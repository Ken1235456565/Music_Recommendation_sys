"""Bounded course inference replay on actual ASIN groups and real local devices.

The original CUDA helper is preserved. This runner reuses its manual tokenize /
Transformer / mean-pooling path, fixes report schema and group validity, and adds
explicit synchronization, persistent workers, finite failure handling and CPU/MPS.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import dataclass,asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import time
import traceback
from replay.common import cap_threads,file_hash,read_jsonl,save_json,write_jsonl
cap_threads()
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"

@dataclass
class RunResult:
    config:str
    workers:int
    backend:str
    precision:str
    repetition:int
    warmup:bool
    wall_seconds:float
    texts:int
    throughput:float
    parallel_eff_pct:float|None=None
    cosine_mae:float|None=None
    jaccard_mean:float|None=None

def format_summary(row):
    # The original summary crashed because the container lacked this field.
    r=asdict(row) if isinstance(row,RunResult) else row
    efficiency=r.get("parallel_eff_pct")
    return f"{r['config']}: {r['wall_seconds']:.4f}s; efficiency="+("n/a" if efficiency is None else f"{efficiency:.1f}%")

def validate_manual_encoder(snapshot):
    modules=json.loads((Path(snapshot)/"modules.json").read_text())
    kinds=[row["type"].rsplit(".",1)[-1] for row in modules]
    if kinds not in (["Transformer","Pooling"],["Transformer","Pooling","Normalize"]):
        raise ValueError("Original fast path only supports Transformer/mean-Pooling/(Normalize); use the complete model.encode path for other module structures")
    pooling=json.loads((Path(snapshot)/modules[1]["path"]/"config.json").read_text())
    other=[v for key,v in pooling.items() if key.startswith("pooling_mode_") and key!="pooling_mode_mean_tokens"]
    if not pooling.get("pooling_mode_mean_tokens") or any(other):raise ValueError("Manual encoder requires mean-only pooling")
    return {"module_types":kinds,"mean_only_pooling":True}

def worker(connection,snapshot,texts,backend,rank,precision,batch_size,padding_length):
    try:
        cap_threads()
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        from sentence_transformers import SentenceTransformer
        from course.controlled_encoder import encode_controlled
        device=torch.device(f"cuda:{rank}" if backend=="cuda" else backend)
        if backend=="cuda" and (not torch.cuda.is_available() or rank>=torch.cuda.device_count()):raise RuntimeError("Requested CUDA device unavailable")
        if backend=="mps" and not torch.backends.mps.is_available():raise RuntimeError("MPS unavailable")
        model=SentenceTransformer(snapshot,device=str(device),local_files_only=True,trust_remote_code=False)
        model.max_seq_length=256
        def sync():
            if backend=="cuda":torch.cuda.synchronize(device)
            elif backend=="mps":torch.mps.synchronize()
        connection.send({"status":"READY","rank":rank,"backend":backend})
        while True:
            request=connection.recv()
            if request=="STOP":break
            if backend=="cuda":torch.cuda.reset_peak_memory_stats(device)
            sync();start=time.perf_counter()
            emb,token_work=encode_controlled(texts,model,precision,batch_size,padding_length,device)
            sync();encode_seconds=time.perf_counter()-start
            convert_start=time.perf_counter();array=emb.detach().float().cpu().numpy();sync()
            transfer_seconds=time.perf_counter()-convert_start
            memory={"scope":"unavailable on CPU"}
            if backend=="cuda":memory={"peak_allocated_bytes":torch.cuda.max_memory_allocated(device),"scope":"per-device peak during this encode"}
            elif backend=="mps":memory={"current_allocated_bytes":torch.mps.current_allocated_memory(),"driver_allocated_bytes":torch.mps.driver_allocated_memory(),"scope":"post-encode snapshot, not peak VRAM"}
            connection.send({"status":"OK","rank":rank,"embeddings":array,"encode_seconds":encode_seconds,
                             "transfer_convert_seconds":transfer_seconds,"memory":memory,"token_work":token_work})
    except BaseException as exc:
        try:connection.send({"status":"ERROR","rank":rank,"type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc()})
        except (OSError,EOFError,BrokenPipeError):pass
    finally:connection.close()

def receive(connection,timeout):
    if not connection.poll(timeout):raise TimeoutError(f"Worker did not respond in {timeout}s")
    try:message=connection.recv()
    except EOFError as e:raise RuntimeError("Worker exited without a response") from e
    if message.get("status")=="ERROR":raise RuntimeError(json.dumps(message))
    return message

def agreement(reference,test,records,k):
    import numpy as np
    groups=defaultdict(list)
    for i,r in enumerate(records):groups[r["asin"]].append(i)
    from replay.review_evidence import diverse_indices
    jaccards={}
    for asin,idx in groups.items():
        if len(idx)<=k:raise ValueError("Diversity comparison needs candidates>k for every true ASIN")
        first={idx[i] for i in diverse_indices(reference[idx],k)}
        other={idx[i] for i in diverse_indices(test[idx],k)}
        jaccards[asin]=len(first&other)/len(first|other)
    return float(np.abs(reference@reference.T-test@test.T).mean()),jaccards

def run_config(config,records,snapshot,output,repetitions,reference,timeout,padding_length):
    import numpy as np
    backend,count,precision=config.split(":");count=int(count)
    if backend not in {"cpu","mps","cuda"} or precision not in {"fp32","fp16","bf16"}:raise ValueError("Unsupported configuration")
    if count<1 or count>len(records) or backend=="cpu" and count>2 or backend=="mps" and count!=1:raise ValueError("Unsafe/unavailable worker count")
    if backend=="cuda":
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()<count:return None,{"status":"BLOCKED","reason":"Requested CUDA devices unavailable"},reference
    ctx=mp.get_context("spawn");procs=[];connections=[];runs=[]
    size=(len(records)+count-1)//count
    start_load=time.perf_counter()
    try:
        for rank in range(count):
            parent,child=ctx.Pipe()
            texts=[r["text"] for r in records[rank*size:(rank+1)*size]]
            proc=ctx.Process(target=worker,args=(child,snapshot,texts,backend,rank,precision,32,padding_length))
            proc.start();child.close();procs.append(proc);connections.append(parent)
        for c in connections:
            if receive(c,timeout).get("status")!="READY":raise RuntimeError("Worker readiness failure")
        load_seconds=time.perf_counter()-start_load
        for rep in range(repetitions+1):
            start=time.perf_counter()
            for c in connections:c.send("ENCODE")
            replies=[receive(c,timeout) for c in connections]
            if sum(m["token_work"]["padded_token_slots"] for m in replies)!=len(records)*padding_length:raise ValueError("Padded workload changed across workers")
            matrix=np.concatenate([m["embeddings"] for m in replies])
            elapsed=time.perf_counter()-start
            if matrix.shape[0]!=len(records) or not np.isfinite(matrix).all():raise ValueError("Invalid worker embeddings")
            if reference is None:reference=matrix.copy();np.save(output/"reference_embeddings.npy",reference)
            mae,jaccards=agreement(reference,matrix,records,5)
            row=asdict(RunResult(config,count,backend,precision,rep,rep==0,elapsed,len(records),len(records)/elapsed,cosine_mae=mae,jaccard_mean=float(np.mean(list(jaccards.values())))))
            row.update(worker_measurements=[{k:v for k,v in r.items() if k!="embeddings"} for r in replies],per_asin_jaccard=jaccards)
            runs.append(row)
            write_jsonl(output/(config.replace(":","_")+".runs.jsonl"),runs)
            np.save(output/(config.replace(":","_")+f".rep{rep}.npy"),matrix)
            print(json.dumps({k:v for k,v in row.items() if k not in {"worker_measurements","per_asin_jaccard"}}),flush=True)
        measured=[r["wall_seconds"] for r in runs if not r["warmup"]]
        summary={"status":"PASS","repetitions":repetitions,"excluded_warmups":1,"model_load_and_startup_seconds":load_seconds,
                 "mean_seconds":statistics.mean(measured),"stdev_seconds":statistics.stdev(measured),
                 "last_cosine_mae":runs[-1]["cosine_mae"],"last_diversity_jaccard":runs[-1]["jaccard_mean"],
                 "parallel_eff_pct":None,"backend":backend,"precision":precision,"workers":count}
        return runs,summary,reference
    finally:
        for c in connections:
            try:c.send("STOP")
            except (OSError,EOFError):pass
        for proc in procs:
            proc.join(3)
            if proc.is_alive():proc.terminate();proc.join(3)
        for c in connections:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--workload",type=Path,required=True);p.add_argument("--model-manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--configs",nargs="+",default=["cpu:1:fp32","cpu:2:fp32","mps:1:fp32","mps:1:fp16"])
    p.add_argument("--repetitions",type=int,default=5);p.add_argument("--timeout",type=int,default=120);a=p.parse_args()
    if a.repetitions<5:raise ValueError("At least5 measured repetitions required")
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    workload=json.loads(a.workload.read_text());model=json.loads(a.model_manifest.read_text())
    if file_hash(workload["data_path"])!=workload["data_sha256"]:raise ValueError("Workload changed")
    snapshot=Path(model["snapshot_path"])
    if any(file_hash(snapshot/n)!=h for n,h in model["files_sha256"].items()):raise ValueError("Model changed")
    structure=validate_manual_encoder(snapshot)
    os.environ["HF_HOME"]=str(a.model_manifest.parent/"cache");os.environ["HF_HUB_OFFLINE"]="1"
    records=read_jsonl(workload["data_path"]);reference=None;results={}
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    tokens=tokenizer([r["text"] for r in records],padding=True,truncation=True,max_length=256,return_tensors="pt")
    padding_length=tokens["input_ids"].shape[1]
    save_json(a.output/"protocol.json",{"workload_sha256":file_hash(a.workload),"model_manifest_sha256":file_hash(a.model_manifest),"model_revision":model["revision"],"configs":a.configs,
        "validated_model_structure":structure,"max_sequence_length":256,"batch_size_per_worker":32,
        "source":"course/controlled_encoder.py adapts the original Transformer/mean-pooling path, reuses original _mean_pool and fixes padding before sharding; original helper bytes preserved",
        "global_padding_length":padding_length,"fixed_padded_token_slots":len(records)*padding_length,"fixed_nonpadding_tokens":int(tokens["attention_mask"].sum()),
        "controlled_encoder_sha256":file_hash(Path(__file__).resolve().parents[1]/"course/controlled_encoder.py"),
        "hardware":"Current local hardware; CPU and Apple MPS measured separately from original RTX/CUDA runs",
        "max_native_threads":1,"mps_cpu_fallback":False,"timeout_per_worker_response_seconds":a.timeout,
        "timing":"Parent wall time: send encode requests through receipt+concatenation, including tokenizer, transfer, Transformer, pooling, normalization, CPU conversion and IPC. Model load/startup excluded; full warmup excluded per configuration.",
        "quality_scope":"Actual-ASIN diversity-set agreement and pairwise cosine drift; no retrieval-relevance or gold-quality claim"})
    for config in a.configs:
        try:_,summary,reference=run_config(config,records,str(snapshot),a.output,a.repetitions,reference,a.timeout,padding_length)
        except Exception as exc:
            summary={"status":"FAIL","type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc()}
            save_json(a.output/(config.replace(":","_")+".failure.json"),summary)
        results[config]=summary;save_json(a.output/"summary.partial.json",results)
    for name,row in results.items():
        base=results.get(f"{row.get('backend')}:1:{row.get('precision')}")
        if row["status"]=="PASS" and base and base["status"]=="PASS":
            row["same_backend_speedup_vs_one_worker"]=base["mean_seconds"]/row["mean_seconds"]
            row["parallel_eff_pct"]=100*row["same_backend_speedup_vs_one_worker"]/row["workers"]
    save_json(a.output/"summary.json",results)
    (a.output/"summary.txt").write_text("\n".join(format_summary({"config":name,"wall_seconds":r["mean_seconds"],"parallel_eff_pct":r["parallel_eff_pct"]}) if r["status"]=="PASS" else f"{name}: {r['status']}" for name,r in results.items())+"\n")
    print(json.dumps({k:{n:v for n,v in r.items() if n not in {"traceback","error"}} for k,r in results.items()}),flush=True)

if __name__=="__main__":main()
