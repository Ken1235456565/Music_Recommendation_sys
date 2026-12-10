"""Same-workload CPU precision runs isolated behind a finite per-dtype budget."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
from replay.common import cap_threads,file_hash,read_jsonl,save_json,write_jsonl
cap_threads()

def worker(data,model_manifest,output,name):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from replay.evaluate import encode,metric_result
    from replay.metrics import rank_scores
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest=json.loads(model_manifest.read_text())
    frozen=json.loads((data/"freeze_manifest.json").read_text())
    if any(file_hash(data/n)!=h for n,h in frozen["frozen_hashes"].items()):raise ValueError("Frozen data integrity failure")
    snapshot=Path(manifest["snapshot_path"])
    if any(file_hash(snapshot/n)!=h for n,h in manifest["files_sha256"].items()):raise ValueError("Model integrity failure")
    os.environ["HF_HOME"]=str(model_manifest.parent/"cache")
    os.environ["HF_HUB_OFFLINE"]="1"
    corpus,queries,qrels=[read_jsonl(data/f) for f in ("corpus.jsonl","queries.jsonl","qrels.jsonl")]
    base_de=np.load(output/"base_doc_embeddings.npy",allow_pickle=False)
    base_qe=np.load(output/"base_query_embeddings.npy",allow_pickle=False)
    base_scores=base_qe@base_de.T
    ids=[d["asin"] for d in corpus]
    base_top=rank_scores(base_scores,ids)
    dtype={"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[name]
    progress={"precision":name,"phase":"load","started_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"completed_repetitions":0}
    save_json(output/f"bounded_{name}.progress.json",progress)
    model=SentenceTransformer(str(snapshot),device="cpu",local_files_only=True,trust_remote_code=False)
    model.max_seq_length=256;model.to(dtype=dtype);model.eval()
    progress["phase"]="warmup";save_json(output/f"bounded_{name}.progress.json",progress)
    encode(model,[d["text"] for d in corpus],32);encode(model,[q["text"] for q in queries],32)
    rows=[]
    for rep in range(1,6):
        progress.update(phase="measured",current_repetition=rep);save_json(output/f"bounded_{name}.progress.json",progress)
        de,ds=encode(model,[d["text"] for d in corpus],32);qe,qs=encode(model,[q["text"] for q in queries],32)
        scores=qe@de.T
        per,metrics=metric_result(scores,corpus,queries,qrels)
        low_top=rank_scores(scores,ids)
        j=[len(set(x[:10])&set(y[:10]))/len(set(x[:10])|set(y[:10])) for x,y in zip(base_top,low_top)]
        row={"precision":name,"repetition":rep,"doc_seconds":ds,"query_seconds":qs,"total_encode_seconds":ds+qs,
             "score_mae_vs_fp32":float(np.abs(base_scores-scores).mean()),"top10_jaccard_mean":float(np.mean(j)),"metrics":metrics}
        rows.append(row);write_jsonl(output/f"bounded_{name}.runs.jsonl",rows)
        write_jsonl(output/f"bounded_{name}.per_query.jsonl",per)
        progress["completed_repetitions"]=rep;save_json(output/f"bounded_{name}.progress.json",progress)
        print(json.dumps({k:v for k,v in row.items() if k!="metrics"}),flush=True)
    times=[r["total_encode_seconds"] for r in rows]
    result={"status":"PASS","runs":5,"warmups":1,"mean_seconds":statistics.mean(times),"stdev_seconds":statistics.stdev(times),
            "metrics":rows[-1]["metrics"],"score_mae_vs_fp32":rows[-1]["score_mae_vs_fp32"],"top10_jaccard_mean":rows[-1]["top10_jaccard_mean"],
            "input_products":len(corpus),"input_queries":len(queries),"device":"cpu","threads":1}
    save_json(output/f"bounded_{name}.result.json",result)

def run_suite(data,model_manifest,output,timeout_seconds=120):
    output=Path(output)
    if (output/"precision.json").exists():raise FileExistsError("Refusing precision suite overwrite")
    results={}
    for name in ("fp32","fp16","bf16"):
        argv=[sys.executable,"-m","replay.precision","--worker",name,"--data",str(data),"--model-manifest",str(model_manifest),"--output",str(output)]
        start=time.perf_counter()
        receipt={"argv":argv,"started_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"timeout_seconds":timeout_seconds}
        with (output/f"bounded_{name}.stdout.log").open("xb") as stdout,(output/f"bounded_{name}.stderr.log").open("xb") as stderr:
            try:
                process=subprocess.run(argv,stdout=stdout,stderr=stderr,timeout=timeout_seconds,check=False)
                receipt["returncode"]=process.returncode
                if process.returncode==0:
                    results[name]=json.loads((output/f"bounded_{name}.result.json").read_text())
                else:
                    results[name]={"status":"FAIL","returncode":process.returncode,"stderr":str(output/f"bounded_{name}.stderr.log")}
            except subprocess.TimeoutExpired:
                receipt["returncode"]="TIMEOUT"
                results[name]={"status":"BLOCKED_TIMEOUT","timeout_seconds":timeout_seconds,"progress_path":str(output/f"bounded_{name}.progress.json"),
                               "not_claimable":"No completed throughput or retrieval-quality result for this precision"}
        receipt["elapsed_seconds"]=time.perf_counter()-start
        save_json(output/f"bounded_{name}.command.json",receipt)
        save_json(output/"precision.bounded.partial.json",results)
        print(json.dumps({"precision":name,**{k:v for k,v in results[name].items() if k!="metrics"}}),flush=True)
    save_json(output/"precision.json",results)
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument("--worker",choices=["fp32","fp16","bf16"])
    p.add_argument("--data",type=Path,required=True);p.add_argument("--model-manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--timeout-seconds",type=int,default=120);a=p.parse_args()
    if a.worker:
        try:worker(a.data,a.model_manifest,a.output,a.worker)
        except Exception as e:
            save_json(a.output/f"bounded_{a.worker}.failure.json",{"type":type(e).__name__,"error":str(e),"traceback":traceback.format_exc()})
            raise
    else:run_suite(a.data,a.model_manifest,a.output,a.timeout_seconds)

if __name__=="__main__":main()
