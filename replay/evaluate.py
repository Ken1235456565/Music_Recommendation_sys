"""Local CPU retrieval baseline and small real-data SimCSE adaptation experiment.

Known-positive ASIN labels are weak labels. Results do not measure human relevance
and do not reconstruct the unavailable original course model checkpoint.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import gc
import importlib.metadata as im
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time
import traceback
from replay.common import cap_threads, file_hash, read_jsonl, save_json, write_jsonl
cap_threads()
import numpy as np
import torch
from replay.metrics import aggregate,per_query_metrics,rank_scores
from replay.split_audit import audit
from replay.grouped_sampling import grouped_batches

def environment():
    def sysctl(name):
        result=subprocess.run(["sysctl","-n",name],capture_output=True,text=True)
        return result.stdout.strip() if result.returncode==0 else None
    return {"platform":platform.platform(),"machine":platform.machine(),"processor":sysctl("machdep.cpu.brand_string"),
            "physical_cores":sysctl("hw.physicalcpu"),"logical_cores":sysctl("hw.logicalcpu"),"ram_bytes":sysctl("hw.memsize"),
            "torch":torch.__version__,"cuda_available":torch.cuda.is_available(),"mps_available":torch.backends.mps.is_available(),
            "device_used":"cpu","torch_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
            "thread_environment":{key:os.environ.get(key) for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","POLARS_MAX_THREADS","TOKENIZERS_PARALLELISM")},
            "packages":{d.metadata["Name"]:d.version for d in im.distributions()},
            "hardware_limit":"No CUDA GPU. CPU inference and pilot training only. No hardware purchase or cloud resource provisioned."}

def metric_result(scores,corpus,queries,qrels):
    ids=[c["asin"] for c in corpus]
    orders=rank_scores(scores,ids)
    rel=defaultdict(dict)
    for r in qrels:rel[r["query_id"]][r["asin"]]=r["relevance"]
    per=[]
    for q,order in zip(queries,orders):
        ranked=[ids[i] for i in order]
        per.append({"query_id":q["query_id"],"positive_asin":q["asin"],"top10":ranked[:10],
                    "positive_rank":ranked.index(q["asin"])+1,"metrics":per_query_metrics(ranked,rel[q["query_id"]])})
    return per,aggregate(per)

def encode(model,texts,batch_size):
    start=time.perf_counter()
    arr=model.encode(texts,batch_size=batch_size,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
    return arr.astype(np.float32),time.perf_counter()-start

def train_pilot(model,rows,output,seed,epochs=2,batch=16):
    from sentence_transformers import losses
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model.train()
    loss_fn=losses.MultipleNegativesRankingLoss(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    log=[]
    start=time.perf_counter()
    generator=torch.Generator().manual_seed(seed)
    output.mkdir(parents=True,exist_ok=True)
    with (output/"steps.jsonl").open("x") as f:
        for epoch in range(epochs):
            batches,sampling=grouped_batches(rows,batch,seed+epoch)
            save_json(output/f"sampling_epoch{epoch+1}.json",sampling)
            for indices in batches:
                texts=[rows[i]["text"] for i in indices]
                features=[model.tokenize(texts),model.tokenize(texts)]
                optimizer.zero_grad(set_to_none=True)
                loss=loss_fn(features,None)
                if not torch.isfinite(loss):raise ValueError("Non-finite training loss")
                loss.backward()
                gradnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
                row={"epoch":epoch+1,"step":len(log)+1,"batch_samples":len(texts),"loss":float(loss.detach()),"gradient_norm":float(gradnorm)}
                f.write(json.dumps(row)+"\n");f.flush();log.append(row)
    elapsed=time.perf_counter()-start
    model.eval()
    model.save(str(output/"model"),safe_serialization=True)
    report={"seed":seed,"epochs":epochs,"train_chunks":len(rows),"batch_size":batch,"steps":len(log),"seconds":elapsed,
            "optimizer":"AdamW","learning_rate":2e-5,"weight_decay":.01,"gradient_clip_norm":1.0,
            "loss":"MultipleNegativesRankingLoss; paired identical real texts, independent dropout views",
            "negative_scope":"In-batch only, one CPU process; not distributed training", "precision":"FP32","last_loss":log[-1]["loss"],
            "batch_sampling":"One exact-normalized-title family per batch; unpairable singleton tails are recorded, not used as negatives",
            "checkpoint_hashes":{str(f.relative_to(output/"model")):file_hash(f) for f in sorted((output/"model").rglob("*")) if f.is_file()},
            "comparison_limit":"New 128-chunk pilot; original 963,448-row course checkpoint is unavailable"}
    save_json(output/"training.json",report)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--model-manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skip-precision",action="store_true",help="Run precision separately with replay.precision")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/"results.json").exists():raise FileExistsError("Refusing to overwrite evaluation")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    save_json(a.output/"environment.json",environment())
    os.environ["HF_HOME"]=str(a.model_manifest.parent/"cache")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
    manifest=json.loads((a.data/"freeze_manifest.json").read_text())
    changed=[name for name,h in manifest["frozen_hashes"].items() if file_hash(a.data/name)!=h]
    if changed:raise ValueError(f"Frozen data changed: {changed}")
    model_manifest=json.loads(a.model_manifest.read_text())
    path=Path(model_manifest["snapshot_path"])
    if any(file_hash(path/name)!=h for name,h in model_manifest["files_sha256"].items()):raise ValueError("Base model hash mismatch")
    corpus,queries,train,qrels=[read_jsonl(a.data/n) for n in ("corpus.jsonl","queries.jsonl","train_chunks.jsonl","qrels.jsonl")]
    audit_report=audit(corpus,queries,train,qrels)
    save_json(a.output/"split_audit.json",audit_report)
    if audit_report["status"]!="PASS":raise ValueError("Leakage audit failed")
    config={"device":"cpu","threads":1,"model_revision":model_manifest["revision"],"max_sequence_length":256,"encode_batch_size":32,
            "fine_tune_seeds":[17,29,43],"train_epochs":2,"train_batch_size":16,
            "precision_comparison":["float32","float16","bfloat16"],"precision_repetitions":5,"precision_warmups":1,
            "precision_scope":"CPU model arithmetic and output agreement on frozen real corpus/queries; no CUDA claim",
            "label_scope":"Weak known-positive ASIN identity; unjudged products treated as no known positive",
            "freeze_manifest_sha256":file_hash(a.data/"freeze_manifest.json"),"tie_policy":"score descending, ASIN ascending"}
    save_json(a.output/"config.json",config)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sentence_transformers import SentenceTransformer
    results={}
    # Lexical baseline has no fitting on queries, labels, or train data.
    start=time.perf_counter()
    vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english",max_features=50000)
    docs=vectorizer.fit_transform([d["text"] for d in corpus]);qs=vectorizer.transform([q["text"] for q in queries])
    scores=(qs@docs.T).toarray()
    per,metrics=metric_result(scores,corpus,queries,qrels)
    results["tfidf"]={"metrics":metrics,"seconds":time.perf_counter()-start,"config":{"ngram_range":[1,2],"stop_words":"english","max_features":50000,"fit_scope":"corpus metadata only"}}
    write_jsonl(a.output/"tfidf.per_query.jsonl",per)
    save_json(a.output/"results.partial.json",results)
    model=SentenceTransformer(str(path),device="cpu",local_files_only=True,trust_remote_code=False)
    model.max_seq_length=256;model.eval()
    model.encode(["Warm-up for the local CPU retrieval experiment."],show_progress_bar=False)
    de,doc_seconds=encode(model,[d["text"] for d in corpus],32)
    qe,query_seconds=encode(model,[q["text"] for q in queries],32)
    np.save(a.output/"base_doc_embeddings.npy",de);np.save(a.output/"base_query_embeddings.npy",qe)
    base_scores=qe@de.T
    per,metrics=metric_result(base_scores,corpus,queries,qrels)
    results["base_fp32"]={"metrics":metrics,"doc_encode_seconds":doc_seconds,"query_encode_seconds":query_seconds}
    write_jsonl(a.output/"base_fp32.per_query.jsonl",per)
    save_json(a.output/"results.partial.json",results)
    print(json.dumps({"completed":"base_fp32","metrics":metrics}),flush=True)
    del model;gc.collect()
    for seed in config["fine_tune_seeds"]:
        model=SentenceTransformer(str(path),device="cpu",local_files_only=True,trust_remote_code=False)
        model.max_seq_length=256
        training=train_pilot(model,train,a.output/f"pilot_seed{seed}",seed)
        de,_=encode(model,[d["text"] for d in corpus],32);qe,_=encode(model,[q["text"] for q in queries],32)
        np.save(a.output/f"pilot_seed{seed}"/"doc_embeddings.npy",de)
        np.save(a.output/f"pilot_seed{seed}"/"query_embeddings.npy",qe)
        per,metrics=metric_result(qe@de.T,corpus,queries,qrels)
        results[f"pilot_seed{seed}"]={"metrics":metrics,"training":training}
        write_jsonl(a.output/f"pilot_seed{seed}.per_query.jsonl",per)
        save_json(a.output/"results.partial.json",results)
        print(json.dumps({"completed":f"pilot_seed{seed}","seconds":training["seconds"],"metrics":metrics}),flush=True)
        del model;gc.collect()
    # Precision runs use isolated workers and a finite wall-time budget.
    from replay.precision import run_suite
    if not a.skip_precision:
        run_suite(a.data,a.model_manifest,a.output,timeout_seconds=120)
    results["pilot_variation"]={key:{"mean":statistics.mean(results[f"pilot_seed{s}"]["metrics"][key]["mean"] for s in config["fine_tune_seeds"]),
                                          "stdev":statistics.stdev(results[f"pilot_seed{s}"]["metrics"][key]["mean"] for s in config["fine_tune_seeds"])} for key in results["base_fp32"]["metrics"]}
    save_json(a.output/"results.json",results)
    print("Evaluation finished. Weak-label quality, training losses, and encode timings are separate artifacts.",flush=True)

if __name__=="__main__":main()
