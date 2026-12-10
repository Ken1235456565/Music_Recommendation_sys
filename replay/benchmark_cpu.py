"""Same-workload serial/process replay with exact recovered course functions."""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import statistics
import time
from replay.common import cap_threads, digest, file_hash, load_kernels, read_jsonl, save_json
cap_threads()
KERNELS=None

def initialize(path):
    global KERNELS
    cap_threads()
    KERNELS=load_kernels(path)

def process_batch(rows):
    return KERNELS.process_review_batch_2023_fast(rows)

def execute(rows, kernel_path, workers, batch_size):
    initialize(kernel_path)
    batches=[rows[i:i+batch_size] for i in range(0,len(rows),batch_size)]
    heaps=defaultdict(list)
    seen=defaultdict(lambda:defaultdict(set))
    kept=dups=0
    start=time.perf_counter()
    if workers==1:
        outputs=map(process_batch,batches)
        for result in outputs:
            a,b=KERNELS.merge_batch_results_into_heaps(result,heaps,seen)
            kept+=a;dups+=b
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),initializer=initialize,initargs=(kernel_path,)) as pool:
            # map preserves source order, including ties and duplicate-rating decisions.
            for result in pool.map(process_batch,batches):
                a,b=KERNELS.merge_batch_results_into_heaps(result,heaps,seen)
                kept+=a;dups+=b
    elapsed=time.perf_counter()-start
    canonical={key:sorted(value,reverse=True) for key,value in sorted(heaps.items())}
    return {"seconds":elapsed,"output_sha256":digest(canonical),"products":len(heaps),"kept_candidates":kept,"duplicates_skipped":dups}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reviews",type=Path,required=True)
    p.add_argument("--kernels",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--repetitions",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=512)
    a=p.parse_args()
    if a.repetitions<5:raise ValueError("At least five measured repetitions are required")
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/"runs.jsonl").exists():raise FileExistsError("Refusing benchmark overwrite")
    rows=read_jsonl(a.reviews)
    runs=[]
    # Each configuration has one excluded full-workload warm-up. Fresh spawn is
    # included for every process run, including measured ones.
    schedule=[(True,0,1),(True,0,2)]+[(False,i,w) for i in range(1,a.repetitions+1) for w in ((1,2) if i%2 else (2,1))]
    with (a.output/"runs.jsonl").open("x") as log:
        for warmup,rep,workers in schedule:
            record={"warmup":warmup,"repetition":rep,"workers":workers,**execute(rows,str(a.kernels),workers,a.batch_size)}
            log.write(json.dumps(record)+"\n");log.flush()
            runs.append(record)
            print(json.dumps(record),flush=True)
    summaries={}
    for workers in (1,2):
        times=[r["seconds"] for r in runs if r["workers"]==workers and not r["warmup"]]
        summaries[str(workers)]={"n":len(times),"mean_seconds":statistics.mean(times),"stdev_seconds":statistics.stdev(times),"median_seconds":statistics.median(times),"min_seconds":min(times),"max_seconds":max(times)}
    base=summaries["1"]["mean_seconds"]
    for workers in (1,2):
        summaries[str(workers)]["speedup_vs_serial_mean"]=base/summaries[str(workers)]["mean_seconds"]
        summaries[str(workers)]["efficiency"]=summaries[str(workers)]["speedup_vs_serial_mean"]/workers
    report={"input_sha256":file_hash(a.reviews),"course_kernels_sha256":file_hash(a.kernels),"input_rows":len(rows),"batch_size":a.batch_size,
            "native_threads_per_process":1,"max_python_workers":2,"warmups_per_config":1,"measured_repetitions_per_config":a.repetitions,
            "timer":"perf_counter; preprocessing, global duplicate/top-5 reduction, pool startup and teardown included; input disk read, kernel import and hash calculation excluded",
            "order":"Alternating serial/process measured run order", "measurement_scope":"2023 fast review kernel only; not full CPU pipeline, embedding, or GPU workload",
            "output_hashes_identical":len({r["output_sha256"] for r in runs})==1,"summaries":summaries,
            "limitation":"Small deterministic prefix on shared local hardware; no full-data or cluster extrapolation"}
    save_json(a.output/"summary.json",report)
    if not report["output_hashes_identical"]:raise SystemExit("FAIL: outputs differ")

if __name__=="__main__":main()
