"""Freeze a smaller real-data precision diagnostic before running any dtype.

This keeps lower-precision CPU tests bounded without silently changing the full
1,000-product retrieval experiment. Both workloads and all failed attempts remain.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from replay.common import cap_threads,file_hash,read_jsonl,save_json,write_jsonl
cap_threads()

def main():
    p=argparse.ArgumentParser();p.add_argument("--source-data",type=Path,required=True);p.add_argument("--reference-evaluation",type=Path,required=True)
    p.add_argument("--model-manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    import numpy as np
    corpus=read_jsonl(a.source_data/"corpus.jsonl")
    queries=read_jsonl(a.source_data/"queries.jsonl")[:16]
    positives={q["asin"] for q in queries}
    chosen=[d for d in corpus if d["asin"] in positives]
    chosen.extend([d for d in corpus if d["asin"] not in positives][:64-len(chosen)])
    chosen_ids={d["asin"] for d in chosen}
    # Preserve source corpus order for a reproducible slice of reference arrays.
    selected=[i for i,d in enumerate(corpus) if d["asin"] in chosen_ids]
    chosen=[corpus[i] for i in selected]
    qids={q["query_id"] for q in queries}
    qrels=[r for r in read_jsonl(a.source_data/"qrels.jsonl") if r["query_id"] in qids]
    data=a.output/"frozen";data.mkdir()
    for name,rows in (("corpus.jsonl",chosen),("queries.jsonl",queries),("qrels.jsonl",qrels)):
        write_jsonl(data/name,rows)
    save_json(data/"freeze_manifest.json",{"frozen_hashes":{p.name:file_hash(p) for p in data.glob("*.jsonl")},
              "scope":"CPU precision diagnostic only: 16 real queries, 64 metadata products, including all 16 weak positives and fixed source-order distractors",
              "selection":"First 16 frozen queries; their positives plus first remaining frozen corpus products; no metric or dtype outputs used for selection",
              "source_freeze_sha256":file_hash(a.source_data/"freeze_manifest.json"),"minimum_gold_eval":False})
    np.save(a.output/"base_doc_embeddings.npy",np.load(a.reference_evaluation/"base_doc_embeddings.npy",allow_pickle=False)[selected])
    np.save(a.output/"base_query_embeddings.npy",np.load(a.reference_evaluation/"base_query_embeddings.npy",allow_pickle=False)[:16])
    from replay.precision import run_suite
    run_suite(data,a.model_manifest,a.output,timeout_seconds=120)

if __name__=="__main__":main()
