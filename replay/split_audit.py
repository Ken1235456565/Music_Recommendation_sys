"""Fail closed on group, text, or label leakage in the frozen pilot."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from replay.common import file_hash, read_jsonl, save_json
from replay.prepare import normalized_text

def audit(corpus,queries,train,qrels,minimum_queries=60):
    failures=[]
    ids=[r["asin"] for r in corpus]
    qids=[r["query_id"] for r in queries]
    if len(ids)!=len(set(ids)):failures.append("duplicate_corpus_asin")
    if len(qids)!=len(set(qids)):failures.append("duplicate_query_id")
    if len(queries)<minimum_queries:failures.append("too_few_queries")
    train_ids={r["asin"] for r in train}
    test_ids=set(ids)
    train_groups={r["group_id"] for r in train}
    test_groups={r["group_id"] for r in corpus}
    if train_ids&test_ids:failures.append("parent_asin_overlap")
    if train_groups&test_groups:failures.append("title_family_overlap")
    qtext=[normalized_text(r["text"]) for r in queries]
    if len(qtext)!=len(set(qtext)):failures.append("duplicate_query_text")
    text_overlap=[]
    for q,t in zip(queries,qtext):
        for collection,name in ((corpus,"corpus"),(train,"train")):
            if any(t and t in normalized_text(d["text"]) for d in collection):
                text_overlap.append({"query_id":q["query_id"],"in":name})
    if text_overlap:failures.append("exact_query_text_containment")
    if set(r["query_id"] for r in qrels)!=set(qids):failures.append("qrel_query_coverage")
    if len({(r["query_id"],r["asin"]) for r in qrels})!=len(qrels):failures.append("duplicate_qrel")
    if any(r["asin"] not in test_ids or r["relevance"]<=0 for r in qrels):failures.append("invalid_qrel")
    query_by_id={q["query_id"]:q for q in queries}
    if any(query_by_id.get(r["query_id"],{}).get("asin")!=r["asin"] for r in qrels):failures.append("weak_label_source_mismatch")
    return {"status":"PASS" if not failures else "FAIL","failures":failures,"parent_asin_overlap":sorted(train_ids&test_ids),
            "title_family_overlap":sorted(train_groups&test_groups),"query_text_overlap":text_overlap,
            "queries":len(queries),"corpus_products":len(corpus),"train_chunks":len(train),
            "label_validity":"Weak same-parent identity only; the audit does not validate human relevance or all cross-edition families"}

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.data/"freeze_manifest.json").read_text())
    changed=[name for name,h in manifest["frozen_hashes"].items() if file_hash(a.data/name)!=h]
    if changed:raise ValueError(f"Frozen input hash mismatch: {changed}")
    report=audit(*[read_jsonl(a.data/f) for f in ("corpus.jsonl","queries.jsonl","train_chunks.jsonl","qrels.jsonl")])
    report["freeze_manifest_sha256"]=file_hash(a.data/"freeze_manifest.json")
    save_json(a.output,report);print(json.dumps(report))
    if report["status"]!="PASS":raise SystemExit(1)

if __name__=="__main__":main()
