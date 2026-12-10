"""Prepare traceable real review evidence using the original cleaning workflow."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
from replay.common import cap_threads,digest,file_hash,load_kernels,read_jsonl,save_json,write_jsonl
cap_threads()
import numpy as np

def diverse_indices(embeddings,k):
    """Greedy low-average-similarity selection with a stable source-order anchor."""
    a=np.asarray(embeddings,dtype=np.float32)
    if a.ndim!=2 or not np.isfinite(a).all() or k<1:raise ValueError("Invalid diversity input")
    if len(a)<=k:return list(range(len(a)))
    norms=np.linalg.norm(a,axis=1,keepdims=True)
    if (norms==0).any():raise ValueError("Zero embedding")
    a=a/norms
    selected=[0]  # inputs are in stable review-ID order, not floating norm order
    while len(selected)<k:
        remaining=[i for i in range(len(a)) if i not in selected]
        means=(a[remaining]@a[selected].T).mean(axis=1)
        selected.append(remaining[int(np.argmin(means))])
    return selected

def prepare_reviews(rows,kernels,exclude_lines=()):
    """Preserve source identity around exact original per-review processing."""
    lookup=defaultdict(list)
    excluded=set(exclude_lines)
    for row in rows:
        if row["source_line"] in excluded:continue
        clean=kernels.truncate_by_words(kernels.clean_basic_text(row["text"]),120)
        lookup[(row["asin"],clean,row.get("rating"))].append(row)
    processed=kernels.process_review_batch_2023_fast([r for r in rows if r["source_line"] not in excluded])
    result=[];seen=set()
    for row in processed:
        rating=row.get("rating")
        if rating is None or not 1<=rating<=5:continue
        key=(row["asin"],row["review_text"],rating)
        original=lookup.get(key,[])
        if not original:raise ValueError("Processed review has no source row")
        source=original.pop(0)
        duplicate=(row["asin"],row["dup_key"],rating)
        if duplicate in seen:continue
        seen.add(duplicate)
        result.append({"review_id":digest([source["source_line"],source["asin"],row["review_text"],rating]),
                       "asin":row["asin"],"source_line":source["source_line"],"text":row["review_text"],"rating":rating,
                       "review_score":row["review_score"],"text_transform":"course HTML/space cleaning and at most120 words"})
    return result

def make_context(data,kernels,output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    corpus=read_jsonl(data/"corpus.jsonl")
    queries=read_jsonl(data/"queries.jsonl")
    excluded={q["source_line"] for q in queries}
    rows=prepare_reviews(read_jsonl(data/"reviews_sanitized.jsonl"),load_kernels(kernels),excluded)
    by_asin=defaultdict(list)
    for row in rows:by_asin[row["asin"]].append(row)
    contexts=[]
    for product in corpus:
        records=sorted(by_asin[product["asin"]],key=lambda r:(-r["review_score"],r["review_id"]))
        ratings=[r["rating"] for r in records]
        contexts.append({"asin":product["asin"],"reviews":records[:20],"available_filtered_review_count":len(records),
             "rating_summary":{"basis":"Stars of retained real reviews in the fixed10k-record sample; not predicted sentiment or full-catalog ratings",
                 "n":len(ratings),"mean":float(np.mean(ratings)) if ratings else None,
                 "positive_4_to_5":sum(r>=4 for r in ratings),"neutral_3":sum(r==3 for r in ratings),"negative_1_to_2":sum(r<=2 for r in ratings)}})
    write_jsonl(output/"contexts.jsonl",contexts)
    manifest={"contexts_path":str((output/"contexts.jsonl").resolve()),"contexts_sha256":file_hash(output/"contexts.jsonl"),
              "corpus_sha256":file_hash(data/"corpus.jsonl"),"source_reviews_path":str((data/"reviews_sanitized.jsonl").resolve()),
              "source_reviews_sha256":file_hash(data/"reviews_sanitized.jsonl"),"source_queries_sha256":file_hash(data/"queries.jsonl"),
              "excluded_query_source_lines":sorted(excluded),"products":len(contexts),"products_with_reviews":sum(bool(x["reviews"]) for x in contexts),
              "retained_review_candidates":sum(len(x["reviews"]) for x in contexts),"model_role":"Review evidence is displayed separately from metadata-only retrieval; not used to score the frozen review-prose queries"}
    save_json(output/"manifest.json",manifest)
    return manifest

def make_workload(data,kernels,output,groups=12,k=5,max_candidates=8):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    by_asin=defaultdict(list)
    for row in prepare_reviews(read_jsonl(data/"reviews_sanitized.jsonl"),load_kernels(kernels)):
        by_asin[row["asin"]].append(row)
    eligible=sorted((a for a,rs in by_asin.items() if len(rs)>k),key=digest)
    if len(eligible)<groups:raise ValueError("Not enough genuine ASIN groups with more candidates than k")
    records=[]
    for asin in eligible[:groups]:
        records.extend(sorted(by_asin[asin],key=lambda r:r["review_id"])[:max_candidates])
    if any(sum(r["asin"]==a for r in records)<=k for a in eligible[:groups]):raise ValueError("Vacuous diversity group")
    write_jsonl(output/"reviews.jsonl",records)
    manifest={"data_path":str((output/"reviews.jsonl").resolve()),"data_sha256":file_hash(output/"reviews.jsonl"),"source_reviews_sha256":file_hash(data/"reviews_sanitized.jsonl"),
              "groups":groups,"texts":len(records),"selection_k":k,"grouping":"Actual parent ASIN; every group has strictly more candidates than selected k",
              "group_counts":{a:sum(r["asin"]==a for r in records) for a in eligible[:groups]},"queries_or_relevance_labels":False}
    save_json(output/"manifest.json",manifest)
    return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["context","workload"]);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--kernels",type=Path,default=Path("course/datawash_2023.py"));p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=make_context(a.data,a.kernels,a.output) if a.mode=="context" else make_workload(a.data,a.kernels,a.output)
    print(json.dumps({k:v for k,v in r.items() if k not in {"excluded_query_source_lines","group_counts"}}))

if __name__=="__main__":main()
