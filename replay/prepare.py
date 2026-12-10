"""Freeze a real-data pilot, course preprocessing inputs, and weak retrieval labels."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from replay.common import cap_threads, digest, file_hash, load_kernels, save_json, write_jsonl
cap_threads()

def normalized_text(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))

def family(title):
    # Conservative exact normalized-title family proxy. Album/artist resolution
    # across releases requires curated IDs; this proxy does not establish that.
    return digest(normalized_text(title))

def split_for_group(group):
    return "test" if int(group[:8],16)%5==0 else "train"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--kernels",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--review-lines",type=int,default=10000)
    p.add_argument("--corpus-size",type=int,default=1000)
    p.add_argument("--queries",type=int,default=60)
    a=p.parse_args()
    if (a.output/"freeze_manifest.json").exists(): raise FileExistsError("Inputs already frozen")
    a.output.mkdir(parents=True,exist_ok=True)
    k=load_kernels(a.kernels)
    reviews,raw_count,parent_changes = [],0,0
    with gzip.open(a.raw/"Digital_Music.jsonl.gz","rt") as f:
        for line in f:
            raw_count+=1
            if raw_count>a.review_lines: break
            r=json.loads(line)
            parent=k.clean_basic_text(r.get("parent_asin") or r.get("asin"))
            parent_changes+=parent!=r.get("asin")
            # Keep no user identifier, image, helpfulness, or timestamp fields.
            reviews.append({"asin":parent,"text":r.get("text", ""),"rating":r.get("rating"),
                            "review_title":k.clean_basic_text(r.get("title")),"source_line":raw_count})
    wanted={r["asin"] for r in reviews}
    metadata,meta_rows,duplicate_ids={},0,0
    with gzip.open(a.raw/"meta_Digital_Music.jsonl.gz","rt") as f:
        for line in f:
            meta_rows+=1
            m=json.loads(line)
            pid=m.get("parent_asin")
            if pid not in wanted: continue
            if pid in metadata: duplicate_ids+=1;continue
            title=k.clean_basic_text(m.get("title"))
            if not title: continue
            row={"asin":pid,"title":title,"brand":k.clean_basic_text(m.get("store")),
                 "category_text":k.normalize_category(m.get("categories")),
                 "feature_text":k.list_to_text(m.get("features")),
                 "description_text":k.list_to_text(m.get("description"))}
            row["text"]=k.build_final_text(row)
            row["group_id"]=family(title)
            row["split"]=split_for_group(row["group_id"])
            metadata[pid]=row
    # Process source review text using exact recovered course functions.
    processed=k.process_review_batch_2023_fast(reviews)
    heaps=defaultdict(list)
    seen=defaultdict(lambda:defaultdict(set))
    kept,dups=k.merge_batch_results_into_heaps(processed,heaps,seen)
    train_rows,course_rows=[],[]
    for pid in sorted(heaps):
        if pid not in metadata: continue
        m=dict(metadata[pid])
        m["selected_reviews_text"]=" | ".join(r[3] for r in sorted(heaps[pid],reverse=True))
        m["text"]=k.build_final_text(m)
        course_rows.append(m)
        for i,chunk in enumerate(k.split_text_into_word_chunks(m["text"],180,40)):
            if m["split"]=="train":
                train_rows.append({"asin":pid,"group_id":m["group_id"],"chunk_id":f"{pid}:{i}","text":chunk})
    test_docs=[m for m in metadata.values() if m["split"]=="test"]
    test_docs.sort(key=lambda x:digest(x["asin"]))
    # Select candidates before inspecting model outputs; reserve no positive-only
    # candidate universe: all eligible held-out products act as distractors.
    corpus=test_docs[:a.corpus_size]
    corpus_ids={x["asin"] for x in corpus}
    candidates=[]
    seen_query_text=set()
    processed_lines={digest(x["review_text"]) for x in processed}
    for r in reviews:
        if r["asin"] not in corpus_ids: continue
        text=k.clean_basic_text(r["review_title"]+". "+r["text"])
        if len(text.split())<12 or not k.is_probably_english_fast(text):continue
        text=" ".join(text.split()[:100])
        nh=normalized_text(text)
        if nh in seen_query_text or len(nh.split())<12:continue
        seen_query_text.add(nh)
        candidates.append({"asin":r["asin"],"text":text,"source_line":r["source_line"],"group_id":metadata[r["asin"]]["group_id"]})
    candidates.sort(key=lambda x:digest([x["asin"],x["source_line"]]))
    queries=[]
    used_groups=set()
    for row in candidates:
        if row["group_id"] in used_groups:continue
        used_groups.add(row["group_id"])
        queries.append({"query_id":f"q{len(queries)+1:03d}",**row})
        if len(queries)==a.queries:break
    if len(queries)<a.queries:raise ValueError(f"Only {len(queries)} eligible query families")
    train_rows.sort(key=lambda x:digest(x["chunk_id"]))
    # A deliberately small adaptation workload, separate from the full course run.
    train_rows=train_rows[:128]
    qrels=[{"query_id":q["query_id"],"asin":q["asin"],"relevance":1,"label_type":"weak_same_parent_asin"} for q in queries]
    write_jsonl(a.output/"reviews_sanitized.jsonl",reviews)
    write_jsonl(a.output/"corpus.jsonl",corpus)
    write_jsonl(a.output/"queries.jsonl",queries)
    write_jsonl(a.output/"qrels.jsonl",qrels)
    write_jsonl(a.output/"train_chunks.jsonl",train_rows)
    import polars as pl
    pl.DataFrame(course_rows).write_parquet(a.output/"course_product_input.parquet")
    rowcounts={"review_lines":len(reviews),"metadata_rows_scanned":meta_rows,"metadata_matched":len(metadata),
               "duplicate_metadata_ids":duplicate_ids,"child_to_parent_asin_changes":parent_changes,
               "course_filtered_reviews":len(processed),"course_duplicate_reviews_skipped":dups,
               "course_eligible_products":len(course_rows),"test_eligible_products":len(test_docs),
               "corpus_products":len(corpus),"queries":len(queries),"train_chunks":len(train_rows)}
    hashes={f.name:file_hash(f) for f in sorted(a.output.iterdir()) if f.is_file()}
    manifest={"dataset":"Amazon Reviews 2023 / Digital Music", "sampling":"First N review JSONL lines, metadata matched by parent_asin; fixed SHA256 order for corpus/queries/train pilot", "counts":rowcounts,
              "raw_input_hashes":{f.name:file_hash(f) for f in a.raw.glob("*.gz")},"frozen_hashes":hashes,
              "course_kernels_sha256":file_hash(a.kernels),"chunk_words":180,"overlap_words":40,
              "evaluation":{"query_source":"Held-out real review title and up to 100 words of review text; query text is not used in corpus documents or pilot training",
                            "corpus_source":"Metadata only, held-out parent ASIN and normalized title families",
                            "labels":"Weak known-positive parent-ASIN identity; not human relevance annotations; other products are unjudged",
                            "acceptance_limit":"Does not satisfy independent human relevance evaluation or base-versus-original-course-checkpoint comparison",
                            "query_count":len(queries),"ks":[1,5,10],"metrics":["Recall@K","nDCG@K","MRR"],"bootstrap_samples":1000,"bootstrap_seed":20261210},
              "split":{"group_keys":["parent_asin","exact normalized product title"],"rule":"SHA256(normalized title) mod 5 = 0 -> test, otherwise train",
                       "family_limit":"Exact title is a family proxy, not complete cross-edition or 2018/2023 entity resolution"},
              "current_run_changes":["Map review child ASIN to parent ASIN to join 2023 metadata", "No review text in test index", "Pilot fine-tuning uses 128 train chunks only"],
              "course_stages_replayed":["HTML/space cleaning","review scoring","light English heuristic","truncation at 120 words","duplicate-prefix-and-rating filter","global top-5 review aggregation","product text build","180/40 word chunking"],
              "not_replayed":["Full 2018 training data","2018 LangDetect/MinHash path","original tokenizer truncation stage","sentiment model inference","production service","GPU DDP"]}
    save_json(a.output/"freeze_manifest.json",manifest)
    print(json.dumps(rowcounts))

if __name__=="__main__": main()
