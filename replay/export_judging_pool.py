"""Export a blinded real-example pool with blank judgments; never invent labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from replay.common import digest,file_hash,read_jsonl,save_json,write_jsonl

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    queries={q["query_id"]:q for q in read_jsonl(a.data/"queries.jsonl")}
    corpus={d["asin"]:d for d in read_jsonl(a.data/"corpus.jsonl")}
    pool={qid:{q["asin"]} for qid,q in queries.items()}
    runs=["tfidf","base_fp32","pilot_seed17","pilot_seed29","pilot_seed43"]
    for name in runs:
        for row in read_jsonl(a.evaluation/f"{name}.per_query.jsonl"):
            pool[row["query_id"]].update(row["top10"])
    records=[]
    for qid in sorted(queries):
        # Stable blinded order; no model name, score or known-positive flag.
        for pid in sorted(pool[qid],key=lambda x:digest([qid,x])):
            d=corpus[pid]
            records.append({"query_id":qid,"query_text":queries[qid]["text"],"candidate_asin":pid,"product_title":d["title"],"product_metadata":d["text"],
                            "relevance":None,"annotator":None,"judged_at":None,"comment":None})
    write_jsonl(a.output,records)
    save_json(a.output.with_suffix(".manifest.json"),{"queries":len(queries),"candidate_pairs":len(records),"sha256":file_hash(a.output),
        "judgments_filled":0,"grades":{"0":"irrelevant","1":"partly relevant","2":"relevant"},
        "review_instructions":"Independently judge the requested music intent from the query and metadata. Leave uncertain examples unjudged with a comment. Use at least two reviewers and adjudicate disagreements before freezing a relevance set.",
        "limitations":["The current queries originate in held-out review prose, not independently elicited search requests", "Reviewing this pool improves label evidence but does not create independent query intent", "No human annotation is claimed by this export", "Original source ASIN plus pooled top-10 candidates are included without identifying which system proposed them"]})
    print(json.dumps({"queries":len(queries),"candidate_pairs":len(records),"judgments_filled":0}))

if __name__=="__main__":main()
