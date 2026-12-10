"""Prepare blinded relevance work, reject incomplete labels, and score judged pools.

No command creates human judgments. Real review queries remain a proxy unless
independent query intent has actually been supplied and recorded.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import datetime as dt
import json
import os
from pathlib import Path
from replay.common import cap_threads,digest,file_hash,read_jsonl,save_json,write_jsonl
cap_threads()

def validate_judgments(pool,judgments):
    expected={(r["query_id"],r["candidate_asin"]):r for r in pool}
    if len(expected)!=len(pool):raise ValueError("Duplicate pairs in the supposedly frozen pool")
    seen=set();errors=[];missing=[];valid=[]
    for row in judgments:
        key=(row.get("query_id"),row.get("candidate_asin"))
        if key not in expected:errors.append({"pair":list(key),"error":"unknown_pair"});continue
        if key in seen:errors.append({"pair":list(key),"error":"duplicate_pair"});continue
        seen.add(key)
        if row.get("query_text")!=expected[key]["query_text"]:errors.append({"pair":list(key),"error":"query_changed"});continue
        grade=row.get("relevance")
        if grade is None:missing.append(list(key));continue
        if type(grade) is not int or grade not in (0,1,2):errors.append({"pair":list(key),"error":"grade_must_be_integer_0_1_2"});continue
        if not str(row.get("annotator") or "").strip():errors.append({"pair":list(key),"error":"missing_human_annotator"});continue
        try:dt.datetime.fromisoformat(str(row.get("judged_at") or "").replace("Z","+00:00"))
        except ValueError:errors.append({"pair":list(key),"error":"missing_or_invalid_judged_at"});continue
        valid.append(row)
    missing.extend(list(k) for k in expected.keys()-seen)
    qids={r["query_id"] for r in pool};positive={r["query_id"] for r in valid if r["relevance"]>0}
    no_positive=sorted(qids-positive)
    return {"status":"PASS" if not errors and not missing and not no_positive and len(qids)>=60 else "BLOCKED",
            "pool_pairs":len(pool),"queries":len(qids),"valid_judgments":len(valid),"missing_count":len(missing),"errors":errors,
            "queries_without_known_positive":no_positive,"minimum_queries":60,"missing_pairs":missing,
            "authority_limit":"Annotator/time are supplied by the submitter, not independently authenticated. This validator does not turn automated labels into human judgments."}

def make_pool(data,queries_path,evaluation,model_manifest,output,origin):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sentence_transformers import SentenceTransformer
    from replay.metrics import rank_scores
    frozen=json.loads((data/"freeze_manifest.json").read_text())
    if any(file_hash(data/n)!=h for n,h in frozen["frozen_hashes"].items()):raise ValueError("Frozen data changed")
    corpus=read_jsonl(data/"corpus.jsonl")
    if queries_path.suffix.lower()==".txt":
        queries=[{"query_id":f"q{i+1:03d}","text":text.strip()} for i,text in enumerate(queries_path.read_text().splitlines()) if text.strip()]
    else:queries=read_jsonl(queries_path)
    if len(queries)<60 or len({q["query_id"] for q in queries})!=len(queries) or any(not str(q.get("text","")).strip() for q in queries):raise ValueError("Need at least60 distinct nonempty actual queries; templates are not data")
    if len({" ".join(q["text"].lower().split()) for q in queries})!=len(queries):raise ValueError("Duplicate query text")
    config=json.loads((evaluation/"config.json").read_text())
    if config["freeze_manifest_sha256"]!=file_hash(data/"freeze_manifest.json"):raise ValueError("Evaluation/corpus identity mismatch")
    mm=json.loads(model_manifest.read_text());snapshot=Path(mm["snapshot_path"])
    if any(file_hash(snapshot/n)!=h for n,h in mm["files_sha256"].items()):raise ValueError("Base encoder changed")
    os.environ["HF_HOME"]=str(model_manifest.parent/"cache");os.environ["HF_HUB_OFFLINE"]="1"
    ids=[r["asin"] for r in corpus];by_id={r["asin"]:r for r in corpus};rankings={}
    vector=TfidfVectorizer(ngram_range=(1,2),stop_words="english",max_features=50000)
    docs=vector.fit_transform([d["text"] for d in corpus]);qs=vector.transform([q["text"] for q in queries])
    rankings["tfidf"]=rank_scores((qs@docs.T).toarray(),ids)
    systems={"base_fp32":(snapshot,evaluation/"base_doc_embeddings.npy")}
    for seed in (17,29,43):
        root=evaluation/f"pilot_seed{seed}"
        training=json.loads((root/"training.json").read_text())
        if any(file_hash(root/"model"/n)!=h for n,h in training["checkpoint_hashes"].items()):raise ValueError("Pilot checkpoint changed")
        systems[f"pilot_seed{seed}"]=(root/"model",root/"doc_embeddings.npy")
    for name,(path,array) in systems.items():
        model=SentenceTransformer(str(path),device="cpu",local_files_only=True,trust_remote_code=False);model.max_seq_length=256
        q=model.encode([q["text"] for q in queries],normalize_embeddings=True,batch_size=32,show_progress_bar=False)
        rankings[name]=rank_scores(q@np.load(array,allow_pickle=False).T,ids)
        del model
    pool=[];ranking_rows=[]
    for i,q in enumerate(queries):
        candidates=set()
        for name,ranked in rankings.items():
            ordered=[ids[j] for j in ranked[i]];candidates.update(ordered[:10])
            ranking_rows.append({"system":name,"query_id":q["query_id"],"ranked_ids":ordered})
        # Do not expose weak source labels or system score/rank in the blinded form.
        for pid in sorted(candidates,key=lambda pid:digest([q["query_id"],pid])):
            d=by_id[pid]
            pool.append({"query_id":q["query_id"],"query_text":q["text"],"candidate_asin":pid,"product_title":d["title"],"product_metadata":d["text"],"relevance":None,"annotator":None,"judged_at":None,"comment":None})
    write_jsonl(output/"pool.jsonl",pool);write_jsonl(output/"queries.jsonl",queries);write_jsonl(output/"rankings.jsonl",ranking_rows)
    manifest={"query_origin":origin,"independent_query_origin_declared":origin=="independent_human_query", "queries":len(queries),"candidate_pairs":len(pool),"judgments_filled":0,
              "pool_path":str((output/"pool.jsonl").resolve()),"pool_sha256":file_hash(output/"pool.jsonl"),"queries_sha256":file_hash(output/"queries.jsonl"),"rankings_sha256":file_hash(output/"rankings.jsonl"),
              "corpus_sha256":file_hash(data/"corpus.jsonl"),"freeze_manifest_sha256":file_hash(data/"freeze_manifest.json"),"model_revision":mm["revision"],"systems":list(rankings),
              "label_policy":"Human0/1/2 graded pooled judgments; no labels supplied by this command. Unpooled corpus items remain unjudged."}
    save_json(output/"manifest.json",manifest)
    return manifest

def freeze_judgments(pool_dir,judgments,output,require_independent):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    m=json.loads((pool_dir/"manifest.json").read_text())
    for name,key in (("pool.jsonl","pool_sha256"),("queries.jsonl","queries_sha256"),("rankings.jsonl","rankings_sha256")):
        if file_hash(pool_dir/name)!=m[key]:raise ValueError("Frozen pool changed")
    pool=read_jsonl(pool_dir/"pool.jsonl");rows=read_jsonl(judgments);receipt=validate_judgments(pool,rows)
    receipt["independent_query_origin_declared"]=m["independent_query_origin_declared"]
    if require_independent and not m["independent_query_origin_declared"]:
        receipt["status"]="BLOCKED";receipt["origin_error"]="Current review-prose queries are not independent natural search requests"
    save_json(output/"validation.json",receipt)
    if receipt["status"]!="PASS":return receipt
    from replay.metrics import per_query_metrics,aggregate
    rel=defaultdict(dict)
    for row in rows:
        if row["relevance"]>0:rel[row["query_id"]][row["candidate_asin"]]=row["relevance"]
    by_system=defaultdict(list)
    for row in read_jsonl(pool_dir/"rankings.jsonl"):
        by_system[row["system"]].append({"query_id":row["query_id"],"metrics":per_query_metrics(row["ranked_ids"],rel[row["query_id"]])})
    report={"scope":"Human-declared pooled relevance; unpooled items are unjudged, and query origin is declared separately", "query_origin":m["query_origin"],
            "queries":len(rel),"systems":{name:aggregate(per) for name,per in by_system.items()},"judgments_sha256":file_hash(judgments),"pool_manifest_sha256":file_hash(pool_dir/"manifest.json")}
    save_json(output/"metrics.json",report)
    write_jsonl(output/"judgments.jsonl",rows)
    write_jsonl(output/"queries.jsonl",read_jsonl(pool_dir/"queries.jsonl"))
    write_jsonl(output/"qrels.jsonl",[{"query_id":r["query_id"],"asin":r["candidate_asin"],"relevance":r["relevance"],"label_type":"human_declared_graded_pool"} for r in rows])
    save_json(output/"freeze_manifest.json",{"query_origin":m["query_origin"],"pool_manifest_sha256":file_hash(pool_dir/"manifest.json"),
        "frozen_hashes":{name:file_hash(output/name) for name in ("judgments.jsonl","queries.jsonl","qrels.jsonl","metrics.json")},
        "positive_query_count":len(rel),"scope":"Pooled judged relevance; not a full-corpus exhaustively judged set"})
    for name,per in by_system.items():write_jsonl(output/f"{name}.per_query.jsonl",per)
    return receipt

def make_form(pool_path,output):
    template=Path(__file__).with_name("review_form.html").read_text()
    data=json.dumps(read_jsonl(pool_path),ensure_ascii=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    output.parent.mkdir(parents=True,exist_ok=True)
    manifest=pool_path.parent/"manifest.json"
    origin=json.loads(manifest.read_text()).get("query_origin") if manifest.exists() else None
    note="当前查询由使用者独立提供。" if origin=="independent_human_query" else "当前预览包的查询来自保留的真实评论；独立搜索意图需要另行提供。"
    output.write_text(template.replace("/*__POOL_DATA__*/[]",data).replace("__QUERY_SOURCE_NOTE__",note))

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="command",required=True)
    pool=s.add_parser("pool");pool.add_argument("--data",type=Path,required=True);pool.add_argument("--queries",type=Path,required=True);pool.add_argument("--evaluation",type=Path,required=True);pool.add_argument("--model-manifest",type=Path,required=True);pool.add_argument("--output",type=Path,required=True);pool.add_argument("--query-origin",choices=["heldout_review_prose","independent_human_query"],required=True)
    form=s.add_parser("form");form.add_argument("--pool",type=Path,required=True);form.add_argument("--output",type=Path,required=True)
    freeze=s.add_parser("freeze");freeze.add_argument("--pool-dir",type=Path,required=True);freeze.add_argument("--judgments",type=Path,required=True);freeze.add_argument("--output",type=Path,required=True);freeze.add_argument("--require-independent",action="store_true")
    a=p.parse_args()
    if a.command=="pool":r=make_pool(a.data,a.queries,a.evaluation,a.model_manifest,a.output,a.query_origin);print(json.dumps({k:v for k,v in r.items() if k not in {"pool_path"}}))
    elif a.command=="form":make_form(a.pool,a.output);print(json.dumps({"form":str(a.output),"human_labels_generated":0}))
    else:
        r=freeze_judgments(a.pool_dir,a.judgments,a.output,a.require_independent);print(json.dumps({k:v for k,v in r.items() if k not in {"missing_pairs","queries_without_known_positive"}}))
        if r["status"]!="PASS":raise SystemExit(2)

if __name__=="__main__":main()
