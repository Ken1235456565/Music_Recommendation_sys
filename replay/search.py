"""Run a real local query against a verified metadata embedding index."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from replay.common import cap_threads,file_hash,read_jsonl,save_json
cap_threads()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index-manifest",type=Path,required=True)
    p.add_argument("--query",required=True)
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--review-context",type=Path,help="Optional locally prepared review-evidence manifest")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not a.query.strip():raise ValueError("Query cannot be empty")
    manifest=json.loads(a.index_manifest.read_text())
    corpus_path=Path(manifest["corpus_path"])
    embedding_path=Path(manifest["embedding_path"])
    if file_hash(corpus_path)!=manifest["corpus_sha256"] or file_hash(embedding_path)!=manifest["embedding_sha256"]:
        raise ValueError("Index and corpus integrity check failed")
    model_manifest=json.loads(Path(manifest["model_manifest_path"]).read_text())
    snapshot=Path(model_manifest["snapshot_path"])
    if model_manifest["revision"]!=manifest["model_revision"]:raise ValueError("Index encoder revision mismatch")
    if any(file_hash(snapshot/n)!=h for n,h in model_manifest["files_sha256"].items()):raise ValueError("Encoder file hash mismatch")
    os.environ["HF_HOME"]=str(Path(manifest["model_manifest_path"]).parent/"cache")
    os.environ["HF_HUB_OFFLINE"]="1"
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from sentence_transformers import SentenceTransformer
    from replay.metrics import rank_scores
    corpus=read_jsonl(corpus_path)
    matrix=np.load(embedding_path,allow_pickle=False)
    if matrix.shape!=tuple(manifest["shape"]) or matrix.shape[0]!=len(corpus):raise ValueError("Index shape mismatch")
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix,axis=1),1.0,atol=1e-4):raise ValueError("Invalid normalized embeddings")
    if not 1<=a.top_k<=len(corpus):raise ValueError("Invalid top-k")
    model=SentenceTransformer(str(snapshot),device="cpu",local_files_only=True,trust_remote_code=False)
    model.max_seq_length=manifest["max_sequence_length"]
    query=model.encode([a.query],normalize_embeddings=True,show_progress_bar=False)
    scores=query@matrix.T
    order=rank_scores(scores,[d["asin"] for d in corpus])[0]
    result={"query":a.query,"scope":"Local metadata-only semantic search demonstration; scores are not relevance judgments", "index_manifest_sha256":file_hash(a.index_manifest),
            "model_revision":manifest["model_revision"],"corpus_products":len(corpus),"results":[{"rank":rank+1,"asin":corpus[i]["asin"],"title":corpus[i]["title"],"cosine_similarity":float(scores[0,i])} for rank,i in enumerate(order[:a.top_k])]}
    if a.review_context:
        context_manifest=json.loads(a.review_context.read_text())
        if context_manifest["corpus_sha256"]!=manifest["corpus_sha256"]:raise ValueError("Review evidence belongs to a different corpus")
        if file_hash(context_manifest["contexts_path"])!=context_manifest["contexts_sha256"]:raise ValueError("Review context changed")
        if file_hash(context_manifest["source_reviews_path"])!=context_manifest["source_reviews_sha256"]:raise ValueError("Review source changed")
        contexts={r["asin"]:r for r in read_jsonl(context_manifest["contexts_path"])}
        from replay.review_evidence import diverse_indices
        for row in result["results"]:
            context=contexts.get(row["asin"])
            if context is None:raise ValueError("Missing product review context")
            reviews=sorted(context["reviews"],key=lambda r:r["review_id"])
            if reviews:
                embeddings=model.encode([r["text"] for r in reviews],normalize_embeddings=True,show_progress_bar=False)
                selected=[reviews[i] for i in diverse_indices(embeddings,3)]
            else:selected=[]
            row["rating_summary"]=context["rating_summary"]
            row["review_evidence"]={"candidate_count":len(reviews),"selected_count":len(selected),"selection":"Greedy embedding diversity within the actual parent ASIN",
                "source_reviews_sha256":context_manifest["source_reviews_sha256"],"excerpts":selected}
            row["rationale"]={"ranking_basis":"Cosine similarity to catalog metadata; similarity is not a probability or independent relevance judgment",
                "review_basis":"Attached real review excerpts support inspection of the product; they do not prove that the query intent is satisfied",
                "rating_basis":"Summary of stars in the fixed retained-review sample; not a sentiment classifier prediction"}
        result["scope"]="Local metadata retrieval plus traceable sampled review evidence and star-derived rating summaries; no generated review claims or relevance-gold conclusion"
        result["review_context_sha256"]=file_hash(a.review_context)
    save_json(a.output,result);print(json.dumps(result,ensure_ascii=False))

if __name__=="__main__":main()
