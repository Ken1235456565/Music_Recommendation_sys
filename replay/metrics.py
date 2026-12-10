"""Ranking metrics with deterministic ties and query-level bootstrap intervals."""
from __future__ import annotations
import math
import numpy as np

def rank_scores(scores, ids):
    scores=np.asarray(scores)
    if scores.ndim!=2 or scores.shape[1]!=len(ids):raise ValueError("Score dimensions do not match corpus")
    if len(set(ids))!=len(ids):raise ValueError("Duplicate corpus IDs")
    if not np.isfinite(scores).all():raise ValueError("Non-finite scores")
    return [np.lexsort((np.asarray(ids),-row)).tolist() for row in scores]

def per_query_metrics(ranked_ids, relevance, ks=(1,5,10)):
    if len(set(ranked_ids))!=len(ranked_ids):raise ValueError("Duplicate ranking IDs")
    positive={k:v for k,v in relevance.items() if v>0}
    if not positive:raise ValueError("Each evaluated query needs a known positive")
    result={}
    for k in ks:
        gains=[positive.get(i,0) for i in ranked_ids[:k]]
        result[f"recall@{k}"]=sum(v>0 for v in gains)/len(positive)
        dcg=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(gains))
        ideal=sorted(positive.values(),reverse=True)[:k]
        idcg=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(ideal))
        result[f"ndcg@{k}"]=dcg/idcg
    result["mrr"]=next((1/(i+1) for i,d in enumerate(ranked_ids) if d in positive),0.0)
    return result

def aggregate(per_query, draws=1000, seed=20261210):
    if not per_query:raise ValueError("No query metrics")
    keys=list(per_query[0]["metrics"])
    matrix=np.array([[r["metrics"][k] for k in keys] for r in per_query])
    rng=np.random.default_rng(seed)
    estimates=matrix[rng.integers(0,len(matrix),size=(draws,len(matrix)))].mean(axis=1)
    return {key:{"mean":float(matrix[:,i].mean()),"query_bootstrap_95_ci":[float(np.quantile(estimates[:,i],.025)),float(np.quantile(estimates[:,i],.975))]} for i,key in enumerate(keys)}
