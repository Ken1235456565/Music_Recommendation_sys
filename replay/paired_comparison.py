"""Paired query bootstrap differences; this does not validate the label source."""
import argparse
import json
from pathlib import Path
import numpy as np
from replay.common import file_hash,read_jsonl,save_json

def compare(baseline,candidate,draws=10000,seed=20261210):
    a={r["query_id"]:r["metrics"] for r in baseline};b={r["query_id"]:r["metrics"] for r in candidate}
    if len(a)!=len(baseline) or len(b)!=len(candidate) or set(a)!=set(b):raise ValueError("Paired comparison requires unique matching query IDs")
    ids=sorted(a);keys=sorted(a[ids[0]])
    delta=np.array([[b[q][k]-a[q][k] for k in keys] for q in ids])
    if not np.isfinite(delta).all():raise ValueError("Non-finite paired metric")
    rng=np.random.default_rng(seed)
    samples=delta[rng.integers(0,len(ids),size=(draws,len(ids)))].mean(axis=1)
    return {key:{"mean_candidate_minus_baseline":float(delta[:,i].mean()),"paired_query_bootstrap_95_ci":[float(np.quantile(samples[:,i],.025)),float(np.quantile(samples[:,i],.975))],
                 "candidate_win_queries":int((delta[:,i]>0).sum()),"baseline_win_queries":int((delta[:,i]<0).sum()),"ties":int((delta[:,i]==0).sum())} for i,key in enumerate(keys)}

def main():
    p=argparse.ArgumentParser();p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    systems=["tfidf","base_fp32","pilot_seed17","pilot_seed29","pilot_seed43"]
    rows={name:read_jsonl(a.evaluation/f"{name}.per_query.jsonl") for name in systems}
    results={f"{base}_vs_{candidate}":compare(rows[base],rows[candidate]) for base in ("tfidf","base_fp32") for candidate in systems if candidate!=base and candidate!="tfidf"}
    save_json(a.output,{"query_count":len(rows["tfidf"]),"draws":10000,"seed":20261210,"sampling_unit":"Matched query; bootstrap uses the same resampled query indices for both systems",
             "scope":"Existing weak-ASIN proxy only; multiple exploratory comparisons, no independent human relevance claim", "comparisons":results,
             "input_hashes":{n:file_hash(a.evaluation/f"{n}.per_query.jsonl") for n in systems}})
    print(json.dumps({"comparisons":len(results),"queries":len(rows["tfidf"])}))

if __name__=="__main__":main()
