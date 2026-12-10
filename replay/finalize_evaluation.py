"""Assemble completed, preserved quality outputs after a precision interruption."""
import argparse
import json
from pathlib import Path
import statistics
from replay.common import file_hash,read_jsonl,save_json

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--evaluation",type=Path,required=True);a=p.parse_args()
    expected=["tfidf","base_fp32","pilot_seed17","pilot_seed29","pilot_seed43"]
    source=a.evaluation/"results.partial.json"
    result=json.loads(source.read_text())
    queries=read_jsonl(a.data/"queries.jsonl")
    qids={q["query_id"] for q in queries}
    for name in expected:
        if name not in result:raise ValueError(f"Missing completed result {name}")
        rows=read_jsonl(a.evaluation/f"{name}.per_query.jsonl")
        if len(rows)!=len(queries) or {x["query_id"] for x in rows}!=qids:raise ValueError(f"Incomplete per-query records: {name}")
        if name.startswith("pilot_"):
            training=json.loads((a.evaluation/name/"training.json").read_text())
            for f,h in training["checkpoint_hashes"].items():
                if file_hash(a.evaluation/name/"model"/f)!=h:raise ValueError(f"Changed pilot checkpoint: {name}/{f}")
            if len(read_jsonl(a.evaluation/name/"steps.jsonl"))!=training["steps"]:raise ValueError("Incomplete training steps")
    seeds=[17,29,43]
    result["pilot_variation"]={key:{"mean":statistics.mean(result[f"pilot_seed{s}"]["metrics"][key]["mean"] for s in seeds),
                                          "stdev":statistics.stdev(result[f"pilot_seed{s}"]["metrics"][key]["mean"] for s in seeds)} for key in result["base_fp32"]["metrics"]}
    result["assembly_receipt"]={"quality_stage":"COMPLETE_WEAK_LABEL_PILOT", "original_command":"017_retrieval_evaluation: SIGINT during later FP16 precision warmup; prior quality and training records were saved", "source_partial_sha256":file_hash(source),
                                "validation":"All five expected systems have complete per-query records; all three pilot checkpoints and training steps match preserved hashes", "new_compute_performed":False,"precision_stage":"Separate bounded replay.precision command"}
    save_json(a.evaluation/"results.json",result)
    print(json.dumps({"systems":expected,"queries":len(queries),"pilot_variation":result["pilot_variation"],"new_model_run":False}))

if __name__=="__main__":main()
