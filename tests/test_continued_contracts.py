"""Synthetic contract fixtures only; real execution evidence lives outside Git."""
from datetime import datetime,timezone
import numpy as np
import pytest
from replay.grouped_sampling import grouped_batches
from replay.inference_benchmark import format_summary,agreement
from replay.review_evidence import diverse_indices
from replay.relevance import validate_judgments
from replay.paired_comparison import compare

def test_summary_does_not_require_original_missing_efficiency_field():
    assert "n/a" in format_summary({"config":"test","wall_seconds":1.0})
    assert "50.0%" in format_summary({"config":"test","wall_seconds":1.0,"parallel_eff_pct":50.0})

def test_five_of_five_diversity_agreement_is_rejected():
    rows=[{"asin":"a"}]*5
    with pytest.raises(ValueError,match="candidates>k"):
        agreement(np.eye(5),np.eye(5),rows,5)

def test_genuine_groups_are_separate_and_perturbation_can_change_selection():
    rng=np.random.default_rng(19)
    a=rng.normal(size=(16,12));a/=np.linalg.norm(a,axis=1,keepdims=True)
    b=rng.normal(size=(16,12));b/=np.linalg.norm(b,axis=1,keepdims=True)
    _,j=agreement(a,b,[{"asin":"a"}]*8+[{"asin":"b"}]*8,5)
    assert set(j)=={"a","b"}
    assert any(v<1 for v in j.values())
    assert all(0<=v<=1 for v in j.values())

def test_grouped_batches_never_use_same_family_as_negative():
    rows=[{"group_id":"family-a"}]*6+[{"group_id":f"family-{i}"} for i in range(12)]
    batches,receipt=grouped_batches(rows,4,42)
    assert all(len({rows[i]["group_id"] for i in batch})==len(batch) for batch in batches)
    assert receipt["used_rows"]+len(receipt["dropped_unpairable_rows"])==len(rows)
    assert (batches,receipt)==grouped_batches(rows,4,42)

def test_single_family_contrastive_training_is_rejected():
    with pytest.raises(ValueError,match="two independent"):
        grouped_batches([{"group_id":"a"}]*5,2,1)

def test_blank_real_style_pool_cannot_be_mistaken_for_labels():
    pool=[{"query_id":"q1","candidate_asin":"a","query_text":"piano music"}]
    result=validate_judgments(pool,[{**pool[0],"relevance":None}])
    assert result["status"]=="BLOCKED" and result["valid_judgments"]==0 and result["missing_count"]==1

def test_boolean_grades_and_changed_query_cannot_enter_freeze():
    pool=[{"query_id":"q1","candidate_asin":"a","query_text":"piano music"}]
    bad={**pool[0],"relevance":True,"annotator":"synthetic-test","judged_at":datetime.now(timezone.utc).isoformat()}
    assert validate_judgments(pool,[bad])["errors"][0]["error"]=="grade_must_be_integer_0_1_2"
    bad["relevance"]=2;bad["query_text"]="changed"
    assert validate_judgments(pool,[bad])["errors"][0]["error"]=="query_changed"

def test_valid_60_query_fixture_requires_known_positive_per_query():
    pool=[{"query_id":f"q{i}","candidate_asin":f"p{i}","query_text":f"synthetic query{i}"} for i in range(60)]
    labels=[{**r,"relevance":2,"annotator":"SYNTHETIC_FIXTURE_NOT_HUMAN","judged_at":"2026-12-10T00:00:00Z"} for r in pool]
    assert validate_judgments(pool,labels)["status"]=="PASS"
    labels[0]["relevance"]=0
    assert validate_judgments(pool,labels)["status"]=="BLOCKED"

def test_paired_bootstrap_matches_by_id_and_keeps_negative_differences():
    baseline=[{"query_id":"a","metrics":{"mrr":1.0}},{"query_id":"b","metrics":{"mrr":.5}}]
    candidate=[{"query_id":"b","metrics":{"mrr":.25}},{"query_id":"a","metrics":{"mrr":.5}}]
    result=compare(baseline,candidate,1000,3)["mrr"]
    assert result["mean_candidate_minus_baseline"]==-.375
    assert result["candidate_win_queries"]==0 and result["baseline_win_queries"]==2
    with pytest.raises(ValueError,match="matching"):
        compare(baseline,candidate[:1])

def test_full_freeze_accept_path_is_only_a_synthetic_contract(tmp_path):
    from replay.relevance import freeze_judgments
    from replay.common import write_jsonl,save_json,file_hash
    pool_dir=tmp_path/"synthetic_pool";pool_dir.mkdir()
    pool=[{"query_id":f"q{i}","candidate_asin":f"p{i}","query_text":f"SYNTHETIC_QUERY_{i}"} for i in range(60)]
    queries=[{"query_id":r["query_id"],"text":r["query_text"]} for r in pool]
    rankings=[{"system":"SYNTHETIC_SYSTEM_NOT_REAL_MODEL","query_id":r["query_id"],"ranked_ids":[r["candidate_asin"]]} for r in pool]
    labels=[{**r,"relevance":2,"annotator":"SYNTHETIC_FIXTURE_NOT_HUMAN","judged_at":"2026-12-10T00:00:00Z"} for r in pool]
    for name,rows in (("pool.jsonl",pool),("queries.jsonl",queries),("rankings.jsonl",rankings),("labels.jsonl",labels)):write_jsonl(pool_dir/name,rows)
    save_json(pool_dir/"manifest.json",{"query_origin":"SYNTHETIC_FIXTURE_NOT_HUMAN","independent_query_origin_declared":False,
        "pool_sha256":file_hash(pool_dir/"pool.jsonl"),"queries_sha256":file_hash(pool_dir/"queries.jsonl"),"rankings_sha256":file_hash(pool_dir/"rankings.jsonl")})
    receipt=freeze_judgments(pool_dir,pool_dir/"labels.jsonl",tmp_path/"frozen",False)
    assert receipt["status"]=="PASS"
    assert (tmp_path/"frozen/qrels.jsonl").exists()
    blocked=freeze_judgments(pool_dir,pool_dir/"labels.jsonl",tmp_path/"independent_gate",True)
    assert blocked["status"]=="BLOCKED"
