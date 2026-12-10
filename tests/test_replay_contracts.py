"""Synthetic fixtures for failure contracts; these are not real-data evaluations."""
import math
import numpy as np
import pytest
from replay.metrics import aggregate,per_query_metrics,rank_scores
from replay.split_audit import audit

def valid_fixture():
    corpus=[{"asin":"a","group_id":"test-family","text":"Slow piano pieces"},
            {"asin":"b","group_id":"other-test-family","text":"Electric guitar"}]
    queries=[{"query_id":"q1","asin":"a","group_id":"test-family","text":"Music to enjoy on a quiet evening"}]
    train=[{"asin":"c","group_id":"train-family","text":"A record with dancing songs"}]
    qrels=[{"query_id":"q1","asin":"a","relevance":1}]
    return corpus,queries,train,qrels

def test_known_rank_metric_values():
    values=per_query_metrics(["wrong","right","also_wrong"],{"right":1},(1,2))
    assert values["recall@1"]==0
    assert values["recall@2"]==1
    assert values["ndcg@2"]==pytest.approx(1/math.log2(3))
    assert values["mrr"]==.5

def test_multiple_relevant_items_and_graded_dcg():
    values=per_query_metrics(["b","c","a"],{"a":2,"b":1},(1,2))
    assert values["recall@2"]==.5
    assert values["ndcg@2"]==pytest.approx(1/(3+1/math.log2(3)))

def test_ties_are_resolved_by_asin_not_input_order():
    assert rank_scores(np.array([[.5,.5,.7]]),["z","a","b"])[0]==[2,1,0]
    with pytest.raises(ValueError,match="Non-finite"):
        rank_scores(np.array([[np.nan]]),["a"])

def test_unjudged_query_and_duplicate_corpus_rejected():
    with pytest.raises(ValueError,match="known positive"):
        per_query_metrics(["a"],{})
    with pytest.raises(ValueError,match="Duplicate corpus"):
        rank_scores(np.array([[1,1]]),["a","a"])

def test_bootstrap_keeps_query_as_sampling_unit():
    per=[{"metrics":{"recall@1":0.0}},{"metrics":{"recall@1":1.0}}]
    report=aggregate(per,1000,7)["recall@1"]
    assert report["mean"]==.5
    assert report["query_bootstrap_95_ci"]==[0,1]
    assert report==aggregate(per,1000,7)["recall@1"]

def test_distinct_parent_same_title_family_is_leakage():
    corpus,queries,train,qrels=valid_fixture()
    train[0]["group_id"]="test-family"
    result=audit(corpus,queries,train,qrels,minimum_queries=1)
    assert result["status"]=="FAIL"
    assert "title_family_overlap" in result["failures"]

def test_query_copy_in_index_is_rejected():
    corpus,queries,train,qrels=valid_fixture()
    corpus[0]["text"]="Introduction "+queries[0]["text"]+" track list"
    result=audit(corpus,queries,train,qrels,minimum_queries=1)
    assert "exact_query_text_containment" in result["failures"]

def test_missing_positive_and_undersized_evaluation_rejected():
    corpus,queries,train,qrels=valid_fixture()
    qrels[0]["asin"]="absent"
    result=audit(corpus,queries,train,qrels)
    assert "invalid_qrel" in result["failures"]
    assert "too_few_queries" in result["failures"]

def test_valid_fixture_can_pass_explicitly_reduced_test_minimum():
    assert audit(*valid_fixture(),minimum_queries=1)["status"]=="PASS"
