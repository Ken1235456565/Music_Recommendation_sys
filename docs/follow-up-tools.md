# Follow-up execution tools

All commands use the pinned replay environment and write to a private evidence directory outside Git. Each experimental run uses a new output folder. Original helpers and historical results are preserved.

## Controlled CPU / Apple GPU / CUDA inference

Prepare real review texts grouped by actual parent ASIN. Every selected group has more candidates than its diversity top-k, avoiding the original five-of-five agreement statistic.

```sh
.venv/bin/python -m replay.review_evidence workload --data "$HPC_EVIDENCE/data/frozen" --output "$HPC_EVIDENCE/asin_workload"
.venv/bin/python -m replay.inference_benchmark --workload "$HPC_EVIDENCE/asin_workload/manifest.json" --model-manifest "$HPC_EVIDENCE/models/base_model_manifest.json" --configs cpu:1:fp32 cpu:2:fp32 mps:1:fp32 mps:1:fp16 --output "$HPC_EVIDENCE/device_run"
```

On a CPU-only host omit the MPS configurations. Once an already authorized CUDA host is available, the same executable accepts `cuda:1:fp32 cuda:2:fp32 cuda:4:fp32` and corresponding FP16/BF16 configurations. Availability is checked before workers start. This is independent-replica inference, not DDP training.

The adapter uses the original mean-pooling function and Transformer inference path, validates the supported model structure, and fixes global padding before worker sharding. Each response reports actual padded and nonpadding token counts. Persistent worker model loading/startup is separate from the timed encode requests. Accelerator operations are synchronized and MPS CPU fallback is disabled. Each configuration has one excluded full-workload warmup and at least five measured repetitions. Worker errors and deadlines are surfaced as records. Peak allocated CUDA memory and post-encode MPS memory snapshots have distinct labels.

## Review evidence in local query results

```sh
.venv/bin/python -m replay.review_evidence context --data "$HPC_EVIDENCE/data/frozen" --output "$HPC_EVIDENCE/review_context"
.venv/bin/python -m replay.search --index-manifest "$HPC_EVIDENCE/index.json" --query "Relaxing piano music for a quiet evening" --review-context "$HPC_EVIDENCE/review_context/manifest.json" --output "$HPC_EVIDENCE/review_search.json"
```

Metadata embeddings rank products. Real review excerpts are attached afterwards, selected for within-product diversity, with ASIN, source line, review ID and rating. Star summaries describe the retained sample and are not a sentiment model prediction. Frozen evaluation-query source reviews are excluded from the context. The implementation does not invent quotations or claim that attached reviews prove the query intent is satisfied.

## Grouped contrastive training and paired comparison

`replay.evaluate` now uses one normalized-title source family per contrastive batch. Epoch manifests record all source rows, batch memberships and any unpairable tail. At least two independent families are required. This remains an exact-title family proxy rather than full cross-edition entity resolution.

```sh
.venv/bin/python -m replay.evaluate --data "$HPC_EVIDENCE/data/frozen" --model-manifest "$HPC_EVIDENCE/models/base_model_manifest.json" --output "$HPC_EVIDENCE/grouped_run" --skip-precision
.venv/bin/python -m replay.paired_comparison --evaluation "$HPC_EVIDENCE/grouped_run" --output "$HPC_EVIDENCE/paired_query_report.json"
```

The paired report aligns query IDs and resamples matched query differences 10,000 times. It retains negative differences and ties. The three seeds and original pilot results stay separate. Weak same-ASIN labels do not become human relevance judgments through statistical analysis.

## Independent human relevance input

The user can supply a plain UTF-8 text file with at least 60 independent actual requests, one per line. IDs are generated automatically. JSONL with `query_id` and `text` is also supported. Blank templates and duplicate/empty queries are rejected.

```sh
.venv/bin/python -m replay.relevance pool --data "$HPC_EVIDENCE/data/frozen" --queries /path/to/queries.txt --evaluation "$HPC_EVIDENCE/grouped_run" --model-manifest "$HPC_EVIDENCE/models/base_model_manifest.json" --query-origin independent_human_query --output "$HPC_EVIDENCE/human_pool"
.venv/bin/python -m replay.relevance form --pool "$HPC_EVIDENCE/human_pool/pool.jsonl" --output "$HPC_EVIDENCE/review.html"
```

Open the HTML locally, enter an assessor alias and choose 0/1/2 or leave uncertain items blank. Save progress downloads JSONL; import restores it. The page makes no network requests. Candidate order hides model names, scores, ranks and weak source-product labels. Labels are never prefilled.

After the actual assessor returns the saved file:

```sh
.venv/bin/python -m replay.relevance freeze --pool-dir "$HPC_EVIDENCE/human_pool" --judgments /path/to/music_relevance_judgments.jsonl --require-independent --output "$HPC_EVIDENCE/judged_eval"
```

Validation checks hashes, identity, duplicate pairs, grades, assessor/time fields, completeness and at least one known positive for each of 60 or more queries. A review-prose pool cannot pass the independent-origin gate. Accepted input is frozen as queries, judgments and graded qrels; Recall/nDCG/MRR are computed from saved full rankings. The evaluation is pooled, with unpooled items unjudged. The assessor and query origin are user-declared, not independently authenticated by software. A second assessor can improve reliability but is not fabricated or required by the import contract.

## Original asset intake

```sh
.venv/bin/python -m replay.asset_inventory --root /path/to/original_assets --output "$HPC_EVIDENCE/original_assets.json"
```

This read-only tool identifies checkpoint files, model configs, raw/Parquet data and run records, and generates hashes automatically. It uploads nothing and prints no raw log contents. Missing original assets cannot be reconstructed from presentation tables.
