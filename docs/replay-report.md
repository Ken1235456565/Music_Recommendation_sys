# Local CPU replay report

Measured on 10 December 2026 using official Amazon Reviews 2023 Digital Music data. These local measurements are separate from the course's historical cluster experiments.

## Data and environment

The replay scanned 10,000 review records and matched 8,103 products from 70,537 metadata records. The retrieval pilot uses 1,000 held-out metadata documents, 60 real-review queries, and weak known-positive parent-ASIN labels. Pilot adaptation uses 128 train chunks from other products and normalized-title groups.

Hardware: Apple M1 Max, 10 physical cores, 64 GiB RAM, macOS-26.5.1-arm64-arm-64bit. All new computation used CPU, one PyTorch/native thread; preprocessing used at most two Python workers. CUDA was unavailable. The machine was shared; no exclusive hardware reservation is claimed.

Base model: `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. This is a new pinned public base model, not the recovered original fine-tuned course checkpoint.

## Same-workload preprocessing

The measured kernel performs course text cleaning/scoring, lightweight English filtering, truncation, duplicate filtering and global top-5 review reduction. It excludes model inference and other pipeline stages. Each mode ran one excluded warmup and five measured repetitions on identical 10,000-review input. Spawn overhead is included. Output hashes matched.

| Mode | Mean seconds | Sample SD | Speedup vs serial |
| --- | ---: | ---: | ---: |
| Serial | 1.6183 | 0.1827 | 1.0000x |
| Two spawned processes | 1.6852 | 0.2507 | 0.9603x |

The two-process result is slower on this small workload. It does not justify a parallel-speedup claim or extrapolation to the historical full-data benchmark.

## Weak-label retrieval

| System | Recall@1 | Recall@10 | nDCG@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 0.3333 | 0.5000 | 0.4105 | 0.3871 |
| MiniLM base FP32 | 0.2833 | 0.4500 | 0.3644 | 0.3438 |
| CPU adaptation seed 17 | 0.3333 | 0.4333 | 0.3823 | 0.3753 |
| CPU adaptation seed 29 | 0.3167 | 0.4167 | 0.3680 | 0.3617 |
| CPU adaptation seed 43 | 0.3167 | 0.4333 | 0.3659 | 0.3550 |

Pilot Recall@10 across three seeds: mean 0.4278, sample SD 0.0096. None of these runs exceeds the TF-IDF Recall@10 baseline. Small differences in other metrics are not claimed as a statistically established relevance improvement.

The labels indicate the source product of a review; other potentially relevant products are unjudged. Review prose is not independently elicited search intent. These results do not satisfy a human relevance gold evaluation or a comparison against the original course fine-tuned weights. Per-query records include 1,000-resample bootstrap intervals; raw losses and metrics are stored separately.

## CPU precision experiments

The full precision workload contains the same 1,000 products and 60 queries. Each dtype has a 120-second process budget for model loading, one excluded full-workload warmup, and five measured repetitions. Timing summaries describe encoding and NumPy conversion only. The budget and encoding timer are different boundaries.

| Full workload dtype | Outcome | Completed measured repetitions |
| --- | --- | ---: |
| fp32 | PASS | 5 |
| fp16 | BLOCKED_TIMEOUT | 0 |
| bf16 | BLOCKED_TIMEOUT | 0 |

The original unbounded FP16 attempt was interrupted after the quality stage had saved all five systems. Its logs and original FP32 repetitions remain. Quality results were assembled from the preserved per-query records and validated checkpoint hashes; no model run was invented by that assembly.

The first full-workload FP32 session measured 8.4405 seconds (SD 0.8589); the isolated bounded session measured 7.2903 seconds (SD 0.2976). Both have five measured repetitions. These are separate sessions on shared hardware, so their difference is retained without an algorithmic speedup claim.

A separate real-data diagnostic freezes the first 16 queries, all their source products and fixed distractors, totaling 64 metadata documents. This smaller corpus is not the full retrieval result above. It uses identical inputs for each dtype, one excluded warmup and five measured repetitions where completed.

| Diagnostic dtype | Outcome | Mean encode seconds | SD | Top-10 Jaccard vs FP32 | Score MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| fp32 | PASS | 0.8491 | 0.0357 | 1.0000 | 0.00000002 |
| fp16 | PASS | 12.8829 | 0.3299 | 1.0000 | 0.00011635 |
| bf16 | PASS | 17.8753 | 0.4633 | 0.9773 | 0.00093860 |

These are CPU results, with precision blocks run sequentially on shared hardware. They do not establish CUDA throughput, VRAM use, GPU scalability, or general recommendation quality. The diagnostic's weak-label metrics and failed attempts remain in its raw artifacts.

## Source correspondence and scope

Sixteen restored preprocessing function texts match the original course functions exactly. Changing host-specific configuration paths does not change the functions. A fresh run from the distributable source reproduced all six frozen data-output hashes, including the Parquet product input. Five original CUDA inference helper files are preserved byte-for-byte, with source hashes; CUDA execution was not performed locally.

Kaining Tian designed the data-cleaning workflow, and both teammates used it to process half the data each. Kaining completed the other project work. Kaining also authored the complete project report, presentation slides, and speaking script. Yu Cao handled original fine-tuning. This division is user-confirmed; it is distinct from recovered historical Git and raw run provenance. The new pilot training and measurement tools were written with Codex assistance and do not reassign the original fine-tuning contribution.

The earlier repository implementation is archived unchanged under `legacy/msd_als/` and remains in Git history. Its metrics are not evidence for the Amazon course experiments. Raw datasets, original notebooks, Office files, private contribution records and checkpoints are excluded from the public source tree.

## Historical evidence boundaries

The historical DDP CSV records 30.3127 minutes for one GPU and 43.2979 for four GPUs: about 0.7001x speedup, a slowdown. The recorded two-GPU BF16 31.42-second measurement is a separate embedding-inference experiment. It cannot be presented as DDP training performance. The original GPU notebook printed individual measurements and then failed at a missing `parallel_eff_pct` summary field.

The original diversity Jaccard used artificial groups of five reviews and selected all five; its reported value of 1 is structurally uninformative about relevance or precision preservation. Current top-10 ranking agreement is computed over a larger candidate set and is still reported separately from relevance. Exact historical model identity, original data hashes, hardware telemetry and independent relevance labels remain necessary to validate broader claims.
