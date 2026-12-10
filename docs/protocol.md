# Reproducibility protocol

The implementation separates source recovery, data preparation, performance measurement, retrieval evaluation, and a local query demonstration. It does not launch a service or schedule a GPU job.

## Original source and data

Supply `2018_datawash+finetuning.ipynb` from the course team with permission. `recover_course` extracts 22 named definitions/constants from cells 21 and 23, preserving the function text and recording a SHA256 for each fragment. Shell and magic lines are neutralized for parsing; no notebook cell is executed. A generated module is a private local artifact.

The new CPU replay uses the official 2023 Digital Music release, with a deterministic prefix of 10,000 review records and matching product metadata. That release belongs to the source family documented by the course; its byte identity to the historical course inputs is not established. Current data and model hashes must accompany every result.

The adapter uses parent ASIN as product identity for 2023 metadata joins. Reviewer IDs, timestamps, images, and helpfulness fields are removed from the processed pilot. Exact normalized-title groups are a conservative duplicate-family proxy; they do not resolve all editions, artists, or cross-release identities.

## CPU performance

The workload is only the course's 2023 fast review kernel: cleaning, scoring, lightweight English heuristic, 120-word truncation, duplicate-prefix/rating filtering, and global top-5 reduction. Do not compare its runtime to a full pipeline or to the original 4.8-million-review run.

Serial and process-pool modes receive the same 10,000 records, fixed 512-record batches, and ordered global reduction. The process mode uses two spawned workers. Native library thread counts are capped at one. Each configuration has one excluded full-workload warmup and five measured repetitions, with alternating serial/process order. Pool creation and teardown are included; input reads, kernel imports in the parent, and output hashing are excluded. Worker imports are included in spawn cost. Output hashes must match.

## Retrieval and pilot adaptation

The corpus contains 1,000 held-out products using metadata only. The 60 queries come from distinct held-out normalized-title groups and consist of real review titles and up to 100 review words. Review text is excluded from the test index. Pilot adaptation uses 128 chunks from other parent ASINs and normalized-title groups. The audit rejects group overlap, exact query-text containment, duplicate IDs, missing positives, and frozen-file hash changes.

Labels are weak, known-positive parent-ASIN identity labels. Other potentially relevant products are unjudged. Thus the reported metrics measure recovery of the review's source product; they do not establish user relevance or general recommendation quality. The query source is review prose rather than elicited search requests. Independent human queries and pooled relevance judgments remain necessary for a gold evaluation.

The lexical baseline fits word unigram/bigram TF-IDF on corpus metadata only, with English stop words and at most 50,000 features. The base model is revision-pinned `all-MiniLM-L6-v2`, CPU FP32, sequence length 256, batch 32. Product and query vectors are L2-normalized and scored by dot product; ties sort by ASIN.

Three new adaptation runs use seeds 17/29/43, two epochs, batch 16, AdamW, learning rate 2e-5, weight decay .01, and gradient clip norm 1.0. MultipleNegativesRankingLoss receives two dropout views of each real text. These are small CPU pilot models, not the original course checkpoint or a DDP reproduction. Same-product chunks can be false in-batch negatives; the training workload must be expanded and group-aware sampling evaluated before drawing a domain-adaptation conclusion.

Report Recall@1/5/10, nDCG@1/5/10, and full-ranking MRR. Query bootstrap intervals use 1,000 resamples and seed 20261210. Seed mean/standard deviation describe pilot training variation; bootstrap intervals describe uncertainty across the 60 fixed query examples. Neither establishes statistical significance without a predeclared paired comparison.

## Precision and failures

The base model is evaluated separately in CPU FP32/FP16/BF16 arithmetic on the same corpus and queries. Each precision attempts one excluded full-workload warmup and five measured repetitions behind a 120-second process budget. Incomplete configurations retain their last progress record and are reported as timed out. Timing includes encoding and conversion to NumPy FP32, and excludes model load and retrieval-metric calculation. The process budget includes loading, warmup and metrics as well. Precision blocks run sequentially, so shared-load or thermal drift can affect comparisons. No CUDA speed, GPU memory, or GPU scaling claim follows from these CPU measurements.

When the full 1,000-product/60-query CPU dtype workload cannot finish, `replay.precision_probe` freezes a separate real-data diagnostic: the first 16 frozen queries, all 16 source products and fixed source-order distractors, totaling 64 products. Every dtype receives that same smaller workload, with one warmup and five measured attempts under the same finite budget. The diagnostic's metrics, timing and agreement must not be substituted for the full retrieval experiment.

Record score MAE and top-10 Jaccard against FP32 separately from weak-label retrieval metrics. Unsupported dtype failures are saved with tracebacks. Original historical GPU Jaccard selected five out of five artificially grouped candidates; that statistic is uninformative about retrieval quality. The original notebook's missing summary field and negative four-GPU DDP scaling are retained in the private historical audit.
