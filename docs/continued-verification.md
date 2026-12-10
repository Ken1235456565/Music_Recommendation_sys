# Continued implementation and current local verification

This report extends the original-course recovery. Original snapshots and every earlier result remain available. New local measurements do not reconstruct the original RTX/CUDA runs.

## Controlled inference workload

The workload contains 84 real review texts from 12 actual parent-ASIN groups. Every group has more than 5 candidates, and selection retains 5. The pinned MiniLM encoder, batch 32, token cap 256, global padding length 148, 12,432 padded token slots and 2,845 content tokens are fixed before sharding.

The original dynamic-padding exploration is retained separately: its two shards used slightly fewer padded token slots. It is not used as the strict fixed-work scaling result. The corrected adapter reuses the original mean pooling and Transformer path, fixes padding globally, and checks work counts at every measured run.

Each configuration loads persistent workers, performs one excluded full-workload warmup and five measured repetitions. Model loading/startup is reported separately. Parent wall time includes tokenization, transfer, Transformer/pooling/normalization, CPU conversion, IPC and concatenation. CUDA/MPS operations are synchronized, and MPS CPU fallback is disabled. All CPU/native workers use one thread; at most two CPU workers run.

| Backend | Workers | Precision | Mean seconds | Sample SD | True-ASIN diversity Jaccard vs CPU FP32 |
| --- | ---: | --- | ---: | ---: | ---: |
| cpu | 1 | fp32 | 0.8560 | 0.0257 | 1.0000 |
| cpu | 2 | fp32 | 0.4543 | 0.0438 | 1.0000 |
| mps | 1 | fp32 | 0.1355 | 0.0019 | 1.0000 |
| mps | 1 | fp16 | 0.1318 | 0.0053 | 1.0000 |

These are small-workload Apple M1 Max measurements. MPS is Apple GPU execution, not NVIDIA/CUDA or NCCL. Diversity agreement and cosine drift are numerical diagnostics, not independent retrieval relevance. MPS memory counters are post-encode snapshots, not peak VRAM. Cross-backend timing ratios are not multi-GPU scaling efficiency.

## Group-aware training and paired quality analysis

The contrastive sampler now admits at most one normalized-title family to a batch. All 128 actual train chunks are used with no family collisions or unpairable drops in these runs. Three CPU pilot seeds 17/29/43 were run for two epochs; epoch batch manifests, checkpoint hashes and step losses are retained. These new pilots do not change the attribution of the original teammate fine-tuning.

| System | Recall@10 | nDCG@10 | MRR |
| --- | ---: | ---: | ---: |
| tfidf | 0.5000 | 0.4105 | 0.3871 |
| base_fp32 | 0.4500 | 0.3644 | 0.3438 |
| pilot_seed17 | 0.4333 | 0.3757 | 0.3666 |
| pilot_seed29 | 0.4333 | 0.3865 | 0.3813 |
| pilot_seed43 | 0.4167 | 0.3775 | 0.3752 |

Matched-query bootstrap comparisons use 10,000 resamples and seed 20261210. The labels are still weak source-ASIN labels. The sampler correction is verified, but these runs do not establish improved independent recommendation relevance; all three pilot Recall@10 results remain below the lexical baseline.

## Query-to-evidence prototype

Three actual natural-language queries returned 15 products and 16 verified source excerpts. Each excerpt's ASIN, rating, cleaned text and source line match the real review source. The 60 frozen evaluation-query reviews are excluded from this review context. Metadata alone determines ranking; review excerpts are attached afterwards for inspection. Star summaries describe the retained sample and are not sentiment-classifier predictions. No network service was deployed.

## Human evaluation tools

A blinded candidate pool contains 60 real review-prose queries and 1491 candidate pairs. The offline form supports 0/1/2 grades, blank/uncertain judgments, progress export and import. Browser interaction testing uses synthetic fixtures only; the actual pool still has zero human judgments. An actual blank-pool import is rejected, and its review origin is not accepted as independent query intent.

The freeze/evaluation command validates pool hashes, query identity, duplicate pairs, legal grades, assessor/time fields, completeness and positive coverage. Once real judgments are supplied it freezes query/qrel/judgment hashes and computes graded Recall/nDCG/MRR. The software acceptance path has a clearly labeled synthetic contract test; that test supplies no real relevance evidence.

## Remaining external inputs

The remaining inputs are the original exported checkpoint, actual independent queries and relevance judgments, access to an authorized CUDA environment for the original multi-GPU gate, and original data/run assets for exact historical reproduction. Providing a directory or file is sufficient; the inventory tool computes hashes and manifests. Candidate contribution and report/PPT/script authorship are already resolved.
