# Amazon Music course replay

Reproducibility tools for the CSYE7105 Amazon music product recommendation project by Kaining Tian and Yu Cao. The tools recover selected preprocessing functions from the original course notebook, replay them on official Amazon Digital Music data, and evaluate local semantic retrieval against a lexical baseline.

`course/datawash_2023.py` contains the candidate-authored course preprocessing functions, with host-specific paths changed to relative paths. `course/source_manifest.json` records fragment hashes and the original GPU helper files. The optional recovery tool can independently extract the same function definitions from the original notebook without executing its setup or file-management cells. The teammate's fine-tuning implementation, original notebooks and documents, raw reviews, and model checkpoints are not distributed here.

## What the code does

- Downloads and hashes official Digital Music 2023 inputs and a revision-pinned `all-MiniLM-L6-v2` base model.
- Recovers the course's 2023 text cleaning, review scoring, language heuristic, duplicate filtering, top-5 aggregation, and 180/40 word chunking.
- Freezes a real-data pilot with separate training products and retrieval products, normalized-title grouping, and integrity checks.
- Measures serial and two-process preprocessing on identical inputs with one warmup and at least five measured repetitions.
- Compares TF-IDF, the base encoder, and three small CPU domain-adaptation runs using Recall@K, nDCG@K, and MRR. The pilot labels identify the review's parent ASIN; they are not independently judged relevance labels.
- Compares CPU FP32, FP16, and BF16 inference and retains unsuccessful runs.
- Runs local natural-language queries against an integrity-checked metadata embedding index.
- Checks CUDA device availability before any CUDA run starts.

See [the experiment protocol](docs/protocol.md) for measurement boundaries, [the initial CPU replay report](docs/replay-report.md), and [continued CPU/Apple GPU verification](docs/continued-verification.md). [The follow-up tool guide](docs/follow-up-tools.md) covers the executable inference benchmark, review-backed query results, grouped training and offline relevance workflow.

The controlled inference runner freezes actual ASIN groups and global padding before sharding, handles worker failures with finite deadlines, and reports five repetitions after warmup. It supports CPU, Apple MPS, and an availability-gated CUDA path. A grouped contrastive sampler keeps same-family chunks out of a batch. The local query tool can attach source-linked review excerpts and sampled star summaries. The relevance tool prepares blinded candidates and validates/imports real human judgments without generating them.

## Reproduce locally

Python 3.11 and the `uv` package manager are used. Install exactly the recorded dependency set:

```sh
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements-replay.lock
```

Choose a private evidence folder outside Git and run the restored course functions:

```sh
HPC_EVIDENCE=/absolute/path/to/local_evidence
.venv/bin/python -m replay.fetch_data --output "$HPC_EVIDENCE/data/raw"
.venv/bin/python -m replay.prepare --raw "$HPC_EVIDENCE/data/raw" --kernels course/datawash_2023.py --output "$HPC_EVIDENCE/data/frozen"
.venv/bin/python -m replay.split_audit --data "$HPC_EVIDENCE/data/frozen" --output "$HPC_EVIDENCE/split_audit.json"
.venv/bin/python -m replay.benchmark_cpu --reviews "$HPC_EVIDENCE/data/frozen/reviews_sanitized.jsonl" --kernels course/datawash_2023.py --output "$HPC_EVIDENCE/benchmark_cpu"
.venv/bin/python -m replay.fetch_model --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --output "$HPC_EVIDENCE/models"
.venv/bin/python -m replay.evaluate --data "$HPC_EVIDENCE/data/frozen" --model-manifest "$HPC_EVIDENCE/models/base_model_manifest.json" --output "$HPC_EVIDENCE/evaluation"
.venv/bin/python -m replay.build_index_manifest --data "$HPC_EVIDENCE/data/frozen" --evaluation "$HPC_EVIDENCE/evaluation" --model-manifest "$HPC_EVIDENCE/models/base_model_manifest.json" --output "$HPC_EVIDENCE/index.json"
.venv/bin/python -m replay.search --index-manifest "$HPC_EVIDENCE/index.json" --query "Relaxing piano music for a quiet evening" --output "$HPC_EVIDENCE/search.json"
.venv/bin/python -m pytest tests -q
```

Each run uses a new output folder. The full frozen input manifest and raw per-run records should be retained locally. Do not upload raw reviews, reviewer identifiers, team materials, credentials, or unapproved checkpoints.

## Attribution and archival code

Kaining Tian designed the data-cleaning workflow; Kaining and Yu Cao each processed half the data with that workflow. Kaining completed the other project components, and Yu Cao handled fine-tuning. Kaining also authored the complete project report, presentation slides, and speaking script. This division is directly user-confirmed. Historical Git commits and raw run-operator receipts have not been recovered. The `replay/` tooling was authored with Codex assistance for this reproducibility work; its small CPU adaptation experiment does not change the attribution of the original fine-tuning.

The repository's earlier code is preserved unchanged under `legacy/msd_als/` and in Git history at `43ef25516587c8fec8e3a96173edcb3fe8b763a5`. It is an MSD/ALS implementation and is not the source of the Amazon course benchmark results. Archiving it does not validate the claims in its historical README.

## Data and model sources

- [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) — McAuley Lab. Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024.
- [Amazon Review Data 2018](https://nijianmo.github.io/amazon/index.html) — Ni, Li, and McAuley, EMNLP 2019; original course training source family.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — base encoder; the actual fetched revision and weight hashes are saved with each local run.
