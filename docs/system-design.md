# Amazon music recommendation system design

This is the course team's system architecture plus the concrete interfaces used by the local reproducibility tools. Design statements specify intended behavior; source inspection, current CPU execution, and historical measurements are separate evidence classes.

## Users and problem

Listeners exploring CDs, vinyl releases, or digital music can describe the kind of music or listening context they want. The product goal is to connect that description to catalog metadata and music-focused review evidence. A research user also needs to select a resource configuration based on both retrieval behavior and compute cost.

## Data contracts and offline flow

1. Ingest compressed Amazon review and metadata records, retaining a data release identifier and input hash. The course uses 2018 text for domain-adaptation experiments and 2023 text for indexing experiments. Parent ASIN is the canonical join key for the 2023 adapter; source release and category remain part of provenance.
2. Normalize markup and whitespace, remove missing core fields, score review informativeness, filter language, and limit retained reviews per product. The 2018 notebook contains a LangDetect/MinHash path. The recovered 2023 path uses an English heuristic and prefix/rating duplicate rules; these are distinct algorithms and must not be treated as equivalent measurements.
3. Build product documents from title, brand/store, categories, features, description and selected reviews. Split long documents into 180-word windows with 40-word overlap. Rating-to-sentiment mappings provide weak sentiment categories; they are not human relevance judgments.
4. Encode documents with a SentenceTransformer. Domain adaptation pairs the same real text under independent dropout views. DDP synchronizes gradients for training; independent model replicas divide inference batches. Training and inference have separate data/configuration/timer manifests.
5. Associate chunk embeddings with product identity and construct a product index. For the verified local metadata demonstration, each product is encoded from metadata text with a 256-token limit; it does not aggregate review-chunk embeddings. The broader architecture includes review diversity selection and sentiment context for the recommendation display.

## Query and response contracts

The conceptual request is `{query: string, top_k: integer}`. Validate nonempty text and a top-k within corpus size. Use the same encoder revision, truncation and normalization as the index, then rank cosine similarity with a deterministic product-ID tie break. The local command returns rank, parent ASIN, title and cosine score. The designed display adds metadata, sentiment context and review-based explanations. It must not present a cosine score as a probability or a generated explanation as a verified review quotation.

The implemented command-line query path checks index, corpus and model hashes, embedding dimensions and vector norms before returning results. It loads only a local pinned model; it does not execute remote model code, call a paid model API or expose a network endpoint.

## Parallelism and measurement

Polars supports table boundaries and Parquet. Partition independent Python work in processes and preserve global duplicate/top-k reduction after worker outputs. Thread-backed tokenization is an option for the Rust tokenizer path. Model precision, batch size and worker count must be chosen from repeated same-workload measurements rather than assumed scaling. Strong scaling fixes work; weak scaling fixes work per resource.

Use grouped train/evaluation lists, separate query text from document text, and freeze queries and labels before scoring. Compare lexical retrieval, the base encoder and adaptation. Report relevance metrics separately from embedding agreement and wall time. Real retrieval relevance needs independent query intent and judgments; the local ASIN proxy cannot establish it. Preserve failures, seed variation, uncertainty intervals, and negative scaling.

## Provenance and contribution

The project is credited to Kaining Tian and Yu Cao. Kaining confirmed that he designed the cleaning workflow, both teammates used it to process half the data each, fine-tuning was his teammate's responsibility, and the other project work was his. Kaining also authored the complete project report, presentation slides, and speaking script. User-confirmed ownership and Git/run provenance are separate evidence: individual historical commits and raw run receipts have not been recovered. The new replay, split auditing, evaluation, precision, and local search tooling was authored with Codex assistance in this work. The teammate's original fine-tuning code and course Office files are not redistributed.
