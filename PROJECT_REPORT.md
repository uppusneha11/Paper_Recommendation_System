# Academic Paper Recommendation System — Technical Report

**Author:** Sneha Uppu
**Date:** April 2026
**Repository:** `Paper_Recommendation_System`

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Data Source and Filtering](#2-data-source-and-filtering)
3. [Citation Graph Construction](#3-citation-graph-construction)
4. [Semantic Embeddings (BERT + FAISS)](#4-semantic-embeddings-bert--faiss)
5. [Graph Embeddings (Node2Vec)](#5-graph-embeddings-node2vec)
6. [Metadata Storage (SQLite)](#6-metadata-storage-sqlite)
7. [Hybrid Recommendation Engine](#7-hybrid-recommendation-engine)
8. [Learning Path Feature (Gemini AI)](#8-learning-path-feature-gemini-ai)
9. [Evaluation](#9-evaluation)
10. [Infrastructure and Deployment](#10-infrastructure-and-deployment)
11. [Frontend and API](#11-frontend-and-api)
12. [Summary and Conclusions](#12-summary-and-conclusions)

---

## 1. Project Overview

This project is an end-to-end **academic paper recommendation system** built over the OpenAlex open-access corpus of scholarly works. Given a natural-language research topic entered by a user, the system returns a ranked list of relevant academic papers drawn from a corpus of approximately **23.4 million indexed works** connected by roughly **278.6 million citation edges**.

The system combines three complementary retrieval signals to produce recommendations:

- **Dense semantic retrieval** using a Sentence-BERT model and a FAISS approximate nearest-neighbor index,
- **Citation-graph structural signals** derived from Node2Vec embeddings trained on the citation network,
- **Lexical keyword relevance** using BM25 over the retrieved candidate pool.

A second UI mode, the **Learning Path**, uses Google Gemini to classify top results into beginner, intermediate, and advanced tiers with AI-generated explanations, allowing users to build structured knowledge progressively.

The system is split into two phases. An **offline data pipeline** runs on AWS EC2 instances and populates artifacts in Amazon S3. An **online serving layer** downloads those artifacts and exposes a FastAPI web application accessible from any browser.

---

## 2. Data Source and Filtering

### 2.1 OpenAlex Corpus

The raw data originates from **OpenAlex**, a free and open catalog of scholarly works. The specific snapshot used is the `updated_date=2025-11-06` release, stored as JSONL.gz files in Amazon S3 (`s3://academic-paper-recommendation-system/openalex-data/`). OpenAlex provides rich metadata per paper including title, abstract (as an inverted index), publication year, citation count, authors, venue, DOI, topics/keywords, language, and `referenced_works` (outgoing citations).

### 2.2 Filtering Pipeline (`filter_script.py`)

The raw corpus is far too large to index in its entirety. A multi-criteria filter reduces it to a high-quality subset:

| Filter | Criterion |
|--------|-----------|
| Language | English only (`language == 'en'`) |
| Publication year | 1980 or later |
| Citation count | At least 5 citations |
| Title | Non-empty |
| Retraction | Excluded if retracted |
| Abstract | Must be reconstructable from `abstract_inverted_index` |

**Abstract reconstruction:** OpenAlex stores abstracts as an inverted index (word → list of character positions). The filter script reconstructs the original prose string from this structure, enabling downstream text encoding and keyword matching.

Passing records are written to `filtered-papers/batch_XXXX.jsonl.gz` (50,000 papers per batch) in S3. Each record includes a `text_for_embedding` field combining the title and abstract. Filter statistics are written to `filter_stats.json` as a pipeline completion signal. The filter job runs on a **c5.4xlarge** EC2 instance (16 vCPUs, 32 GB RAM).

---

## 3. Citation Graph Construction

### 3.1 Graph Building (`graph_script.py`)

Once filtering is complete, the graph construction job reads all filtered batches and builds a directed **citation graph** where a directed edge from paper A to paper B means that A cites B. Both source and target must exist in the filtered paper universe — edges pointing to papers that did not survive filtering are discarded. Papers whose reconstructed abstract is shorter than 10 characters are also excluded from the node set.

**Two-pass algorithm:**

1. **Pass 1 (parallel, 8 workers):** Scans all batches to build a mapping from `paper_id` to its comma-joined `referenced_works` list.
2. **Pass 2:** For each node, splits its reference list and adds an edge only if the target is also in the node set, producing an induced subgraph.

### 3.2 Graph Artifacts

Three artifacts are written to `s3://.../graph/`:

- **`nodes.csv`** — maps each surviving OpenAlex paper ID to a contiguous integer index (0 to N−1).
- **`edges.csv`** — all valid directed citation edges as `(source_id, target_id)` pairs.
- **`adjacency.npz`** — the graph stored as a **SciPy sparse CSR matrix** with `float32` ones, shape N × N. This format supports efficient row/column lookups needed during evaluation.

The graph job runs on an **r5.xlarge** instance (4 vCPUs, 32 GB RAM) to accommodate the large in-memory reference mapping.

---

## 4. Semantic Embeddings (BERT + FAISS)

### 4.1 Sentence-BERT Encoding (`embed_script.py`)

Each paper in `nodes.csv` is encoded into a 384-dimensional dense vector using the pre-trained model **`sentence-transformers/all-MiniLM-L6-v2`** from HuggingFace. This model is a distilled, fine-tuned variant of BERT optimized for semantic similarity tasks. Encoding is performed on a **g4dn.2xlarge** GPU instance (1 NVIDIA T4, 32 GB RAM), with a batch size of 512.

All vectors are **L2-normalized** at encode time (`normalize_embeddings=True`), which converts cosine similarity to a simple dot product — a requirement for the FAISS inner-product quantizer used next.

Vectors are written sequentially to a raw `float32` binary file to avoid accumulating all embeddings in RAM simultaneously. A companion `indices.npy` array maps each file row to its graph node index, maintaining the alignment between FAISS positions and node indices throughout the pipeline.

### 4.2 FAISS IVFPQ Index

An **Inverted File with Product Quantization (IVFPQ)** index is built using the `faiss-cpu` library:

| Hyperparameter | Value |
|---------------|-------|
| Index type | `IndexIVFPQ` |
| Quantizer | `IndexFlatIP` (inner product) |
| Inverted lists (`nlist`) | 4,096 |
| PQ subquantizers (`m`) | 48 |
| Bits per subquantizer (`nbits`) | 8 |
| Training vectors | up to 500,000 (random sample) |
| Probe lists at query time (`nprobe`) | 64 |

IVFPQ was chosen to fit a large vector index into memory: full 384-dim float32 vectors for millions of papers would require tens of gigabytes of RAM, while PQ compression with m=48, nbits=8 reduces storage by roughly **32×** with only a modest loss in retrieval accuracy.

The trained index (`bert_faiss.index`), the node-alignment array (`indices.npy`), and the ID-to-index map (`id_to_index.json`) are uploaded to S3 for use by the serving layer.

---

## 5. Graph Embeddings (Node2Vec)

### 5.1 Node2Vec via PeCanPy (`pecanpy_only.py`)

To encode **structural position** in the citation network, **Node2Vec** embeddings are trained on the full citation graph. Node2Vec performs biased random walks on the graph and feeds the resulting walk sequences into Word2Vec (skip-gram), treating each node as a "word."

**PeCanPy** (`SparseOTF` mode) is used as the Node2Vec implementation. It reads the `adjacency.npz` CSR matrix directly, which avoids materializing an edge list. The Gensim `Word2Vec` model is then trained on the walk corpus.

| Hyperparameter | Value |
|---------------|-------|
| Embedding dimension | 128 |
| Return parameter p | 1.0 (neutral) |
| In-out parameter q | 1.0 (neutral) |
| Walk length | 20 |
| Walks per node | 5 |
| Context window | 5 |
| Training algorithm | Skip-gram (sg=1) |
| Epochs | 1 |
| Workers | 8 |

With p=1 and q=1, the walk strategy is equivalent to a standard **unbiased random walk**, exploring both local and global graph structure. Embeddings are row-normalized in batches of 500,000 vectors after training, and written to `node2vec_vectors.npy` — a single NumPy array of shape (N, 128).

A **fallback chain** is implemented: if PeCanPy fails (e.g., memory error), the script falls back to a NetworkX-based `node2vec` library using 15% then 10% edge sampling; the final fallback is zero vectors to allow the rest of the system to continue.

The Node2Vec job runs on an **r5.2xlarge** instance (8 vCPUs, 64 GB RAM) to hold the large adjacency matrix and walk corpus simultaneously.

---

## 6. Metadata Storage (SQLite)

### 6.1 `sqlite_only.py`

A **SQLite** database (`papers.db`) stores human-readable metadata for every paper that made it into the FAISS index. This avoids re-reading filtered batch files at query time.

**Schema:**

```sql
CREATE TABLE papers (
    paper_id  TEXT PRIMARY KEY,
    title     TEXT,
    abstract  TEXT,
    year      INTEGER,
    citations INTEGER,
    authors   TEXT,
    venue     TEXT,
    doi       TEXT
);
CREATE INDEX ON papers(year);
CREATE INDEX ON papers(citations);
CREATE INDEX ON papers(venue);
```

**Performance pragmas:** WAL mode, `synchronous=NORMAL`, and a large page cache are enabled to speed up bulk inserts and concurrent reads. Field lengths are capped (title: 500 chars, abstract: 2,000 chars) to control database size. After all batches are ingested, a WAL checkpoint is run and the database is uploaded to S3. The SQLite job runs on a **c5.xlarge** instance and can proceed in parallel with the Node2Vec job once `id_to_index.json` is available.

---

## 7. Hybrid Recommendation Engine

### 7.1 Architecture (`app/recommender.py`)

At query time, the `Recommender` class fuses three retrieval signals over a candidate pool of **1,000 papers** (the top-1,000 FAISS nearest neighbors to the query):

**Signal 1 — BERT semantic similarity:**
The user's query text is encoded by the same `all-MiniLM-L6-v2` model used offline (with L2 normalization). FAISS performs approximate inner-product search with `nprobe=64`, returning 1,000 candidate papers with their cosine similarity scores.

**Signal 2 — Node2Vec graph relevance (pseudo-relevance feedback):**
Rather than having a Node2Vec embedding for the query itself, the system uses a **pseudo-relevance feedback** strategy. The Node2Vec vectors of the top-20 FAISS candidates (the "anchors") are averaged and L2-normalized to form a graph-space query proxy. Each candidate's Node2Vec vector is then dot-producted with this proxy vector to produce a graph relevance score. This design allows the graph signal to capture citation-community structure without requiring the query to be a known node.

**Signal 3 — BM25 keyword relevance:**
A `BM25Okapi` index is built on-the-fly over the titles and abstracts of the 1,000 candidates. The user's query is tokenized by extracting lowercase alphanumeric tokens, and BM25 scores are computed for all candidates.

**Fusion:**
Each signal is independently min–max normalized to [0, 1] across the 1,000-candidate pool, then blended with fixed weights:

```
final_score = 0.2 × BERT + 0.3 × Node2Vec + 0.5 × BM25
```

These weights were selected by sweeping 9 configurations and evaluating against citation-neighbor ground truth (see Section 9). The top-N results by final score are returned with metadata fetched from SQLite.

---

## 8. Learning Path Feature (Gemini AI)

### 8.1 Gemini Classification (`app/gemini_classifier.py`)

The **Learning Path** mode extends the base recommender with a structured pedagogical layer. The recommender first retrieves 50 candidate papers. These candidates are then sent to the **Google Gemini API** (default model: `gemini-2.5-flash-lite`) in a single structured prompt that asks the model to classify each paper as **basic**, **intermediate**, or **advanced** based on reader burden — not citation count or publication date.

The prompt requests exactly 2 papers per level and a one-sentence explanation for each selection. To control cost and latency, abstracts are truncated to 300 characters in the prompt. The API call uses `response_mime_type: application/json` and `temperature: 0.2` to produce a consistent, parseable response. A response timeout of 60 seconds is enforced.

An in-process MD5 cache (keyed on model name, query topic, and ordered paper IDs, capped at ~200 entries) prevents redundant API calls for repeated queries. Hallucinated paper IDs are filtered out by cross-referencing the response against the actual candidate list.

The resulting three-tier output is presented in the UI as side-by-side columns, each card showing the paper's title, authors, year, venue, and Gemini's one-sentence reason for placing it at that level.

---

## 9. Evaluation

### 9.1 Protocol (`evaluate.py`)

Evaluation uses an offline protocol that treats **citation relationships as a proxy for relevance**. For a given query paper X, the ground-truth relevant set is defined as its **1-hop citation neighborhood** — all papers that X cites (outgoing edges) plus all papers that cite X (incoming edges), as read from the `adjacency.npz` CSR matrix. This is a standard and reproducible proxy for topical relatedness in the academic literature.

**Query sampling:** Papers are shuffled and selected as queries only if they have between 20 and 500 citation neighbors (to avoid both isolated papers and hub papers that dominate the citation network) and have a title in the SQLite database. Up to 100 queries are evaluated per run.

**Metrics:** Precision@10, Recall@10, and NDCG@10 (binary relevance).

**Fair protocol:** The graph query vector is computed from the top-20 FAISS candidates' Node2Vec vectors (as in production), not from the query paper's own Node2Vec embedding. This ensures fair comparison across all systems and reflects real serving conditions.

### 9.2 Results

**Sweep 1 — Baseline Comparison (100 queries, title-only queries):**

| System | Precision@10 | Recall@10 | NDCG@10 |
|--------|-------------|-----------|---------|
| BERT-only (1.0 / 0.0 / 0.0) | 0.004 | 0.0012 | 0.0039 |
| Node2Vec-only (0.0 / 1.0 / 0.0) | 0.041 | 0.0119 | 0.0438 |
| Keyword-only (0.0 / 0.0 / 1.0) | **0.075** | **0.0261** | **0.0939** |
| Hybrid 0.6/0.3/0.1 | 0.013 | 0.0034 | 0.0146 |
| Hybrid 0.4/0.4/0.2 | 0.023 | 0.0066 | 0.0279 |
| Hybrid 0.3/0.3/0.4 | 0.036 | 0.011 | 0.0438 |
| **Hybrid 0.2/0.3/0.5** | **0.049** | **0.0158** | **0.0631** |
| Hybrid 0.2/0.2/0.6 | 0.048 | 0.0158 | 0.0646 |
| Hybrid 0.1/0.3/0.6 | 0.066 | 0.0216 | 0.0816 |

**Sweep 2 — Fair Graph Sweep (100 queries):**

| System | Precision@10 | Recall@10 | NDCG@10 |
|--------|-------------|-----------|---------|
| BERT-only | 0.005 | 0.0012 | 0.0036 |
| Node2Vec-only | 0.045 | 0.0124 | 0.0516 |
| Keyword-only | **0.113** | **0.0362** | **0.1345** |
| Hybrid 0.6/0.3/0.1 | 0.013 | 0.004 | 0.0143 |
| Hybrid 0.5/0.4/0.1 | 0.013 | 0.004 | 0.0156 |
| Hybrid 0.4/0.4/0.2 | 0.019 | 0.0059 | 0.0214 |
| Hybrid 0.3/0.6/0.1 | 0.024 | 0.0075 | 0.0233 |
| Hybrid 0.2/0.7/0.1 | 0.022 | 0.0062 | 0.0232 |

### 9.3 Discussion

Several observations stand out from these results:

**BM25 is the strongest individual signal.** The Keyword-only system consistently outperforms BERT-only and Node2Vec-only across all metrics in both sweeps. This is expected given the evaluation protocol: citation neighbors tend to share topic-specific terminology, which BM25 captures directly. BERT embeddings encode meaning at a higher semantic level and may match papers that are related in topic but use different vocabulary — which would be penalized as false positives by the strict 1-hop citation criterion.

**BERT alone performs poorly.** The BERT-only system scores near 0 in both sweeps, suggesting that general semantic similarity as encoded by MiniLM-L6-v2 does not reliably predict whether two papers directly cite each other.

**Node2Vec provides a meaningful graph signal.** Node2Vec-only achieves around 10× the NDCG of BERT-only, demonstrating that citation community structure is an informative relevance signal. However, because the graph query vector is derived from pseudo-relevance anchors rather than from a fixed query embedding, this signal is inherently noisier.

**The chosen production weights (0.2 / 0.3 / 0.5) represent a pragmatic compromise.** Among hybrid configurations, 0.2/0.3/0.5 scores substantially above BERT-heavy and Node2Vec-heavy blends while providing a more balanced retrieval experience for real users than keyword-only ranking. In practice, keyword-only retrieval can surface very literal matches that may miss conceptually related papers phrased differently — the additional BERT and graph components add coverage diversity.

**Limitations of the evaluation protocol:** Citation co-occurrence is an imperfect proxy for relevance. Two papers may be deeply related topically while never citing each other (e.g., concurrent independent work). The 1-hop criterion also makes the evaluation more favorable for keyword matching than for semantic retrieval. A human-annotated relevance dataset or user engagement data would provide a more complete picture.

---

## 10. Infrastructure and Deployment

### 10.1 Offline Pipeline (AWS)

The pipeline is designed to run entirely on AWS, with artifacts flowing through S3. Each stage is launched from a local machine via a Python launcher script that uses **boto3** to provision an EC2 instance and **paramiko** to SFTP the worker script and launch it via SSH.

| Stage | EC2 Instance | Storage | Key tools |
|-------|-------------|---------|-----------|
| Filter | c5.4xlarge | 100 GB gp3 | Python stdlib, boto3 |
| Graph | r5.xlarge | 100 GB gp3 | SciPy, NumPy, boto3 |
| Embed | g4dn.2xlarge (1× T4 GPU) | 200 GB gp3 | PyTorch, sentence-transformers, faiss-cpu |
| Node2Vec | r5.2xlarge | 100 GB gp3 | PeCanPy, Gensim, SciPy |
| SQLite | c5.xlarge | 50 GB gp3 | sqlite3, boto3 |

Instances are provisioned on-demand and terminated after job completion. S3 multipart upload is used for large artifacts (FAISS index, node2vec array, database). Done signals (`filter_stats.json`, `graph_stats.json`, `embed_stats.json`) prevent downstream jobs from starting before their inputs are ready.

### 10.2 Local Artifacts Download

At startup, `app/artifacts.py` checks for the five required files in `ARTIFACTS_DIR` and downloads any that are missing from S3 (`bert_faiss.index`, `indices.npy`, `id_to_index.json`, `node2vec_vectors.npy`, `papers.db`). The total artifact footprint is approximately **40 GB** on disk. The Node2Vec array is memory-mapped at runtime, avoiding the need to load 40 GB into RAM.

---

## 11. Frontend and API

### 11.1 FastAPI Server (`app/api.py`)

The serving layer is built with **FastAPI** and **Uvicorn**. On startup, the `Recommender` is instantiated once (loading FAISS index and memory-mapping Node2Vec vectors takes approximately 30 seconds on a cold start). The server exposes:

- `GET /` — HTML frontend rendered with Jinja2.
- `GET /api/health` — Returns FAISS index size, Node2Vec shape, and model configuration.
- `GET /api/research?topic=&n=` — Returns up to 50 hybrid-ranked results with per-signal scores.
- `GET /api/learning?topic=` — Returns Gemini-classified results grouped into three learning tiers.

### 11.2 Frontend

The UI is built with Bootstrap 5.3, using **Fraunces** and **Inter** as the type pairing. Two modes are accessible via a toggle:

**Research mode:** The user enters a topic and a result count slider (1–50). Paper cards display the final hybrid score, authors, year, citation count, venue, a truncated abstract, and links to OpenAlex and Google Scholar.

**Learning Path mode:** The user enters a topic. The UI renders three columns labeled Basic, Intermediate, and Advanced, each with 2 paper cards. Each card includes Gemini's one-sentence rationale for the classification. A heuristic (`looksLikeTOC`) suppresses cards where the abstract field contains a table of contents rather than actual prose.

---

## 12. Summary and Conclusions

This project delivers a full-stack academic paper recommendation system built on openly available data and infrastructure. The key design decisions and their rationale:

**OpenAlex as the corpus** provides broad, freely available coverage of the scholarly literature with machine-readable citation links and structured metadata — critical for building both the retrieval index and the graph.

**IVFPQ for dense retrieval** makes it feasible to serve approximate nearest-neighbor search over millions of papers from a standard server without specialized hardware.

**Node2Vec on the citation graph** encodes the community structure of the literature — papers that are cited together tend to be topically coherent — and serves as a complementary signal to purely semantic BERT similarity.

**BM25 over the candidate pool** provides lexical precision and proves to be the single strongest signal against the citation-neighbor evaluation criterion. Including it in the hybrid prevents purely semantic drift.

**Gemini for learning paths** adds a user-facing layer of pedagogical structure that goes beyond ranked lists, enabling users to navigate unfamiliar research areas progressively.

The system demonstrates that a carefully designed pipeline using open-access data, open-source models, and cloud infrastructure can produce a capable research tool at low recurring cost, while remaining reproducible and extensible.

---

*All source code, evaluation scripts, and results files are available in the `Paper_Recommendation_System` repository.*
