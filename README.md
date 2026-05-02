# Academic Paper Recommendation System

A hybrid paper recommender over **23.4 million OpenAlex works** and **278.6 million citation edges**. It combines BERT semantic similarity, Node2Vec graph structure, and BM25 lexical overlap, and offers a Gemini-powered *learning path* that classifies results by difficulty.

**This README is the full runbook** — from copying the [OpenAlex](https://openalex.org) snapshot into your S3 bucket, through every `data_pipeline/` job, to running the FastAPI app locally.

---

## Table of contents

1. [How to run this project (end-to-end)](#how-to-run-this-project-end-to-end)
2. [Overview](#overview)
3. [Prerequisites](#prerequisites)
4. [Phase 0 — Copy OpenAlex data into your S3 bucket](#phase-0--copy-openalex-data-into-your-s3-bucket)
5. [Pipeline order and S3 layout](#pipeline-order-and-s3-layout)
6. [Phase-by-phase: what each file does](#phase-by-phase-what-each-file-does)
7. [Launcher reference (EC2 launch scripts)](#launcher-reference-ec2-launch-scripts)
8. [Configure bucket name and paths](#configure-bucket-name-and-paths)
9. [EC2 jobs — step-by-step runbook](#ec2-jobs--step-by-step-runbook)
10. [Run the EC2 launchers from your laptop (quick reference)](#run-the-ec2-launchers-from-your-laptop-quick-reference)
11. [Deploy artifacts to your machine](#deploy-artifacts-to-your-machine)
12. [Quick start — API only](#quick-start--api-only-if-artifacts-already-exist)
13. [Repository layout](#repository-layout)
14. [Evaluation (`evaluate.py`)](#evaluation-evaluate-py)
15. [Hybrid weights](#hybrid-weights-how-they-were-chosen)
16. [Tech stack](#tech-stack)

---

## How to run this project (end-to-end)

**If you already have the five API artifacts** (`bert_faiss.index`, `indices.npy`, `id_to_index.json`, `node2vec_vectors.npy`, `papers.db`) on disk or in S3: skip to steps 5–6.

1. **Prerequisites** — AWS account, S3 bucket in **`us-east-1`**, an IAM instance profile for EC2 with **`s3:GetObject`**, **`s3:PutObject`**, **`s3:ListBucket`** on that bucket, an EC2 key pair (`.pem`), and on your laptop: **Python 3.10+**, **AWS CLI v2**, and `pip install -r requirements.txt`. Details: [Prerequisites](#prerequisites).

2. **Load OpenAlex works into S3** — Mirror `s3://openalex/data/works/updated_date=…/` into `s3://<YOUR_BUCKET>/openalex-data/updated_date=…/`. If the date folder name differs from the repo default, update **`INPUT_PREFIX`** in `data_pipeline/filter_script.py`. Commands and context: [Phase 0](#phase-0--copy-openalex-data-into-your-s3-bucket).

3. **Configure the bucket name** — Set **`BUCKET`** (and region if needed) in every `data_pipeline/*.py`, plus `app/artifacts.py` and `evaluate.py` as applicable. Set **`S3_BUCKET`** in `.env` for downloads. See [Configure bucket name and paths](#configure-bucket-name-and-paths).

4. **Run the data pipeline on EC2** — Edit **`KEY_PATH`**, **`KEY_NAME`**, and **`IAM_ROLE`** at the top of each `data_pipeline/launch_*.py`. From `data_pipeline/`, run in order, waiting for each stage’s S3 “done” output before the next:
   - `python launch_filter.py` → `filtered-papers/filter_stats.json`
   - `python launch_graph.py` → `graph/graph_stats.json`
   - `python launch_embed.py` → `embeddings/embed_stats.json` and FAISS / id map files
   - `python launch_pecanpy.py` → `embeddings/node2vec_vectors.npy`
   - `python launch_sqlite.py` → `embeddings/papers.db` (may run in parallel with pecanpy after embed finishes)  
   Per-job instance types, AMIs, log paths, and monitoring: [EC2 jobs — step-by-step runbook](#ec2-jobs--step-by-step-runbook). One-line command list: [quick reference](#run-the-ec2-launchers-from-your-laptop-quick-reference). **Terminate** each EC2 instance when its job completes to avoid extra cost.

5. **Download artifacts for local serving** — Copy `.env.example` to `.env` and set **`GEMINI_API_KEY`**, **`S3_BUCKET`**, **`AWS_REGION`**, **`ARTIFACTS_DIR`**. From the repo root: `python -m app.artifacts` (large download, ~40 GB). See [Deploy artifacts to your machine](#deploy-artifacts-to-your-machine).

6. **Start the web app** — `python -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload`, then open **http://localhost:8000**. First load of models/indexes can take on the order of **30 seconds**. See [Quick start — API only](#quick-start--api-only-if-artifacts-already-exist).

7. **(Optional) Run offline evaluation** — With `artifacts/` in place: `python evaluate.py` (and flags as needed). See [Evaluation](#evaluation-evaluate-py).

---

## Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        OFFLINE (AWS EC2 + S3)                               │
│  OpenAlex snapshot → filter → graph → embed → pecanpy ∥ sqlite              │
│                              (see phases below)                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼  s3://…/embeddings/*.index, *.npy, *.db
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ONLINE (your laptop / server)                       │
│  python -m app.artifacts   →   python -m uvicorn app.api:app                │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites

### AWS

| Item | Purpose |
|------|---------|
| **S3 bucket** | Stores raw OpenAlex copies, filtered JSONL, graph files, and final `embeddings/` artifacts. Create in **`us-east-1`** (all scripts use this region unless you edit them). |
| **IAM role for EC2** | e.g. `openalex-transfer-role` — attach a policy allowing `s3:GetObject`, `s3:PutObject`, `s3:ListBucket` on your bucket prefix. The `launch_*.py` scripts attach this role at instance launch. |
| **EC2 key pair** | `.pem` file for SSH. The launch scripts default to `openalex-keypair` — create that name in EC2 or edit `KEY_NAME` / `KEY_PATH` in each `launch_*.py`. |
| **Service quotas** | Ability to launch `c5.4xlarge`, `g4dn.2xlarge`, `r5.2xlarge`, `r5.xlarge`, `c5.xlarge` (request limit increases if needed). |

### Your laptop (for launch scripts + API)

- **Python 3.10+**
- **AWS CLI v2** configured with credentials that can **write to your bucket** (and launch EC2 if you use the launchers).
- Dependencies: `pip install -r requirements.txt` (includes `boto3`, `paramiko` for SSH from the launch scripts).

### Optional — evaluation

- `evaluate.py` needs `adjacency.npz` under `ARTIFACTS_DIR` for citation-neighbour ground truth (auto-downloads from S3 if missing — see `evaluate.py`).

---

## Phase 0 — Copy OpenAlex data into your S3 bucket

The public OpenAlex snapshot lives in **`s3://openalex`** (anonymous read — no AWS account needed for the source). Official guide: **[Download to your machine](https://docs.openalex.org/download-all-data/download-to-your-machine)**.

This project’s filter step does **not** read `s3://openalex/...` directly. It reads **your** bucket under a prefix that matches `filter_script.py`:

```text
s3://<YOUR_BUCKET>/openalex-data/updated_date=2025-11-06/*.gz
```

So you must **mirror** the **works** partition from OpenAlex into that prefix (the folder name `updated_date=…` must match what you set in `filter_script.py`).

### List available work partitions

```bash
aws s3 ls "s3://openalex/data/works/" --no-sign-request
```

Pick the `updated_date=YYYY-MM-DD/` folder you want (this repo was built from **`2025-11-06`**).

### Copy works into your bucket (recommended: run from EC2 in `us-east-1`)

Running the sync **inside AWS** avoids downloading hundreds of GB to your laptop.

Replace `YOUR_BUCKET` and the date:

```bash
export BUCKET="academic-paper-recommendation-system"
export DATE="2025-11-06"

aws s3 sync \
  "s3://openalex/data/works/updated_date=${DATE}/" \
  "s3://${BUCKET}/openalex-data/updated_date=${DATE}/" \
  --no-sign-request
```

- **`--no-sign-request`** applies to reading the **source** (`openalex` public bucket).
- Your **destination** uses your normal AWS credentials (`aws configure` or instance role).

If you use a **different** `updated_date`, edit **`INPUT_PREFIX`** at the top of `data_pipeline/filter_script.py` to match.

### Why not copy the entire `s3://openalex` bucket?

The full snapshot includes authors, institutions, sources, etc. **Only `data/works/` is required** for this pipeline (~330 GB compressed for the full corpus; your filters shrink downstream).

---

## Pipeline order and S3 layout

**Dependency rule:** strictly **`filter` → `graph` → `embed` → `pecanpy`** (Node2Vec reads `embeddings/id_to_index.json` for a size sanity-check) → **`sqlite`** can run **in parallel with `pecanpy`** once `embed` is done (both only need `id_to_index.json` + filtered batches; SQLite does not need Node2Vec vectors).

```
openalex-data/          ← Phase 0 (your copy from s3://openalex/data/works/...)
       │
       ▼  filter_script.py
filtered-papers/        ← batch_*.jsonl.gz + filter_stats.json
       │
       ▼  graph_script.py
graph/                  ← nodes.csv, edges.csv, adjacency.npz, graph_stats.json
       │
       ▼  embed_script.py
embeddings/             ← bert_faiss.index, indices.npy, id_to_index.json, embed_stats.json
       │
       ├────────────────────────────┬────────────────────────────┐
       ▼                            ▼                            │
pecanpy_only.py              sqlite_only.py                     │
(graph + id_to_index)        (filtered batches + id_to_index)   │
       │                            │                            │
       ▼                            ▼                            │
embeddings/                  embeddings/                        │
  node2vec_vectors.npy         papers.db                         │
```

**Final artifacts for the API** (downloaded by `python -m app.artifacts` from `s3://<BUCKET>/embeddings/`):

| File | Produced by |
|------|----------------|
| `bert_faiss.index` | `embed_script.py` |
| `indices.npy` | `embed_script.py` |
| `id_to_index.json` | `embed_script.py` |
| `node2vec_vectors.npy` | `pecanpy_only.py` |
| `papers.db` | `sqlite_only.py` |

---

## Phase-by-phase: what each file does

### `filter_script.py` (runs **on EC2**, not your laptop)

| | |
|--|--|
| **Triggered by** | `launch_filter.py` |
| **Reads** | `s3://<BUCKET>/openalex-data/updated_date=…/*.gz` (gzipped JSON lines, OpenAlex work records) |
| **Writes** | `s3://<BUCKET>/filtered-papers/batch_XXXX.jsonl.gz` + **`filtered-papers/filter_stats.json`** (done signal) |
| **Logic** | Keeps English, `publication_year ≥ 1980`, `cited_by_count ≥ 5`, non-empty title; reconstructs abstract from inverted index; keeps `referenced_works` for the graph phase. |

### `graph_script.py` (on EC2)

| | |
|--|--|
| **Triggered by** | `launch_graph.py` |
| **Reads** | `filtered-papers/*.jsonl.gz` |
| **Writes** | `graph/nodes.csv`, `graph/edges.csv`, `graph/adjacency.npz`, **`graph/graph_stats.json`** |
| **Logic** | Two-pass build: valid nodes + compact reference strings → edges where both endpoints exist; scipy CSR → `adjacency.npz`. Skips papers with abstract shorter than 10 characters. |

### `embed_script.py` (on EC2, **GPU**)

| | |
|--|--|
| **Triggered by** | `launch_embed.py` |
| **Reads** | `filtered-papers/*.jsonl.gz`, `graph/nodes.csv` |
| **Writes** | `embeddings/bert_faiss.index`, `embeddings/indices.npy`, `embeddings/id_to_index.json`, **`embeddings/embed_stats.json`** |
| **Logic** | SBERT `all-MiniLM-L6-v2`, batched GPU encoding, memmap staging, **FAISS IndexIVFPQ** (compresses ~36 GB flat → ~1.1 GB index). |

### `pecanpy_only.py` (on EC2, **RAM-heavy**)

| | |
|--|--|
| **Triggered by** | `launch_pecanpy.py` |
| **Reads** | `graph/adjacency.npz`, `embeddings/id_to_index.json` (for row alignment check) |
| **Writes** | **`embeddings/node2vec_vectors.npy`** |
| **Logic** | PeCanPy Node2Vec (`p=q=1`, walk length 20, 5 walks, window 5, 128 dims); uploads large file via multipart. |

### `sqlite_only.py` (on EC2)

| | |
|--|--|
| **Triggered by** | `launch_sqlite.py` |
| **Reads** | `filtered-papers/*.jsonl.gz`, **`embeddings/id_to_index.json`** (only inserts papers that appear in the FAISS index) |
| **Writes** | **`embeddings/papers.db`** |
| **Logic** | Streaming insert, WAL mode, checkpoint at end so the uploaded DB is self-contained. |

---

## Launcher reference (EC2 launch scripts)

Each launcher: creates an EC2 instance → waits for SSH → installs deps → uploads the `.py` payload → starts **`nohup python3 …`** so the job survives logout.

| Script | Instance type (default in repo) | Remote log file |
|--------|--------------------------------|-----------------|
| `launch_filter.py` | `c5.4xlarge` | `/home/ec2-user/filter_log.txt` |
| `launch_graph.py` | `r5.xlarge` | `/home/ec2-user/graph_log.txt` |
| `launch_embed.py` | `g4dn.2xlarge` (Deep Learning AMI, CUDA) | `/home/ec2-user/embed_log.txt` |
| `launch_pecanpy.py` | `r5.2xlarge` | `/home/ec2-user/pecanpy_log.txt` |
| `launch_sqlite.py` | `c5.xlarge` | `/home/ec2-user/sqlite_log.txt` |

**Done signals (S3):**

| Phase | Look for this object in your bucket |
|-------|-------------------------------------|
| Filter | `filtered-papers/filter_stats.json` |
| Graph | `graph/graph_stats.json` |
| Embed | `embeddings/embed_stats.json` |
| Node2Vec | `embeddings/node2vec_vectors.npy` (large upload) |
| SQLite | `embeddings/papers.db` |

---

## Configure bucket name and paths

These Python files hardcode the bucket name **`academic-paper-recommendation-system`** and region **`us-east-1`**:

- All files under `data_pipeline/*.py`
- `app/artifacts.py`
- `evaluate.py` (adjacency download defaults)

To use your own bucket, **replace the string** across the repo (or edit each `BUCKET =` constant). Example:

```bash
# From repo root — review the diff before committing
grep -r "academic-paper-recommendation-system" --include="*.py"
```

Also set `S3_BUCKET` in `.env` to match for `app.artifacts` and local tooling.

---

## EC2 jobs — step-by-step runbook

Use this section when you want **artifacts in S3** (`filtered-papers/`, `graph/`, `embeddings/`). All launchers are designed to run **from your laptop**; they create an EC2 instance, install dependencies, upload the worker `.py`, and start the job with **`nohup`** so it keeps running after SSH disconnects.

### Before any EC2 job (once)

1. **AWS account** in **`us-east-1`** (or edit `REGION` in every script).
2. **S3 bucket** with OpenAlex **works** copied under `openalex-data/updated_date=…/` (see [Phase 0](#phase-0--copy-openalex-data-into-your-s3-bucket)). If your date folder name differs, set **`INPUT_PREFIX`** in `filter_script.py` to match.
3. **IAM instance profile** attached at launch (scripts use `IAM_ROLE` — e.g. `openalex-transfer-role`) with **`s3:GetObject`**, **`s3:PutObject`**, **`s3:ListBucket`** on your bucket.
4. **EC2 key pair** (`.pem` on disk). Edit **`KEY_PATH`** and **`KEY_NAME`** at the top of **each** `data_pipeline/launch_*.py` to match your machine and EC2 console.
5. **Security group** for the instances must allow **SSH (port 22)** from **your current public IP** (launch scripts connect from your laptop). Some launchers open this automatically; if SSH fails, add an inbound rule in the EC2 console.
6. **Python on laptop:** `python -m pip install -r requirements.txt` (needs **boto3**, **paramiko**).

### Job 1 — Filter raw OpenAlex → `filtered-papers/`

| | |
|--|--|
| **Launcher** | `data_pipeline/launch_filter.py` |
| **Worker** | `filter_script.py` |
| **Default instance** | `c5.4xlarge` |
| **AMI** | Amazon Linux 2 (`ami-098e39bafa7e7303d` in repo — verify in EC2 “Launch instance” AMIs if launches fail) |
| **SSH user** | `ec2-user` |

**Steps**

1. Complete **Phase 0** so `s3://<BUCKET>/openalex-data/updated_date=…/*.gz` exists.
2. Edit `KEY_PATH`, `KEY_NAME`, `IAM_ROLE`, `BUCKET` (and `INPUT_PREFIX` inside `filter_script.py` if needed).
3. From laptop: `cd data_pipeline && python launch_filter.py`
4. Note the **public IP** printed; optional: `ssh -i YOUR.pem ec2-user@IP` then `tail -f /home/ec2-user/filter_log.txt`
5. **Done when** `s3://<BUCKET>/filtered-papers/filter_stats.json` appears (and `batch_*.jsonl.gz` files). Example: `aws s3 ls s3://YOUR_BUCKET/filtered-papers/`
6. **Terminate** the instance when finished (EC2 console or `instance_id_*.txt` if written).

### Job 2 — Build citation graph → `graph/`

| | |
|--|--|
| **Launcher** | `launch_graph.py` |
| **Worker** | `graph_script.py` |
| **Default instance** | `r5.xlarge` (memory for large maps) |
| **AMI** | Same Amazon Linux 2 as filter |
| **SSH user** | `ec2-user` |

**Steps**

1. Wait until **filter** is done (`filter_stats.json` present).
2. Edit the same header constants in `launch_graph.py`.
3. `python launch_graph.py`
4. Monitor: `tail -f /home/ec2-user/graph_log.txt`
5. **Done when** `graph/graph_stats.json`, `graph/nodes.csv`, `graph/edges.csv`, and `graph/adjacency.npz` exist in S3.
6. Terminate the instance.

### Job 3 — BERT embeddings + FAISS index → `embeddings/`

| | |
|--|--|
| **Launcher** | `launch_embed.py` |
| **Worker** | `embed_script.py` |
| **Default instance** | `g4dn.2xlarge` (NVIDIA GPU) |
| **AMI** | **AWS Deep Learning AMI** (`ami-0f147be39bd3dd0c3` in repo — GPU AMIs change often; pick a current Deep Learning AMI for Amazon Linux 2 in `us-east-1` if needed) |
| **SSH user** | `ec2-user` |
| **Note** | Launcher activates **`/opt/pytorch`** on the instance before installing extra packages (see script comments). |

**Steps**

1. Wait until **graph** is done (`graph/nodes.csv` and `adjacency.npz` in S3).
2. Edit `launch_embed.py` header (`KEY_PATH`, `KEY_NAME`, `IAM_ROLE`, `BUCKET`, `AMI_ID` if you refresh the AMI).
3. `python launch_embed.py`
4. Monitor: `tail -f /home/ec2-user/embed_log.txt`
5. **Done when** `embeddings/embed_stats.json`, `embeddings/bert_faiss.index`, `embeddings/indices.npy`, and `embeddings/id_to_index.json` are in S3 (this phase can take a long time).
6. Terminate the instance.

### Job 4 — Node2Vec → `embeddings/node2vec_vectors.npy`

| | |
|--|--|
| **Launcher** | `launch_pecanpy.py` |
| **Worker** | `pecanpy_only.py` |
| **Default instance** | `r5.2xlarge` (64 GB RAM) |
| **AMI** | Deep Learning AMI (same pattern as embed — uses `/opt/pytorch` activate for a consistent Python stack) |
| **SSH user** | `ec2-user` |

**Steps**

1. Wait until **embed** is done (needs `graph/adjacency.npz` and `embeddings/id_to_index.json`).
2. Edit `launch_pecanpy.py` header.
3. `python launch_pecanpy.py`
4. Monitor: `tail -f /home/ec2-user/pecanpy_log.txt`
5. **Done when** a large **`embeddings/node2vec_vectors.npy`** appears in S3 (multipart upload may take time after the job finishes).
6. Terminate the instance.

### Job 5 — SQLite metadata DB → `embeddings/papers.db`

| | |
|--|--|
| **Launcher** | `launch_sqlite.py` |
| **Worker** | `sqlite_only.py` |
| **Default instance** | `c5.xlarge` |
| **AMI** | Amazon Linux 2 (same family as filter/graph) |
| **SSH user** | `ec2-user` |

**Steps**

1. Wait until **embed** is done (script keys off `id_to_index.json` + filtered batches). **Can run in parallel with Job 4** on a **second** instance if you launch both separately.
2. Edit `launch_sqlite.py` header.
3. `python launch_sqlite.py`
4. Monitor: `tail -f /home/ec2-user/sqlite_log.txt`
5. **Done when** `embeddings/papers.db` is in S3.
6. Terminate the instance.

### After all jobs

Download artifacts locally (see [Deploy artifacts to your machine](#deploy-artifacts-to-your-machine)): `python -m app.artifacts` expects the five files under `s3://<BUCKET>/embeddings/`.

---

## Run the EC2 launchers from your laptop (quick reference)

1. Install deps: `python -m pip install -r requirements.txt`
2. Configure AWS CLI: `aws configure`
3. Edit **each** `data_pipeline/launch_*.py` header:
   - `KEY_PATH` — path to your `.pem`
   - `KEY_NAME` — EC2 key pair name
   - `IAM_ROLE` — instance profile name
   - `BUCKET` — if not using the default
4. Run **in order** (or parallelize embed + pecanpy after graph):

```bash
cd data_pipeline

python launch_filter.py    # wait for filter_stats.json in S3
python launch_graph.py     # wait for graph_stats.json

python launch_embed.py     # wait for embeddings/embed_stats.json + id_to_index.json

python launch_pecanpy.py   # AFTER embed — downloads id_to_index.json from S3 for checks

python launch_sqlite.py    # AFTER embed — can run in parallel with pecanpy if you SSH two instances
```

**Monitor progress:** SSH to the printed public IP and `tail -f` the log path from the **Launcher reference** table (earlier in this README), or watch S3 for the done files.

**Terminate instances** when jobs finish to avoid charges (launch scripts may save `instance_id_*.txt` — check each file).

---

## Deploy artifacts to your machine

Point `.env` at your bucket (and region). Then:

```bash
python -m app.artifacts
```

This downloads the five files under `embeddings/` into `ARTIFACTS_DIR` (default `./artifacts`). Expect **~40 GB** total.

---

## Quick start — API only (if artifacts already exist)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cp .env.example .env
# Set GEMINI_API_KEY, S3_BUCKET, AWS_REGION, ARTIFACTS_DIR

python -m app.artifacts   # if files not already local
python -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

Open <http://localhost:8000>. First request after startup may take **~30 s** while models and indexes load.

---

## Repository layout

```
Paper_Recommendation_System/
├── app/                      # FastAPI + UI
├── data_pipeline/            # EC2 workers + launch_filter/embed/graph/pecanpy/sqlite
├── evaluate.py               # Offline metrics (needs artifacts + optional adjacency.npz)
├── results/                  # Saved evaluation JSON
├── requirements.txt
├── .env.example
└── README.md
```

---

## Evaluation (`evaluate.py`)

```bash
python evaluate.py                    # 100 queries, title mode, fair protocol
python evaluate.py --queries 50       # faster smoke test
python evaluate.py --seeded         # biased upper-bound for Node2Vec
```

Writes `results/baseline_comparison.json` by default. Requires local `artifacts/` with FAISS + Node2Vec + SQLite; downloads `graph/adjacency.npz` from S3 if missing.

---

## Hybrid weights — how they were chosen

Production weights: **`0.2 · BERT + 0.3 · Node2Vec + 0.5 · BM25`**, with each signal min–max normalised **per query** inside the 1 000-candidate pool.

They were selected by an **8-configuration sweep** on 100 held-out query papers (title-only queries, fair pseudo-relevance protocol). Full table: `results/baseline_comparison.json`.

---

## Tech stack

- **API** — FastAPI, Uvicorn, Jinja2, SQLite (WAL)
- **ML** — sentence-transformers (`all-MiniLM-L6-v2`), FAISS (`IndexIVFPQ`), PeCanPy, `rank_bm25`
- **LLM** — Google Gemini (`gemini-2.5-flash-lite` by default)
- **Infra** — AWS EC2 + S3, boto3, paramiko (launchers)

---

## Data source

- **[OpenAlex](https://openalex.org)** — snapshot works copied from `s3://openalex` into your bucket, then filtered and processed as above.

---

## Acknowledgements

- [OpenAlex](https://openalex.org) — open scholarly graph.
- [sentence-transformers](https://www.sbert.net/), [FAISS](https://github.com/facebookresearch/faiss), [PeCanPy](https://github.com/krishnanlab/PecanPy), [rank_bm25](https://github.com/dorianbrown/rank_bm25).
- [Google Gemini API](https://aistudio.google.com/).
