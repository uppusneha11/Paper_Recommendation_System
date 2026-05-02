# Academic Paper Recommendation System

A hybrid paper recommender over **23.4 million OpenAlex works** and **278.6 million citation edges**. It combines BERT semantic similarity, Node2Vec graph structure, and BM25 lexical overlap, and offers a Gemini-powered *learning path* that classifies results by difficulty.

**Pipeline, AWS, EC2, and S3 details** (OpenAlex copy, every `data_pipeline/` job, artifact layout): **[`docs/RUNBOOK.md`](docs/RUNBOOK.md)**

---

## Quick start — run the API

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cp .env.example .env
# Set GEMINI_API_KEY, S3_BUCKET, AWS_REGION, ARTIFACTS_DIR

python -m app.artifacts   # downloads ~40 GB from S3 if artifacts not already local
python -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000**. The first request after startup may take on the order of **30 seconds** while models and indexes load.

---

## How to run the full project (summary)

If you **already have** the five files under `embeddings/` locally or in S3: use **Quick start** above.

Otherwise, in order:

1. **Prerequisites** — AWS S3 in `us-east-1`, EC2 IAM profile with S3 access, key pair, Python 3.10+, `pip install -r requirements.txt`, AWS CLI. [Details →](docs/RUNBOOK.md#prerequisites)
2. **Mirror OpenAlex works** into your bucket. [Phase 0 →](docs/RUNBOOK.md#phase-0--copy-openalex-data-into-your-s3-bucket)
3. **Set your bucket** in `data_pipeline/*.py`, `app/artifacts.py`, `evaluate.py`, and `S3_BUCKET` in `.env`. [Details →](docs/RUNBOOK.md#configure-bucket-name-and-paths)
4. **Run EC2 jobs** from `data_pipeline/`: `launch_filter.py` → `launch_graph.py` → `launch_embed.py` → `launch_pecanpy.py`; `launch_sqlite.py` after embed (can parallel pecanpy). [Step-by-step →](docs/RUNBOOK.md#ec2-jobs--step-by-step-runbook) · [Command list →](docs/RUNBOOK.md#run-the-ec2-launchers-from-your-laptop-quick-reference)
5. **Download artifacts**: `python -m app.artifacts`. [Details →](docs/RUNBOOK.md#deploy-artifacts-to-your-machine)
6. **Optional:** `python evaluate.py`. [Details →](docs/RUNBOOK.md#evaluation-evaluate-py)

---

## Repository layout

```
Paper_Recommendation_System/
├── app/                      # FastAPI + UI
├── data_pipeline/            # EC2 workers + launch scripts
├── docs/
│   └── RUNBOOK.md            # full pipeline & AWS runbook
├── evaluate.py
├── results/                  # saved evaluation JSON
├── requirements.txt
├── .env.example
└── README.md
```

---

## Hybrid weights

Production blend: **`0.2 · BERT + 0.3 · Node2Vec + 0.5 · BM25`** (min–max per signal inside the 1,000-candidate pool). Sweep results: `results/baseline_comparison.json`.

---

## Tech stack

- **API** — FastAPI, Uvicorn, Jinja2, SQLite (WAL)
- **ML** — sentence-transformers (`all-MiniLM-L6-v2`), FAISS (`IndexIVFPQ`), PeCanPy, `rank_bm25`
- **LLM** — Google Gemini (`gemini-2.5-flash-lite` by default)
- **Infra** — AWS EC2 + S3, boto3, paramiko

---

## Data source

- **[OpenAlex](https://openalex.org)** — works mirrored from `s3://openalex` into your bucket; see the runbook.

---

## Acknowledgements

- [OpenAlex](https://openalex.org)
- [sentence-transformers](https://www.sbert.net/), [FAISS](https://github.com/facebookresearch/faiss), [PeCanPy](https://github.com/krishnanlab/PecanPy), [rank_bm25](https://github.com/dorianbrown/rank_bm25)
- [Google Gemini API](https://aistudio.google.com/)
