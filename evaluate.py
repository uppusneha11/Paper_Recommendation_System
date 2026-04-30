"""
evaluate.py
-----------
Offline evaluation of the hybrid paper recommender. Compares several weight configurations (BERT-only, Node2Vec-only, Keyword-only, and multiple hybrid
variants) using Precision@k, Recall@k, NDCG@k.

Ground truth
------------
For each query paper X, "relevant" = papers in X's 1-hop citation neighbourhood (incoming + outgoing edges from adjacency.npz).

How it works
------------
1. Randomly sample N query papers with a reasonable number of citation neighbours (so recall is meaningful and metrics are stable).
2. For each paper, run all weight configurations in SYSTEMS with the chosen protocol (fair / seeded) and compute P@k, R@k, NDCG@k.
3. Average across queries, sort systems by NDCG@k, print table, persist JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from typing import Any

import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from scipy.sparse import load_npz

from app.recommender import (
    DEFAULT_ANCHORS,
    DEFAULT_K,
    Recommender,
    _minmax,
    _tokenize,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s - %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger('evaluate')

ARTIFACTS_DIR = os.getenv('ARTIFACTS_DIR', './artifacts')
S3_BUCKET     = os.getenv('S3_BUCKET', 'academic-paper-recommendation-system')
AWS_REGION    = os.getenv('AWS_REGION', 'us-east-1')

SYSTEMS: dict[str, tuple[float, float, float]] = {
    'BERT-only':             (1.0, 0.0, 0.0),   # semantic similarity alone
    'Node2Vec-only':         (0.0, 1.0, 0.0),   # graph structure alone
    'Hybrid 0.2/0.3/0.5':    (0.2, 0.3, 0.5),   # live-app hybrid
}


# S3 helpers
def _fmt_bytes(n: float) -> str:
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024:
            return f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} TB'


def ensure_adjacency(artifacts_dir: str) -> str:
    """Download adjacency.npz from S3 if it is not already local."""
    path = os.path.join(artifacts_dir, 'adjacency.npz')
    if os.path.exists(path):
        return path

    import boto3
    from boto3.s3.transfer import TransferConfig

    log.info('adjacency.npz not found locally. Downloading from S3 ...')
    os.makedirs(artifacts_dir, exist_ok=True)
    s3 = boto3.client('s3', region_name=AWS_REGION)
    key = 'graph/adjacency.npz'
    head = s3.head_object(Bucket=S3_BUCKET, Key=key)
    total = head['ContentLength']
    log.info('Size: %s', _fmt_bytes(total))
    cfg = TransferConfig(
        multipart_threshold=100 * 1024 * 1024,
        multipart_chunksize=100 * 1024 * 1024,
        max_concurrency=8,
        use_threads=True,
    )
    done = {'n': 0}

    def cb(amount):
        done['n'] += amount
        pct = 100 * done['n'] / total if total else 0
        sys.stdout.write(
            f"\r  adjacency.npz: {_fmt_bytes(done['n'])} / "
            f'{_fmt_bytes(total)} ({pct:.1f}%)'
        )
        sys.stdout.flush()

    s3.download_file(
        Bucket=S3_BUCKET, Key=key, Filename=path, Config=cfg, Callback=cb,
    )
    print()
    log.info('Downloaded: %s', path)
    return path


# Ground truth
def citation_neighbours(adj_csr, node_idx: int) -> set[int]:
    """1-hop citation neighbours (both directions)."""
    out_refs = adj_csr.getrow(node_idx).indices
    in_refs  = adj_csr.getcol(node_idx).indices
    neigh    = set(out_refs.tolist()) | set(in_refs.tolist())
    neigh.discard(node_idx)
    return neigh


def sample_queries(
    rec: Recommender,
    adj_csr,
    n_queries: int,
    min_neigh: int = 20,
    max_neigh: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample query papers with enough citation signal for meaningful metrics."""
    rng = random.Random(seed)
    all_nodes = list(rec.idx_to_id.keys())
    rng.shuffle(all_nodes)

    queries: list[dict[str, Any]] = []
    scanned = 0
    for node_idx in all_nodes:
        if len(queries) >= n_queries:
            break
        scanned += 1
        if scanned > 100_000:
            log.warning('Scanned 100k nodes and only found %d queries.',
                        len(queries))
            break

        neigh = citation_neighbours(adj_csr, int(node_idx))
        if not (min_neigh <= len(neigh) <= max_neigh):
            continue

        paper_id = rec.idx_to_id[int(node_idx)]
        row = rec.db.execute(
            'SELECT paper_id, title, abstract FROM papers WHERE paper_id = ?',
            (paper_id,),
        ).fetchone()
        if not row or not row['title']:
            continue

        queries.append({
            'node_idx':  int(node_idx),
            'paper_id':  paper_id,
            'title':     row['title'],
            'abstract':  row['abstract'] or '',
            'gt':        neigh,
        })

    log.info('Sampled %d query papers (scanned %d nodes).', len(queries), scanned)
    return queries


# Shared candidate pool per query 
def build_query_signals(
    rec: Recommender,
    query_text: str,
    seed_node_idx: int,
    k: int,
    fair: bool,
) -> dict[str, Any]:
    """Run BERT retrieval once and compute BERT / Graph / BM25 scores for the pool.

    Returns a dict with node_ids (candidate list) and three length-P score arrays already min-max normalised to [0, 1]. Callers just blend them with their chosen weights.
    """
    # 1. BERT retrieval — build the candidate pool of size k.
    q_bert = rec.bert.encode(
        [query_text], normalize_embeddings=True, show_progress_bar=False,
    ).astype('float32')
    scores, positions = rec.faiss_index.search(q_bert, k)
    positions = positions[0]
    bert_raw  = scores[0]

    mask      = positions >= 0
    positions = positions[mask]
    bert_raw  = bert_raw[mask]
    if positions.size == 0:
        return {'node_ids': np.array([], dtype=np.int64)}

    node_ids = rec.indices[positions].astype(np.int64)

    # Never recommend the query paper itself.
    keep = node_ids != seed_node_idx
    node_ids = node_ids[keep]
    bert_raw = bert_raw[keep]
    if node_ids.size == 0:
        return {'node_ids': node_ids}

    # 2. Graph query vector.
    if fair:
        anchor_n = min(DEFAULT_ANCHORS, len(node_ids))
        q_graph = np.asarray(
            rec.n2v[node_ids[:anchor_n]], dtype=np.float32
        ).mean(axis=0)
    else:
        q_graph = np.asarray(rec.n2v[seed_node_idx], dtype=np.float32)

    norm = float(np.linalg.norm(q_graph))
    if norm > 1e-9:
        q_graph = q_graph / norm
    pool_vecs = np.asarray(rec.n2v[node_ids], dtype=np.float32)
    graph_raw = pool_vecs @ q_graph

    # 3. BM25 over titles + abstracts of the pool.
    metadata = rec._fetch_metadata(node_ids)
    docs = [
        _tokenize((m.get('title') or '') + ' ' + (m.get('abstract') or ''))
        for m in metadata
    ]
    q_tokens = _tokenize(query_text)
    if any(docs) and q_tokens:
        bm25 = BM25Okapi(docs)
        kw_raw = bm25.get_scores(q_tokens)
    else:
        kw_raw = np.zeros(len(metadata), dtype=np.float32)

    return {
        'node_ids':  node_ids,
        'bert_n':    _minmax(bert_raw),
        'graph_n':   _minmax(graph_raw),
        'kw_n':      _minmax(kw_raw),
    }


def rank_with_weights(
    signals: dict[str, Any],
    weights: tuple[float, float, float],
    top_n: int,
) -> list[int]:
    """Cheap reranking from pre-computed signals with arbitrary weights."""
    node_ids = signals.get('node_ids')
    if node_ids is None or node_ids.size == 0:
        return []
    w_bert, w_graph, w_kw = weights
    final = (
        w_bert  * signals['bert_n']
        + w_graph * signals['graph_n']
        + w_kw    * signals['kw_n']
    )
    order = np.argsort(-final)[:top_n]
    return node_ids[order].tolist()


# Metrics
def precision_at_k(pred: list[int], rel: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for p in pred[:k] if p in rel)
    return hits / k


def recall_at_k(pred: list[int], rel: set[int], k: int) -> float:
    if not rel:
        return 0.0
    hits = sum(1 for p in pred[:k] if p in rel)
    return hits / len(rel)


def ndcg_at_k(pred: list[int], rel: set[int], k: int) -> float:
    """Binary-relevance NDCG@k."""
    dcg = 0.0
    for i, p in enumerate(pred[:k], start=1):
        if p in rel:
            dcg += 1.0 / np.log2(i + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--queries', type=int, default=100,
                        help='Number of query papers to evaluate on.')
    parser.add_argument('--k', type=int, default=10,
                        help='Cutoff for Precision@k / Recall@k / NDCG@k.')
    parser.add_argument('--pool', type=int, default=DEFAULT_K,
                        help='FAISS retrieval pool size (candidate pool).')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-neigh', type=int, default=20,
                        help='Minimum citation neighbours to qualify as a query.')
    parser.add_argument('--max-neigh', type=int, default=500,
                        help='Maximum citation neighbours (guards against hubs).')
    parser.add_argument('--seeded', action='store_true',
                        help='Use the query paper\'s own Node2Vec vector as the '
                             'graph query (biased: inflates graph-heavy systems). '
                             'Default is fair mode matching the live app.')
    parser.add_argument('--query-mode', choices=('title', 'full'), default='title',
                        help='"title" uses just the paper title (~5-10 words, '
                             'matches real user queries). "full" uses title + '
                             'abstract (biased toward BM25). Default: title.')
    parser.add_argument('--output', type=str,
                        default='results/baseline_comparison.json')
    args = parser.parse_args()

    fair = not args.seeded
    protocol = 'fair (live-app pseudo-relevance feedback)' if fair else \
               'seeded (query paper\'s own Node2Vec vector)'
    query_mode = args.query_mode

    t0 = time.time()

    rec = Recommender(ARTIFACTS_DIR)

    adj_path = ensure_adjacency(ARTIFACTS_DIR)
    log.info('Loading adjacency.npz ...')
    adj = load_npz(adj_path).tocsr()
    log.info('Adjacency shape=%s  nnz=%s', adj.shape, f'{adj.nnz:,}')

    queries = sample_queries(
        rec, adj,
        n_queries=args.queries,
        min_neigh=args.min_neigh,
        max_neigh=args.max_neigh,
        seed=args.seed,
    )
    if not queries:
        raise SystemExit('No valid query papers found. Try --min-neigh lower.')

    scores: dict[str, dict[str, list[float]]] = {
        name: {'P': [], 'R': [], 'NDCG': []} for name in SYSTEMS
    }

    log.info('Protocol: %s', protocol)
    log.info('Query mode: %s', query_mode)
    log.info('Running %d queries × %d systems ...', len(queries), len(SYSTEMS))
    t_search = time.time()

    for i, q in enumerate(queries, 1):
        if query_mode == 'title':
            q_text = q['title']
        else:
            q_text = (q['title'] + ' ' + q['abstract'])[:1000]
        gt = q['gt']

        signals = build_query_signals(
            rec,
            query_text=q_text,
            seed_node_idx=q['node_idx'],
            k=args.pool,
            fair=fair,
        )
        if signals['node_ids'].size == 0:
            continue

        for name, weights in SYSTEMS.items():
            preds = rank_with_weights(signals, weights, args.k)
            scores[name]['P'].append(precision_at_k(preds, gt, args.k))
            scores[name]['R'].append(recall_at_k(preds, gt, args.k))
            scores[name]['NDCG'].append(ndcg_at_k(preds, gt, args.k))

        if i % 10 == 0 or i == len(queries):
            elapsed = time.time() - t_search
            per_q = elapsed / i
            eta = per_q * (len(queries) - i)
            log.info('Progress: %d / %d queries  (%.1fs/q, ETA %.0fs)',
                     i, len(queries), per_q, eta)

    # Average across queries.
    summary: dict[str, dict[str, float]] = {}
    for name in SYSTEMS:
        summary[name] = {
            f'Precision@{args.k}': round(float(np.mean(scores[name]['P'])), 4),
            f'Recall@{args.k}':    round(float(np.mean(scores[name]['R'])), 4),
            f'NDCG@{args.k}':      round(float(np.mean(scores[name]['NDCG'])), 4),
        }

    # Sort systems by NDCG descending — the winner sits at the top.
    ranked = sorted(
        summary.items(),
        key=lambda kv: kv[1][f'NDCG@{args.k}'],
        reverse=True,
    )
    best_name = ranked[0][0]

    # Pretty-print results table
    k = args.k
    print()
    print('=' * 78)
    print(f'  Baseline + Weight-Sweep Comparison  (n={len(queries)} queries, k={k})')
    print(f'  Protocol:    {protocol}')
    print(f'  Query mode:  {query_mode} '
          f'({"title only" if query_mode == "title" else "title + abstract up to 1000 chars"})')
    print(f'  Ground truth: 1-hop citation neighbourhood from adjacency.npz')
    print('=' * 78)
    header = (
        f'  {"System":<22}  {"Precision@"+str(k):>14}  '
        f'{"Recall@"+str(k):>12}  {"NDCG@"+str(k):>10}'
    )
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for name, row in ranked:
        marker = ' ←'  if name == best_name else ''
        print(
            f'  {name:<22}  '
            f'{row[f"Precision@{k}"]:>14.4f}  '
            f'{row[f"Recall@{k}"]:>12.4f}  '
            f'{row[f"NDCG@{k}"]:>10.4f}{marker}'
        )
    print('=' * 78)
    print(f'  Best NDCG@{k}: {best_name}')
    print(f'  Total time: {time.time() - t0:.1f}s')
    print()

    # Persist
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump({
            'queries':    len(queries),
            'k':          k,
            'pool':       args.pool,
            'seed':       args.seed,
            'protocol':   'fair' if fair else 'seeded',
            'query_mode': query_mode,
            'weights':    SYSTEMS,
            'ground_truth': '1-hop citation neighbourhood (in + out edges)',
            'results':    summary,
            'best':       best_name,
        }, f, indent=2)
    log.info('Results saved to %s', args.output)


if __name__ == '__main__':
    main()
