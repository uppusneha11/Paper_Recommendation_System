"""
recommender.py
--------------
Hybrid paper recommender combining three signals:

    final_score = 0.2 * BERT similarity + 0.3 * Node2Vec graph similarity + 0.5 * BM25 keyword similarity

These weights were chosen empirically from an 8-configuration weight sweep on 100 held-out query papers. See evaluate.py and results/baseline_comparison.json.

"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

BERT_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
BERT_DIMS       = 384
N2V_DIMS        = 128

DEFAULT_K         = 1000  
DEFAULT_ANCHORS   = 20 
DEFAULT_NPROBE    = 64

WEIGHT_BERT       = 0.2
WEIGHT_GRAPH      = 0.3
WEIGHT_KEYWORD    = 0.5

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Simple lowercase word tokeniser used for BM25."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _minmax(arr: np.ndarray) -> np.ndarray:
    """Scale an array to [0, 1]. Returns zeros if the range is degenerate."""
    arr = np.asarray(arr, dtype=np.float32)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class Recommender:
    """Loads all artifacts once and exposes a `.search(topic, n)` method."""

    def __init__(self, artifacts_dir: str):
        self.artifacts_dir = artifacts_dir
        self._db_lock = threading.Lock()

        self._load_bert()
        self._load_faiss()
        self._load_indices()
        self._load_id_maps()
        self._load_node2vec()
        self._open_sqlite()

        log.info('Recommender ready.')

    # Artifact loading
    def _load_bert(self) -> None:
        log.info('Loading BERT model %s ...', BERT_MODEL_NAME)
        self.bert = SentenceTransformer(BERT_MODEL_NAME)

    def _load_faiss(self) -> None:
        path = os.path.join(self.artifacts_dir, 'bert_faiss.index')
        log.info('Loading FAISS index from %s', path)
        self.faiss_index = faiss.read_index(path)
        try:
            self.faiss_index.nprobe = DEFAULT_NPROBE
        except AttributeError:
            pass
        log.info('FAISS index has %s vectors.', f'{self.faiss_index.ntotal:,}')

    def _load_indices(self) -> None:
        path = os.path.join(self.artifacts_dir, 'indices.npy')
        log.info('Loading indices.npy (FAISS row -> node_idx)')
        self.indices = np.load(path)
        log.info('indices.npy shape=%s dtype=%s', self.indices.shape, self.indices.dtype)

    def _load_id_maps(self) -> None:
        path = os.path.join(self.artifacts_dir, 'id_to_index.json')
        log.info('Loading id_to_index.json (paper_id -> node_idx)')
        with open(path, 'r') as f:
            self.id_to_index: dict[str, int] = json.load(f)
        log.info('id_to_index has %s entries.', f'{len(self.id_to_index):,}')

        log.info('Building reverse map (node_idx -> paper_id) ...')
        self.idx_to_id: dict[int, str] = {
            int(v): k for k, v in self.id_to_index.items()
        }

    def _load_node2vec(self) -> None:
        path = os.path.join(self.artifacts_dir, 'node2vec_vectors.npy')
        log.info('Memory-mapping node2vec_vectors.npy')
        self.n2v = np.load(path, mmap_mode='r')
        log.info('node2vec shape=%s dtype=%s', self.n2v.shape, self.n2v.dtype)

    def _open_sqlite(self) -> None:
        path = os.path.join(self.artifacts_dir, 'papers.db')
        log.info('Opening SQLite at %s', path)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row

    # Core search
    def search(
        self,
        topic: str,
        n: int = 10,
        k: int = DEFAULT_K,
        n_anchors: int = DEFAULT_ANCHORS,
    ) -> list[dict[str, Any]]:
        """Return the top `n` papers for `topic`, ranked by the hybrid score."""
        topic = (topic or '').strip()
        if not topic:
            return []

        # 1. BERT encode + FAISS search
        q_bert = self.bert.encode(
            [topic], normalize_embeddings=True, show_progress_bar=False
        ).astype('float32')
        scores, positions = self.faiss_index.search(q_bert, k)
        positions = positions[0]
        bert_raw = scores[0]

        mask = positions >= 0
        positions = positions[mask]
        bert_raw = bert_raw[mask]
        if positions.size == 0:
            return []

        node_ids = self.indices[positions].astype(np.int64)

        # 2. Node2Vec pseudo-query from the most confident BERT anchors.
        anchor_n = min(n_anchors, len(node_ids))
        anchor_vecs = np.asarray(self.n2v[node_ids[:anchor_n]], dtype=np.float32)
        q_graph = anchor_vecs.mean(axis=0)
        norm = float(np.linalg.norm(q_graph))
        if norm > 1e-9:
            q_graph = q_graph / norm

        pool_vecs = np.asarray(self.n2v[node_ids], dtype=np.float32)
        graph_raw = pool_vecs @ q_graph  

        # 3. Metadata + BM25 keyword score.
        metadata = self._fetch_metadata(node_ids)
        docs = [
            _tokenize((m.get('title') or '') + ' ' + (m.get('abstract') or ''))
            for m in metadata
        ]
        query_tokens = _tokenize(topic)
        if any(docs) and query_tokens:
            bm25 = BM25Okapi(docs)
            keyword_raw = bm25.get_scores(query_tokens)
        else:
            keyword_raw = np.zeros(len(metadata), dtype=np.float32)

        # 4. Normalise each signal independently, then weighted sum.
        bert_n    = _minmax(bert_raw)
        graph_n   = _minmax(graph_raw)
        keyword_n = _minmax(keyword_raw)

        final = (
            WEIGHT_BERT    * bert_n
            + WEIGHT_GRAPH   * graph_n
            + WEIGHT_KEYWORD * keyword_n
        )

        # 5. Take the top N
        top_idx = np.argsort(-final)[:n]

        results: list[dict[str, Any]] = []
        for rank, i in enumerate(top_idx, start=1):
            m = metadata[int(i)]
            m['rank']           = rank
            m['final_score']    = float(final[i])
            m['bert_score']     = float(bert_n[i])
            m['graph_score']    = float(graph_n[i])
            m['keyword_score']  = float(keyword_n[i])
            results.append(m)
        return results

    # SQLite metadata 

    def _fetch_metadata(self, node_ids: np.ndarray) -> list[dict[str, Any]]:
        """Return metadata dicts in the same order as `node_ids` (missing => empty)."""
        paper_ids: list[str] = []
        order_by_pid: dict[str, int] = {}
        for order, node_idx in enumerate(node_ids.tolist()):
            pid = self.idx_to_id.get(int(node_idx))
            if pid is None:
                continue
            paper_ids.append(pid)
            order_by_pid[pid] = order

        rows_by_pid: dict[str, dict[str, Any]] = {}
        if paper_ids:
            placeholders = ','.join('?' * len(paper_ids))
            query = (
                'SELECT paper_id, title, abstract, year, citations, '
                'authors, venue, doi FROM papers '
                f'WHERE paper_id IN ({placeholders})'
            )
            with self._db_lock:
                cursor = self.db.execute(query, paper_ids)
                for row in cursor.fetchall():
                    rows_by_pid[row['paper_id']] = {
                        'paper_id': row['paper_id'],
                        'title':    row['title']    or '',
                        'abstract': row['abstract'] or '',
                        'year':     row['year'],
                        'citations': row['citations'] or 0,
                        'authors':  row['authors']  or '',
                        'venue':    row['venue']    or '',
                        'doi':      row['doi']      or '',
                    }

        # Build the result list aligned with node_ids order.
        empty_template = {
            'paper_id': '', 'title': '', 'abstract': '', 'year': None,
            'citations': 0, 'authors': '', 'venue': '', 'doi': '',
        }
        metadata: list[dict[str, Any]] = [dict(empty_template) for _ in node_ids]
        for pid, row in rows_by_pid.items():
            metadata[order_by_pid[pid]] = row
        return metadata
