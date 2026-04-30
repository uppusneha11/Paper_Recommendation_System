"""
pecanpy_only.py
---------------
Runs ON EC2. Downloads adjacency.npz from S3, runs Node2Vec using PeCanPy, uploads node2vec_vectors.npy.

Instance: r5.2xlarge (8 vCPUs, 64GB RAM). Estimated time: ~45 min total.
Fallback: If PeCanPy fails, uses NetworkX with 15% edge sampling (~5-6 hrs).
Uploads: node2vec_vectors.npy to s3://academic-paper-recommendation-system/embeddings/
"""

import boto3
import json
import os
import time
import logging
import tempfile
import numpy as np
from scipy import sparse
from pecanpy import pecanpy as pcp
import networkx as nx
from node2vec import Node2Vec

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger()

BUCKET        = 'academic-paper-recommendation-system'
GRAPH_PREFIX  = 'graph/'
OUTPUT_PREFIX = 'embeddings/'
WORK_DIR      = '/home/ec2-user/pecanpy_work'

N2V_DIMS        = 128
N2V_WALK_LEN    = 20
N2V_NUM_WALKS   = 5
N2V_WINDOW      = 5
N2V_P           = 1.0
N2V_Q           = 1.0
N2V_WORKERS     = 8


def multipart_upload(s3, local_path, bucket, key):
    file_size = os.path.getsize(local_path)
    log.info(f'Uploading {key} ({file_size / 1e9:.3f} GB) ...')
    config = boto3.s3.transfer.TransferConfig(
        multipart_threshold=100 * 1024 * 1024,
        multipart_chunksize=100 * 1024 * 1024,
        max_concurrency=4
    )
    s3.upload_file(local_path, bucket, key, Config=config)
    log.info(f'Upload complete: s3://{bucket}/{key}')


def download_s3_file(s3, key, local_path):
    log.info(f'Downloading s3://{BUCKET}/{key} ...')
    s3.download_file(BUCKET, key, local_path)
    size_mb = os.path.getsize(local_path) / 1e6
    log.info(f'  Saved to {local_path} ({size_mb:.1f} MB)')


def run_pecanpy(npz_path, n_nodes):
    """Run Node2Vec using PeCanPy with correct read_npz initialization."""

    log.info('PeCanPy: initializing SparseOTF ...')
    g = pcp.SparseOTF(
        p=N2V_P,
        q=N2V_Q,
        workers=N2V_WORKERS,
        verbose=True,
        random_state=42
    )

    log.info('PeCanPy: calling read_npz ...')
    g.read_npz(npz_path, weighted=False, implicit_ids=True)
    log.info(f'PeCanPy: graph loaded. Nodes: {n_nodes:,}')

    log.info('PeCanPy: simulating random walks ...')
    t_walks = time.time()
    walks = g.simulate_walks(
        num_walks=N2V_NUM_WALKS,
        walk_length=N2V_WALK_LEN
    )
    log.info(f'PeCanPy: walks done in {(time.time() - t_walks) / 60:.1f} min')

    log.info('PeCanPy: training Word2Vec ...')
    import gc
    from gensim.models import Word2Vec
    t_w2v = time.time()
    model = Word2Vec(
        sentences=walks,
        vector_size=N2V_DIMS,
        window=N2V_WINDOW,
        min_count=0,
        sg=1,
        workers=N2V_WORKERS,
        epochs=1
    )
    log.info(f'PeCanPy: Word2Vec done in {(time.time() - t_w2v) / 60:.1f} min')

    log.info('Freeing walks (~20GB) ...')
    del walks
    gc.collect()

    log.info('Building node2vec_vectors array ...')
    vectors = np.zeros((n_nodes, N2V_DIMS), dtype=np.float32)
    found = 0
    wv = model.wv
    for i in range(n_nodes):
        key = str(i)
        if key in wv:
            vectors[i] = wv[key]
            found += 1
    log.info(f'Mapped {found:,} / {n_nodes:,} nodes to vectors.')

    log.info('Freeing Word2Vec model (~24GB) ...')
    del wv, model
    gc.collect()

    log.info(f'Normalizing {n_nodes:,} vectors in batches of 500,000 ...')
    BATCH = 500_000
    for start in range(0, n_nodes, BATCH):
        end = min(start + BATCH, n_nodes)
        chunk_norms = np.linalg.norm(vectors[start:end], axis=1, keepdims=True)
        chunk_norms[chunk_norms == 0] = 1
        vectors[start:end] = vectors[start:end] / chunk_norms
    log.info('Normalization complete.')

    return vectors


def run_networkx_fallback(adj_csr, n_nodes, sample_frac=0.15):
    """
    NetworkX fallback with edge sampling if PeCanPy fails.
    """

    log.info(f'NetworkX fallback: sampling {sample_frac*100:.0f}% of edges ...')
    adj_coo = adj_csr.tocoo()
    total_edges = len(adj_coo.row)
    n_sample = int(total_edges * sample_frac)

    idx = np.random.choice(total_edges, n_sample, replace=False)
    idx.sort() 
    rows_s = adj_coo.row[idx].copy()
    cols_s = adj_coo.col[idx].copy()
    del adj_coo, idx

    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(
        (int(rows_s[i]), int(cols_s[i]))
        for i in range(len(rows_s))
    )
    del rows_s, cols_s
    log.info(f'NetworkX graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges')

    n2v = Node2Vec(
        G, dimensions=N2V_DIMS, walk_length=N2V_WALK_LEN,
        num_walks=N2V_NUM_WALKS, workers=N2V_WORKERS, p=N2V_P, q=N2V_Q
    )
    model = n2v.fit(window=N2V_WINDOW, min_count=0, batch_words=4)

    vectors = np.zeros((n_nodes, N2V_DIMS), dtype=np.float32)
    found = 0
    for i in range(n_nodes):
        key = str(i)
        if key in model.wv:
            vectors[i] = model.wv[key]
            found += 1
    log.info(f'NetworkX: mapped {found:,} / {n_nodes:,} nodes.')

    del model
    import gc
    gc.collect()

    log.info(f'Normalizing {n_nodes:,} vectors in batches of 500,000 ...')
    BATCH = 500_000
    for start in range(0, n_nodes, BATCH):
        end = min(start + BATCH, n_nodes)
        chunk_norms = np.linalg.norm(vectors[start:end], axis=1, keepdims=True)
        chunk_norms[chunk_norms == 0] = 1
        vectors[start:end] = vectors[start:end] / chunk_norms
    return vectors


def main():
    t0 = time.time()
    os.makedirs(WORK_DIR, exist_ok=True)

    s3 = boto3.client('s3', region_name='us-east-1')

    log.info('=' * 60)
    log.info('Node2Vec Phase (PeCanPy) — standalone script')
    log.info('=' * 60)

    npz_path = os.path.join(WORK_DIR, 'adjacency.npz')
    download_s3_file(s3, f'{GRAPH_PREFIX}adjacency.npz', npz_path)

    log.info('Loading adjacency matrix to get node count ...')
    adj = sparse.load_npz(npz_path)
    n_nodes = adj.shape[0]
    log.info(f'Graph: {n_nodes:,} nodes')

    log.info('Checking id_to_index.json matches graph ...')
    resp = s3.get_object(Bucket=BUCKET, Key=f'{OUTPUT_PREFIX}id_to_index.json')
    id_to_index = json.loads(resp['Body'].read().decode('utf-8'))
    log.info(f'id_to_index has {len(id_to_index):,} entries')
    if len(id_to_index) != n_nodes:
        log.warning(f'id_to_index size ({len(id_to_index):,}) != n_nodes ({n_nodes:,})')
    del id_to_index
    import gc
    gc.collect()

    vectors = None
    method_used = 'none'

    # Attempt 1: PeCanPy
    try:
        log.info('\n--- Attempting PeCanPy (primary) ---')
        from pecanpy import pecanpy as pcp 
        log.info('PeCanPy import OK')
        del adj
        vectors = run_pecanpy(npz_path, n_nodes)
        method_used = 'pecanpy'
        log.info('PeCanPy SUCCESS')
    except Exception as e:
        log.warning(f'PeCanPy failed: {e}')
        log.info('Reloading adjacency.npz for fallback ...')
        adj = sparse.load_npz(npz_path)

        # Attempt 2: NetworkX 15% sample
        try:
            log.info('\n--- Attempting NetworkX fallback (15% edges) ---')
            vectors = run_networkx_fallback(adj, n_nodes, sample_frac=0.15)
            method_used = 'networkx_15pct'
            log.info('NetworkX fallback SUCCESS')
        except MemoryError:
            log.warning('NetworkX 15% OOM. Trying 10% ...')
            try:
                vectors = run_networkx_fallback(adj, n_nodes, sample_frac=0.10)
                method_used = 'networkx_10pct'
            except Exception as e2:
                log.error(f'All Node2Vec methods failed: {e2}')
                log.warning('Using zero vectors as last resort.')
                vectors = np.zeros((n_nodes, N2V_DIMS), dtype=np.float32)
                method_used = 'zeros'

    log.info(f'\nMethod used: {method_used}')
    log.info(f'Vectors shape: {vectors.shape}')

    # Save and upload
    out_path = os.path.join(WORK_DIR, 'node2vec_vectors.npy')
    np.save(out_path, vectors)
    log.info(f'Saved locally: {out_path}')

    multipart_upload(s3, out_path, BUCKET, f'{OUTPUT_PREFIX}node2vec_vectors.npy')

    # Update embed_stats.json with node2vec info
    try:
        resp = s3.get_object(Bucket=BUCKET, Key=f'{OUTPUT_PREFIX}embed_stats.json')
        stats = json.loads(resp['Body'].read().decode('utf-8'))
    except Exception:
        stats = {}

    stats['node2vec_used']   = method_used not in ('zeros', 'none')
    stats['node2vec_method'] = method_used
    stats['node2vec_done']   = True

    s3.put_object(
        Bucket=BUCKET,
        Key=f'{OUTPUT_PREFIX}embed_stats.json',
        Body=json.dumps(stats, indent=2).encode('utf-8')
    )
    log.info('Updated embed_stats.json')

    elapsed = (time.time() - t0) / 60
    log.info('=' * 60)
    log.info(f'DONE. Method: {method_used} | Time: {elapsed:.1f} min')
    log.info(f's3://{BUCKET}/{OUTPUT_PREFIX}node2vec_vectors.npy')
    log.info('=' * 60)


if __name__ == '__main__':
    main()
