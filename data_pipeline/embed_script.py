"""
embed_script.py
---------------
Phase 3: Generate BERT (sentence-transformers) embeddings of every paper and build a FAISS index for semantic similarity search.
Runs ON EC2 (g4dn.2xlarge GPU instance, Deep Learning AMI). 

Inputs (read from s3://<BUCKET>/):
  - filtered-papers/batch_*.jsonl.gz   (from Phase 1)
  - graph/nodes.csv                    (from Phase 2)

Outputs (uploaded to s3://<BUCKET>/embeddings/):
  - bert_faiss.index   FAISS IVFPQ index of BERT vectors (~1.1 GB)
  - indices.npy        maps FAISS row -> graph node index
  - id_to_index.json   maps paper_id  -> graph node index
  - embed_stats.json   metadata about the run (done signal)

"""

import boto3
import gzip
import json
import io
import os
import time
import logging
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger()

# Configuration
BUCKET          = 'academic-paper-recommendation-system'
FILTERED_PREFIX = 'filtered-papers/'
GRAPH_PREFIX    = 'graph/'
OUTPUT_PREFIX   = 'embeddings/'

BERT_MODEL      = 'sentence-transformers/all-MiniLM-L6-v2'
BERT_BATCH_SIZE = 512
BERT_DIMS       = 384

FAISS_NLIST     = 4096
FAISS_M         = 48
FAISS_NBITS     = 8

WORK_DIR        = '/home/ec2-user/embeddings_work'
EMBEDDINGS_FILE = os.path.join(WORK_DIR, 'embeddings.dat')
INDICES_FILE    = os.path.join(WORK_DIR, 'indices.npy')


def list_batch_files(s3_client):
    paginator = s3_client.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=BUCKET, Prefix=FILTERED_PREFIX)
    keys = []
    for page in pages:
        for obj in page.get('Contents', []):
            key = obj['Key']
            if key.endswith('.jsonl.gz') and 'batch_' in key:
                keys.append(key)
    return sorted(keys)


def stream_batch_file(s3_client, key):
    response = s3_client.get_object(Bucket=BUCKET, Key=key)
    compressed = response['Body'].read()
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as gz:
        for raw_line in gz:
            line = raw_line.decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def multipart_upload_file(s3_client, local_path, bucket, key):
    """Upload file to S3. Uses multipart for files larger than 50 MB."""
    PART_SIZE = 50 * 1024 * 1024
    file_size = os.path.getsize(local_path)
    log.info(f'  Uploading {os.path.basename(local_path)} '
             f'({file_size/1e6:.0f} MB) -> s3://{bucket}/{key}')
    if file_size <= PART_SIZE:
        with open(local_path, 'rb') as f:
            s3_client.put_object(Bucket=bucket, Key=key, Body=f.read())
        return
    mpu = s3_client.create_multipart_upload(Bucket=bucket, Key=key)
    upload_id = mpu['UploadId']
    parts = []
    try:
        with open(local_path, 'rb') as f:
            part_num = 1
            while True:
                chunk = f.read(PART_SIZE)
                if not chunk:
                    break
                resp = s3_client.upload_part(
                    Bucket=bucket, Key=key,
                    PartNumber=part_num, UploadId=upload_id, Body=chunk
                )
                parts.append({'PartNumber': part_num, 'ETag': resp['ETag']})
                log.info(f'    Part {part_num} ({len(chunk)/1e6:.0f} MB)')
                part_num += 1
        s3_client.complete_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id,
            MultipartUpload={'Parts': parts}
        )
    except Exception as e:
        s3_client.abort_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id
        )
        raise e


# BERT Phase
def bert_phase(s3_client, batch_keys, node_to_idx, model):
    """
    Stream one batch file at a time, encode with BERT, append vectors to
    a disk file. Embeddings never accumulate in RAM.
    """
    log.info('BERT: streaming batch files, writing embeddings to disk...')
    all_indices = []
    emb_tmp = EMBEDDINGS_FILE + '.tmp'
    start = time.time()
    n_encoded = 0

    with open(emb_tmp, 'wb') as f:
        for i, key in enumerate(batch_keys):
            b_idx, b_texts = [], []
            for paper in stream_batch_file(s3_client, key):
                pid = paper.get('id', '').strip()
                if pid not in node_to_idx:
                    continue
                text = paper.get('text_for_embedding', paper.get('title', ''))
                if not text:
                    continue
                b_idx.append(node_to_idx[pid])
                b_texts.append(text)

            if not b_texts:
                continue

            emb = model.encode(
                b_texts,
                batch_size=BERT_BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            ).astype(np.float32)

            f.write(emb.tobytes())
            all_indices.extend(b_idx)
            n_encoded += len(b_idx)
            del emb, b_texts, b_idx

            if (i + 1) % 50 == 0:
                elapsed = (time.time() - start) / 60
                rate = n_encoded / max(elapsed * 60, 1)
                remaining = (len(batch_keys) - i - 1) * (elapsed / (i + 1))
                log.info(f'  [{i+1}/{len(batch_keys)}] {n_encoded:,} papers '
                         f'| {elapsed:.1f} min | ~{remaining:.1f} min left '
                         f'| {rate:.0f} p/s')

    bert_time = (time.time() - start) / 60
    os.rename(emb_tmp, EMBEDDINGS_FILE)
    log.info(f'BERT done: {n_encoded:,} papers in {bert_time:.1f} min')
    log.info(f'Embeddings on disk: {os.path.getsize(EMBEDDINGS_FILE)/1e9:.1f} GB')

    all_indices_np = np.array(all_indices, dtype=np.int64)
    np.save(INDICES_FILE, all_indices_np)
    return all_indices_np, n_encoded, bert_time


# FAISS Phase
def faiss_phase(n_encoded):
    """
    Build IndexIVFPQ from the on-disk embeddings memmap in 500k chunks.
    """
    CHUNK = 500_000
    log.info(f'FAISS: IndexIVFPQ nlist={FAISS_NLIST} m={FAISS_M} '
             f'nbits={FAISS_NBITS}')
    log.info(f'  Index RAM: ~{n_encoded * FAISS_M * FAISS_NBITS // 8 / 1e6:.0f} MB')

    quantizer = faiss.IndexFlatIP(BERT_DIMS)
    index = faiss.IndexIVFPQ(
        quantizer, BERT_DIMS, FAISS_NLIST, FAISS_M, FAISS_NBITS
    )

    mmap = np.memmap(
        EMBEDDINGS_FILE, dtype=np.float32,
        mode='r', shape=(n_encoded, BERT_DIMS)
    )

    n_train = min(CHUNK, n_encoded)
    t_idx = np.random.choice(n_encoded, n_train, replace=False)
    t_vecs = np.array(mmap[t_idx])
    log.info(f'  Training on {n_train:,} vectors...')
    index.train(t_vecs)
    del t_vecs, t_idx
    log.info('  Training done')

    for start in range(0, n_encoded, CHUNK):
        end = min(start + CHUNK, n_encoded)
        chunk = np.array(mmap[start:end])
        index.add(chunk)
        del chunk
        log.info(f'  Added {end:,}/{n_encoded:,}')

    del mmap
    index.nprobe = 64
    log.info(f'  FAISS done: {index.ntotal:,} vectors')
    return index


# Main 
def main():
    log.info('=' * 60)
    log.info('PHASE 3a — BERT + FAISS')
    log.info(f'FAISS: IndexIVFPQ m={FAISS_M} (~1.1 GB)')
    log.info('=' * 60)

    s3 = boto3.client('s3', region_name='us-east-1')
    os.makedirs(WORK_DIR, exist_ok=True)
    total_start = time.time()

    log.info('Downloading nodes.csv...')
    nodes_path = os.path.join(WORK_DIR, 'nodes.csv')
    s3.download_file(BUCKET, f'{GRAPH_PREFIX}nodes.csv', nodes_path)

    log.info('Loading node index...')
    node_to_idx = {}
    idx_to_node = {}
    with open(nodes_path, 'r') as f:
        next(f)
        for line in f:
            parts = line.strip().split(',')
            if len(parts) == 2:
                pid, idx = parts[0].strip(), int(parts[1].strip())
                node_to_idx[pid] = idx
                idx_to_node[idx] = pid
    total_nodes = len(node_to_idx)
    log.info(f'Node index: {total_nodes:,} nodes')

    batch_keys = list_batch_files(s3)
    log.info(f'Found {len(batch_keys)} batch files')

    log.info('')
    log.info('PART 1: BERT Embeddings')
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log.info(f'Device: {device}')
    if device == 'cuda':
        log.info(f'GPU: {torch.cuda.get_device_name(0)}')

    model = SentenceTransformer(BERT_MODEL, device=device)
    all_indices_np, n_encoded, bert_time = bert_phase(
        s3, batch_keys, node_to_idx, model
    )
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()
    log.info('BERT model freed from RAM')

    log.info('')
    log.info('PART 2: FAISS Index')
    faiss_index = faiss_phase(n_encoded)
    faiss_total = faiss_index.ntotal

    faiss_path = os.path.join(WORK_DIR, 'bert_faiss.index')
    faiss.write_index(faiss_index, faiss_path)
    del faiss_index
    log.info('FAISS index written to disk')
    multipart_upload_file(
        s3, faiss_path, BUCKET, f'{OUTPUT_PREFIX}bert_faiss.index'
    )

    log.info('Uploading indices.npy...')
    multipart_upload_file(
        s3, INDICES_FILE, BUCKET, f'{OUTPUT_PREFIX}indices.npy'
    )

    log.info('Saving id_to_index.json...')
    id_to_index = {
        idx_to_node[int(i)]: int(i)
        for i in all_indices_np
        if int(i) in idx_to_node
    }
    id_path = os.path.join(WORK_DIR, 'id_to_index.json')
    with open(id_path, 'w') as f:
        json.dump(id_to_index, f)
    multipart_upload_file(
        s3, id_path, BUCKET, f'{OUTPUT_PREFIX}id_to_index.json'
    )

    elapsed = (time.time() - total_start) / 60
    stats = {
        'status': 'COMPLETE',
        'total_papers_embedded': int(n_encoded),
        'bert_model': BERT_MODEL,
        'bert_dimensions': BERT_DIMS,
        'faiss_type': 'IndexIVFPQ',
        'faiss_nlist': FAISS_NLIST,
        'faiss_m': FAISS_M,
        'faiss_nbits': FAISS_NBITS,
        'faiss_vectors': faiss_total,
        'bert_time_minutes': round(bert_time, 1),
        'total_time_minutes': round(elapsed, 1),
        'device_used': device
    }
    s3.put_object(
        Bucket=BUCKET, Key=f'{OUTPUT_PREFIX}embed_stats.json',
        Body=json.dumps(stats, indent=2).encode('utf-8'),
        ContentType='application/json'
    )

    log.info('')
    log.info('=' * 60)
    log.info('PHASE 3a COMPLETE')
    log.info(f'  Papers:      {n_encoded:,}')
    log.info(f'  BERT:        {bert_time:.1f} min')
    log.info(f'  Total:       {elapsed:.1f} min')
    log.info(f'  Done signal: s3://{BUCKET}/{OUTPUT_PREFIX}embed_stats.json')
    log.info('=' * 60)


if __name__ == '__main__':
    main()
