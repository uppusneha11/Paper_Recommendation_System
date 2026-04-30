"""
graph_script.py
---------------------
Runs ON EC2.

What this does:
1. Reads all cleaned batch files from filtered-papers/
2. Skips papers with no abstract (MIN_ABSTRACT = 10 chars)
3. Pass 1 (parallel) — builds node set, stores refs as compact strings
4. Pass 2 — builds edge list by checking refs against node set
5. Saves nodes.csv, edges.csv, adjacency.npz, graph_stats.json to S3
"""

import boto3
import gzip
import json
import io
import time
import logging
import csv
import numpy as np
from scipy import sparse
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger()

BUCKET        = 'academic-paper-recommendation-system'
INPUT_PREFIX  = 'filtered-papers/'
OUTPUT_PREFIX = 'graph/'
MIN_ABSTRACT  = 10
MAX_WORKERS   = 8
PART_SIZE_MIN = 5 * 1024 * 1024
PART_SIZE_NPZ = 50 * 1024 * 1024


def list_batch_files(s3_client):
    paginator = s3_client.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=BUCKET, Prefix=INPUT_PREFIX)
    keys = []
    for page in pages:
        for obj in page.get('Contents', []):
            key = obj['Key']
            if key.endswith('.jsonl.gz') and 'batch_' in key:
                keys.append(key)
    return sorted(keys)


def has_valid_abstract(paper):
    abstract = paper.get('abstract', '')
    return isinstance(abstract, str) and len(abstract.strip()) >= MIN_ABSTRACT


def process_batch_for_nodes(key):
    """
    Each thread creates its own boto3 client (thread-safe).
    Returns: dict {paper_id: 'ref1,ref2,ref3'}, skipped_count
    """
    s3 = boto3.client('s3', region_name='us-east-1')
    result = {}
    skipped = 0
    try:
        response = s3.get_object(Bucket=BUCKET, Key=key)
        compressed = response['Body'].read()
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as gz:
            for raw_line in gz:
                line = raw_line.decode('utf-8', errors='ignore').strip()
                if not line:
                    continue
                try:
                    paper = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not has_valid_abstract(paper):
                    skipped += 1
                    continue
                pid = paper.get('id', '').strip()
                if not pid:
                    continue
                refs = paper.get('referenced_works', [])
                result[pid] = ','.join(refs) if refs else ''
    except Exception as e:
        log.warning(f'  Error reading {key}: {e}')
    return result, skipped


def multipart_upload_text(s3_client, bucket, key, lines_iter):
    """Stream text lines to S3 using multipart upload. """
    mpu = s3_client.create_multipart_upload(Bucket=bucket, Key=key, ContentType='text/csv')
    upload_id = mpu['UploadId']
    parts = []
    part_num = 1
    buf = io.BytesIO()
    try:
        for line in lines_iter:
            buf.write(line.encode('utf-8'))
            if buf.tell() >= PART_SIZE_MIN:
                buf.seek(0)
                resp = s3_client.upload_part(
                    Bucket=bucket, Key=key,
                    PartNumber=part_num, UploadId=upload_id,
                    Body=buf.read()
                )
                parts.append({'PartNumber': part_num, 'ETag': resp['ETag']})
                part_num += 1
                buf = io.BytesIO()
        remaining = buf.getvalue()
        if remaining:
            resp = s3_client.upload_part(
                Bucket=bucket, Key=key,
                PartNumber=part_num, UploadId=upload_id,
                Body=remaining
            )
            parts.append({'PartNumber': part_num, 'ETag': resp['ETag']})
        s3_client.complete_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id,
            MultipartUpload={'Parts': parts}
        )
    except Exception as e:
        s3_client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise e


def multipart_upload_bytes(s3_client, bucket, key, data_bytes):
    """Upload bytes to S3 using multipart upload."""
    if len(data_bytes) <= PART_SIZE_NPZ:
        s3_client.put_object(Bucket=bucket, Key=key, Body=data_bytes,
                             ContentType='application/octet-stream')
        return
    mpu = s3_client.create_multipart_upload(
        Bucket=bucket, Key=key, ContentType='application/octet-stream'
    )
    upload_id = mpu['UploadId']
    parts = []
    try:
        for i, offset in enumerate(range(0, len(data_bytes), PART_SIZE_NPZ)):
            chunk = data_bytes[offset:offset + PART_SIZE_NPZ]
            resp = s3_client.upload_part(
                Bucket=bucket, Key=key,
                PartNumber=i + 1, UploadId=upload_id,
                Body=chunk
            )
            parts.append({'PartNumber': i + 1, 'ETag': resp['ETag']})
            log.info(f'  npz part {i+1} uploaded ({len(chunk)/1e6:.1f} MB)')
        s3_client.complete_multipart_upload(
            Bucket=bucket, Key=key, UploadId=upload_id,
            MultipartUpload={'Parts': parts}
        )
    except Exception as e:
        s3_client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise e


def main():
    log.info('=' * 60)
    log.info('PHASE 3 — GRAPH CONSTRUCTION (v4)')
    log.info(f'Input:  s3://{BUCKET}/{INPUT_PREFIX}')
    log.info(f'Output: s3://{BUCKET}/{OUTPUT_PREFIX}')
    log.info(f'Workers: {MAX_WORKERS} | Min abstract: {MIN_ABSTRACT} chars')
    log.info('Memory fix: refs stored as compact strings (not lists)')
    log.info('=' * 60)

    s3 = boto3.client('s3', region_name='us-east-1')
    start_time = time.time()

    log.info('Listing batch files...')
    batch_keys = list_batch_files(s3)
    log.info(f'Found {len(batch_keys)} batch files')
    if not batch_keys:
        log.error('No batch files found. Make sure Phase 2 is complete.')
        return

    # PASS 1: Parallel node collection
    log.info('')
    log.info(f'PASS 1: Reading papers in parallel ({MAX_WORKERS} workers)...')
    log.info('Refs stored as compact strings to minimize RAM usage.')

    paper_data = {}
    total_skipped = 0
    total_seen = 0
    completed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_batch_for_nodes, key): key for key in batch_keys}
        for future in as_completed(futures):
            result, skipped = future.result()
            paper_data.update(result)
            total_skipped += skipped
            total_seen += len(result) + skipped
            completed += 1
            if completed % 50 == 0:
                elapsed = (time.time() - start_time) / 60
                log.info(f'  [{completed}/{len(batch_keys)}] '
                         f'{len(paper_data):,} valid papers | {elapsed:.1f} min')

    total_papers = len(paper_data)
    log.info(f'Pass 1 complete.')
    log.info(f'  Total seen:            {total_seen:,}')
    log.info(f'  Skipped (no abstract): {total_skipped:,}')
    log.info(f'  Valid papers (nodes):  {total_papers:,}')

    # Build integer index
    log.info('Building node index...')
    node_ids = sorted(paper_data.keys())
    node_to_idx = {pid: i for i, pid in enumerate(node_ids)}
    log.info(f'Node index ready: {len(node_ids):,} nodes')

    # PASS 2: Build edges
    log.info('')
    log.info('PASS 2: Building citation edges...')
    rows = []
    cols = []
    edges_found = 0
    refs_checked = 0
    refs_missing = 0

    for pid, refs_str in paper_data.items():
        if not refs_str:
            continue
        src_idx = node_to_idx[pid]
        # Split the compact string back into individual ref IDs
        for ref_id in refs_str.split(','):
            ref_id = ref_id.strip()
            if not ref_id:
                continue
            refs_checked += 1
            if ref_id in node_to_idx:
                rows.append(src_idx)
                cols.append(node_to_idx[ref_id])
                edges_found += 1
            else:
                refs_missing += 1

    log.info(f'Pass 2 complete.')
    log.info(f'  Refs checked:          {refs_checked:,}')
    log.info(f'  Valid edges:           {edges_found:,}')
    log.info(f'  Refs outside dataset:  {refs_missing:,}')

    # Free paper_data — no longer needed
    del paper_data
    log.info('  Freed paper_data from RAM')

    # Build sparse adjacency matrix
    log.info('Building sparse adjacency matrix...')
    data = np.ones(len(rows), dtype=np.float32)
    adj = sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(total_papers, total_papers),
        dtype=np.float32
    )
    log.info(f'Matrix: shape={adj.shape}, nnz={adj.nnz:,}')

    # Save nodes.csv
    log.info('Saving nodes.csv...')
    nodes_buf = io.StringIO()
    writer = csv.writer(nodes_buf)
    writer.writerow(['paper_id', 'index'])
    for idx, pid in enumerate(node_ids):
        writer.writerow([pid, idx])
    s3.put_object(
        Bucket=BUCKET, Key=f'{OUTPUT_PREFIX}nodes.csv',
        Body=nodes_buf.getvalue().encode('utf-8'), ContentType='text/csv'
    )
    log.info(f'  nodes.csv saved ({len(node_ids):,} rows)')

    # Save edges.csv via streaming multipart
    log.info('Saving edges.csv (streaming multipart)...')

    def edges_line_generator():
        yield 'source_id,target_id\n'
        for r, c in zip(rows, cols):
            yield f'{node_ids[r]},{node_ids[c]}\n'

    multipart_upload_text(s3, BUCKET, f'{OUTPUT_PREFIX}edges.csv', edges_line_generator())
    log.info(f'  edges.csv saved ({edges_found:,} edges)')

    del rows, cols
    log.info('  Freed edge lists from RAM')

    # Save adjacency.npz 
    log.info('Saving adjacency.npz...')
    npz_buf = io.BytesIO()
    sparse.save_npz(npz_buf, adj)
    npz_bytes = npz_buf.getvalue()
    log.info(f'  Size: {len(npz_bytes)/1e6:.1f} MB')
    multipart_upload_bytes(s3, BUCKET, f'{OUTPUT_PREFIX}adjacency.npz', npz_bytes)
    log.info('  adjacency.npz saved')

    # Save graph_stats.json 
    elapsed_total = (time.time() - start_time) / 60
    stats = {
        'status': 'COMPLETE',
        'total_nodes': total_papers,
        'total_edges': edges_found,
        'skipped_no_abstract': total_skipped,
        'total_seen': total_seen,
        'refs_checked': refs_checked,
        'refs_outside_dataset': refs_missing,
        'matrix_shape': [total_papers, total_papers],
        'matrix_nnz': int(adj.nnz),
        'elapsed_minutes': round(elapsed_total, 1)
    }
    s3.put_object(
        Bucket=BUCKET, Key=f'{OUTPUT_PREFIX}graph_stats.json',
        Body=json.dumps(stats, indent=2).encode('utf-8'),
        ContentType='application/json'
    )

    log.info('')
    log.info('=' * 60)
    log.info('PHASE 3 COMPLETE')
    log.info(f'  Nodes:  {total_papers:,}')
    log.info(f'  Edges:  {edges_found:,}')
    log.info(f'  Time:   {elapsed_total:.1f} minutes')
    log.info(f'  Done:   s3://{BUCKET}/{OUTPUT_PREFIX}graph_stats.json')
    log.info('=' * 60)


if __name__ == '__main__':
    main()
