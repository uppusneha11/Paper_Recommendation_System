"""
sqlite_only.py
--------------
Runs ON EC2. Builds papers.db from filtered batch files in S3.
Streams one batch at a time — peak RAM ~1GB.
Uploads papers.db to s3://academic-paper-recommendation-system/embeddings/
Instance recommendation: c5.xlarge (4 vCPUs, 8GB RAM)
"""

import boto3
import gzip
import json
import io
import os
import time
import logging
import sqlite3

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger()

BUCKET          = 'academic-paper-recommendation-system'
FILTERED_PREFIX = 'filtered-papers/'
OUTPUT_PREFIX   = 'embeddings/'
WORK_DIR        = '/home/ec2-user/sqlite_work'
DB_PATH         = os.path.join(WORK_DIR, 'papers.db')


def list_batch_files(s3):
    paginator = s3.get_paginator('list_objects_v2')
    keys = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=FILTERED_PREFIX):
        for obj in page.get('Contents', []):
            key = obj['Key']
            if key.endswith('.jsonl.gz') and 'batch_' in key:
                keys.append(key)
    return sorted(keys)


def stream_batch(s3, key):
    resp = s3.get_object(Bucket=BUCKET, Key=key)
    data = resp['Body'].read()
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
        for raw in gz:
            line = raw.decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def init_db(conn):
    conn.execute('''
        CREATE TABLE IF NOT EXISTS papers (
            paper_id    TEXT PRIMARY KEY,
            title       TEXT,
            abstract    TEXT,
            year        INTEGER,
            citations   INTEGER,
            authors     TEXT,
            venue       TEXT,
            doi         TEXT
        )
    ''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_year    ON papers(year)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_citations ON papers(citations)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_venue   ON papers(venue)')
    conn.commit()
    log.info('SQLite schema initialized.')


def multipart_upload(s3, local_path, bucket, key):
    file_size = os.path.getsize(local_path)
    log.info(f'Uploading {key} ({file_size / 1e9:.2f} GB) ...')
    config = boto3.s3.transfer.TransferConfig(
        multipart_threshold=100 * 1024 * 1024,
        multipart_chunksize=100 * 1024 * 1024,
        max_concurrency=4
    )
    s3.upload_file(local_path, bucket, key, Config=config)
    log.info(f'Upload complete: s3://{bucket}/{key}')


def main():
    t0 = time.time()
    os.makedirs(WORK_DIR, exist_ok=True)

    s3 = boto3.client('s3', region_name='us-east-1')

    log.info('=' * 60)
    log.info('SQLite Phase — building papers.db')
    log.info('=' * 60)

    # Load id_to_index.json so we only insert papers that are in the FAISS index
    log.info('Downloading id_to_index.json from S3 ...')
    resp = s3.get_object(Bucket=BUCKET, Key=f'{OUTPUT_PREFIX}id_to_index.json')
    id_to_index = json.loads(resp['Body'].read().decode('utf-8'))
    log.info(f'  Loaded {len(id_to_index):,} paper IDs from id_to_index.json')

    batch_keys = list_batch_files(s3)
    log.info(f'Found {len(batch_keys)} batch files to process.')

    conn = sqlite3.connect(DB_PATH)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    conn.execute('PRAGMA cache_size=-512000') 
    init_db(conn)

    total_inserted = 0
    total_skipped  = 0

    for i, key in enumerate(batch_keys, 1):
        batch_rows = []
        for paper in stream_batch(s3, key):
            pid = paper.get('id', '') or paper.get('paper_id', '')
            if not pid or pid not in id_to_index:
                total_skipped += 1
                continue

            authors_raw = paper.get('authorships', []) or paper.get('authors', [])
            if isinstance(authors_raw, list):
                authors_str = ', '.join(
                    a.get('author', {}).get('display_name', '')
                    if isinstance(a, dict) else str(a)
                    for a in authors_raw[:10]
                )
            else:
                authors_str = str(authors_raw)

            venue_raw = paper.get('primary_location', {}) or {}
            if isinstance(venue_raw, dict):
                source = venue_raw.get('source', {}) or {}
                venue = source.get('display_name', '') if isinstance(source, dict) else ''
            else:
                venue = ''

            batch_rows.append((
                pid,
                (paper.get('title') or '')[:500],
                (paper.get('abstract') or '')[:2000],
                paper.get('publication_year') or paper.get('year'),
                paper.get('cited_by_count') or paper.get('citations', 0),
                authors_str[:500],
                venue[:200],
                paper.get('doi', '') or ''
            ))

        if batch_rows:
            conn.executemany(
                'INSERT OR IGNORE INTO papers VALUES (?,?,?,?,?,?,?,?)',
                batch_rows
            )
            conn.commit()
            total_inserted += len(batch_rows)

        elapsed = (time.time() - t0) / 60
        rate = total_inserted / elapsed if elapsed > 0 else 0
        log.info(f'[{i:3d}/{len(batch_keys)}] inserted {total_inserted:,} | '
                 f'{elapsed:.1f} min | {rate:.0f} papers/min')

    log.info('Checkpointing WAL into main db ...')
    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    conn.commit()
    conn.close()

    db_size_gb = os.path.getsize(DB_PATH) / 1e9
    log.info(f'SQLite complete. {total_inserted:,} papers inserted, {total_skipped:,} skipped.')
    log.info(f'papers.db size: {db_size_gb:.2f} GB')

    multipart_upload(s3, DB_PATH, BUCKET, f'{OUTPUT_PREFIX}papers.db')

    elapsed_total = (time.time() - t0) / 60
    log.info('=' * 60)
    log.info(f'DONE. Total time: {elapsed_total:.1f} min')
    log.info(f's3://{BUCKET}/{OUTPUT_PREFIX}papers.db')
    log.info('=' * 60)


if __name__ == '__main__':
    main()
