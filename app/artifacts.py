"""
artifacts.py
------------
Downloads the five S3 artifacts needed by the recommender into a local
cache folder. Skips files that already exist. Run this once before
starting the API.

    python -m app.artifacts

"""

import os
import sys
import boto3
from boto3.s3.transfer import TransferConfig
from dotenv import load_dotenv

load_dotenv()

BUCKET         = os.getenv('S3_BUCKET', 'academic-paper-recommendation-system')
REGION         = os.getenv('AWS_REGION', 'us-east-1')
ARTIFACTS_DIR  = os.getenv('ARTIFACTS_DIR', './artifacts')
EMBED_PREFIX   = 'embeddings/'

FILES = [
    'bert_faiss.index',
    'indices.npy',
    'id_to_index.json',
    'node2vec_vectors.npy',
    'papers.db',
]


def _transfer_config():
    return TransferConfig(
        multipart_threshold=100 * 1024 * 1024,
        multipart_chunksize=100 * 1024 * 1024,
        max_concurrency=8,
        use_threads=True,
    )


def _fmt_bytes(n):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if n < 1024:
            return f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} TB'


def _progress(total, filename):
    done = {'bytes': 0}

    def cb(bytes_amount):
        done['bytes'] += bytes_amount
        pct = 100 * done['bytes'] / total if total else 0
        sys.stdout.write(
            f'\r  {filename}: {_fmt_bytes(done["bytes"])} / '
            f'{_fmt_bytes(total)} ({pct:.1f}%)'
        )
        sys.stdout.flush()

    return cb


def download_all(artifacts_dir=ARTIFACTS_DIR):
    os.makedirs(artifacts_dir, exist_ok=True)
    s3 = boto3.client('s3', region_name=REGION)
    cfg = _transfer_config()

    print(f'Downloading artifacts to {os.path.abspath(artifacts_dir)}')
    print('-' * 60)

    for fname in FILES:
        local_path = os.path.join(artifacts_dir, fname)
        s3_key = f'{EMBED_PREFIX}{fname}'

        if os.path.exists(local_path):
            size = os.path.getsize(local_path)
            print(f'  [skip] {fname} already exists ({_fmt_bytes(size)})')
            continue

        head = s3.head_object(Bucket=BUCKET, Key=s3_key)
        total = head['ContentLength']
        print(f'  [get ] {fname} ({_fmt_bytes(total)})')

        s3.download_file(
            Bucket=BUCKET,
            Key=s3_key,
            Filename=local_path,
            Config=cfg,
            Callback=_progress(total, fname),
        )
        print()

    print('-' * 60)
    print('All artifacts ready.')


if __name__ == '__main__':
    download_all()
