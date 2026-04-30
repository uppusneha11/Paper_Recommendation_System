"""
filter_script.py
-----------------
This script runs ON EC2 (uploaded and started by launch_filter.py).

What it does:
1. Reads all gz files from s3://academic-paper-recommendation-system/openalex-data/updated_date=2025-11-06/
2. Filters papers: English, year >= 1980, citations >= 5
3. Reconstructs abstracts from OpenAlex inverted index format
4. Saves referenced_works (needed for graph construction in Phase 3)
5. Writes cleaned papers in batches back to s3://academic-paper-recommendation-system/filtered-papers/
6. Writes filter_stats.json when done (this is how you know it finished)
"""

import boto3
import gzip
import json
import io
import time
import logging

# Setup logging so you can see progress in the log file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger()

# Configuration
BUCKET          = 'academic-paper-recommendation-system'
INPUT_PREFIX    = 'openalex-data/updated_date=2025-11-06/'
OUTPUT_PREFIX   = 'filtered-papers/'
BATCH_SIZE      = 50_000
MIN_YEAR        = 1980
MIN_CITATIONS   = 5
LANGUAGE        = 'en'

def reconstruct_abstract(inverted_index):
    """
    OpenAlex stores abstracts as {word: [position1, position2, ...]}. This rebuilds the original sentence by sorting words by position. Returns empty string if no abstract exists.
    """
    if not inverted_index:
        return ''
    word_positions = []
    for word, positions in inverted_index.items():
        for pos in positions:
            word_positions.append((pos, word))
    word_positions.sort(key=lambda x: x[0])
    return ' '.join(w for _, w in word_positions)


def extract_authors(authorships):
    authors = []
    for a in (authorships or []):
        name = a.get('author', {}).get('display_name')
        if name:
            authors.append(name)
    return authors


def extract_venue(primary_location):
    if not primary_location:
        return ''
    source = primary_location.get('source') or {}
    return source.get('display_name', '')


def extract_topics(topics):
    return [t.get('display_name', '') for t in (topics or []) if t.get('display_name')]


def extract_keywords(keywords):
    return [k['display_name'] for k in (keywords or []) if k.get('score', 0) > 0.3]


def passes_filters(paper):
    """
    Returns (True, '') if paper passes all filters. Returns (False, reason) if paper fails.
    """
    # Must be English
    if paper.get('language') != LANGUAGE:
        return False, f'language={paper.get("language")}'

    # Must be year 2000 or later
    year = paper.get('publication_year')
    if not year or year < MIN_YEAR:
        return False, f'year={year}'

    # Must have at least 5 citations
    if paper.get('cited_by_count', 0) < MIN_CITATIONS:
        return False, f'citations={paper.get("cited_by_count", 0)}'

    # Must have a title
    if not paper.get('title'):
        return False, 'no_title'

    # Must not be retracted
    if paper.get('is_retracted'):
        return False, 'retracted'

    return True, ''


def clean_paper(paper):
    """
    Extract only the fields we need and flatten into a clean structure.
    Includes referenced_works for graph construction in Phase 3.
    """
    abstract = reconstruct_abstract(paper.get('abstract_inverted_index'))
    title = paper.get('title', '')

    # Extract referenced work IDs (strip the URL prefix)
    raw_refs = paper.get('referenced_works', [])
    ref_ids = [r.split('/')[-1] for r in raw_refs if r]

    return {
        'id': paper['id'].split('/')[-1], 
        'full_id': paper['id'], 
        'doi': paper.get('doi', ''),
        'title': title,
        'abstract': abstract,
        'text_for_embedding': f'{title}. {abstract}'.strip(),
        'year': paper.get('publication_year'),
        'cited_by_count': paper.get('cited_by_count', 0),
        'authors': extract_authors(paper.get('authorships', [])),
        'venue': extract_venue(paper.get('primary_location')),
        'topics': extract_topics(paper.get('topics', [])),
        'keywords': extract_keywords(paper.get('keywords', [])),
        'referenced_works': ref_ids,                # needed for citation graph
        'is_oa': paper.get('open_access', {}).get('is_oa', False),
        'url': (paper.get('primary_location') or {}).get('landing_page_url', ''),
        'paper_type': paper.get('type', ''),
    }


def process_one_file(s3_client, key, global_stats):
    """
    Download and process one gz file from S3. Returns list of cleaned papers that passed filters.
    """
    cleaned = []
    fail_reasons = {}

    try:
        response = s3_client.get_object(Bucket=BUCKET, Key=key)
        compressed_data = response['Body'].read()
    except Exception as e:
        log.error(f'  Failed to download {key}: {e}')
        return []

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(compressed_data)) as gz:
            for raw_line in gz:
                line = raw_line.decode('utf-8', errors='ignore').strip()
                if not line:
                    continue
                try:
                    paper = json.loads(line)
                    global_stats['total'] += 1

                    passes, reason = passes_filters(paper)
                    if not passes:
                        global_stats['filtered_out'] += 1
                        fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
                        continue

                    cleaned.append(clean_paper(paper))
                    global_stats['kept'] += 1

                except json.JSONDecodeError:
                    global_stats['parse_errors'] += 1
                except Exception as e:
                    global_stats['parse_errors'] += 1
                    log.warning(f'  Unexpected error on record: {e}')
    except Exception as e:
        log.error(f'  Failed to decompress {key}: {e}')
        return []

    # Merge fail reasons into global stats
    for reason, count in fail_reasons.items():
        global_stats['fail_reasons'][reason] = (
            global_stats['fail_reasons'].get(reason, 0) + count
        )

    return cleaned


def write_batch_to_s3(s3_client, papers, batch_num):
    """
    Write a batch of cleaned papers to S3 as a gzipped JSONL file.
    """
    key = f'{OUTPUT_PREFIX}batch_{batch_num:04d}.jsonl.gz'
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb') as gz:
        for p in papers:
            gz.write((json.dumps(p) + '\n').encode('utf-8'))
    buf.seek(0)
    s3_client.put_object(
        Bucket=BUCKET,
        Key=key,
        Body=buf.read(),
        ContentType='application/gzip'
    )
    log.info(f'  Wrote batch {batch_num:04d} ({len(papers):,} papers) → s3://{BUCKET}/{key}')


def main():
    log.info('=' * 60)
    log.info('PHASE 2 — FILTER SCRIPT STARTING')
    log.info(f'Input:  s3://{BUCKET}/{INPUT_PREFIX}')
    log.info(f'Output: s3://{BUCKET}/{OUTPUT_PREFIX}')
    log.info(f'Filters: language={LANGUAGE}, year>={MIN_YEAR}, citations>={MIN_CITATIONS}')
    log.info('=' * 60)

    s3 = boto3.client('s3', region_name='us-east-1')

    # List all gz files in the 2025-11-06 partition
    log.info('Listing files in S3...')
    paginator = s3.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=BUCKET, Prefix=INPUT_PREFIX)

    all_keys = []
    for page in pages:
        for obj in page.get('Contents', []):
            if obj['Key'].endswith('.gz'):
                all_keys.append(obj['Key'])

    log.info(f'Found {len(all_keys):,} gz files to process')
    log.info('')

    if len(all_keys) == 0:
        log.error('No files found! Check your S3 bucket and prefix.')
        return

    # Process files one by one
    global_stats = {
        'total': 0,
        'kept': 0,
        'filtered_out': 0,
        'parse_errors': 0,
        'fail_reasons': {}
    }

    batch = []
    batch_num = 0
    start_time = time.time()

    for i, key in enumerate(all_keys):
        log.info(f'[{i+1}/{len(all_keys)}] {key}')

        papers = process_one_file(s3, key, global_stats)
        batch.extend(papers)

        if len(batch) >= BATCH_SIZE:
            batch_num += 1
            write_batch_to_s3(s3, batch, batch_num)
            batch = []

        if (i + 1) % 50 == 0:
            elapsed = (time.time() - start_time) / 3600
            pct = 100 * global_stats['kept'] / max(global_stats['total'], 1)
            rate = global_stats['total'] / max(time.time() - start_time, 1)
            remaining = (len(all_keys) - i - 1) * (time.time() - start_time) / (i + 1)
            log.info('')
            log.info(f'  ── Progress: {i+1}/{len(all_keys)} files ──')
            log.info(f'  Total processed: {global_stats["total"]:,}')
            log.info(f'  Kept:            {global_stats["kept"]:,} ({pct:.1f}%)')
            log.info(f'  Elapsed:         {elapsed:.1f} hrs')
            log.info(f'  Est. remaining:  {remaining/3600:.1f} hrs')
            log.info('')

    if batch:
        batch_num += 1
        write_batch_to_s3(s3, batch, batch_num)

    # Write final stats to S3
    stats_key = f'{OUTPUT_PREFIX}filter_stats.json'
    final_stats = {
        'status': 'COMPLETE',
        'total_processed': global_stats['total'],
        'total_kept': global_stats['kept'],
        'total_filtered_out': global_stats['filtered_out'],
        'parse_errors': global_stats['parse_errors'],
        'keep_rate_pct': round(100 * global_stats['kept'] / max(global_stats['total'], 1), 2),
        'batches_written': batch_num,
        'filters_applied': {
            'language': LANGUAGE,
            'min_year': MIN_YEAR,
            'min_citations': MIN_CITATIONS
        },
        'top_filter_reasons': dict(
            sorted(global_stats['fail_reasons'].items(), key=lambda x: -x[1])[:20]
        )
    }

    s3.put_object(
        Bucket=BUCKET,
        Key=stats_key,
        Body=json.dumps(final_stats, indent=2).encode('utf-8'),
        ContentType='application/json'
    )

    elapsed_total = (time.time() - start_time) / 3600
    log.info('')
    log.info('=' * 60)
    log.info('PHASE 2 COMPLETE')
    log.info(f'Total processed: {global_stats["total"]:,}')
    log.info(f'Total kept:      {global_stats["kept"]:,}')
    log.info(f'Keep rate:       {final_stats["keep_rate_pct"]}%')
    log.info(f'Batches in S3:   {batch_num}')
    log.info(f'Total time:      {elapsed_total:.1f} hours')
    log.info(f'Stats file:      s3://{BUCKET}/{stats_key}')
    log.info('=' * 60)


if __name__ == '__main__':
    main()
