"""
Learning mode classifier: Takes a topic + 50 candidate papers and asks Gemini to:

  1. classify each paper as basic / intermediate / advanced,
  2. pick the top 2 best-fitting papers per level,
  3. return the 6 picks in structured JSON with a one-sentence reason each.

A single API call per request keeps latency and cost low.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any

import google.generativeai as genai

log = logging.getLogger(__name__)

GEMINI_MODEL   = os.getenv('GEMINI_MODEL', 'gemini-2.5-flash-lite')
GEMINI_TIMEOUT = int(os.getenv('GEMINI_TIMEOUT', '60'))  # seconds

_CACHE: dict[str, dict] = {}
_CACHE_MAX = 200

LEVELS = ('basic', 'intermediate', 'advanced')

RUBRIC = """\
Classify each paper into exactly one level. Base your decision on what the paper demands from the reader, NOT on age or citation count.

  basic        = introductory surveys, tutorials, textbook-style overviews, background material, broadly accessible language.
  intermediate = applied work, comparative studies, empirical case studies, moderate technical depth, assumes familiarity with the field.
  advanced     = novel methods, state-of-the-art results, theoretical or mathematical depth, specialised jargon, for domain experts.

Then select exactly 2 papers per level — the ones that most clearly represent that level for the given topic. Give one concise sentence explaining why each paper fits the level.

If the pool genuinely lacks papers for a level, still return your best 2 picks but say so in the reason.
"""

SCHEMA_HINT = """\
Return ONLY valid JSON matching this shape (no markdown, no prose):

{
  "basic":        [{"paper_id": "...", "reason": "..."}, {"paper_id": "...", "reason": "..."}],
  "intermediate": [{"paper_id": "...", "reason": "..."}, {"paper_id": "...", "reason": "..."}],
  "advanced":     [{"paper_id": "...", "reason": "..."}, {"paper_id": "...", "reason": "..."}]
}
"""


def _configure_client() -> None:
    key = (os.getenv('GEMINI_API_KEY') or '').strip()
    if not key or key.startswith('your_'):
        raise RuntimeError(
            'GEMINI_API_KEY is not set. Edit .env in the project root with a real '
            'key from https://aistudio.google.com/apikey, then restart the server.'
        )
    genai.configure(api_key=key)


def _build_prompt(topic: str, papers: list[dict[str, Any]]) -> str:
    lines = [
        f'TOPIC: {topic}',
        '',
        'PAPERS (ranked by our hybrid recommender):',
    ]
    for p in papers:
        abstract = (p.get('abstract') or '').strip().replace('\n', ' ')
        if len(abstract) > 300:
            abstract = abstract[:300] + '...'
        lines.append(
            f'- paper_id: {p["paper_id"]}\n'
            f'  title:    {p.get("title") or ""}\n'
            f'  year:     {p.get("year") or "n/a"}\n'
            f'  citations: {p.get("citations") or 0}\n'
            f'  abstract: {abstract}'
        )
    return (
        RUBRIC + '\n'
        + '\n'.join(lines) + '\n\n'
        + SCHEMA_HINT
    )


def _empty_result() -> dict[str, list]:
    return {level: [] for level in LEVELS}


def _cache_key(topic: str, papers: list[dict[str, Any]]) -> str:
    ids = '|'.join(p['paper_id'] for p in papers)
    raw = f'{GEMINI_MODEL}::{topic.strip().lower()}::{ids}'
    return hashlib.md5(raw.encode()).hexdigest()


def classify(topic: str, papers: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Call Gemini and return {basic, intermediate, advanced} -> [{paper_id, reason}, ...].

    The returned paper_ids are guaranteed to be a subset of the input `papers`(anything Gemini hallucinates is dropped).
    """
    if not papers:
        return _empty_result()

    cache_key = _cache_key(topic, papers)
    if cache_key in _CACHE:
        log.info('Gemini cache HIT for topic=%r (saved one API call).', topic)
        return _CACHE[cache_key]

    _configure_client()

    model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={
            'response_mime_type': 'application/json',
            'temperature': 0.2,
        },
    )

    prompt = _build_prompt(topic, papers)
    log.info(
        'Calling Gemini (%s): prompt=%d chars, %d papers, timeout=%ds ...',
        GEMINI_MODEL, len(prompt), len(papers), GEMINI_TIMEOUT,
    )

    t0 = time.time()
    response = model.generate_content(
        prompt,
        request_options={'timeout': GEMINI_TIMEOUT},
    )
    log.info('Gemini responded in %.1fs.', time.time() - t0)
    raw = (response.text or '').strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        log.error('Gemini returned invalid JSON: %s', e)
        log.debug('Raw response: %s', raw[:400])
        return _empty_result()

    valid_ids = {p['paper_id'] for p in papers}
    cleaned: dict[str, list[dict[str, str]]] = _empty_result()
    for level in LEVELS:
        items = parsed.get(level, []) or []
        for item in items:
            if not isinstance(item, dict):
                continue
            pid = (item.get('paper_id') or '').strip()
            reason = (item.get('reason') or '').strip()
            if pid and pid in valid_ids:
                cleaned[level].append({'paper_id': pid, 'reason': reason})
            if len(cleaned[level]) == 2:
                break

    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[cache_key] = cleaned

    return cleaned
