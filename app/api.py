"""
api.py
------
FastAPI backend for the paper recommendation system.

Endpoints
    GET  /                         Serve the HTML UI.
    GET  /api/health               Service + artifact status.
    GET  /api/research?topic=&n=   Research mode: return top n papers.
    GET  /api/learning?topic=      Learning mode: 50 -> Gemini -> 2/level.

Run
    uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import gemini_classifier
from app.recommender import Recommender

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s - %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger('api')

ARTIFACTS_DIR = os.getenv('ARTIFACTS_DIR', './artifacts')
LEARNING_POOL = 50  

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TEMPLATES   = Jinja2Templates(directory=os.path.join(BASE_DIR, 'templates'))
STATIC_DIR  = os.path.join(BASE_DIR, 'static')


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info('Loading recommender (this takes ~30 seconds)...')
    app.state.recommender = Recommender(ARTIFACTS_DIR)
    log.info('Recommender loaded. API is ready.')
    yield
    log.info('Shutting down.')


app = FastAPI(title='Paper Recommender', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')


# UI 
@app.get('/')
async def home(request: Request):
    return TEMPLATES.TemplateResponse(request, 'index.html')


# API
@app.get('/api/health')
async def health(request: Request):
    rec: Recommender = request.app.state.recommender
    return {
        'status':         'ok',
        'faiss_vectors':  int(rec.faiss_index.ntotal),
        'node2vec_shape': list(rec.n2v.shape),
        'papers_indexed': len(rec.id_to_index),
        'gemini_model':   os.getenv('GEMINI_MODEL', 'gemini-2.5-flash-lite'),
    }


@app.get('/api/research')
async def research(
    request: Request,
    topic: str = Query(..., min_length=1, max_length=500),
    n: int = Query(10, ge=1, le=50),
):
    """Return top `N` papers for the given topic."""
    rec: Recommender = request.app.state.recommender
    papers = rec.search(topic=topic, n=n)
    return {
        'topic': topic,
        'count': len(papers),
        'weights': {'bert': 0.2, 'node2vec': 0.3, 'keywords': 0.5},
        'papers': papers,
    }


@app.get('/api/learning')
async def learning(
    request: Request,
    topic: str = Query(..., min_length=1, max_length=500),
):
    """Retrieve 50 candidates then ask Gemini to split them by difficulty."""
    rec: Recommender = request.app.state.recommender

    candidates = rec.search(topic=topic, n=LEARNING_POOL)
    if not candidates:
        return {
            'topic': topic,
            'basic': [], 'intermediate': [], 'advanced': [],
            'pool_size': 0,
        }

    try:
        classification = gemini_classifier.classify(topic, candidates)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        log.exception('Gemini classification failed.')
        raise HTTPException(status_code=502, detail=f'Gemini error: {e}')

    by_id = {p['paper_id']: p for p in candidates}

    def enrich(items):
        out = []
        for item in items:
            p = by_id.get(item['paper_id'])
            if p is None:
                continue
            out.append({**p, 'reason': item['reason']})
        return out

    return {
        'topic': topic,
        'pool_size': len(candidates),
        'basic':        enrich(classification['basic']),
        'intermediate': enrich(classification['intermediate']),
        'advanced':     enrich(classification['advanced']),
    }


# Error handler
@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception('Unhandled error on %s', request.url.path)
    return JSONResponse(
        status_code=500,
        content={'detail': f'{type(exc).__name__}: {exc}'},
    )
