(() => {
  'use strict';

  const els = {
    form:              document.getElementById('search-form'),
    topic:             document.getElementById('topic-input'),
    submitBtn:         document.getElementById('submit-btn'),
    nSlider:           document.getElementById('n-slider'),
    nValue:            document.getElementById('n-value'),
    researchControls:  document.getElementById('research-controls'),
    learningHint:      document.getElementById('learning-hint'),

    statusBox:  document.getElementById('status-box'),
    statusText: document.getElementById('status-text'),
    errorBox:   document.getElementById('error-box'),

    researchResults: document.getElementById('research-results'),
    resultsMeta:     document.getElementById('results-meta'),
    papersList:      document.getElementById('papers-list'),

    learningResults: document.getElementById('learning-results'),
    learningMeta:    document.getElementById('learning-meta'),
    listBasic:        document.getElementById('list-basic'),
    listIntermediate: document.getElementById('list-intermediate'),
    listAdvanced:     document.getElementById('list-advanced'),
  };

  // Helpers

  const escapeHtml = (s) => (s ?? '').toString()
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');

  const formatAuthors = (authors) => {
    if (!authors) return '';
    const list = authors.split(',').map(a => a.trim()).filter(Boolean);
    if (list.length <= 3) return list.join(', ');
    return list.slice(0, 3).join(', ') + ` +${list.length - 3} more`;
  };

  /* OpenAlex (canonical record) + Google Scholar (discovery / alternate copies). */
  const paperLinks = (p) => {
    const links = [];
    if (p.paper_id) {
      const url = p.paper_id.startsWith('http')
        ? p.paper_id
        : `https://openalex.org/${p.paper_id}`;
      links.push({ url, label: 'OpenAlex' });
    }
    if (p.title) {
      const q = encodeURIComponent(p.title);
      links.push({
        url: `https://scholar.google.com/scholar?q=${q}`,
        label: 'Google Scholar',
      });
    }
    return links;
  };

  const truncate = (s, n) => {
    if (!s) return '';
    if (s.length <= n) return s;
    return s.slice(0, n).trimEnd() + '...';
  };

  const looksLikeTOC = (s) => {
    if (!s) return false;
    const head = s.slice(0, 120).toLowerCase();
    const TOC_STARTS = [
      'list of ', 'acknowledg', 'preface', 'contents', 'table of contents',
      'chapter 1', 'this chapter contains', 'this book contains',
      'foreword', 'index\n', 'bibliograph',
    ];
    if (TOC_STARTS.some(p => head.startsWith(p))) return true;

    const numberedSections = (s.match(/\b\d{1,2}\.\s+[A-Z]/g) || []).length;
    if (numberedSections >= 4) return true;

    const words = s.split(/\s+/).filter(Boolean);
    const shortWords = words.filter(w => w.length <= 3).length;
    if (words.length > 20 && shortWords / words.length < 0.15) {
      const periods = (s.match(/\./g) || []).length;
      if (periods / words.length > 0.12) return true;
    }
    return false;
  };

  const getMode = () =>
    document.querySelector('input[name="mode"]:checked').value;

  const showStatus = (text) => {
    els.statusText.textContent = text;
    els.statusBox.classList.remove('d-none');
  };
  const hideStatus = () => els.statusBox.classList.add('d-none');

  const showError = (msg) => {
    els.errorBox.textContent = msg;
    els.errorBox.classList.remove('d-none');
  };
  const hideError = () => els.errorBox.classList.add('d-none');

  const hideResults = () => {
    els.researchResults.classList.add('d-none');
    els.learningResults.classList.add('d-none');
  };

  // Rendering

  const paperCard = (p, opts = {}) => {
    const { showRank = true, reason = null } = opts;
    const links = paperLinks(p);
    const year = p.year ?? '—';
    const cites = Number(p.citations || 0).toLocaleString();

    const scores = (!reason && p.final_score !== undefined) ? `
      <div class="paper-score-row mt-2">
        <span class="score-chip">Score <strong>${p.final_score.toFixed(3)}</strong></span>
      </div>` : '';

    const reasonBlock = reason ? `
      <div class="gemini-reason">${escapeHtml(reason)}</div>
    ` : '';

    const rank = showRank && p.rank ? `<span class="paper-rank">${p.rank}</span>` : '';

    const link = links.length ? `
      <div class="paper-links">
        ${links.map(({url, label}) => `
          <a href="${url}" target="_blank" rel="noopener" class="paper-link">
            ${label} <i class="bi bi-box-arrow-up-right"></i>
          </a>`).join('')}
      </div>` : '';

    return `
      <article class="paper-card">
        <h3 class="paper-title">${rank}${escapeHtml(p.title || '(untitled)')}</h3>
        <div class="paper-meta">
          <span>${escapeHtml(formatAuthors(p.authors) || 'Unknown authors')}</span>
          <span>${year}</span>
          <span>${cites} citations</span>
          ${p.venue ? `<span>${escapeHtml(p.venue)}</span>` : ''}
        </div>
        ${(p.abstract && !looksLikeTOC(p.abstract)) ? `<p class="paper-abstract">${escapeHtml(truncate(p.abstract, 320))}</p>` : ''}
        ${scores}
        ${reasonBlock}
        ${link}
      </article>`;
  };

  const renderResearch = (data) => {
    els.researchResults.classList.remove('d-none');
    els.resultsMeta.textContent =
      `${data.papers.length} papers for "${data.topic}"`;

    if (!data.papers.length) {
      els.papersList.innerHTML = '<p class="text-muted">No results.</p>';
      return;
    }
    els.papersList.innerHTML = data.papers.map(p => paperCard(p)).join('');
  };

  const renderLearningColumn = (target, items, emptyLabel) => {
    if (!items || !items.length) {
      target.innerHTML = `<div class="empty-level">${emptyLabel}</div>`;
      return;
    }
    target.innerHTML = items
      .map(p => paperCard(p, { showRank: false, reason: p.reason }))
      .join('');
  };

  const renderLearning = (data) => {
    els.learningResults.classList.remove('d-none');
    els.learningMeta.textContent =
      `Classified ${data.pool_size} candidates for "${data.topic}" via Gemini.`;

    renderLearningColumn(els.listBasic,        data.basic,        'No basic papers in the pool.');
    renderLearningColumn(els.listIntermediate, data.intermediate, 'No intermediate papers in the pool.');
    renderLearningColumn(els.listAdvanced,     data.advanced,     'No advanced papers in the pool.');
  };

  // Events

  const syncModeUI = () => {
    const mode = getMode();
    els.researchControls.classList.toggle('d-none', mode !== 'research');
    els.learningHint.classList.toggle('d-none', mode !== 'learning');
  };

  document.querySelectorAll('input[name="mode"]').forEach((input) => {
    input.addEventListener('change', syncModeUI);
  });

  els.nSlider.addEventListener('input', () => {
    els.nValue.textContent = els.nSlider.value;
  });

  els.form.addEventListener('submit', async (event) => {
    event.preventDefault();

    const topic = els.topic.value.trim();
    if (!topic) return;

    hideError();
    hideResults();
    els.submitBtn.disabled = true;

    const mode = getMode();
    try {
      if (mode === 'research') {
        const n = Number(els.nSlider.value);
        showStatus(`Ranking ${n} papers for "${topic}"...`);
        const resp = await fetch(
          `/api/research?topic=${encodeURIComponent(topic)}&n=${n}`
        );
        if (!resp.ok) throw new Error(await extractErr(resp));
        renderResearch(await resp.json());
      } else {
        showStatus('Retrieving 50 candidates and asking Gemini to classify them...');
        const resp = await fetch(
          `/api/learning?topic=${encodeURIComponent(topic)}`
        );
        if (!resp.ok) throw new Error(await extractErr(resp));
        renderLearning(await resp.json());
      }
    } catch (err) {
      showError(err.message || 'Something went wrong.');
    } finally {
      hideStatus();
      els.submitBtn.disabled = false;
    }
  });

  const extractErr = async (resp) => {
    try {
      const body = await resp.json();
      return body.detail || `HTTP ${resp.status}`;
    } catch {
      return `HTTP ${resp.status}`;
    }
  };

  syncModeUI();
})();
