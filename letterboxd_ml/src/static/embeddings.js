/* ==========================================================================
   TasteLens — rAF-Throttled Interactive Embedding Map Module
   ========================================================================== */

(function () {
  'use strict';

  const U = window.TLUtils;
  const STATE = {
    initialized: false,
    points: [],
    screenPts: [],
    selectedKey: null,
    hoveredIdx: -1,
    neighborKeys: new Set(),
    colorBy: 'rating',
    dataset: 'ratings',
    space: 'plot',
    method: 'pca',
    rafId: 0,
    pendingMouse: null,
    resizeObserver: null,
  };

  const GENRE_COLORS = {
    Drama: '#60a5fa',
    Thriller: '#f87171',
    'Science Fiction': '#a78bfa',
    'Sci-Fi & Fantasy': '#a78bfa',
    Crime: '#fb923c',
    Action: '#f43f5e',
    Comedy: '#fbbf24',
    Horror: '#ec4899',
    Mystery: '#2dd4bf',
    Romance: '#f472b6',
    Animation: '#34d399',
    Adventure: '#38bdf8',
  };

  const SOURCE_COLORS = {
    rated: '#e5a93c',
    watchlist: '#60a5fa',
    candidate: '#34d399',
    gem: '#a78bfa',
    tv: '#fb923c',
    tv_gem: '#f472b6',
  };

  function pointKey(p) {
    return `${p.media_type || 'movie'}:${p.tmdb_id}`;
  }

  function pointColor(p) {
    if (STATE.colorBy === 'source') {
      return SOURCE_COLORS[p.source] || '#94a3b8';
    }
    if (STATE.colorBy === 'genre') {
      const g = Array.isArray(p.genres) && p.genres.length ? p.genres[0] : '';
      return GENRE_COLORS[g] || '#64748b';
    }
    if (p.rating == null) {
      return p.in_watchlist ? '#60a5fa' : '#475569';
    }
    if (p.rating >= 4.5 || p.is_liked) return '#e5a93c';
    if (p.rating >= 4.0) return '#34d399';
    if (p.rating >= 3.0) return '#94a3b8';
    return '#f87171';
  }

  function renderLegend() {
    const el = document.getElementById('embLegend');
    if (!el) return;
    let items = [];
    if (STATE.colorBy === 'source') {
      items = [
        ['#e5a93c', 'Rated'],
        ['#60a5fa', 'Watchlist'],
        ['#34d399', 'Movie Recs'],
        ['#a78bfa', 'Movie Gems'],
        ['#fb923c', 'TV Recs'],
        ['#f472b6', 'TV Gems'],
      ];
    } else if (STATE.colorBy === 'genre') {
      items = [
        ['#60a5fa', 'Drama'],
        ['#f87171', 'Thriller'],
        ['#a78bfa', 'Sci-Fi'],
        ['#fb923c', 'Crime'],
        ['#fbbf24', 'Comedy'],
        ['#34d399', 'Animation'],
        ['#64748b', 'Other'],
      ];
    } else {
      items = [
        ['#e5a93c', '4.5★+ / Liked'],
        ['#34d399', '4.0★'],
        ['#94a3b8', '3.0–3.5★'],
        ['#f87171', '≤ 2.5★'],
        ['#60a5fa', 'Watchlist'],
        ['#475569', 'Unseen'],
      ];
    }
    el.innerHTML = items
      .map(([c, lbl]) => `<span><span class="legend-dot" style="background:${c}"></span>${U.esc(lbl)}</span>`)
      .join('');
  }

  function layoutPoints(w, h) {
    const pad = 26;
    const usableW = Math.max(10, w - pad * 2);
    const usableH = Math.max(10, h - pad * 2);
    STATE.screenPts = STATE.points.map((p) => ({
      sx: pad + ((p.x + 1) * 0.5) * usableW,
      sy: pad + ((1 - (p.y + 1) * 0.5)) * usableH,
    }));
  }

  function drawCanvas() {
    const canvas = document.getElementById('embCanvas');
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    // Subtle crosshair axes
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rect.height / 2);
    ctx.lineTo(rect.width, rect.height / 2);
    ctx.moveTo(rect.width / 2, 0);
    ctx.lineTo(rect.width / 2, rect.height);
    ctx.stroke();

    layoutPoints(rect.width, rect.height);
    const hasHighlight = STATE.selectedKey !== null || STATE.neighborKeys.size > 0;

    for (let i = 0; i < STATE.points.length; i++) {
      const p = STATE.points[i];
      const sp = STATE.screenPts[i];
      const k = pointKey(p);
      const isSelected = k === STATE.selectedKey;
      const isNeighbor = STATE.neighborKeys.has(k);
      const isHovered = i === STATE.hoveredIdx;

      let r = p.source === 'rated' ? 4.2 : 3.2;
      let alpha = hasHighlight ? 0.22 : 0.78;
      if (isNeighbor) {
        r = 5.4;
        alpha = 0.96;
      }
      if (isSelected || isHovered) {
        r = 6.8;
        alpha = 1.0;
      }

      ctx.globalAlpha = alpha;
      ctx.fillStyle = pointColor(p);
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, r, 0, Math.PI * 2);
      ctx.fill();

      if (isSelected || isHovered) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = '#f8fafc';
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }

  function scheduleDraw() {
    if (STATE.rafId) return;
    STATE.rafId = requestAnimationFrame(() => {
      STATE.rafId = 0;
      if (STATE.pendingMouse) {
        const { x, y } = STATE.pendingMouse;
        STATE.pendingMouse = null;
        hitTest(x, y);
      }
      drawCanvas();
    });
  }

  function hitTest(mx, my) {
    let bestIdx = -1;
    let bestDist = 144; // 12px radius squared
    for (let i = 0; i < STATE.screenPts.length; i++) {
      const dx = STATE.screenPts[i].sx - mx;
      const dy = STATE.screenPts[i].sy - my;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDist) {
        bestDist = d2;
        bestIdx = i;
      }
    }
    STATE.hoveredIdx = bestIdx;
    const tip = document.getElementById('embTooltip');
    if (!tip) return;
    if (bestIdx < 0) {
      tip.style.display = 'none';
      return;
    }
    const p = STATE.points[bestIdx];
    const ratingStr = p.rating != null ? `${p.rating}★${p.is_liked ? ' ♥' : ''}` : (p.vote_average ? `TMDB ${p.vote_average}` : '');
    tip.innerHTML = `
      <div style="font-weight:600;color:var(--text-primary)">${U.esc(p.title)}${p.year ? ` (${U.esc(p.year)})` : ''}</div>
      <div class="meta-line" style="margin-top:2px">${U.esc((p.genres || []).slice(0, 3).join(' · '))}</div>
      ${ratingStr ? `<div class="num" style="margin-top:3px;color:var(--accent)">${U.esc(ratingStr)}</div>` : ''}
    `;
    const canvas = document.getElementById('embCanvas');
    const rect = canvas.getBoundingClientRect();
    const left = Math.min(rect.width - 230, Math.max(8, mx + 14));
    const top = Math.min(rect.height - 80, Math.max(8, my - 12));
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
    tip.style.display = 'block';
  }

  async function loadNeighbors(params) {
    const side = document.getElementById('embNeighborsBody');
    if (!side) return;
    side.innerHTML = `<div style="color:var(--text-muted);padding:12px 0">Finding nearest semantic matches...</div>`;
    const qs = new URLSearchParams({
      dataset: STATE.dataset,
      space: STATE.space,
      k: '15',
      ...params,
    });
    try {
      const resp = await fetch(`/api/embeddings/neighbors?${qs}`);
      if (!resp.ok) throw new Error('Failed to load neighbors');
      const data = await resp.json();
      const neighbors = data.neighbors || [];
      STATE.neighborKeys = new Set(neighbors.map(pointKey));
      if (data.anchor) {
        STATE.selectedKey = pointKey(data.anchor);
      } else {
        STATE.selectedKey = null;
      }
      scheduleDraw();

      const header = data.anchor
        ? `<div style="margin-bottom:10px;padding-bottom:10px;border-bottom:1px solid var(--border-subtle)">
             <div style="font-size:11px;text-transform:uppercase;color:var(--text-muted)">Selected Title</div>
             <div style="font-weight:600;margin-top:2px">${U.esc(data.anchor.title)} ${data.anchor.year ? `(${U.esc(data.anchor.year)})` : ''}</div>
             <div class="meta-line">${U.esc((data.anchor.genres || []).slice(0, 3).join(' · '))}</div>
             <button class="btn btn-sm" style="margin-top:8px" data-open-detail="${U.esc(data.anchor.media_type || 'movie')}:${U.esc(data.anchor.tmdb_id)}">Open Details</button>
           </div>`
        : `<div style="margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid var(--border-subtle);font-size:12px;color:var(--text-secondary)">
             Semantic matches for <strong>"${U.esc(data.query || '')}"</strong>
           </div>`;

      const listHtml = neighbors.map((n) => {
        const simPct = Math.round((n.similarity || 0) * 100);
        const tag = n.rating != null ? `${n.rating}★` : (n.in_watchlist ? 'Watchlist' : (n.vote_average ? `TMDB ${n.vote_average}` : ''));
        return `
          <div class="neighbor-item">
            <div style="min-width:0">
              <div class="tbl-title-link" data-open-detail="${U.esc(n.media_type || 'movie')}:${U.esc(n.tmdb_id)}">${U.esc(n.title)} ${n.year ? `<span style="color:var(--text-muted);font-weight:400">(${U.esc(n.year)})</span>` : ''}</div>
              <div class="meta-line">${U.esc((n.genres || []).slice(0, 2).join(' · '))}${tag ? ` · ${U.esc(tag)}` : ''}</div>
            </div>
            <div class="num" style="color:var(--positive);font-size:12px;flex-shrink:0">${simPct}%</div>
          </div>
        `;
      }).join('');

      side.innerHTML = header + (listHtml || `<div style="color:var(--text-muted)">No neighbors found.</div>`);
    } catch (err) {
      side.innerHTML = `<div style="color:var(--negative)">${U.esc(err.message)}</div>`;
    }
  }

  async function loadMap() {
    const status = document.getElementById('embMetaStatus');
    if (status) status.textContent = 'Computing 2D projection...';
    STATE.selectedKey = null;
    STATE.neighborKeys.clear();
    STATE.hoveredIdx = -1;
    try {
      const qs = new URLSearchParams({
        dataset: STATE.dataset,
        space: STATE.space,
        method: STATE.method,
      });
      const resp = await fetch(`/api/embeddings/map?${qs}`);
      if (!resp.ok) throw new Error('Embeddings not ready yet.');
      const data = await resp.json();
      STATE.points = data.points || [];
      if (status) {
        const ev = Array.isArray(data.explained_variance) && data.explained_variance.length === 2
          ? ` · PCA variance ${data.explained_variance[0]}% + ${data.explained_variance[1]}%`
          : '';
        status.textContent = `${STATE.points.length} titles plotted${ev}`;
      }
      renderLegend();
      scheduleDraw();
    } catch (err) {
      STATE.points = [];
      if (status) status.textContent = err.message;
      scheduleDraw();
    }
  }

  function init() {
    if (STATE.initialized) {
      scheduleDraw();
      return;
    }
    STATE.initialized = true;

    const dsSel = document.getElementById('embDataset');
    const spSel = document.getElementById('embSpace');
    const mtSel = document.getElementById('embMethod');
    const clSel = document.getElementById('embColorBy');
    const searchInput = document.getElementById('embSearchInput');
    const searchBtn = document.getElementById('embSearchBtn');
    const clearBtn = document.getElementById('embClearBtn');
    const canvas = document.getElementById('embCanvas');

    dsSel?.addEventListener('change', () => { STATE.dataset = dsSel.value; loadMap(); });
    spSel?.addEventListener('change', () => { STATE.space = spSel.value; loadMap(); });
    mtSel?.addEventListener('change', () => { STATE.method = mtSel.value; loadMap(); });
    clSel?.addEventListener('change', () => { STATE.colorBy = clSel.value; renderLegend(); scheduleDraw(); });

    const runQuery = () => {
      const q = (searchInput?.value || '').trim();
      if (!q) return;
      loadNeighbors({ query: q });
    };
    searchBtn?.addEventListener('click', runQuery);
    searchInput?.addEventListener('keydown', (e) => { if (e.key === 'Enter') runQuery(); });
    clearBtn?.addEventListener('click', () => {
      STATE.selectedKey = null;
      STATE.neighborKeys.clear();
      if (searchInput) searchInput.value = '';
      const side = document.getElementById('embNeighborsBody');
      if (side) side.innerHTML = `<div style="color:var(--text-muted);font-size:13px">Click any point on the map or search a vibe above to inspect its nearest semantic neighbors.</div>`;
      scheduleDraw();
    });

    if (canvas) {
      canvas.addEventListener('mousemove', (e) => {
        const rect = canvas.getBoundingClientRect();
        STATE.pendingMouse = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        scheduleDraw();
      });
      canvas.addEventListener('mouseleave', () => {
        STATE.hoveredIdx = -1;
        const tip = document.getElementById('embTooltip');
        if (tip) tip.style.display = 'none';
        scheduleDraw();
      });
      canvas.addEventListener('click', () => {
        if (STATE.hoveredIdx >= 0 && STATE.points[STATE.hoveredIdx]) {
          const p = STATE.points[STATE.hoveredIdx];
          loadNeighbors({ tmdb_id: String(p.tmdb_id), media_type: p.media_type || 'movie' });
        }
      });
      if (typeof ResizeObserver !== 'undefined') {
        STATE.resizeObserver = new ResizeObserver(() => scheduleDraw());
        STATE.resizeObserver.observe(canvas.parentElement || canvas);
      }
    }

    loadMap();
  }

  window.TLEmbeddings = { init, reload: loadMap };
})();
