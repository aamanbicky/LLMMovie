/* ==========================================================================
   TasteLens — Main Application Controller
   4-space navigation · Lazy tab loading · Poster Cards & Compact Table
   ========================================================================== */

(function () {
  'use strict';

  const U = window.TLUtils;
  const M = window.TLModals;

  const STATE = {
    activeTab: 'discover',
    tasteSubtab: 'dna',
    modelMode: localStorage.getItem('tl_model_mode') || 'standard',
    viewMode: localStorage.getItem('tl_view_mode') || 'cards',
    readOnly: false,
    overview: null,

    // Discover state
    mediaType: 'movie',       // 'movie' | 'tv'
    pool: 'acclaimed',        // 'acclaimed' | 'gems' | 'live'
    discoverRows: [],
    discoverPage: 1,
    discoverMood: null,       // { query, scores }
    discoverMoodMode: false,
    discoverFiltersOpen: false,
    discoverFilters: { query: '', genre: 'all', language: 'all', runtime: 'all', decade: 'all', minScore: '0', sortBy: 'composite' },

    // Live TMDB state
    tmdbGenres: null,
    liveSelectedGenres: new Set(),
    liveRows: [],
    livePage: 1,
    liveLoading: false,

    // Watchlist state
    watchlistLoaded: false,
    watchlistRows: [],
    watchlistPage: 1,
    watchlistMood: null,
    watchlistMoodMode: false,
    watchlistFiltersOpen: false,
    watchlistFilters: { query: '', genre: 'all', language: 'all', runtime: 'all', decade: 'all', minScore: '0', sortBy: 'composite' },

    // Library state
    libraryLoaded: false,
    libraryData: null,
    libraryPage: 1,
    libraryFilters: { query: '', ratingBucket: 'all', mediaType: 'all', sortBy: 'date_desc' },

    // Taste Lab state
    tasteLabLoaded: false,
    ddInfo: null,
    errorAuditRows: null,
    probesLoaded: false,
    probes: [],

    // Keyboard focus index on current visible page
    focusedIdx: -1,
    currentPageItems: [],
  };

  const PAGE_SIZE = 24;

  function cacheKey(prefix) {
    return `${prefix}:${STATE.modelMode}`;
  }
  const POOL_CACHE = new Map();

  async function fetchJson(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
  }

  /* ---- Top Bar & Navigation ---- */
  function updateNavCounts() {
    const c = STATE.overview?.counts || {};
    const setTxt = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
    const discCount = (c.movies || 0) + (c.series || 0);
    setTxt('navCountDiscover', discCount ? String(discCount) : '');
    setTxt('navCountWatchlist', c.watchlist != null ? String(c.watchlist) : '');
    const nRated = STATE.overview?.comparison?.n_samples;
    setTxt('navCountLibrary', nRated ? String(nRated) : '');

    const pending = Number(STATE.overview?.pending_changes || 0);
    const retrainBtn = document.getElementById('topRetrainBtn');
    if (retrainBtn) {
      retrainBtn.innerHTML = `${U.svgIcon('refresh', 14)} ${pending > 0 ? `Retrain · ${pending}` : 'Retrain'}`;
    }

    const roBanner = document.getElementById('readonlyBanner');
    if (roBanner) roBanner.style.display = STATE.readOnly ? 'block' : 'none';
    const addBtn = document.getElementById('topAddBtn');
    if (addBtn) addBtn.style.display = STATE.readOnly ? 'none' : '';
    if (retrainBtn) retrainBtn.style.display = STATE.readOnly ? 'none' : '';
  }

  function switchTab(tab) {
    STATE.activeTab = tab;
    STATE.focusedIdx = -1;
    document.querySelectorAll('.nav-link[data-tab]').forEach((el) => {
      const active = el.getAttribute('data-tab') === tab;
      el.classList.toggle('active', active);
      el.setAttribute('aria-current', active ? 'page' : 'false');
    });
    document.querySelectorAll('.panel[data-panel]').forEach((el) => {
      el.classList.toggle('active', el.getAttribute('data-panel') === tab);
    });

    if (tab === 'discover') {
      ensureDiscoverLoaded();
    } else if (tab === 'watchlist') {
      ensureWatchlistLoaded();
    } else if (tab === 'library') {
      ensureLibraryLoaded();
    } else if (tab === 'tastelab') {
      ensureTasteLabLoaded();
    }
  }

  /* ---- Runtime Filter Option Labels (Media-Aware TV vs Movie) ---- */
  function updateRuntimeSelectLabels(selectId, mediaType) {
    const sel = document.getElementById(selectId);
    if (!sel) return;
    const isTv = mediaType === 'tv';
    const opts = sel.options;
    if (opts.length >= 4) {
      opts[1].textContent = isTv ? 'Short (≤ 45m / ep)' : 'Short (≤ 100m)';
      opts[2].textContent = isTv ? 'Standard (46–65m / ep)' : 'Medium (101–130m)';
      opts[3].textContent = isTv ? 'Long (> 65m / ep)' : 'Long (> 130m)';
    }
  }

  function populateFilterDropdowns(rows, genreSelId, langSelId) {
    const genres = new Set();
    const langs = new Set();
    (rows || []).forEach((r) => {
      (r.genres || []).forEach((g) => genres.add(g));
      if (r.original_language) langs.add(String(r.original_language));
    });
    const gSel = document.getElementById(genreSelId);
    if (gSel) {
      const prev = gSel.value;
      gSel.innerHTML = `<option value="all">All Genres</option>` +
        Array.from(genres).sort().map((g) => `<option value="${U.esc(g)}">${U.esc(g)}</option>`).join('');
      if (Array.from(genres).includes(prev)) gSel.value = prev;
    }
    const lSel = document.getElementById(langSelId);
    if (lSel) {
      const prev = lSel.value;
      lSel.innerHTML = `<option value="all">All Languages</option>` +
        Array.from(langs).sort().map((l) => `<option value="${U.esc(l)}">${U.esc(l.toUpperCase())}</option>`).join('');
      if (Array.from(langs).includes(prev)) lSel.value = prev;
    }
  }

  /* ---- Shared Card & Table Renderers ---- */
  function renderMediaCards(items, opts) {
    const { context, mediaType, pageOffset, useTvPercentile } = opts;
    if (!items.length) {
      return `<div class="empty-state"><h3>No matching titles</h3><p>Try widening your filters or clearing your search query.</p></div>`;
    }
    return `<div class="card-grid">${items.map((r, i) => {
      const title = r.tmdb_title || r.Name || r.title || 'Untitled';
      const year = r.release_year ?? r.Year ?? r.year ?? '';
      const mt = r.media_type || mediaType || 'movie';
      const rank = pageOffset + i + 1;
      const rtStr = U.formatRuntime(r.runtime_min, mt);
      const genreStr = (r.genres || []).slice(0, 2).join(', ');
      const metaBits = [year, rtStr, genreStr].filter(Boolean);
      const showPctl = useTvPercentile && mt === 'tv' && r.tv_percentile != null;
      const primaryScore = showPctl ? `Top ${(100 - Number(r.tv_percentile)).toFixed(0)}%` : U.formatStars(r.pred_rating);
      const drivers = U.parseDrivers(r.top_drivers).slice(0, 2);
      const driversHtml = drivers.map((d) => `<span class="${d.negative ? 'drv-neg' : 'drv-pos'}">${U.esc(d.text)}</span>`).join(' · ');
      const isFocused = STATE.focusedIdx === i;

      return `
        <article class="media-card${isFocused ? ' kbd-focused' : ''}" data-item-idx="${i}">
          <div class="card-poster-wrap" data-open-detail="${U.esc(mt)}:${U.esc(r.tmdb_id)}">
            ${r.poster_url
              ? `<img class="card-poster-img" src="${U.esc(r.poster_url)}" alt="${U.esc(title)} poster" loading="lazy" />`
              : `<div class="card-poster-fallback">${U.svgIcon('film', 28)}<span>${U.esc(title)}</span></div>`
            }
            <div class="card-rank">#${rank}</div>
            <div class="card-score-scrim">
              <div class="card-pred">${U.esc(primaryScore)}</div>
              ${r.p_elite != null ? `<div class="card-elite">${U.formatPct(r.p_elite)} elite</div>` : ''}
            </div>
          </div>
          <div class="card-body">
            <h3 class="card-title" data-open-detail="${U.esc(mt)}:${U.esc(r.tmdb_id)}">${U.esc(title)}</h3>
            <div class="meta-line">${U.esc(metaBits.join(' · '))}</div>
            <div class="ratings-inline">
              ${r.imdb_rating ? `<span>IMDb <strong>${Number(r.imdb_rating).toFixed(1)}</strong></span>` : ''}
              ${r.rt_tomatometer != null ? `<span>RT <strong>${Math.round(r.rt_tomatometer)}%</strong></span>` : ''}
              ${r.metacritic_score != null ? `<span>MC <strong>${Math.round(r.metacritic_score)}</strong></span>` : ''}
              ${!r.imdb_rating && r.vote_average ? `<span>TMDB <strong>${Number(r.vote_average).toFixed(1)}</strong></span>` : ''}
            </div>
            ${driversHtml ? `<div class="card-drivers">${driversHtml}</div>` : ''}
            ${r.because_you_loved ? `<div class="card-because" title="${U.esc(r.because_you_loved)}">Like: ${U.esc(r.because_you_loved)}</div>` : ''}
          </div>
          <div class="card-actions">
            <div class="card-actions-left">
              <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Watch Trailer (P)" data-action="trailer" data-idx="${i}">${U.svgIcon('play', 14)}</button>
              <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Rate Title (H)" data-action="rate" data-idx="${i}">${U.svgIcon('star', 14)}</button>
              ${context === 'watchlist'
                ? `<button type="button" class="btn btn-sm btn-ghost btn-icon" title="Remove from Watchlist" data-action="remove_wl" data-idx="${i}">${U.svgIcon('trash', 14)}</button>`
                : `<button type="button" class="btn btn-sm btn-ghost btn-icon" title="Add to Watchlist (W)" data-action="add_wl" data-idx="${i}">${U.svgIcon('bookmark', 14)}</button>`
              }
            </div>
            <div class="card-actions-right">
              <button type="button" class="btn btn-sm btn-ghost btn-icon btn-danger" title="Dismiss (X)" data-action="dismiss" data-idx="${i}">${U.svgIcon('x', 14)}</button>
            </div>
          </div>
        </article>
      `;
    }).join('')}</div>`;
  }

  function renderMediaTable(items, opts) {
    const { context, mediaType, pageOffset, useTvPercentile } = opts;
    if (!items.length) {
      return `<div class="empty-state"><h3>No matching titles</h3><p>Try widening your filters or clearing your search query.</p></div>`;
    }
    const isTv = mediaType === 'tv';
    return `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Title</th>
              <th>${useTvPercentile && isTv ? 'TV Pctl' : 'Pred ★'}</th>
              <th>P(Elite)</th>
              <th>Critics / Crowd</th>
              <th>Top Drivers</th>
              <th style="text-align:right">Actions</th>
            </tr>
          </thead>
          <tbody>
            ${items.map((r, i) => {
              const title = r.tmdb_title || r.Name || r.title || 'Untitled';
              const year = r.release_year ?? r.Year ?? r.year ?? '';
              const mt = r.media_type || mediaType || 'movie';
              const rank = pageOffset + i + 1;
              const rtStr = U.formatRuntime(r.runtime_min, mt);
              const sub = [year, rtStr, (r.genres || []).slice(0, 3).join(', '), (r.directors || []).slice(0, 1).join('')].filter(Boolean).join(' · ');
              const showPctl = useTvPercentile && mt === 'tv' && r.tv_percentile != null;
              const primaryScore = showPctl ? `${Number(r.tv_percentile).toFixed(0)}%` : U.formatStars(r.pred_rating);
              const scores = [
                r.imdb_rating ? `IMDb ${Number(r.imdb_rating).toFixed(1)}` : '',
                r.rt_tomatometer != null ? `RT ${Math.round(r.rt_tomatometer)}%` : '',
                r.metacritic_score != null ? `MC ${Math.round(r.metacritic_score)}` : '',
                !r.imdb_rating && r.vote_average ? `TMDB ${Number(r.vote_average).toFixed(1)}` : '',
              ].filter(Boolean).join(' · ');
              const drivers = U.parseDrivers(r.top_drivers).slice(0, 3)
                .map((d) => `<span class="${d.negative ? 'drv-neg' : 'drv-pos'}">${U.esc(d.text)}</span>`).join(' · ');
              const isFocused = STATE.focusedIdx === i;

              return `
                <tr class="${isFocused ? 'kbd-focused' : ''}" data-item-idx="${i}">
                  <td class="num" style="color:var(--text-muted)">${rank}</td>
                  <td>
                    <div class="tbl-title-cell">
                      ${r.poster_url ? `<img class="tbl-thumb" src="${U.esc(r.poster_url)}" alt="" loading="lazy" />` : ''}
                      <div>
                        <div class="tbl-title-link" data-open-detail="${U.esc(mt)}:${U.esc(r.tmdb_id)}">${U.esc(title)}</div>
                        <div class="tbl-sub">${U.esc(sub)}</div>
                      </div>
                    </div>
                  </td>
                  <td class="num" style="color:var(--accent);font-weight:600">${U.esc(primaryScore)}</td>
                  <td class="num" style="color:var(--positive)">${U.formatPct(r.p_elite)}</td>
                  <td class="num" style="color:var(--text-secondary);font-size:12px">${U.esc(scores || '—')}</td>
                  <td style="font-size:12px;max-width:280px">${drivers || '—'}</td>
                  <td>
                    <div class="tbl-actions">
                      <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Trailer" data-action="trailer" data-idx="${i}">${U.svgIcon('play', 14)}</button>
                      <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Rate" data-action="rate" data-idx="${i}">${U.svgIcon('star', 14)}</button>
                      ${context === 'watchlist'
                        ? `<button type="button" class="btn btn-sm btn-ghost btn-icon" title="Remove" data-action="remove_wl" data-idx="${i}">${U.svgIcon('trash', 14)}</button>`
                        : `<button type="button" class="btn btn-sm btn-ghost btn-icon" title="Watchlist" data-action="add_wl" data-idx="${i}">${U.svgIcon('bookmark', 14)}</button>`
                      }
                      <button type="button" class="btn btn-sm btn-ghost btn-icon btn-danger" title="Dismiss" data-action="dismiss" data-idx="${i}">${U.svgIcon('x', 14)}</button>
                    </div>
                  </td>
                </tr>
              `;
            }).join('')}
          </tbody>
        </table>
      </div>
    `;
  }

  function renderPaginationBar(pg, onPageChange) {
    if (pg.total <= pg.pageSize) return '';
    return `
      <div class="pagination">
        <span>Showing <strong class="num">${pg.start}–${pg.end}</strong> of <strong class="num">${pg.total}</strong></span>
        <div class="pagination-controls">
          <button type="button" class="btn btn-sm" data-pg-prev ${pg.page <= 1 ? 'disabled' : ''}>Prev</button>
          <span class="num" style="padding:0 8px">Page ${pg.page} / ${pg.totalPages}</span>
          <button type="button" class="btn btn-sm" data-pg-next ${pg.page >= pg.totalPages ? 'disabled' : ''}>Next</button>
        </div>
      </div>
    `;
  }

  function wireItemActions(container, items, context, defaultMt) {
    container.querySelectorAll('[data-action]').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const action = btn.getAttribute('data-action');
        const idx = Number(btn.getAttribute('data-idx'));
        const item = items[idx];
        if (!item) return;
        const mt = item.media_type || defaultMt || 'movie';
        const title = item.tmdb_title || item.Name || item.title || 'Title';

        if (action === 'trailer') {
          M.openTrailer(mt, item.tmdb_id, title);
        } else if (action === 'rate') {
          M.openRatePopover({ ...item, media_type: mt }, btn, () => reloadActive());
        } else if (action === 'dismiss') {
          M.openDismissPopover({ ...item, media_type: mt }, btn, () => removeItemLocally(item, context));
        } else if (action === 'add_wl') {
          if (STATE.readOnly) { M.showToast('Read-only demo mode.'); return; }
          await fetch('/api/watchlist', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              tmdb_id: item.tmdb_id,
              media_type: mt,
              name: title,
              year: item.release_year ?? item.Year ?? item.year ?? null,
              pred_rating: item.pred_rating ?? null,
              p_elite: item.p_elite ?? null,
              composite_score: item.composite_score ?? null,
              vote_average: item.vote_average ?? null,
              genres: item.genres || [],
              directors: item.directors || [],
              original_language: item.original_language || '',
              top_drivers: item.top_drivers || '',
            }),
          });
          M.showToast(`Added "${title}" to Watchlist`);
          STATE.watchlistLoaded = false;
          removeItemLocally(item, context);
          onMutation();
        } else if (action === 'remove_wl') {
          if (STATE.readOnly) { M.showToast('Read-only demo mode.'); return; }
          await fetch(`/api/watchlist/${encodeURIComponent(mt)}/${encodeURIComponent(item.tmdb_id)}`, { method: 'DELETE' });
          M.showToast(`Removed "${title}" from Watchlist`);
          removeItemLocally(item, 'watchlist');
          onMutation();
        }
      });
    });
  }

  function removeItemLocally(item, context) {
    const tid = Number(item.tmdb_id);
    if (context === 'watchlist') {
      STATE.watchlistRows = STATE.watchlistRows.filter((r) => Number(r.tmdb_id) !== tid);
      renderWatchlist();
    } else if (context === 'live') {
      STATE.liveRows = STATE.liveRows.filter((r) => Number(r.tmdb_id) !== tid);
      renderDiscover();
    } else {
      STATE.discoverRows = STATE.discoverRows.filter((r) => Number(r.tmdb_id) !== tid);
      renderDiscover();
    }
  }

  /* ---- Discover Tab ---- */
  async function ensureDiscoverLoaded() {
    updateRuntimeSelectLabels('discFilterRuntime', STATE.mediaType);
    const liveBar = document.getElementById('liveTmdbBar');
    if (liveBar) liveBar.style.display = STATE.pool === 'live' ? 'block' : 'none';

    if (STATE.pool === 'live') {
      await ensureTmdbGenres();
      if (!STATE.liveRows.length) await fetchLiveTmdb(true);
      else renderDiscover();
      return;
    }

    const endpoint = STATE.mediaType === 'tv' ? '/api/series' : '/api/movies';
    const key = cacheKey(`${endpoint}:${STATE.pool}`);
    if (POOL_CACHE.has(key)) {
      STATE.discoverRows = POOL_CACHE.get(key);
      populateFilterDropdowns(STATE.discoverRows, 'discFilterGenre', 'discFilterLang');
      renderDiscover();
      return;
    }

    const container = document.getElementById('discoverContent');
    if (container) container.innerHTML = `<div class="skeleton-grid">${'<div class="skeleton-card"></div>'.repeat(8)}</div>`;
    try {
      const rows = await fetchJson(`${endpoint}?mode=${encodeURIComponent(STATE.pool)}&model_mode=${encodeURIComponent(STATE.modelMode)}`);
      POOL_CACHE.set(key, rows);
      STATE.discoverRows = rows;
      populateFilterDropdowns(rows, 'discFilterGenre', 'discFilterLang');
      renderDiscover();
    } catch (err) {
      if (container) container.innerHTML = `<div class="empty-state"><h3>Could not load recommendations</h3><p>${U.esc(err.message)}</p></div>`;
    }
  }

  function getDiscoverFiltered() {
    const src = STATE.pool === 'live' ? STATE.liveRows : STATE.discoverRows;
    return U.filterCatalogRows(src, {
      ...STATE.discoverFilters,
      mediaType: STATE.mediaType,
      moodScores: STATE.discoverMood ? STATE.discoverMood.scores : null,
    });
  }

  function countActiveFilters(f) {
    let n = 0;
    if (f.genre !== 'all') n++;
    if (f.language !== 'all') n++;
    if (f.runtime !== 'all') n++;
    if (f.decade !== 'all') n++;
    if (Number(f.minScore) > 0) n++;
    return n;
  }

  function renderDiscover() {
    const container = document.getElementById('discoverContent');
    const metaEl = document.getElementById('discoverMeta');
    const filterBtn = document.getElementById('discFiltersToggle');
    if (!container) return;

    const activeCount = countActiveFilters(STATE.discoverFilters);
    if (filterBtn) {
      filterBtn.innerHTML = `${U.svgIcon('sliders', 14)} Filters${activeCount ? ` · ${activeCount}` : ''}`;
      filterBtn.classList.toggle('btn-active', STATE.discoverFiltersOpen || activeCount > 0);
    }

    const filtered = getDiscoverFiltered();
    const pg = U.paginateRows(filtered, STATE.discoverPage, PAGE_SIZE);
    STATE.discoverPage = pg.page;
    STATE.currentPageItems = pg.items;

    const nTvTrain = Number(STATE.overview?.comparison?.n_tv_train || 0);
    const useTvPercentile = STATE.mediaType === 'tv' && nTvTrain < 100;

    if (metaEl) {
      const poolLabel = STATE.pool === 'gems' ? 'Hidden Gems' : (STATE.pool === 'live' ? 'Live TMDB Discovery' : 'Acclaimed');
      const mediaLabel = STATE.mediaType === 'tv' ? 'TV Series' : 'Movies';
      const moodTag = STATE.discoverMood
        ? ` · Ranked by mood <strong>"${U.esc(STATE.discoverMood.query)}"</strong> <button type="button" class="btn btn-sm btn-ghost" id="clearDiscMoodBtn" style="height:22px;padding:0 6px">Clear</button>`
        : '';
      metaEl.innerHTML = `
        <div><strong>${pg.total}</strong> ${mediaLabel} · ${poolLabel}${useTvPercentile ? ' · Ranked by within-TV percentile' : ''}${moodTag}</div>
        <div style="font-size:12px;color:var(--text-muted)">Click any title for full ML breakdown & trailer</div>
      `;
      document.getElementById('clearDiscMoodBtn')?.addEventListener('click', () => {
        STATE.discoverMood = null;
        renderDiscover();
      });
    }

    const opts = {
      context: STATE.pool === 'live' ? 'live' : 'discover',
      mediaType: STATE.mediaType,
      pageOffset: (pg.page - 1) * pg.pageSize,
      useTvPercentile,
    };
    const bodyHtml = STATE.viewMode === 'table' ? renderMediaTable(pg.items, opts) : renderMediaCards(pg.items, opts);
    const liveMoreHtml = STATE.pool === 'live' && STATE.liveRows.length
      ? `<div style="text-align:center;margin-top:18px"><button type="button" class="btn" id="liveLoadMoreBtn" ${STATE.liveLoading ? 'disabled' : ''}>${STATE.liveLoading ? 'Scoring next batch...' : 'Load & Score More from TMDB'}</button></div>`
      : '';
    container.innerHTML = bodyHtml + renderPaginationBar(pg) + liveMoreHtml;

    wireItemActions(container, pg.items, opts.context, STATE.mediaType);
    container.querySelector('[data-pg-prev]')?.addEventListener('click', () => { STATE.discoverPage--; renderDiscover(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
    container.querySelector('[data-pg-next]')?.addEventListener('click', () => { STATE.discoverPage++; renderDiscover(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
    document.getElementById('liveLoadMoreBtn')?.addEventListener('click', () => fetchLiveTmdb(false));
  }

  /* ---- Live TMDB Genre Discovery ---- */
  async function ensureTmdbGenres() {
    if (!STATE.tmdbGenres) {
      try {
        STATE.tmdbGenres = await fetchJson('/api/tmdb/genres');
      } catch (_) {
        STATE.tmdbGenres = { movie: [], tv: [] };
      }
    }
    const wrap = document.getElementById('liveGenreButtons');
    if (!wrap) return;
    const list = STATE.tmdbGenres[STATE.mediaType] || [];
    wrap.innerHTML = list.map((g) => `
      <button type="button" class="genre-toggle${STATE.liveSelectedGenres.has(g.id) ? ' active' : ''}" data-gid="${g.id}">${U.esc(g.name)}</button>
    `).join('');
    wrap.querySelectorAll('[data-gid]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const gid = Number(btn.getAttribute('data-gid'));
        if (STATE.liveSelectedGenres.has(gid)) STATE.liveSelectedGenres.delete(gid);
        else STATE.liveSelectedGenres.add(gid);
        btn.classList.toggle('active', STATE.liveSelectedGenres.has(gid));
      });
    });
  }

  async function fetchLiveTmdb(reset) {
    if (STATE.liveLoading) return;
    STATE.liveLoading = true;
    if (reset) {
      STATE.livePage = 1;
      STATE.liveRows = [];
      const container = document.getElementById('discoverContent');
      if (container) container.innerHTML = `<div class="skeleton-grid">${'<div class="skeleton-card"></div>'.repeat(8)}</div>`;
    } else {
      STATE.livePage += 1;
      renderDiscover();
    }
    const minRating = document.getElementById('liveMinRating')?.value || '6.8';
    const minVotes = document.getElementById('liveMinVotes')?.value || '100';
    const sortBy = document.getElementById('liveSortBy')?.value || 'popularity.desc';
    const qs = new URLSearchParams({
      media_type: STATE.mediaType,
      genres: Array.from(STATE.liveSelectedGenres).join(','),
      min_rating: minRating,
      min_votes: minVotes,
      sort_by: sortBy,
      page: String(STATE.livePage),
      limit: '12',
      model_mode: STATE.modelMode,
    });
    try {
      const batch = await fetchJson(`/api/tmdb/discover?${qs}`);
      const seen = new Set(STATE.liveRows.map((x) => Number(x.tmdb_id)));
      batch.forEach((item) => {
        if (!seen.has(Number(item.tmdb_id))) {
          seen.add(Number(item.tmdb_id));
          STATE.liveRows.push(item);
        }
      });
      populateFilterDropdowns(STATE.liveRows, 'discFilterGenre', 'discFilterLang');
    } catch (err) {
      M.showToast(`Live TMDB error: ${err.message}`);
    } finally {
      STATE.liveLoading = false;
      renderDiscover();
    }
  }

  /* ---- Watchlist Tab ---- */
  async function ensureWatchlistLoaded() {
    if (STATE.watchlistLoaded) {
      renderWatchlist();
      return;
    }
    const container = document.getElementById('watchlistContent');
    if (container) container.innerHTML = `<div class="skeleton-grid">${'<div class="skeleton-card"></div>'.repeat(8)}</div>`;
    try {
      STATE.watchlistRows = await fetchJson(`/api/watchlist?model_mode=${encodeURIComponent(STATE.modelMode)}`);
      STATE.watchlistLoaded = true;
      populateFilterDropdowns(STATE.watchlistRows, 'wlFilterGenre', 'wlFilterLang');
      renderWatchlist();
    } catch (err) {
      if (container) container.innerHTML = `<div class="empty-state"><h3>Could not load watchlist</h3><p>${U.esc(err.message)}</p></div>`;
    }
  }

  function getWatchlistFiltered() {
    return U.filterCatalogRows(STATE.watchlistRows, {
      ...STATE.watchlistFilters,
      mediaType: 'movie',
      moodScores: STATE.watchlistMood ? STATE.watchlistMood.scores : null,
    });
  }

  function renderWatchlist() {
    const container = document.getElementById('watchlistContent');
    const metaEl = document.getElementById('watchlistMeta');
    const filterBtn = document.getElementById('wlFiltersToggle');
    if (!container) return;

    const activeCount = countActiveFilters(STATE.watchlistFilters);
    if (filterBtn) {
      filterBtn.innerHTML = `${U.svgIcon('sliders', 14)} Filters${activeCount ? ` · ${activeCount}` : ''}`;
      filterBtn.classList.toggle('btn-active', STATE.watchlistFiltersOpen || activeCount > 0);
    }

    const filtered = getWatchlistFiltered();
    const pg = U.paginateRows(filtered, STATE.watchlistPage, PAGE_SIZE);
    STATE.watchlistPage = pg.page;
    STATE.currentPageItems = pg.items;

    if (metaEl) {
      const moodTag = STATE.watchlistMood
        ? ` · Ranked by mood <strong>"${U.esc(STATE.watchlistMood.query)}"</strong> <button type="button" class="btn btn-sm btn-ghost" id="clearWlMoodBtn" style="height:22px;padding:0 6px">Clear</button>`
        : '';
      metaEl.innerHTML = `<div><strong>${pg.total}</strong> Watchlist titles ranked by your predicted enjoyment${moodTag}</div>`;
      document.getElementById('clearWlMoodBtn')?.addEventListener('click', () => {
        STATE.watchlistMood = null;
        renderWatchlist();
      });
    }

    const opts = {
      context: 'watchlist',
      mediaType: 'movie',
      pageOffset: (pg.page - 1) * pg.pageSize,
      useTvPercentile: false,
    };
    const bodyHtml = STATE.viewMode === 'table' ? renderMediaTable(pg.items, opts) : renderMediaCards(pg.items, opts);
    container.innerHTML = bodyHtml + renderPaginationBar(pg);
    wireItemActions(container, pg.items, 'watchlist', 'movie');
    container.querySelector('[data-pg-prev]')?.addEventListener('click', () => { STATE.watchlistPage--; renderWatchlist(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
    container.querySelector('[data-pg-next]')?.addEventListener('click', () => { STATE.watchlistPage++; renderWatchlist(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
  }

  /* ---- Library Tab (My Rated Films & TV) ---- */
  async function ensureLibraryLoaded() {
    if (STATE.libraryLoaded) {
      renderLibrary();
      return;
    }
    const container = document.getElementById('libraryContent');
    if (container) container.innerHTML = `<div class="skeleton-grid">${'<div class="skeleton-card"></div>'.repeat(8)}</div>`;
    try {
      STATE.libraryData = await fetchJson('/api/rated');
      STATE.libraryLoaded = true;
      renderLibrary();
    } catch (err) {
      if (container) container.innerHTML = `<div class="empty-state"><h3>Could not load rated library</h3><p>${U.esc(err.message)}</p></div>`;
    }
  }

  function renderLibrary() {
    const statsEl = document.getElementById('libraryStats');
    const insightsEl = document.getElementById('libraryInsights');
    const container = document.getElementById('libraryContent');
    if (!STATE.libraryData || !container) return;

    const st = STATE.libraryData.stats || {};
    if (statsEl) {
      statsEl.innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Rated Titles</div><div class="kpi-value">${st.total ?? 0}</div><div class="kpi-sub">Movies & TV shows</div></div>
        <div class="kpi-card"><div class="kpi-label">Average Rating</div><div class="kpi-value" style="color:var(--accent)">${st.avg_rating != null ? `${st.avg_rating}★` : '—'}</div><div class="kpi-sub">Personal baseline</div></div>
        <div class="kpi-card"><div class="kpi-label">Elite Favorites</div><div class="kpi-value" style="color:var(--positive)">${st.elite_count ?? 0}</div><div class="kpi-sub">4.5★+ or Liked</div></div>
        <div class="kpi-card"><div class="kpi-label">Liked Hearts</div><div class="kpi-value">${st.liked_count ?? 0}</div><div class="kpi-sub">Explicitly hearted</div></div>
      `;
    }

    if (insightsEl) {
      const activeQ = STATE.libraryFilters.query.trim().toLowerCase();
      const renderBucket = (title, list) => `
        <div class="insight-block">
          <h4 class="insight-title">${U.esc(title)}</h4>
          <div class="insight-list">
            ${(list || []).slice(0, 5).map((x) => {
              const isAct = activeQ === x.name.toLowerCase();
              return `
                <button type="button" class="insight-item${isAct ? ' active' : ''}" data-lib-filter="${U.esc(x.name)}">
                  <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${U.esc(x.name)}</span>
                  <span class="insight-stat">${x.avg_rating}★ · ${x.count}</span>
                </button>
              `;
            }).join('') || `<div style="font-size:12px;color:var(--text-muted)">Not enough data yet</div>`}
          </div>
        </div>
      `;
      insightsEl.innerHTML =
        renderBucket('Top Directors', st.top_directors) +
        renderBucket('Top Cinematographers', st.top_cinematographers) +
        renderBucket('Top Composers', st.top_composers) +
        renderBucket('Top Genres', st.top_genres);

      insightsEl.querySelectorAll('[data-lib-filter]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const val = btn.getAttribute('data-lib-filter') || '';
          const next = STATE.libraryFilters.query.trim().toLowerCase() === val.toLowerCase() ? '' : val;
          STATE.libraryFilters.query = next;
          STATE.libraryPage = 1;
          const inp = document.getElementById('libSearchInput');
          if (inp) inp.value = next;
          renderLibrary();
        });
      });
    }

    const filtered = U.filterRatedItems(STATE.libraryData.items || [], STATE.libraryFilters);
    const pg = U.paginateRows(filtered, STATE.libraryPage, 30);
    STATE.libraryPage = pg.page;

    const metaEl = document.getElementById('libraryMeta');
    if (metaEl) {
      metaEl.innerHTML = `<div>Showing <strong>${pg.total}</strong> rated titles${STATE.libraryFilters.query ? ` matching <strong>"${U.esc(STATE.libraryFilters.query)}"</strong>` : ''}</div>`;
    }

    if (!pg.items.length) {
      container.innerHTML = `<div class="empty-state"><h3>No rated titles match</h3><p>Clear your search or filter to see your full library.</p></div>`;
      return;
    }

    container.innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Title</th>
              <th>Your Rating</th>
              <th>Logged</th>
              <th>IMDb / RT / MC</th>
              <th>Crew</th>
              <th style="text-align:right">Actions</th>
            </tr>
          </thead>
          <tbody>
            ${pg.items.map((it, idx) => {
              const crew = [
                ...(it.directors || []).slice(0, 1),
                ...(it.cinematographers || []).slice(0, 1).map((c) => `DP: ${c}`),
                ...(it.composers || []).slice(0, 1).map((c) => `Score: ${c}`),
              ].filter(Boolean).join(' · ');
              const ext = [
                it.imdb_rating ? `IMDb ${Number(it.imdb_rating).toFixed(1)}` : '',
                it.rt_tomatometer != null ? `RT ${Math.round(it.rt_tomatometer)}%` : '',
                it.metacritic_score != null ? `MC ${Math.round(it.metacritic_score)}` : '',
              ].filter(Boolean).join(' · ');
              return `
                <tr>
                  <td>
                    <div class="tbl-title-cell">
                      ${it.poster_url ? `<img class="tbl-thumb" src="${U.esc(it.poster_url)}" alt="" loading="lazy" />` : ''}
                      <div>
                        <div class="tbl-title-link" data-open-detail="${U.esc(it.media_type)}:${U.esc(it.tmdb_id)}">${U.esc(it.title)}</div>
                        <div class="tbl-sub">${U.esc([it.year, it.media_type === 'tv' ? 'TV' : 'Film', (it.genres || []).slice(0, 3).join(', ')].filter(Boolean).join(' · '))}</div>
                      </div>
                    </div>
                  </td>
                  <td class="num" style="color:var(--accent);font-weight:600">${it.rating != null ? `${it.rating}★` : '—'}${it.is_liked ? ' <span style="color:var(--negative)">♥</span>' : ''}</td>
                  <td class="num" style="color:var(--text-muted);font-size:12px">${U.esc(it.date || '—')}</td>
                  <td class="num" style="color:var(--text-secondary);font-size:12px">${U.esc(ext || '—')}</td>
                  <td style="font-size:12px;color:var(--text-secondary);max-width:240px">${U.esc(crew || '—')}</td>
                  <td>
                    <div class="tbl-actions">
                      <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Edit Rating" data-lib-rate="${idx}">${U.svgIcon('star', 14)}</button>
                      <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Trailer" data-lib-trailer="${idx}">${U.svgIcon('play', 14)}</button>
                    </div>
                  </td>
                </tr>
              `;
            }).join('')}
          </tbody>
        </table>
      </div>
      ${renderPaginationBar(pg)}
    `;

    container.querySelectorAll('[data-lib-rate]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const it = pg.items[Number(btn.getAttribute('data-lib-rate'))];
        M.openRatePopover(it, btn, () => { STATE.libraryLoaded = false; ensureLibraryLoaded(); });
      });
    });
    container.querySelectorAll('[data-lib-trailer]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const it = pg.items[Number(btn.getAttribute('data-lib-trailer'))];
        M.openTrailer(it.media_type || 'movie', it.tmdb_id, it.title);
      });
    });
    container.querySelector('[data-pg-prev]')?.addEventListener('click', () => { STATE.libraryPage--; renderLibrary(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
    container.querySelector('[data-pg-next]')?.addEventListener('click', () => { STATE.libraryPage++; renderLibrary(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
  }

  /* ---- Taste Lab Tab ---- */
  function switchTasteSubtab(sub) {
    STATE.tasteSubtab = sub;
    document.querySelectorAll('[data-taste-subtab]').forEach((b) => {
      b.classList.toggle('active', b.getAttribute('data-taste-subtab') === sub);
    });
    document.querySelectorAll('[data-taste-panel]').forEach((p) => {
      p.classList.toggle('active', p.getAttribute('data-taste-panel') === sub);
    });
    if (sub === 'dna') {
      window.TLTasteDNA?.load(false);
    } else if (sub === 'overview') {
      renderTasteOverview();
    } else if (sub === 'embeddings') {
      window.TLEmbeddings?.init();
    } else if (sub === 'audit') {
      loadErrorAudit();
    } else if (sub === 'probes') {
      loadProbes();
    }
  }

  async function ensureTasteLabLoaded() {
    if (!STATE.tasteLabLoaded) {
      try {
        STATE.ddInfo = await fetchJson('/api/datadriven/info');
        STATE.tasteLabLoaded = true;
      } catch (_) {
        STATE.ddInfo = {};
      }
    }
    renderTasteOverview();
    if (STATE.tasteSubtab === 'dna') window.TLTasteDNA?.load(false);
    if (STATE.tasteSubtab === 'embeddings') window.TLEmbeddings?.init();
    if (STATE.tasteSubtab === 'audit') loadErrorAudit();
    if (STATE.tasteSubtab === 'probes') loadProbes();
  }

  function renderTasteOverview() {
    const comp = STATE.overview?.comparison || {};
    const drivers = STATE.overview?.taste_drivers || {};
    const plotsPrefix = STATE.overview?.plots_prefix || '/plots/';
    const regWinner = (comp.regression_models || []).find((m) => m.name === comp.winner_regressor) || (comp.regression_models || [])[0];
    const clfWinner = (comp.classification_models || []).find((m) => m.name === comp.winner_classifier) || (comp.classification_models || [])[0];

    const kpiEl = document.getElementById('tasteKpis');
    if (kpiEl) {
      const ho = regWinner?.holdout_2026 || {};
      const biasNote = ho.rmse_bias_adjusted != null ? `Bias-adj: ${Number(ho.rmse_bias_adjusted).toFixed(3)}` : `n=${comp.n_live_2026 ?? 0} live`;
      kpiEl.innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Training Corpus</div><div class="kpi-value">${comp.n_samples ?? '—'}</div><div class="kpi-sub">${comp.n_tv_train ?? 0} TV · ${comp.n_live_2026 ?? 0} live 2026</div></div>
        <div class="kpi-card"><div class="kpi-label">CV Spearman <span style="text-transform:none">ρ</span></div><div class="kpi-value" style="color:var(--accent)">${regWinner ? Number(regWinner.cv.spearman_rho).toFixed(3) : '—'}</div><div class="kpi-sub">CV RMSE ${regWinner ? Number(regWinner.cv.rmse).toFixed(3) : '—'}</div></div>
        <div class="kpi-card"><div class="kpi-label">2026 Holdout <span style="text-transform:none">ρ</span></div><div class="kpi-value" style="color:var(--positive)">${ho.spearman_rho != null ? Number(ho.spearman_rho).toFixed(3) : '—'}</div><div class="kpi-sub">${U.esc(biasNote)}</div></div>
        <div class="kpi-card"><div class="kpi-label">Elite ROC-AUC</div><div class="kpi-value">${clfWinner ? Number(clfWinner.cv.roc_auc).toFixed(3) : '—'}</div><div class="kpi-sub">Precision@20 ${clfWinner ? Number(clfWinner.cv.precision_at_20).toFixed(2) : '—'}</div></div>
      `;
    }

    const drvEl = document.getElementById('tasteDriversBox');
    if (drvEl) {
      const pos = (drivers.positive || []).slice(0, 8);
      const neg = (drivers.negative || []).slice(0, 8);
      const maxVal = Math.max(...pos.map((d) => Math.abs(d.importance)), ...neg.map((d) => Math.abs(d.importance)), 0.05);
      const renderList = (list, isNeg) => list.map((d) => {
        const pct = Math.min(100, Math.round((Math.abs(d.importance) / maxVal) * 100));
        return `
          <div class="driver-bar-row">
            <span>${U.esc(d.feature)}</span>
            <div class="bar-track"><div class="bar-fill ${isNeg ? 'neg' : 'pos'}" style="width:${pct}%"></div></div>
            <span class="num" style="text-align:right;color:${isNeg ? 'var(--negative)' : 'var(--positive)'}">${d.importance > 0 ? '+' : ''}${Number(d.importance).toFixed(3)}</span>
          </div>
        `;
      }).join('') || `<div style="color:var(--text-muted)">No driver data yet.</div>`;
      drvEl.innerHTML = `
        <div class="surface-card" style="margin-bottom:0">
          <h3>Top Positive Taste Drivers</h3>
          ${renderList(pos, false)}
        </div>
        <div class="surface-card" style="margin-bottom:0">
          <h3>Top Negative Taste Drags</h3>
          ${renderList(neg, true)}
        </div>
      `;
    }

    const clustersEl = document.getElementById('tasteClustersBox');
    const cdata = STATE.ddInfo?.clusters || {};
    if (clustersEl) {
      const clusters = cdata.clusters || [];
      if (!clusters.length) {
        clustersEl.innerHTML = `<p class="muted">Retrain the model to populate learned taste clusters from your watch history.</p>`;
      } else {
        clustersEl.innerHTML = `
          <div class="cluster-grid">
            ${clusters.map((cl) => `
              <div class="cluster-card">
                <div class="cluster-head">
                  <div class="cluster-title">${U.esc(cl.label)}</div>
                  <div class="num" style="font-size:12px;color:var(--text-muted)">${cl.model_weight != null ? Number(cl.model_weight).toFixed(3) : ''}</div>
                </div>
                <div class="meta-line">${cl.count} beloved titles · avg ${cl.avg_rating}★</div>
                <ul class="cluster-films">
                  ${(cl.top_films || []).slice(0, 4).map((f) => `<li>${U.esc(f)}</li>`).join('')}
                </ul>
              </div>
            `).join('')}
          </div>
        `;
      }
    }

    const plotsEl = document.getElementById('tastePlotsBox');
    if (plotsEl) {
      const ts = Date.now();
      const rawPrefix = STATE.overview?.plots_prefix || '';
      const base = rawPrefix.startsWith('/plots/') ? rawPrefix : `/plots/${rawPrefix}`;
      const imgs = [
        ['Model Benchmark Comparison', `${base}model_comparison.png?t=${ts}`],
        ['Predicted vs. Actual Ratings', `${base}pred_vs_actual.png?t=${ts}`],
        ['Elite Calibration Curve', `${base}calibration_curve.png?t=${ts}`],
        ['Global Feature Importance', `${base}feature_importance.png?t=${ts}`],
      ];
      plotsEl.innerHTML = imgs.map(([title, src]) => `
        <div class="plot-card">
          <h4>${U.esc(title)}</h4>
          <img src="${U.esc(src)}" alt="${U.esc(title)}" loading="lazy" onerror="this.outerHTML='<div style=\\'padding:28px 12px;text-align:center;font-size:12px;color:var(--text-muted);background:var(--bg-canvas);border-radius:6px\\'>Run Retrain to generate this diagnostic chart.</div>'" />
        </div>
      `).join('');
    }

    const modeSel = document.getElementById('tasteModelModeSelect');
    if (modeSel) {
      modeSel.value = STATE.modelMode;
      const ddOpt = modeSel.querySelector('option[value="datadriven"]');
      if (ddOpt) ddOpt.disabled = !STATE.overview?.datadriven_ready;
    }
  }

  async function loadErrorAudit() {
    const el = document.getElementById('errorAuditBody');
    if (!el) return;
    el.innerHTML = `<div style="color:var(--text-muted);padding:16px 0">Loading prediction error audit...</div>`;
    try {
      const rows = await fetchJson(`/api/error-audit?model_mode=${encodeURIComponent(STATE.modelMode)}`);
      if (!rows.length) {
        el.innerHTML = `<div class="empty-state"><h3>No error audit data</h3><p>Run diagnostics during retraining to generate error audits.</p></div>`;
        return;
      }
      el.innerHTML = `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Title</th>
                <th>Actual ★</th>
                <th>Predicted ★</th>
                <th>Residual</th>
                <th>TMDB</th>
              </tr>
            </thead>
            <tbody>
              ${rows.slice(0, 40).map((r) => {
                const res = Number(r.residual ?? ((r.Rating || 0) - (r.oof_pred || 0)));
                const linkAttr = r.tmdb_id ? `data-open-detail="${U.esc(r.media_type || 'movie')}:${U.esc(r.tmdb_id)}"` : '';
                return `
                  <tr>
                    <td><span class="${r.tmdb_id ? 'tbl-title-link' : ''}" ${linkAttr}>${U.esc(r.Name)}</span> <span style="color:var(--text-muted)">(${U.esc(r.Year || '')})</span></td>
                    <td class="num" style="color:var(--accent)">${Number(r.Rating).toFixed(1)}★</td>
                    <td class="num">${Number(r.oof_pred ?? r.pred_rating ?? 0).toFixed(2)}★</td>
                    <td class="num" style="color:${res >= 0 ? 'var(--positive)' : 'var(--negative)'}">${res >= 0 ? '+' : ''}${res.toFixed(2)}</td>
                    <td class="num" style="color:var(--text-secondary)">${r.vote_average != null ? Number(r.vote_average).toFixed(1) : '—'}</td>
                  </tr>
                `;
              }).join('')}
            </tbody>
          </table>
        </div>
      `;
    } catch (err) {
      el.innerHTML = `<div style="color:var(--negative)">${U.esc(err.message)}</div>`;
    }
  }

  async function loadProbes() {
    const el = document.getElementById('probesEditorBody');
    if (!el) return;
    try {
      const data = await fetchJson('/api/probes');
      STATE.probes = data.probes || [];
      el.innerHTML = STATE.probes.map((p, i) => `
        <div class="probe-row">
          <div>
            <input type="text" class="input" style="width:100%" data-probe-label="${i}" value="${U.esc(p.label)}" ${STATE.readOnly ? 'disabled' : ''} />
            <div class="mono" style="font-size:11px;color:var(--text-muted);margin-top:4px">${U.esc(p.key)}</div>
          </div>
          <textarea data-probe-prompt="${i}" ${STATE.readOnly ? 'disabled' : ''}>${U.esc(p.prompt)}</textarea>
        </div>
      `).join('');
    } catch (err) {
      el.innerHTML = `<div style="color:var(--negative)">${U.esc(err.message)}</div>`;
    }
  }

  /* ---- Mood Search ---- */
  async function runMoodSearch(context, query) {
    const q = query.trim();
    const rows = context === 'watchlist' ? STATE.watchlistRows : (STATE.pool === 'live' ? STATE.liveRows : STATE.discoverRows);
    if (!q) {
      if (context === 'watchlist') { STATE.watchlistMood = null; renderWatchlist(); }
      else { STATE.discoverMood = null; renderDiscover(); }
      return;
    }
    M.showToast(`Ranking by mood: "${q}"...`);
    try {
      const resp = await fetch('/api/mood-rank', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mood: q,
          items: rows.slice(0, 600).map((r) => ({ tmdb_id: r.tmdb_id, media_type: r.media_type || (context === 'watchlist' ? 'movie' : STATE.mediaType) })),
        }),
      });
      if (!resp.ok) throw new Error('Mood ranking unavailable');
      const data = await resp.json();
      if (context === 'watchlist') {
        STATE.watchlistMood = { query: q, scores: data.scores || {} };
        STATE.watchlistPage = 1;
        renderWatchlist();
      } else {
        STATE.discoverMood = { query: q, scores: data.scores || {} };
        STATE.discoverPage = 1;
        renderDiscover();
      }
    } catch (err) {
      M.showToast(err.message);
    }
  }

  /* ---- Global Mutations & Reloads ---- */
  async function loadOverview() {
    try {
      STATE.overview = await fetchJson(`/api/overview?model_mode=${encodeURIComponent(STATE.modelMode)}`);
      STATE.readOnly = Boolean(STATE.overview.demo_readonly);
      updateNavCounts();
    } catch (err) {
      M.showToast(`Failed to connect to backend: ${err.message}`);
    }
  }

  function onMutation(pendingCount) {
    if (STATE.overview && pendingCount != null) {
      STATE.overview.pending_changes = pendingCount;
      updateNavCounts();
    } else {
      loadOverview();
    }
  }

  function reloadActive() {
    POOL_CACHE.clear();
    STATE.watchlistLoaded = false;
    STATE.libraryLoaded = false;
    STATE.tasteLabLoaded = false;
    loadOverview();
    switchTab(STATE.activeTab);
  }

  function reloadAll() {
    reloadActive();
  }

  /* ---- Keyboard Shortcuts ---- */
  function initKeyboard() {
    document.addEventListener('keydown', (e) => {
      const tag = (e.target?.tagName || '').toLowerCase();
      const inInput = tag === 'input' || tag === 'textarea' || tag === 'select';
      if (e.key === 'Escape') {
        M.closeAllPopovers();
        document.querySelectorAll('.modal-backdrop.open').forEach((m) => M.closeBackdrop(m.id));
        if (inInput) e.target.blur();
        return;
      }
      if (inInput) return;

      if (e.key === '?') {
        e.preventDefault();
        M.openBackdrop('shortcutsModal');
        return;
      }
      if (e.key === 'g' || e.key === 'G') {
        e.preventDefault();
        window.TLHelpGuide?.open();
        return;
      }
      if (e.key === '/') {
        e.preventDefault();
        const target = STATE.activeTab === 'watchlist' ? 'wlSearchInput'
          : (STATE.activeTab === 'library' ? 'libSearchInput' : 'discSearchInput');
        document.getElementById(target)?.focus();
        return;
      }

      if (STATE.activeTab !== 'discover' && STATE.activeTab !== 'watchlist') return;
      const items = STATE.currentPageItems || [];
      if (!items.length) return;

      if (e.key === 'j' || e.key === 'ArrowDown') {
        e.preventDefault();
        STATE.focusedIdx = Math.min(items.length - 1, STATE.focusedIdx + 1);
        STATE.activeTab === 'watchlist' ? renderWatchlist() : renderDiscover();
      } else if (e.key === 'k' || e.key === 'ArrowUp') {
        e.preventDefault();
        STATE.focusedIdx = Math.max(0, STATE.focusedIdx - 1);
        STATE.activeTab === 'watchlist' ? renderWatchlist() : renderDiscover();
      } else if (STATE.focusedIdx >= 0 && items[STATE.focusedIdx]) {
        const it = items[STATE.focusedIdx];
        const mt = it.media_type || (STATE.activeTab === 'discover' ? STATE.mediaType : 'movie');
        const title = it.tmdb_title || it.Name || it.title || '';
        if (e.key === 'Enter' || e.key === 'o') {
          e.preventDefault();
          M.openDetail(mt, it.tmdb_id);
        } else if (e.key === 'p') {
          e.preventDefault();
          M.openTrailer(mt, it.tmdb_id, title);
        } else if (e.key === 'h') {
          e.preventDefault();
          M.openRatePopover({ ...it, media_type: mt }, null, () => reloadActive());
        } else if (e.key === 'x') {
          e.preventDefault();
          M.openDismissPopover({ ...it, media_type: mt }, null, () => removeItemLocally(it, STATE.activeTab));
        }
      }
    });
  }

  /* ---- Wire Controls ---- */
  function bindEvents() {
    // Primary nav
    document.querySelectorAll('.nav-link[data-tab]').forEach((el) => {
      el.addEventListener('click', () => switchTab(el.getAttribute('data-tab')));
    });

    // Header actions
    document.getElementById('topGuideBtn')?.addEventListener('click', () => window.TLHelpGuide?.open());
    document.getElementById('topShortcutsBtn')?.addEventListener('click', () => M.openBackdrop('shortcutsModal'));
    document.getElementById('topAddBtn')?.addEventListener('click', () => M.openAddImportModal());
    document.getElementById('topRetrainBtn')?.addEventListener('click', () => M.openRetrainModal());

    // Inline Guide triggers anywhere on the page
    document.querySelectorAll('[data-open-guide]').forEach((btn) => {
      btn.addEventListener('click', () => window.TLHelpGuide?.open(btn.getAttribute('data-open-guide')));
    });

    // Discover media toggle
    document.querySelectorAll('[data-media-btn]').forEach((btn) => {
      btn.addEventListener('click', () => {
        STATE.mediaType = btn.getAttribute('data-media-btn');
        STATE.discoverPage = 1;
        STATE.discoverMood = null;
        STATE.liveSelectedGenres.clear();
        STATE.liveRows = [];
        document.querySelectorAll('[data-media-btn]').forEach((b) => b.classList.toggle('active', b === btn));
        ensureDiscoverLoaded();
      });
    });

    // Discover pool toggle
    document.querySelectorAll('[data-pool-btn]').forEach((btn) => {
      btn.addEventListener('click', () => {
        STATE.pool = btn.getAttribute('data-pool-btn');
        STATE.discoverPage = 1;
        STATE.discoverMood = null;
        document.querySelectorAll('[data-pool-btn]').forEach((b) => b.classList.toggle('active', b === btn));
        ensureDiscoverLoaded();
      });
    });

    // View mode toggle (shared across Discover & Watchlist)
    const syncViewButtons = () => {
      document.querySelectorAll('[data-view-btn]').forEach((b) => {
        b.classList.toggle('active', b.getAttribute('data-view-btn') === STATE.viewMode);
      });
    };
    syncViewButtons();
    document.querySelectorAll('[data-view-btn]').forEach((btn) => {
      btn.addEventListener('click', () => {
        STATE.viewMode = btn.getAttribute('data-view-btn');
        localStorage.setItem('tl_view_mode', STATE.viewMode);
        syncViewButtons();
        if (STATE.activeTab === 'watchlist') renderWatchlist();
        else if (STATE.activeTab === 'discover') renderDiscover();
      });
    });

    // Discover Search / Mood combo
    const discSearch = document.getElementById('discSearchInput');
    const discMoodBtn = document.getElementById('discMoodToggle');
    discMoodBtn?.addEventListener('click', () => {
      STATE.discoverMoodMode = !STATE.discoverMoodMode;
      discMoodBtn.classList.toggle('mood-on', STATE.discoverMoodMode);
      discMoodBtn.textContent = STATE.discoverMoodMode ? 'Mood' : 'Title';
      if (discSearch) {
        discSearch.placeholder = STATE.discoverMoodMode
          ? 'Describe a mood (e.g. rainy neo-noir mystery) + Enter'
          : 'Search title, director, genre...';
        discSearch.focus();
      }
      if (!STATE.discoverMoodMode && STATE.discoverMood) {
        STATE.discoverMood = null;
        renderDiscover();
      }
    });
    discSearch?.addEventListener('input', () => {
      if (!STATE.discoverMoodMode) {
        STATE.discoverFilters.query = discSearch.value;
        STATE.discoverPage = 1;
        renderDiscover();
      }
    });
    discSearch?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && STATE.discoverMoodMode) {
        runMoodSearch('discover', discSearch.value);
      }
    });

    // Discover Filters drawer
    document.getElementById('discFiltersToggle')?.addEventListener('click', () => {
      STATE.discoverFiltersOpen = !STATE.discoverFiltersOpen;
      document.getElementById('discFiltersDrawer')?.classList.toggle('open', STATE.discoverFiltersOpen);
      renderDiscover();
    });
    const bindDiscFilter = (id, key) => {
      document.getElementById(id)?.addEventListener('change', (e) => {
        STATE.discoverFilters[key] = e.target.value;
        STATE.discoverPage = 1;
        renderDiscover();
      });
    };
    bindDiscFilter('discFilterGenre', 'genre');
    bindDiscFilter('discFilterLang', 'language');
    bindDiscFilter('discFilterRuntime', 'runtime');
    bindDiscFilter('discFilterDecade', 'decade');
    bindDiscFilter('discFilterMinScore', 'minScore');
    bindDiscFilter('discFilterSort', 'sortBy');

    document.getElementById('discFiltersReset')?.addEventListener('click', () => {
      STATE.discoverFilters = { query: '', genre: 'all', language: 'all', runtime: 'all', decade: 'all', minScore: '0', sortBy: 'composite' };
      STATE.discoverMood = null;
      STATE.discoverPage = 1;
      ['discFilterGenre', 'discFilterLang', 'discFilterRuntime', 'discFilterDecade'].forEach((id) => { const el = document.getElementById(id); if (el) el.value = 'all'; });
      const ms = document.getElementById('discFilterMinScore'); if (ms) ms.value = '0';
      const so = document.getElementById('discFilterSort'); if (so) so.value = 'composite';
      if (discSearch) discSearch.value = '';
      renderDiscover();
    });

    document.getElementById('discPickBtn')?.addEventListener('click', () => M.openSpotlight(getDiscoverFiltered(), STATE.mediaType));
    document.getElementById('liveDiscoverRunBtn')?.addEventListener('click', () => fetchLiveTmdb(true));

    // Watchlist Search / Mood + Filters
    const wlSearch = document.getElementById('wlSearchInput');
    const wlMoodBtn = document.getElementById('wlMoodToggle');
    wlMoodBtn?.addEventListener('click', () => {
      STATE.watchlistMoodMode = !STATE.watchlistMoodMode;
      wlMoodBtn.classList.toggle('mood-on', STATE.watchlistMoodMode);
      wlMoodBtn.textContent = STATE.watchlistMoodMode ? 'Mood' : 'Title';
      if (wlSearch) {
        wlSearch.placeholder = STATE.watchlistMoodMode ? 'Describe a mood + Enter' : 'Search watchlist...';
        wlSearch.focus();
      }
      if (!STATE.watchlistMoodMode && STATE.watchlistMood) {
        STATE.watchlistMood = null;
        renderWatchlist();
      }
    });
    wlSearch?.addEventListener('input', () => {
      if (!STATE.watchlistMoodMode) {
        STATE.watchlistFilters.query = wlSearch.value;
        STATE.watchlistPage = 1;
        renderWatchlist();
      }
    });
    wlSearch?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && STATE.watchlistMoodMode) runMoodSearch('watchlist', wlSearch.value);
    });
    document.getElementById('wlFiltersToggle')?.addEventListener('click', () => {
      STATE.watchlistFiltersOpen = !STATE.watchlistFiltersOpen;
      document.getElementById('wlFiltersDrawer')?.classList.toggle('open', STATE.watchlistFiltersOpen);
      renderWatchlist();
    });
    const bindWlFilter = (id, key) => {
      document.getElementById(id)?.addEventListener('change', (e) => {
        STATE.watchlistFilters[key] = e.target.value;
        STATE.watchlistPage = 1;
        renderWatchlist();
      });
    };
    bindWlFilter('wlFilterGenre', 'genre');
    bindWlFilter('wlFilterLang', 'language');
    bindWlFilter('wlFilterRuntime', 'runtime');
    bindWlFilter('wlFilterDecade', 'decade');
    bindWlFilter('wlFilterSort', 'sortBy');
    document.getElementById('wlPickBtn')?.addEventListener('click', () => M.openSpotlight(getWatchlistFiltered(), 'movie'));

    // Library controls
    document.getElementById('libSearchInput')?.addEventListener('input', (e) => {
      STATE.libraryFilters.query = e.target.value;
      STATE.libraryPage = 1;
      renderLibrary();
    });
    document.getElementById('libRatingFilter')?.addEventListener('change', (e) => {
      STATE.libraryFilters.ratingBucket = e.target.value;
      STATE.libraryPage = 1;
      renderLibrary();
    });
    document.getElementById('libMediaFilter')?.addEventListener('change', (e) => {
      STATE.libraryFilters.mediaType = e.target.value;
      STATE.libraryPage = 1;
      renderLibrary();
    });
    document.getElementById('libSortSelect')?.addEventListener('change', (e) => {
      STATE.libraryFilters.sortBy = e.target.value;
      STATE.libraryPage = 1;
      renderLibrary();
    });
    document.getElementById('libAddBtn')?.addEventListener('click', () => M.openAddImportModal());

    // Taste Lab subtabs & controls
    document.querySelectorAll('[data-taste-subtab]').forEach((b) => {
      b.addEventListener('click', () => switchTasteSubtab(b.getAttribute('data-taste-subtab')));
    });
    document.getElementById('tasteModelModeSelect')?.addEventListener('change', async (e) => {
      STATE.modelMode = e.target.value;
      localStorage.setItem('tl_model_mode', STATE.modelMode);
      POOL_CACHE.clear();
      STATE.watchlistLoaded = false;
      STATE.tasteLabLoaded = false;
      await loadOverview();
      ensureTasteLabLoaded();
      if (STATE.tasteSubtab === 'dna') window.TLTasteDNA?.load(true);
      M.showToast(`Switched active model to ${STATE.modelMode === 'datadriven' ? 'Data-Driven Add-On' : 'Unified Standard'}`);
    });
    document.getElementById('saveProbesBtn')?.addEventListener('click', async () => {
      if (STATE.readOnly) return;
      const updated = STATE.probes.map((p, i) => ({
        key: p.key,
        label: document.querySelector(`[data-probe-label="${i}"]`)?.value.trim() || p.label,
        prompt: document.querySelector(`[data-probe-prompt="${i}"]`)?.value.trim() || p.prompt,
      }));
      const resp = await fetch('/api/probes', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ probes: updated, retrain: false }),
      });
      if (resp.ok) M.showToast('Saved custom probes. Retrain to apply them to rankings.');
    });
    document.getElementById('resetProbesBtn')?.addEventListener('click', async () => {
      if (STATE.readOnly) return;
      const resp = await fetch('/api/probes/reset', { method: 'POST' });
      if (resp.ok) {
        M.showToast('Reset probes to defaults.');
        loadProbes();
      }
    });
  }

  async function init() {
    M.init();
    bindEvents();
    initKeyboard();
    await loadOverview();
    switchTab('discover');
  }

  window.TLApp = {
    getActiveTab: () => STATE.activeTab,
    getTasteSubtab: () => STATE.tasteSubtab,
    getModelMode: () => STATE.modelMode,
    isReadOnly: () => STATE.readOnly,
    onMutation,
    reloadActive,
    reloadAll,
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
