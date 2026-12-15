/* ==========================================================================
   TasteLens — Interactive Taste DNA & Trait-Based Movie/TV Discovery
   Turns watch history clusters into plain-English taste insights + live discovery
   ========================================================================== */

(function (globalScope) {
  'use strict';

  /* ---- Pure testable state helpers ---- */
  function toggleTraitInList(list, trait) {
    const arr = Array.isArray(list) ? list.slice() : [];
    const idx = arr.findIndex((t) => t.id === trait.id);
    if (idx >= 0) {
      arr.splice(idx, 1);
    } else {
      arr.push({
        id: trait.id,
        label: trait.label,
        kind: trait.kind,
        probe_key: trait.probe_key || null,
      });
    }
    return arr;
  }

  function formatMediaMix(movieCount, tvCount) {
    const m = Number(movieCount || 0);
    const tv = Number(tvCount || 0);
    const parts = [];
    if (m > 0) parts.push(`${m} ${m === 1 ? 'Movie' : 'Movies'}`);
    if (tv > 0) parts.push(`${tv} ${tv === 1 ? 'TV Show' : 'TV Shows'}`);
    return parts.length ? parts.join(' · ') : '0 titles';
  }

  function filterTraitsByCategory(traits, category) {
    if (!Array.isArray(traits)) return [];
    if (!category || category === 'all') return traits;
    if (category === 'vibe') return traits.filter((t) => t.kind === 'vibe');
    if (category === 'theme') return traits.filter((t) => t.kind === 'keyword');
    if (category === 'craft') return traits.filter((t) => ['genre', 'creator', 'language', 'era', 'pacing'].includes(t.kind));
    return traits;
  }

  function buildDiscoverPayload(sel) {
    return {
      cluster_id: sel.clusterId || null,
      traits: (sel.loveTraits || []).map((t) => ({
        id: t.id,
        label: t.label,
        kind: t.kind,
        probe_key: t.probe_key || null,
      })),
      exclude_traits: (sel.avoidTraits || []).map((t) => ({
        id: t.id,
        label: t.label,
        kind: t.kind,
        probe_key: t.probe_key || null,
      })),
      media_filter: sel.mediaFilter || 'all',
      limit: 24,
      model_mode: sel.modelMode || 'standard',
    };
  }

  const KIND_LABELS = {
    vibe: 'Mood & Craft',
    keyword: 'Theme',
    genre: 'Genre',
    creator: 'Filmmaker',
    language: 'Origin',
    pacing: 'Pacing',
    era: 'Era',
  };

  /* ---- Interactive UI Controller ---- */
  function createController() {
    const S = {
      loadedMode: null,
      data: null,
      loveCategory: 'all',
      clusterId: null,
      clusterTitle: null,
      loveTraits: [],
      avoidTraits: [],
      mediaFilter: 'all',
      discoverLoading: false,
      discoverResult: null,
      discoverError: null,
    };

    function hasActiveSelection() {
      return Boolean(S.clusterId || S.loveTraits.length || S.avoidTraits.length);
    }

    async function load(force) {
      const mode = globalScope.TLApp?.getModelMode?.() || 'standard';
      if (!force && S.data && S.loadedMode === mode) {
        renderAll();
        return;
      }
      const root = document.getElementById('tasteDnaRoot');
      if (root) {
        root.innerHTML = `<div class="dna-loading">Analyzing your rated movies & TV shows to uncover your Taste DNA...</div>`;
      }
      try {
        const resp = await fetch(`/api/taste-dna?model_mode=${encodeURIComponent(mode)}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        S.data = await resp.json();
        S.loadedMode = mode;
        renderAll();
      } catch (err) {
        if (root) {
          root.innerHTML = `<div class="empty-state"><h3>Could not load Taste DNA</h3><p>${globalScope.TLUtils.esc(err.message)}</p></div>`;
        }
      }
    }

    async function runDiscovery(scrollToTray) {
      if (!hasActiveSelection()) {
        S.discoverResult = null;
        S.discoverError = null;
        renderDiscoveryTray();
        return;
      }
      S.discoverLoading = true;
      S.discoverError = null;
      renderDiscoveryTray();

      if (scrollToTray) {
        document.getElementById('dnaDiscoverTray')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }

      try {
        const payload = buildDiscoverPayload({
          clusterId: S.clusterId,
          loveTraits: S.loveTraits,
          avoidTraits: S.avoidTraits,
          mediaFilter: S.mediaFilter,
          modelMode: globalScope.TLApp?.getModelMode?.() || 'standard',
        });
        const resp = await fetch('/api/taste-dna/discover', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        S.discoverResult = await resp.json();
      } catch (err) {
        S.discoverError = err.message;
        S.discoverResult = null;
      } finally {
        S.discoverLoading = false;
        renderDiscoveryTray();
      }
    }

    function selectCluster(clusterId, clusterTitle) {
      if (S.clusterId === clusterId) {
        S.clusterId = null;
        S.clusterTitle = null;
      } else {
        S.clusterId = clusterId;
        S.clusterTitle = clusterTitle;
      }
      renderAll();
      runDiscovery(true);
    }

    function toggleLoveTrait(trait) {
      const wasIdle = !hasActiveSelection();
      S.loveTraits = toggleTraitInList(S.loveTraits, trait);
      // Remove from avoid if present
      S.avoidTraits = S.avoidTraits.filter((t) => t.id !== trait.id);
      renderAll();
      runDiscovery(wasIdle);
    }

    function toggleAvoidTrait(trait) {
      const wasIdle = !hasActiveSelection();
      S.avoidTraits = toggleTraitInList(S.avoidTraits, trait);
      S.loveTraits = S.loveTraits.filter((t) => t.id !== trait.id);
      renderAll();
      runDiscovery(wasIdle);
    }

    function clearSelection() {
      S.clusterId = null;
      S.clusterTitle = null;
      S.loveTraits = [];
      S.avoidTraits = [];
      S.discoverResult = null;
      S.discoverError = null;
      renderAll();
    }

    function renderAll() {
      const root = document.getElementById('tasteDnaRoot');
      if (!root || !S.data) return;
      const U = globalScope.TLUtils;
      const d = S.data;
      const sum = d.summary || {};
      const clusters = d.clusters || [];
      const loveTraits = d.love_traits || [];
      const dislikeTraits = d.dislike_traits || [];
      const poles = d.love_vs_dislike_poles || {};

      if (!sum.total_rated) {
        root.innerHTML = `<div class="empty-state"><h3>Not enough rated history yet</h3><p>Rate movies and TV shows or import your Letterboxd history to unlock your Taste DNA.</p></div>`;
        return;
      }

      const activeLoveIds = new Set(S.loveTraits.map((t) => t.id));
      const activeAvoidIds = new Set(S.avoidTraits.map((t) => t.id));
      const visibleLoveTraits = filterTraitsByCategory(loveTraits, S.loveCategory);

      root.innerHTML = `
        <!-- Summary Intro Strip -->
        <div class="dna-header-banner">
          <div>
            <h2 class="dna-heading">Your Movie & TV Taste DNA</h2>
            <p class="dna-lead">
              Built from <strong>${sum.total_rated}</strong> rated titles (${formatMediaMix(sum.movie_count, sum.tv_count)}) ·
              <strong>${sum.elite_count}</strong> favorites (${formatMediaMix(sum.elite_movies, sum.elite_tv)}) ·
              avg <strong class="num">${sum.avg_rating ?? '—'}★</strong>.
              Click any Taste Pillar or trait below to immediately find unseen movies & TV shows that match those exact qualities.
            </p>
          </div>
          <button type="button" class="btn btn-ghost" id="dnaHowItWorksBtn">${U.svgIcon('info', 14)} How Taste DNA Works</button>
        </div>

        <!-- 1. Interactive Trait-Based Discovery Tray -->
        <section class="dna-discover-tray${hasActiveSelection() ? ' active' : ''}" id="dnaDiscoverTray" aria-label="Discover movies and TV shows by your traits"></section>

        <!-- 2. Taste Pillars (What Brings Your Favorite Movies & TV Shows Together) -->
        <section class="dna-section">
          <div class="dna-section-head">
            <div>
              <h3>What Brings Your Favorite Movies & TV Shows Together</h3>
              <p class="muted">Each Taste Pillar explains the shared themes, mood, and craft connecting a group of titles you loved — not just a list of names.</p>
            </div>
          </div>
          ${clusters.length ? `
            <div class="dna-pillar-grid">
              ${clusters.map((cl) => {
                const isSelected = S.clusterId === cl.id;
                const mediaMix = formatMediaMix(cl.movie_count, cl.tv_count);
                return `
                  <article class="dna-pillar-card${isSelected ? ' selected' : ''}">
                    <div class="dna-pillar-top">
                      <div>
                        <div class="dna-pillar-kicker">${U.esc(cl.signal_label || 'Taste Pillar')}</div>
                        <h4 class="dna-pillar-title">${U.esc(cl.title)}</h4>
                      </div>
                      <div class="dna-pillar-rating num">${Number(cl.avg_rating).toFixed(2)}★</div>
                    </div>
                    <div class="meta-line" style="margin-bottom:8px">${U.esc(mediaMix)}</div>
                    <p class="dna-pillar-why">${U.esc(cl.why_similar)}</p>

                    <div class="dna-trait-label">Defining Qualities (click to filter discovery)</div>
                    <div class="dna-trait-wrap">
                      ${(cl.traits || []).map((t) => `
                        <button type="button" class="trait-btn${activeLoveIds.has(t.id) ? ' active' : ''}" data-dna-love='${U.esc(JSON.stringify(t))}'>
                          ${U.esc(t.label)}
                        </button>
                      `).join('')}
                    </div>

                    <div class="dna-trait-label" style="margin-top:12px">Your Favorites Here</div>
                    <ul class="dna-example-list">
                      ${(cl.titles || []).slice(0, 5).map((f) => {
                        const mtTag = f.media_type === 'tv' ? 'TV' : 'Film';
                        const openAttr = f.tmdb_id ? `data-open-detail="${U.esc(f.media_type)}:${U.esc(f.tmdb_id)}"` : '';
                        return `
                          <li>
                            <button type="button" class="dna-title-link" ${openAttr}>
                              <span class="dna-media-tag${f.media_type === 'tv' ? ' is-tv' : ''}">${mtTag}</span>
                              <span>${U.esc(f.title)}${f.year ? ` (${f.year})` : ''}</span>
                            </button>
                            <span class="num dna-ex-rating">${f.rating != null ? `${f.rating}★` : ''}${f.is_liked ? ' ♥' : ''}</span>
                          </li>
                        `;
                      }).join('')}
                    </ul>

                    <div class="dna-pillar-footer">
                      <button type="button" class="btn ${isSelected ? 'btn-active' : 'btn-primary'} btn-sm" data-dna-cluster="${U.esc(cl.id)}" data-dna-cluster-title="${U.esc(cl.title)}">
                        ${U.svgIcon('sparkles', 14)} ${isSelected ? 'Showing Matching Movies & TV' : 'Find Similar Movies & Shows'}
                      </button>
                    </div>
                  </article>
                `;
              }).join('')}
            </div>
          ` : `<p class="muted">Rate at least 6 favorite movies or TV shows to uncover distinct Taste Pillars.</p>`}
        </section>

        <!-- 3. Hidden Love Qualities vs. Turn-Off Patterns -->
        <section class="dna-section">
          <div class="dna-contrast-grid">
            <!-- Left: What Makes Titles Special For You -->
            <div class="surface-card" style="margin-bottom:0">
              <div class="dna-col-head" style="display:flex;align-items:flex-start;justify-content:space-between;gap:10px">
                <div>
                  <h3 style="margin-bottom:4px">Qualities That Make Titles Special For You</h3>
                  <p class="muted" style="margin-bottom:0">Traits appearing far more often in your 4.5★+ favorites than in average watches. Click any trait to search for more.</p>
                </div>
                ${hasActiveSelection() ? `<button type="button" class="btn btn-sm btn-active" data-dna-jump-tray style="flex-shrink:0">View Matches ↑</button>` : ''}
              </div>
              <div class="dna-cat-tabs" role="tablist" aria-label="Filter love traits">
                ${[
                  ['all', 'All Qualities'],
                  ['vibe', 'Mood & Craft'],
                  ['theme', 'Themes'],
                  ['craft', 'Genres, Crew & Era'],
                ].map(([k, lbl]) => `
                  <button type="button" class="dna-cat-btn${S.loveCategory === k ? ' active' : ''}" data-dna-cat="${k}">${lbl}</button>
                `).join('')}
              </div>
              <div class="dna-trait-cards">
                ${visibleLoveTraits.length ? visibleLoveTraits.map((t) => {
                  const isAct = activeLoveIds.has(t.id);
                  const kindLbl = KIND_LABELS[t.kind] || 'Trait';
                  const liftTxt = t.effect_size != null ? `+${t.effect_size}σ` : `${t.lift}×`;
                  const mixTxt = formatMediaMix(t.movie_count, t.tv_count);
                  return `
                    <div class="dna-quality-row${isAct ? ' active-love' : ''}">
                      <div class="dna-quality-main">
                        <div class="dna-quality-head">
                          <span class="dna-quality-name">${U.esc(t.label)}</span>
                          <span class="dna-quality-meta num">${U.esc(kindLbl)} · <strong style="color:var(--positive)">${U.esc(liftTxt)}</strong> · ${t.avg_rating != null ? `${t.avg_rating}★` : ''} · ${U.esc(mixTxt)}</span>
                        </div>
                        <p class="dna-quality-why">${U.esc(t.why)}</p>
                        ${(t.examples || []).length ? `
                          <div class="dna-quality-examples">
                            ${t.examples.slice(0, 3).map((ex) => {
                              const openAttr = ex.tmdb_id ? `data-open-detail="${U.esc(ex.media_type)}:${U.esc(ex.tmdb_id)}"` : '';
                              return `<button type="button" class="dna-inline-ex" ${openAttr}>${U.esc(ex.title)}${ex.media_type === 'tv' ? ' (TV)' : ''}</button>`;
                            }).join(' · ')}
                          </div>
                        ` : ''}
                      </div>
                      <button type="button" class="btn btn-sm ${isAct ? 'btn-active' : ''}" data-dna-love='${U.esc(JSON.stringify({ id: t.id, label: t.label, kind: t.kind, probe_key: t.probe_key || null }))}'>
                        ${isAct ? 'Selected ✓' : '+ Use Trait'}
                      </button>
                    </div>
                  `;
                }).join('') : `<p class="muted">No traits in this category yet.</p>`}
              </div>
            </div>

            <!-- Right: Patterns That Turn You Off -->
            <div class="surface-card" style="margin-bottom:0">
              <div class="dna-col-head" style="display:flex;align-items:flex-start;justify-content:space-between;gap:10px">
                <div>
                  <h3 style="margin-bottom:4px">Patterns That Tend to Turn You Off</h3>
                  <p class="muted" style="margin-bottom:0">Qualities over-represented in your low-rated (≤ 2.5★) watches. Click "Avoid" to push these down during discovery.</p>
                </div>
                ${hasActiveSelection() ? `<button type="button" class="btn btn-sm btn-active" data-dna-jump-tray style="flex-shrink:0">View Matches ↑</button>` : ''}
              </div>
              <div class="dna-trait-cards" style="margin-top:12px">
                ${dislikeTraits.length ? dislikeTraits.map((t) => {
                  const isAct = activeAvoidIds.has(t.id);
                  const kindLbl = KIND_LABELS[t.kind] || 'Trait';
                  const liftTxt = t.effect_size != null ? `${t.effect_size}σ` : `${t.lift}×`;
                  return `
                    <div class="dna-quality-row${isAct ? ' active-avoid' : ''}">
                      <div class="dna-quality-main">
                        <div class="dna-quality-head">
                          <span class="dna-quality-name">${U.esc(t.label)}</span>
                          <span class="dna-quality-meta num">${U.esc(kindLbl)} · <strong style="color:var(--negative)">${U.esc(liftTxt)}</strong> · ${t.avg_rating != null ? `avg ${t.avg_rating}★` : ''}</span>
                        </div>
                        <p class="dna-quality-why">${U.esc(t.why)}</p>
                        ${(t.examples || []).length ? `
                          <div class="dna-quality-examples">
                            ${t.examples.slice(0, 3).map((ex) => {
                              const openAttr = ex.tmdb_id ? `data-open-detail="${U.esc(ex.media_type)}:${U.esc(ex.tmdb_id)}"` : '';
                              return `<button type="button" class="dna-inline-ex" ${openAttr}>${U.esc(ex.title)}${ex.rating != null ? ` (${ex.rating}★)` : ''}</button>`;
                            }).join(' · ')}
                          </div>
                        ` : ''}
                      </div>
                      <button type="button" class="btn btn-sm ${isAct ? 'btn-danger-active' : ''}" data-dna-avoid='${U.esc(JSON.stringify({ id: t.id, label: t.label, kind: t.kind, probe_key: t.probe_key || null }))}'>
                        ${isAct ? 'Avoiding ✕' : 'Avoid'}
                      </button>
                    </div>
                  `;
                }).join('') : `<p class="muted">Not enough low-rated titles (≤ 2.5★) yet to identify reliable turn-off patterns.</p>`}
              </div>
            </div>
          </div>
        </section>

        <!-- 4. Pure-You vs Anti-You Benchmark Titles -->
        ${(poles.top_loved?.length || poles.top_disliked?.length) ? `
          <section class="surface-card">
            <h3>Your Taste Spectrum Benchmarks</h3>
            <p class="muted">Representative titles anchoring the high and low ends of your watch history (click any title to inspect its full breakdown).</p>
            <div class="dna-poles-grid">
              <div>
                <div class="dna-trait-label" style="color:var(--positive)">Peak Favorites</div>
                <div class="dna-pole-list">
                  ${(poles.top_loved || []).map((x) => `
                    <button type="button" class="dna-pole-item pos" ${x.tmdb_id ? `data-open-detail="${U.esc(x.media_type)}:${U.esc(x.tmdb_id)}"` : ''}>
                      <span>${U.esc(x.title)}${x.year ? ` (${x.year})` : ''}${x.media_type === 'tv' ? ' · TV' : ''}</span>
                      <span class="num">${x.rating != null ? `${x.rating}★` : ''}</span>
                    </button>
                  `).join('')}
                </div>
              </div>
              <div>
                <div class="dna-trait-label" style="color:var(--negative)">Lowest-Rated Misses</div>
                <div class="dna-pole-list">
                  ${(poles.top_disliked || []).map((x) => `
                    <button type="button" class="dna-pole-item neg" ${x.tmdb_id ? `data-open-detail="${U.esc(x.media_type)}:${U.esc(x.tmdb_id)}"` : ''}>
                      <span>${U.esc(x.title)}${x.year ? ` (${x.year})` : ''}${x.media_type === 'tv' ? ' · TV' : ''}</span>
                      <span class="num">${x.rating != null ? `${x.rating}★` : ''}</span>
                    </button>
                  `).join('')}
                </div>
              </div>
            </div>
          </section>
        ` : ''}
      `;

      wireDnaEvents(root);
      renderDiscoveryTray();
    }

    function wireDnaEvents(root) {
      root.querySelector('#dnaHowItWorksBtn')?.addEventListener('click', () => {
        globalScope.TLHelpGuide?.open('tastelab');
      });
      root.querySelectorAll('[data-dna-cluster]').forEach((btn) => {
        btn.addEventListener('click', () => {
          selectCluster(btn.getAttribute('data-dna-cluster'), btn.getAttribute('data-dna-cluster-title'));
        });
      });
      root.querySelectorAll('[data-dna-love]').forEach((btn) => {
        btn.addEventListener('click', () => {
          try {
            toggleLoveTrait(JSON.parse(btn.getAttribute('data-dna-love')));
          } catch (_) {}
        });
      });
      root.querySelectorAll('[data-dna-avoid]').forEach((btn) => {
        btn.addEventListener('click', () => {
          try {
            toggleAvoidTrait(JSON.parse(btn.getAttribute('data-dna-avoid')));
          } catch (_) {}
        });
      });
      root.querySelectorAll('[data-dna-cat]').forEach((btn) => {
        btn.addEventListener('click', () => {
          S.loveCategory = btn.getAttribute('data-dna-cat') || 'all';
          renderAll();
        });
      });
      root.querySelectorAll('[data-dna-jump-tray]').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.getElementById('dnaDiscoverTray')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
      });
    }

    function renderDiscoveryTray() {
      const tray = document.getElementById('dnaDiscoverTray');
      if (!tray) return;
      const U = globalScope.TLUtils;

      if (!hasActiveSelection()) {
        tray.classList.remove('active');
        tray.innerHTML = `
          <div class="dna-tray-idle">
            <div>
              <strong>Explore Unseen Movies & TV Shows by Trait</strong>
              <p class="muted" style="margin:3px 0 0">Click <em>"Find Similar Movies & Shows"</em> on any Taste Pillar below, or combine multiple Love & Avoid traits to build a custom discovery search across both films and TV series.</p>
            </div>
          </div>
        `;
        return;
      }

      tray.classList.add('active');
      const chipsHtml = [
        S.clusterId
          ? `<button type="button" class="trait-btn active" data-remove-cluster>Pillar: ${U.esc(S.clusterTitle || S.clusterId)} ✕</button>`
          : '',
        ...S.loveTraits.map((t) => `<button type="button" class="trait-btn active" data-remove-love="${U.esc(t.id)}">${U.esc(t.label)} ✕</button>`),
        ...S.avoidTraits.map((t) => `<button type="button" class="trait-btn avoid-chip" data-remove-avoid="${U.esc(t.id)}">Avoid: ${U.esc(t.label)} ✕</button>`),
      ].filter(Boolean).join('');

      let resultsHtml = '';
      if (S.discoverLoading) {
        resultsHtml = `<div class="skeleton-grid" style="margin-top:14px">${'<div class="skeleton-card"></div>'.repeat(4)}</div>`;
      } else if (S.discoverError) {
        resultsHtml = `<div class="empty-state" style="padding:28px"><p style="color:var(--negative)">${U.esc(S.discoverError)}</p></div>`;
      } else if (S.discoverResult) {
        const res = S.discoverResult;
        const matches = res.matches || [];
        const summaryLine = `Found <strong>${matches.length}</strong> unseen matches (${formatMediaMix(res.movie_matches, res.tv_matches)}) from ${res.total_scanned} scored titles`;
        if (!matches.length) {
          resultsHtml = `<div class="empty-state" style="padding:28px"><h3>No unseen matches for this exact combination</h3><p>Try removing one trait or switching the media filter to All.</p></div>`;
        } else {
          resultsHtml = `
            <div class="results-meta" style="margin:12px 0 10px"><div>${summaryLine}</div></div>
            <div class="dna-match-grid">
              ${matches.map((m, idx) => {
                const mt = m.media_type === 'tv' ? 'tv' : 'movie';
                const mtLabel = mt === 'tv' ? 'TV Series' : 'Movie';
                const rtStr = U.formatRuntime(m.runtime_min, mt);
                const meta = [mtLabel, m.year, rtStr, (m.genres || []).slice(0, 2).join(', ')].filter(Boolean).join(' · ');
                const reasons = (m.match_reasons || []).join(' · ');
                return `
                  <article class="media-card dna-match-card">
                    <div class="card-poster-wrap" data-open-detail="${U.esc(mt)}:${U.esc(m.tmdb_id)}">
                      ${m.poster_url
                        ? `<img class="card-poster-img" src="${U.esc(m.poster_url)}" alt="${U.esc(m.title)} poster" loading="lazy" />`
                        : `<div class="card-poster-fallback">${U.svgIcon('film', 26)}<span>${U.esc(m.title)}</span></div>`
                      }
                      <div class="card-rank">${mt === 'tv' ? 'TV' : 'FILM'}${m.in_watchlist ? ' · WL' : (m.is_hidden_gem ? ' · GEM' : '')}</div>
                      <div class="card-score-scrim">
                        <div class="card-pred">${U.formatStars(m.pred_rating)}</div>
                        ${m.trait_match_score != null ? `<div class="card-elite">${Math.round(m.trait_match_score)}% match</div>` : ''}
                      </div>
                    </div>
                    <div class="card-body">
                      <h4 class="card-title" data-open-detail="${U.esc(mt)}:${U.esc(m.tmdb_id)}">${U.esc(m.title)}</h4>
                      <div class="meta-line">${U.esc(meta)}</div>
                      ${reasons ? `<div class="dna-match-why">${U.esc(reasons)}</div>` : ''}
                    </div>
                    <div class="card-actions">
                      <div class="card-actions-left">
                        <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Watch Trailer" data-dna-act="trailer" data-idx="${idx}">${U.svgIcon('play', 14)}</button>
                        <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Rate Title" data-dna-act="rate" data-idx="${idx}">${U.svgIcon('star', 14)}</button>
                        <button type="button" class="btn btn-sm btn-ghost btn-icon" title="Add to Watchlist" data-dna-act="add_wl" data-idx="${idx}">${U.svgIcon('bookmark', 14)}</button>
                      </div>
                      <div class="card-actions-right">
                        <button type="button" class="btn btn-sm btn-ghost btn-icon btn-danger" title="Dismiss" data-dna-act="dismiss" data-idx="${idx}">${U.svgIcon('x', 14)}</button>
                      </div>
                    </div>
                  </article>
                `;
              }).join('')}
            </div>
          `;
        }
      }

      tray.innerHTML = `
        <div class="dna-tray-header">
          <div>
            <h3 style="margin:0 0 6px">Matching Unseen Movies & TV Shows</h3>
            <div class="dna-trait-wrap">${chipsHtml}</div>
          </div>
          <div class="toolbar-group">
            <div class="segmented" role="group" aria-label="Filter trait matches by media type">
              <button type="button" class="seg-btn${S.mediaFilter === 'all' ? ' active' : ''}" data-dna-media="all">Movies + TV</button>
              <button type="button" class="seg-btn${S.mediaFilter === 'movie' ? ' active' : ''}" data-dna-media="movie">Movies</button>
              <button type="button" class="seg-btn${S.mediaFilter === 'tv' ? ' active' : ''}" data-dna-media="tv">TV Shows</button>
            </div>
            <button type="button" class="btn btn-sm btn-ghost" id="dnaClearSelBtn">Clear</button>
          </div>
        </div>
        ${resultsHtml}
      `;

      tray.querySelector('[data-remove-cluster]')?.addEventListener('click', () => {
        S.clusterId = null;
        S.clusterTitle = null;
        renderAll();
        runDiscovery(false);
      });
      tray.querySelectorAll('[data-remove-love]').forEach((b) => {
        b.addEventListener('click', () => {
          const id = b.getAttribute('data-remove-love');
          S.loveTraits = S.loveTraits.filter((t) => t.id !== id);
          renderAll();
          runDiscovery(false);
        });
      });
      tray.querySelectorAll('[data-remove-avoid]').forEach((b) => {
        b.addEventListener('click', () => {
          const id = b.getAttribute('data-remove-avoid');
          S.avoidTraits = S.avoidTraits.filter((t) => t.id !== id);
          renderAll();
          runDiscovery(false);
        });
      });
      tray.querySelectorAll('[data-dna-media]').forEach((b) => {
        b.addEventListener('click', () => {
          S.mediaFilter = b.getAttribute('data-dna-media') || 'all';
          runDiscovery(false);
        });
      });
      tray.querySelector('#dnaClearSelBtn')?.addEventListener('click', clearSelection);

      const matches = S.discoverResult?.matches || [];
      tray.querySelectorAll('[data-dna-act]').forEach((btn) => {
        btn.addEventListener('click', async (e) => {
          e.stopPropagation();
          const act = btn.getAttribute('data-dna-act');
          const item = matches[Number(btn.getAttribute('data-idx'))];
          if (!item) return;
          const M = globalScope.TLModals;
          const mt = item.media_type === 'tv' ? 'tv' : 'movie';
          if (act === 'trailer') {
            M.openTrailer(mt, item.tmdb_id, item.title);
          } else if (act === 'rate') {
            M.openRatePopover(item, btn, () => runDiscovery(false));
          } else if (act === 'dismiss') {
            M.openDismissPopover(item, btn, () => {
              if (S.discoverResult) {
                S.discoverResult.matches = S.discoverResult.matches.filter((x) => !(x.tmdb_id === item.tmdb_id && x.media_type === item.media_type));
                renderDiscoveryTray();
              }
            });
          } else if (act === 'add_wl') {
            if (globalScope.TLApp?.isReadOnly?.()) { M.showToast('Read-only demo mode.'); return; }
            await fetch('/api/watchlist', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                tmdb_id: item.tmdb_id,
                media_type: mt,
                name: item.title,
                year: item.year ?? null,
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
            M.showToast(`Added "${item.title}" to Watchlist`);
            item.in_watchlist = true;
            renderDiscoveryTray();
            globalScope.TLApp?.onMutation?.();
          }
        });
      });
    }

    return {
      load,
      clearSelection,
      // Pure helpers exposed for unit testing
      toggleTraitInList,
      formatMediaMix,
      filterTraitsByCategory,
      buildDiscoverPayload,
    };
  }

  const exported = createController();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exported;
  }
  if (globalScope) {
    globalScope.TLTasteDNA = exported;
  }
})(typeof window !== 'undefined' ? window : globalThis);
