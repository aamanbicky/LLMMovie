/* ==========================================================================
   TasteLens — Modals & Popovers Module
   Title Detail · Trailer Lightbox · Explicit-Like Rate Popover
   Reason-Tagged Dismiss Popover · Add/Import · Retrain · Shortcuts
   ========================================================================== */

(function () {
  'use strict';

  const U = window.TLUtils;

  let activeRateTarget = null;
  let activeRateStar = 4.0;
  let activeRateLiked = false;
  let activeDismissTarget = null;
  let retrainPollTimer = null;

  function showToast(msg, undoAction) {
    const el = document.getElementById('appToast');
    if (!el) return;
    el.innerHTML = `
      <span>${U.esc(msg)}</span>
      ${undoAction ? `<button class="btn btn-sm" id="toastUndoBtn">Undo</button>` : ''}
    `;
    el.classList.add('open');
    if (undoAction) {
      document.getElementById('toastUndoBtn')?.addEventListener('click', () => {
        el.classList.remove('open');
        undoAction();
      });
    }
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.remove('open'), 4500);
  }

  function openBackdrop(id) {
    document.getElementById(id)?.classList.add('open');
  }

  function closeBackdrop(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('open');
    if (id === 'trailerModal') {
      const wrap = document.getElementById('trailerPlayerWrap');
      if (wrap) wrap.innerHTML = '';
    }
  }

  function closeAllPopovers() {
    document.getElementById('ratePopover')?.classList.remove('open');
    document.getElementById('dismissPopover')?.classList.remove('open');
    activeRateTarget = null;
    activeDismissTarget = null;
  }

  function positionPopover(pop, anchorEl) {
    pop.classList.add('open');
    const popW = pop.offsetWidth || 268;
    const popH = pop.offsetHeight || 200;
    const rect = anchorEl ? anchorEl.getBoundingClientRect() : { left: window.innerWidth / 2 - 130, bottom: window.innerHeight / 2 - 80, top: window.innerHeight / 2 };
    let left = Math.min(window.innerWidth - popW - 12, Math.max(12, rect.left - popW / 2 + (rect.width || 0) / 2));
    let top = rect.bottom + 8;
    if (top + popH > window.innerHeight - 12) {
      top = Math.max(12, rect.top - popH - 8);
    }
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }

  /* ---- Quick Rate Popover (Explicit Like — NO auto-liking on >=4.5★) ---- */
  function openRatePopover(item, anchorEl, onSaved) {
    if (window.TLApp?.isReadOnly()) {
      showToast('Read-only demo mode: rating is disabled.');
      return;
    }
    closeAllPopovers();
    activeRateTarget = { item, onSaved };
    activeRateStar = Number(item.rating ?? item.user_rating ?? 4.0) || 4.0;
    activeRateLiked = Boolean(item.is_liked);

    const pop = document.getElementById('ratePopover');
    if (!pop) return;
    const title = item.tmdb_title || item.Name || item.title || 'Rate Title';
    const stars = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5];

    pop.innerHTML = `
      <div class="popover-title">${U.esc(title)}</div>
      <div class="star-grid" id="rateStarGrid">
        ${stars.map((s) => `<button type="button" class="star-opt${s === activeRateStar ? ' selected' : ''}" data-star="${s}">${s}★</button>`).join('')}
      </div>
      <label style="display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--text-secondary);margin-bottom:10px;cursor:pointer">
        <input type="checkbox" id="rateLikedCheck" ${activeRateLiked ? 'checked' : ''} />
        <span>Mark as Liked (heart)</span>
      </label>
      <div style="display:flex;justify-content:flex-end;gap:6px">
        <button type="button" class="btn btn-sm btn-ghost" id="rateCancelBtn">Cancel</button>
        <button type="button" class="btn btn-sm btn-primary" id="rateSubmitBtn">Save Rating</button>
      </div>
    `;

    positionPopover(pop, anchorEl);

    pop.querySelectorAll('[data-star]').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeRateStar = Number(btn.getAttribute('data-star'));
        pop.querySelectorAll('[data-star]').forEach((b) => b.classList.toggle('selected', b === btn));
        // Deliberately do NOT mutate #rateLikedCheck when picking 4.5★ or 5.0★
      });
    });

    const likedEl = document.getElementById('rateLikedCheck');
    likedEl?.addEventListener('change', () => { activeRateLiked = Boolean(likedEl.checked); });
    document.getElementById('rateCancelBtn')?.addEventListener('click', closeAllPopovers);
    document.getElementById('rateSubmitBtn')?.addEventListener('click', async () => {
      const payload = U.buildRatePayload(item, activeRateStar, activeRateLiked);
      try {
        const resp = await fetch('/api/rate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (!resp.ok) throw new Error('Could not save rating');
        const data = await resp.json();
        closeAllPopovers();
        showToast(`Saved ${activeRateStar}★${activeRateLiked ? ' + Liked' : ''} for ${title}`);
        if (typeof onSaved === 'function') onSaved(data, payload);
        window.TLApp?.onMutation(data.pending_changes);
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  /* ---- Reason-Tagged Dismiss Popover ---- */
  function openDismissPopover(item, anchorEl, onDismissed) {
    if (window.TLApp?.isReadOnly()) {
      showToast('Read-only demo mode: dismissing is disabled.');
      return;
    }
    closeAllPopovers();
    activeDismissTarget = { item, onDismissed };
    const pop = document.getElementById('dismissPopover');
    if (!pop) return;
    const title = item.tmdb_title || item.Name || item.title || 'Dismiss Title';
    pop.innerHTML = `
      <div class="popover-title">Hide "${U.esc(title)}"</div>
      <button type="button" class="dismiss-opt" data-reason="not_my_taste">
        <strong>Not my taste</strong>
        <span>Hides title and penalizes similar recommendations</span>
      </button>
      <button type="button" class="dismiss-opt" data-reason="seen_it">
        <strong>Already seen</strong>
        <span>Hides title without penalizing your taste profile</span>
      </button>
      <button type="button" class="dismiss-opt" data-reason="not_tonight">
        <strong>Not in the mood</strong>
        <span>Hides from feed without teaching a negative preference</span>
      </button>
    `;
    positionPopover(pop, anchorEl);

    pop.querySelectorAll('[data-reason]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const reason = btn.getAttribute('data-reason') || 'not_my_taste';
        const tmdbId = Number(item.tmdb_id);
        const mediaType = String(item.media_type || 'movie');
        try {
          const resp = await fetch('/api/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ tmdb_id: tmdbId, media_type: mediaType, action: 'dismiss', reason }),
          });
          if (!resp.ok) throw new Error('Dismiss failed');
          const data = await resp.json();
          closeAllPopovers();
          if (typeof onDismissed === 'function') onDismissed(item, reason);
          window.TLApp?.onMutation(data.pending_changes);
          showToast(`Hidden "${title}" (${reason.replace(/_/g, ' ')})`, async () => {
            await fetch('/api/feedback', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ tmdb_id: tmdbId, media_type: mediaType, action: 'undo_dismiss', reason }),
            });
            window.TLApp?.reloadActive();
          });
        } catch (err) {
          showToast(err.message);
        }
      });
    });
  }

  /* ---- Trailer Lightbox Modal ---- */
  async function openTrailer(mediaType, tmdbId, fallbackTitle) {
    openBackdrop('trailerModal');
    const titleEl = document.getElementById('trailerModalTitle');
    const wrap = document.getElementById('trailerPlayerWrap');
    const tabs = document.getElementById('trailerTabs');
    if (titleEl) titleEl.textContent = fallbackTitle ? `${fallbackTitle} — Trailer` : 'Trailer';
    if (wrap) wrap.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;height:100%;color:var(--text-secondary)">Loading trailer...</div>`;
    if (tabs) tabs.innerHTML = '';

    try {
      const resp = await fetch(`/api/title/${encodeURIComponent(mediaType)}/${encodeURIComponent(tmdbId)}/trailer`);
      if (!resp.ok) throw new Error('Trailer unavailable');
      const data = await resp.json();
      if (titleEl) titleEl.textContent = `${data.title || fallbackTitle || 'Title'}${data.year ? ` (${data.year})` : ''}`;
      const videos = data.videos || [];
      if (!videos.length) {
        wrap.innerHTML = `
          <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;gap:10px;padding:24px;text-align:center">
            <div style="color:var(--text-secondary)">No embedded YouTube trailer found on TMDB.</div>
            <a class="btn btn-primary" href="${U.esc(data.youtube_search_url)}" target="_blank" rel="noopener">Search on YouTube</a>
          </div>`;
        return;
      }
      const playVideo = (v) => {
        wrap.innerHTML = `<iframe src="${U.esc(v.embed_url)}" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen title="${U.esc(v.name)}"></iframe>`;
      };
      playVideo(videos[0]);
      if (videos.length > 1 && tabs) {
        tabs.innerHTML = videos.slice(0, 5).map((v, i) => `
          <button type="button" class="btn btn-sm${i === 0 ? ' btn-active' : ''}" data-vid-idx="${i}">${U.esc(v.type)}: ${U.esc(v.name.slice(0, 28))}</button>
        `).join('');
        tabs.querySelectorAll('[data-vid-idx]').forEach((b) => {
          b.addEventListener('click', () => {
            const idx = Number(b.getAttribute('data-vid-idx'));
            tabs.querySelectorAll('[data-vid-idx]').forEach((x) => x.classList.toggle('btn-active', x === b));
            playVideo(videos[idx]);
          });
        });
      }
    } catch (err) {
      if (wrap) wrap.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;height:100%;color:var(--negative)">${U.esc(err.message)}</div>`;
    }
  }

  /* ---- Rich Title Detail Modal ---- */
  async function openDetail(mediaType, tmdbId) {
    openBackdrop('detailModal');
    const titleEl = document.getElementById('detailModalHeaderTitle');
    const body = document.getElementById('detailModalBody');
    if (titleEl) titleEl.textContent = 'Loading...';
    if (body) body.innerHTML = `<div style="padding:40px 0;text-align:center;color:var(--text-secondary)">Loading title details & ML breakdown...</div>`;

    const mode = window.TLApp?.getModelMode() || 'standard';
    try {
      const resp = await fetch(`/api/title/${encodeURIComponent(mediaType)}/${encodeURIComponent(tmdbId)}?model_mode=${encodeURIComponent(mode)}`);
      if (!resp.ok) throw new Error('Could not load title details');
      const d = await resp.json();
      renderDetailBody(d, mode);
    } catch (err) {
      if (body) body.innerHTML = `<div class="empty-state"><h3>Unavailable</h3><p>${U.esc(err.message)}</p></div>`;
    }
  }

  function renderDetailBody(d, activeMode) {
    const titleEl = document.getElementById('detailModalHeaderTitle');
    const body = document.getElementById('detailModalBody');
    if (!body) return;
    if (titleEl) titleEl.textContent = `${d.title}${d.year ? ` (${d.year})` : ''}`;

    const mlModel = (d.ml?.models || {})[activeMode] || (d.ml?.models || {}).standard || null;
    const rt = d.ratings || {};
    const us = d.user_status || {};
    const cr = d.credits || {};
    const runtimeStr = U.formatRuntime(d.runtime_min, d.media_type);
    const metaParts = [
      d.media_type === 'tv' ? 'TV Series' : 'Film',
      d.year ? String(d.year) : '',
      runtimeStr,
      d.number_of_seasons ? `${d.number_of_seasons} Seasons` : '',
      d.original_language ? d.original_language.toUpperCase() : '',
    ].filter(Boolean);

    const wp = d.watch_providers || {};
    const availCountries = wp.available_countries || [];
    const defaultCountry = availCountries.includes('US') ? 'US' : (availCountries.includes('IN') ? 'IN' : availCountries[0] || '');

    const renderDrivers = (list, isNeg) => {
      if (!list || !list.length) return `<div style="font-size:12.5px;color:var(--text-muted)">None notable</div>`;
      const maxAbs = Math.max(...list.map((x) => Math.abs(x.contribution || 0)), 0.05);
      return list.map((it) => {
        const pct = Math.min(100, Math.round((Math.abs(it.contribution) / maxAbs) * 100));
        return `
          <div class="driver-bar-row">
            <span>${U.esc(it.label)}</span>
            <div class="bar-track"><div class="bar-fill ${isNeg ? 'neg' : 'pos'}" style="width:${pct}%"></div></div>
            <span class="num" style="text-align:right;color:${isNeg ? 'var(--negative)' : 'var(--positive)'}">${it.contribution > 0 ? '+' : ''}${it.contribution.toFixed(2)}</span>
          </div>
        `;
      }).join('');
    };

    const crewHtml = (d.crew_history || []).length
      ? d.crew_history.map((c) => `
          <div class="mini-card" style="cursor:default">
            <div style="font-weight:600;font-size:13px">${U.esc(c.name)}</div>
            <div class="meta-line">${U.esc(c.role)} · ${c.count} rated · avg ${c.avg_rating != null ? `${c.avg_rating}★` : '—'}</div>
            <div style="margin-top:6px;display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--text-secondary)">
              ${(c.films || []).slice(0, 4).map((f) => `<div class="tbl-title-link" style="font-weight:400" data-open-detail="${U.esc(f.media_type)}:${U.esc(f.tmdb_id)}">${U.esc(f.title)} (${U.esc(f.year || '')}) — <span class="num" style="color:var(--accent)">${f.rating}★</span></div>`).join('')}
            </div>
          </div>
        `).join('')
      : '';

    const relatedLoved = (d.related_rated?.loved || []);
    const similarUnseen = (d.similar_unseen?.best_matches || []);

    const links = d.links || {};
    const linkPairs = [
      ['imdb', 'IMDb'],
      ['letterboxd', 'Letterboxd'],
      ['tmdb', 'TMDB'],
      ['rt', 'Rotten Tomatoes'],
      ['metacritic', 'Metacritic'],
      ['wikipedia', 'Wikipedia'],
    ].filter(([k]) => links[k]);

    body.innerHTML = `
      <div class="detail-hero">
        ${d.backdrop_url ? `<div class="detail-backdrop" style="background-image:url('${U.esc(d.backdrop_url)}')"></div>` : ''}
        <div class="detail-hero-inner">
          ${d.poster_url
            ? `<img class="detail-poster" src="${U.esc(d.poster_url)}" alt="${U.esc(d.title)} poster" />`
            : `<div class="detail-poster" style="display:flex;align-items:center;justify-content:center;color:var(--text-muted)">${U.svgIcon('film', 32)}</div>`
          }
          <div style="min-width:0">
            <h3 class="detail-title">${U.esc(d.title)}</h3>
            <div class="meta-line" style="margin-bottom:4px">${U.esc(metaParts.join(' · '))}</div>
            ${d.genres?.length ? `<div class="meta-line" style="color:var(--text-primary);margin-bottom:6px">${U.esc(d.genres.join(' · '))}</div>` : ''}
            ${d.tagline ? `<p class="detail-tagline">"${U.esc(d.tagline)}"</p>` : ''}
            <div class="detail-metrics">
              ${mlModel ? `<div class="detail-metric"><span class="lbl">Predicted</span><span class="val" style="color:var(--accent)">${mlModel.pred_rating.toFixed(2)}★</span></div>` : ''}
              ${mlModel ? `<div class="detail-metric"><span class="lbl">P(Elite)</span><span class="val" style="color:var(--positive)">${Math.round(mlModel.p_elite * 100)}%</span></div>` : ''}
              ${us.is_rated ? `<div class="detail-metric"><span class="lbl">Your Rating</span><span class="val" style="color:var(--accent)">${us.user_rating}★${us.is_liked ? ' ♥' : ''}</span></div>` : ''}
              ${rt.imdb_rating ? `<div class="detail-metric"><span class="lbl">IMDb</span><span class="val">${rt.imdb_rating}</span></div>` : ''}
              ${rt.rt_tomatometer != null ? `<div class="detail-metric"><span class="lbl">RT</span><span class="val">${Math.round(rt.rt_tomatometer)}%</span></div>` : ''}
              ${rt.metacritic_score != null ? `<div class="detail-metric"><span class="lbl">Metacritic</span><span class="val">${Math.round(rt.metacritic_score)}</span></div>` : ''}
              ${rt.vote_average ? `<div class="detail-metric"><span class="lbl">TMDB</span><span class="val">${rt.vote_average.toFixed(1)}</span></div>` : ''}
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:8px">
              <button type="button" class="btn btn-sm btn-primary" id="detailTrailerBtn">${U.svgIcon('play', 13)} Trailer</button>
              <button type="button" class="btn btn-sm" id="detailRateBtn">${U.svgIcon('star', 13)} ${us.is_rated ? 'Update Rating' : 'Rate'}</button>
              <button type="button" class="btn btn-sm" id="detailWlBtn">${U.svgIcon(us.in_watchlist ? 'bookmarkFill' : 'bookmark', 13)} ${us.in_watchlist ? 'In Watchlist' : 'Watchlist'}</button>
              <button type="button" class="btn btn-sm btn-danger" id="detailDismissBtn">${U.svgIcon('x', 13)} Dismiss</button>
            </div>
          </div>
        </div>
      </div>

      ${d.overview ? `<div class="detail-section"><h4>Synopsis</h4><p style="margin:0;color:var(--text-secondary);line-height:1.6">${U.esc(d.overview)}</p></div>` : ''}

      ${rt.awards_text ? `<div class="detail-section"><h4>Awards & Recognition</h4><div style="font-size:13px;color:var(--accent)">${U.esc(rt.awards_text)}</div></div>` : ''}

      ${mlModel ? `
        <div class="detail-section">
          <h4>Model Attribution Breakdown (Ensemble)</h4>
          <div class="section-grid-2" style="margin-bottom:0">
            <div>
              <div style="font-size:12px;color:var(--positive);font-weight:600;margin-bottom:4px">Positive Drivers</div>
              ${renderDrivers(mlModel.positive_drivers, false)}
            </div>
            <div>
              <div style="font-size:12px;color:var(--negative);font-weight:600;margin-bottom:4px">Negative Drags</div>
              ${renderDrivers(mlModel.negative_drags, true)}
            </div>
          </div>
        </div>
      ` : ''}

      ${availCountries.length ? `
        <div class="detail-section">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">
            <h4 style="margin:0">Where to Watch</h4>
            <select class="select" id="wpCountrySelect" style="height:28px;font-size:12px">
              ${availCountries.map((c) => `<option value="${U.esc(c)}"${c === defaultCountry ? ' selected' : ''}>${U.esc(c)}</option>`).join('')}
            </select>
          </div>
          <div id="wpProvidersBody" style="font-size:13px;color:var(--text-secondary)"></div>
        </div>
      ` : ''}

      <div class="detail-section">
        <h4>Key Credits</h4>
        <div style="display:flex;flex-direction:column;gap:4px;font-size:13px;color:var(--text-secondary)">
          ${cr.directors?.length ? `<div><strong style="color:var(--text-primary)">Director:</strong> ${U.esc(cr.directors.join(', '))}</div>` : ''}
          ${cr.writers?.length ? `<div><strong style="color:var(--text-primary)">Writers:</strong> ${U.esc(cr.writers.slice(0, 4).join(', '))}</div>` : ''}
          ${cr.cinematographers?.length ? `<div><strong style="color:var(--text-primary)">Cinematography:</strong> ${U.esc(cr.cinematographers.join(', '))}</div>` : ''}
          ${cr.composers?.length ? `<div><strong style="color:var(--text-primary)">Score:</strong> ${U.esc(cr.composers.join(', '))}</div>` : ''}
          ${cr.cast?.length ? `<div><strong style="color:var(--text-primary)">Cast:</strong> ${U.esc(cr.cast.slice(0, 6).map((c) => c.name).join(', '))}</div>` : ''}
        </div>
      </div>

      ${crewHtml ? `<div class="detail-section"><h4>Your History With This Crew</h4><div class="mini-card-grid">${crewHtml}</div></div>` : ''}

      ${relatedLoved.length ? `
        <div class="detail-section">
          <h4>Closest Films You Loved</h4>
          <div class="mini-card-grid">
            ${relatedLoved.map((r) => `
              <div class="mini-card" data-open-detail="${U.esc(r.media_type)}:${U.esc(r.tmdb_id)}">
                <div style="font-weight:600;font-size:13px">${U.esc(r.title)}</div>
                <div class="meta-line">${U.esc(r.year || '')} · <span class="num" style="color:var(--accent)">${r.rating}★</span> · ${Math.round((r.similarity || 0) * 100)}% match</div>
              </div>
            `).join('')}
          </div>
        </div>
      ` : ''}

      ${similarUnseen.length ? `
        <div class="detail-section">
          <h4>Similar Unseen Recommendations</h4>
          <div class="mini-card-grid">
            ${similarUnseen.slice(0, 6).map((r) => `
              <div class="mini-card" data-open-detail="${U.esc(r.media_type)}:${U.esc(r.tmdb_id)}">
                <div style="font-weight:600;font-size:13px">${U.esc(r.title)}</div>
                <div class="meta-line">${U.esc(r.year || '')}${r.pred_rating ? ` · <span class="num" style="color:var(--accent)">${r.pred_rating.toFixed(2)}★</span>` : ''} · ${Math.round((r.similarity || 0) * 100)}% match</div>
              </div>
            `).join('')}
          </div>
        </div>
      ` : ''}

      ${linkPairs.length ? `
        <div class="detail-section" style="margin-bottom:0">
          <h4>External Links</h4>
          <div class="detail-links">
            ${linkPairs.map(([k, lbl]) => `<a class="btn btn-sm" href="${U.esc(links[k])}" target="_blank" rel="noopener">${U.esc(lbl)} ${U.svgIcon('external', 12)}</a>`).join('')}
          </div>
        </div>
      ` : ''}
    `;

    // Wire watch provider switcher
    const renderWp = (code) => {
      const box = document.getElementById('wpProvidersBody');
      if (!box) return;
      const bucket = (wp.countries || {})[code] || {};
      const lines = [];
      if (bucket.flatrate?.length) lines.push(`<div><strong style="color:var(--positive)">Stream:</strong> ${U.esc(bucket.flatrate.map((p) => p.name).join(', '))}</div>`);
      if (bucket.free?.length) lines.push(`<div><strong style="color:var(--info)">Free:</strong> ${U.esc(bucket.free.map((p) => p.name).join(', '))}</div>`);
      if (bucket.rent?.length) lines.push(`<div><strong style="color:var(--text-primary)">Rent:</strong> ${U.esc(bucket.rent.map((p) => p.name).join(', '))}</div>`);
      if (bucket.buy?.length) lines.push(`<div><strong style="color:var(--text-primary)">Buy:</strong> ${U.esc(bucket.buy.map((p) => p.name).join(', '))}</div>`);
      box.innerHTML = lines.join('') || 'Not listed in this region.';
    };
    if (defaultCountry) renderWp(defaultCountry);
    document.getElementById('wpCountrySelect')?.addEventListener('change', (e) => renderWp(e.target.value));

    // Wire modal action buttons
    const itemProxy = {
      tmdb_id: d.tmdb_id,
      media_type: d.media_type,
      title: d.title,
      year: d.year,
      rating: us.user_rating,
      is_liked: us.is_liked,
      letterboxd_uri: us.letterboxd_uri,
      genres: d.genres,
      directors: cr.directors,
      original_language: d.original_language,
      vote_average: rt.vote_average,
      pred_rating: mlModel?.pred_rating,
      p_elite: mlModel?.p_elite,
    };

    document.getElementById('detailTrailerBtn')?.addEventListener('click', () => openTrailer(d.media_type, d.tmdb_id, d.title));
    document.getElementById('detailRateBtn')?.addEventListener('click', (e) => openRatePopover(itemProxy, e.currentTarget, () => openDetail(d.media_type, d.tmdb_id)));
    document.getElementById('detailDismissBtn')?.addEventListener('click', (e) => openDismissPopover(itemProxy, e.currentTarget, () => {
      closeBackdrop('detailModal');
      window.TLApp?.reloadActive();
    }));
    document.getElementById('detailWlBtn')?.addEventListener('click', async () => {
      if (window.TLApp?.isReadOnly()) {
        showToast('Read-only demo mode.');
        return;
      }
      if (us.in_watchlist) {
        await fetch(`/api/watchlist/${encodeURIComponent(d.media_type)}/${encodeURIComponent(d.tmdb_id)}`, { method: 'DELETE' });
        showToast(`Removed "${d.title}" from Watchlist`);
      } else {
        await fetch('/api/watchlist', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            tmdb_id: d.tmdb_id,
            media_type: d.media_type,
            name: d.title,
            year: d.year,
            pred_rating: mlModel?.pred_rating ?? null,
            p_elite: mlModel?.p_elite ?? null,
            vote_average: rt.vote_average ?? null,
            genres: d.genres || [],
            directors: cr.directors || [],
            original_language: d.original_language || '',
          }),
        });
        showToast(`Added "${d.title}" to Watchlist`);
      }
      window.TLApp?.onMutation();
      openDetail(d.media_type, d.tmdb_id);
    });
  }

  /* ---- Pick For Me Spotlight Modal ---- */
  function openSpotlight(poolRows, mediaType) {
    if (!poolRows || !poolRows.length) {
      showToast('No matching titles in current view to pick from.');
      return;
    }
    const topSlice = poolRows.slice(0, Math.min(25, poolRows.length));
    const pick = topSlice[Math.floor(Math.random() * topSlice.length)];
    const body = document.getElementById('spotlightBody');
    if (!body) return;
    const title = pick.tmdb_title || pick.Name || pick.title || 'Title';
    const year = pick.release_year || pick.Year || pick.year || '';
    const mt = pick.media_type || mediaType || 'movie';
    const drivers = U.parseDrivers(pick.top_drivers).slice(0, 3).map((d) => d.text).join(' · ');

    body.innerHTML = `
      <div class="spotlight-card">
        ${pick.poster_url
          ? `<img class="detail-poster" style="width:150px" src="${U.esc(pick.poster_url)}" alt="${U.esc(title)}" />`
          : `<div class="detail-poster" style="width:150px;display:flex;align-items:center;justify-content:center;color:var(--text-muted)">${U.svgIcon('film', 32)}</div>`
        }
        <div>
          <h3 style="margin:0 0 4px;font-family:var(--font-display);font-size:20px">${U.esc(title)} ${year ? `<span style="color:var(--text-muted);font-weight:400">(${U.esc(year)})</span>` : ''}</h3>
          <div class="meta-line" style="margin-bottom:10px">${U.esc((pick.genres || []).join(' · '))}${pick.runtime_min ? ` · ${U.formatRuntime(pick.runtime_min, mt)}` : ''}</div>
          <div class="ratings-inline" style="margin-bottom:10px">
            <span style="color:var(--accent)"><strong>${U.formatStars(pick.pred_rating)}</strong> predicted</span>
            <span style="color:var(--positive)"><strong>${U.formatPct(pick.p_elite)}</strong> elite</span>
            ${pick.imdb_rating ? `<span>IMDb <strong>${pick.imdb_rating}</strong></span>` : ''}
          </div>
          ${pick.overview ? `<p style="margin:0 0 10px;font-size:13px;color:var(--text-secondary)">${U.esc(pick.overview)}</p>` : ''}
          ${drivers ? `<div style="font-size:12px;color:var(--positive);margin-bottom:14px">${U.esc(drivers)}</div>` : ''}
          <div style="display:flex;flex-wrap:wrap;gap:8px">
            <button type="button" class="btn btn-primary btn-sm" id="spotDetailBtn">Full Details</button>
            <button type="button" class="btn btn-sm" id="spotTrailerBtn">${U.svgIcon('play', 13)} Trailer</button>
            <button type="button" class="btn btn-sm" id="spotRerollBtn">${U.svgIcon('dice', 13)} Pick Another</button>
          </div>
        </div>
      </div>
    `;
    openBackdrop('spotlightModal');
    document.getElementById('spotDetailBtn')?.addEventListener('click', () => {
      closeBackdrop('spotlightModal');
      openDetail(mt, pick.tmdb_id);
    });
    document.getElementById('spotTrailerBtn')?.addEventListener('click', () => openTrailer(mt, pick.tmdb_id, title));
    document.getElementById('spotRerollBtn')?.addEventListener('click', () => openSpotlight(poolRows, mediaType));
  }

  /* ---- Add / Import Modal ---- */
  function openAddImportModal() {
    openBackdrop('addImportModal');
    document.getElementById('tmdbSearchInput')?.focus();
  }

  async function runTmdbQuickSearch() {
    const q = (document.getElementById('tmdbSearchInput')?.value || '').trim();
    const out = document.getElementById('tmdbSearchResults');
    if (!q || !out) return;
    out.innerHTML = `<div style="color:var(--text-muted);padding:12px 0">Searching TMDB...</div>`;
    try {
      const resp = await fetch(`/api/tmdb/search?q=${encodeURIComponent(q)}&media_type=multi`);
      if (!resp.ok) throw new Error('Search failed');
      const rows = await resp.json();
      if (!rows.length) {
        out.innerHTML = `<div style="color:var(--text-muted);padding:12px 0">No results found for "${U.esc(q)}".</div>`;
        return;
      }
      out.innerHTML = rows.map((r, i) => `
        <div class="neighbor-item">
          <div style="display:flex;gap:10px;min-width:0">
            ${r.poster_url ? `<img class="tbl-thumb" src="${U.esc(r.poster_url)}" alt="" />` : ''}
            <div style="min-width:0">
              <div class="tbl-title-link" data-open-detail="${U.esc(r.media_type)}:${U.esc(r.tmdb_id)}">${U.esc(r.title)} ${r.year ? `(${U.esc(r.year)})` : ''}</div>
              <div class="meta-line">${r.media_type === 'tv' ? 'TV Series' : 'Film'}${r.vote_average ? ` · TMDB ${Number(r.vote_average).toFixed(1)}` : ''}</div>
            </div>
          </div>
          <div style="display:flex;gap:6px;flex-shrink:0">
            <button type="button" class="btn btn-sm" data-qs-rate="${i}">Rate</button>
            <button type="button" class="btn btn-sm" data-qs-wl="${i}">Watchlist</button>
          </div>
        </div>
      `).join('');
      out.querySelectorAll('[data-qs-rate]').forEach((btn) => {
        btn.addEventListener('click', (e) => {
          const item = rows[Number(btn.getAttribute('data-qs-rate'))];
          openRatePopover(item, e.currentTarget);
        });
      });
      out.querySelectorAll('[data-qs-wl]').forEach((btn) => {
        btn.addEventListener('click', async () => {
          const item = rows[Number(btn.getAttribute('data-qs-wl'))];
          await fetch('/api/watchlist', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              tmdb_id: item.tmdb_id,
              media_type: item.media_type,
              name: item.title,
              year: item.year,
              vote_average: item.vote_average,
            }),
          });
          showToast(`Added "${item.title}" to Watchlist`);
          window.TLApp?.onMutation();
        });
      });
    } catch (err) {
      out.innerHTML = `<div style="color:var(--negative)">${U.esc(err.message)}</div>`;
    }
  }

  /* ---- Retrain Modal ---- */
  function openRetrainModal() {
    openBackdrop('retrainModal');
    pollRetrainStatus();
  }

  async function startRetrain() {
    const mode = document.getElementById('retrainModeSelect')?.value || 'standard';
    const refreshPool = Boolean(document.getElementById('retrainRefreshPool')?.checked);
    const btn = document.getElementById('retrainStartBtn');
    if (btn) btn.disabled = true;
    try {
      const resp = await fetch('/api/retrain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, refresh_pool: refreshPool }),
      });
      if (!resp.ok) throw new Error('Retrain request failed');
      pollRetrainStatus();
    } catch (err) {
      showToast(err.message);
      if (btn) btn.disabled = false;
    }
  }

  async function pollRetrainStatus() {
    try {
      const resp = await fetch('/api/retrain/status');
      if (!resp.ok) return;
      const st = await resp.json();
      const statusEl = document.getElementById('retrainStatusText');
      const logEl = document.getElementById('retrainLogOutput');
      const btn = document.getElementById('retrainStartBtn');
      if (statusEl) {
        statusEl.textContent = st.status === 'running'
          ? `Running (${st.current_step || 'working'})...`
          : (st.status === 'done' ? 'Completed successfully' : (st.status === 'error' ? `Error: ${st.error}` : 'Ready to retrain'));
      }
      if (logEl) {
        logEl.textContent = (st.logs || []).join('\n') || 'No recent training logs.';
        logEl.scrollTop = logEl.scrollHeight;
      }
      if (btn) btn.disabled = st.status === 'running';
      clearTimeout(retrainPollTimer);
      if (st.status === 'running') {
        retrainPollTimer = setTimeout(pollRetrainStatus, 1800);
      } else if (st.status === 'done') {
        window.TLApp?.reloadAll();
      }
    } catch (_) {
      /* ignore transient poll failures */
    }
  }

  function initModals() {
    // Backdrop click-to-close + X buttons
    document.querySelectorAll('.modal-backdrop').forEach((bd) => {
      bd.addEventListener('click', (e) => {
        if (e.target === bd) closeBackdrop(bd.id);
      });
    });
    document.querySelectorAll('[data-close-modal]').forEach((btn) => {
      btn.addEventListener('click', () => closeBackdrop(btn.getAttribute('data-close-modal')));
    });

    // Global click outside popovers
    document.addEventListener('click', (e) => {
      const rp = document.getElementById('ratePopover');
      const dp = document.getElementById('dismissPopover');
      if (rp?.classList.contains('open') && !rp.contains(e.target) && !e.target.closest('[data-action="rate"], #detailRateBtn, [data-qs-rate]')) {
        rp.classList.remove('open');
      }
      if (dp?.classList.contains('open') && !dp.contains(e.target) && !e.target.closest('[data-action="dismiss"], #detailDismissBtn')) {
        dp.classList.remove('open');
      }
    });

    // Delegate [data-open-detail] clicks anywhere in the document
    document.addEventListener('click', (e) => {
      const el = e.target.closest('[data-open-detail]');
      if (!el) return;
      const spec = el.getAttribute('data-open-detail') || '';
      const [mt, id] = spec.split(':');
      if (mt && id) openDetail(mt, Number(id));
    });

    // Quick search & upload form
    document.getElementById('tmdbSearchBtn')?.addEventListener('click', runTmdbQuickSearch);
    document.getElementById('tmdbSearchInput')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') runTmdbQuickSearch();
    });
    document.getElementById('uploadCsvForm')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      const input = document.getElementById('uploadCsvInput');
      if (!input?.files?.length) {
        showToast('Choose a Letterboxd CSV or ZIP export first.');
        return;
      }
      const fd = new FormData();
      fd.append('file', input.files[0]);
      fd.append('auto_retrain', 'false');
      try {
        const resp = await fetch('/api/upload', { method: 'POST', body: fd });
        if (!resp.ok) throw new Error('Upload failed');
        const data = await resp.json();
        showToast(`Imported: ${(data.updated_files || []).join(', ') || 'files updated'}`);
        closeBackdrop('addImportModal');
        window.TLApp?.reloadAll();
      } catch (err) {
        showToast(err.message);
      }
    });

    document.getElementById('retrainStartBtn')?.addEventListener('click', startRetrain);
  }

  window.TLModals = {
    init: initModals,
    showToast,
    openBackdrop,
    closeBackdrop,
    closeAllPopovers,
    openRatePopover,
    openDismissPopover,
    openTrailer,
    openDetail,
    openSpotlight,
    openAddImportModal,
    openRetrainModal,
  };
})();
