/* Title Detail Modal, Inline Trailer Player, External Links, Mood Search, Pick For Me & Rated Library */

const COUNTRY_NAMES = {
  US: "United States",
  MY: "Malaysia",
  GB: "United Kingdom",
  IN: "India",
  SG: "Singapore",
  CA: "Canada",
  AU: "Australia",
  DE: "Germany",
  FR: "France",
  JP: "Japan",
  KR: "South Korea",
  ID: "Indonesia",
  TH: "Thailand",
  PH: "Philippines",
  NL: "Netherlands",
  ES: "Spain",
  IT: "Italy",
  BR: "Brazil",
  MX: "Mexico",
  NZ: "New Zealand",
};

const MOOD_PRESETS = [
  "slow-burn psychological tension",
  "rainy melancholic neo-noir",
  "mind-bending sci-fi mystery",
  "visually stunning poetic cinema",
  "gritty intense crime thriller",
  "warm comforting witty story",
];

const MOOD_SCORES = { watchlist: null, movies: null, series: null };
const MOOD_QUERY = { watchlist: "", movies: "", series: "" };
const MODAL_HISTORY = [];
let CURRENT_DETAIL = null;
let CURRENT_MODAL_VIDEO_IDX = 0;
let CURRENT_SIM_TAB = "best_matches";
let CURRENT_LIGHTBOX_DATA = null;
let RATED_LOADED = false;
let RATED_TITLE_LOOKUP = new Map();

function applyDemoReadonlyUI() {
  const badge = document.getElementById("hdr-demo-badge");
  if (badge) badge.style.display = DEMO_READONLY ? "inline-flex" : "none";
  if (!DEMO_READONLY) return;
  for (const id of ["btn-retrain-top", "btn-retrain-panel", "btn-dd-activate", "btn-save-retrain-probes"]) {
    const el = document.getElementById(id);
    if (el) {
      el.disabled = true;
      el.title = "Disabled in Read-Only Demo mode";
    }
  }
}

function getWatchCountry() {
  try {
    return localStorage.getItem("lb_ml_watch_country") || "US";
  } catch {
    return "US";
  }
}

function setWatchCountry(code) {
  try {
    localStorage.setItem("lb_ml_watch_country", code);
  } catch {
    // ignore storage errors
  }
  if (CURRENT_DETAIL) {
    renderWatchProvidersSection(CURRENT_DETAIL);
  }
}

function jsArg(s) {
  return esc(JSON.stringify(String(s ?? "")));
}

function makeTitleKey(name, year) {
  const n = String(name || "").toLowerCase().trim();
  return year ? `${n} (${year})` : n;
}

function buildGoQuery(row, fallbackMediaType = "movie") {
  const tid = row.tmdb_id != null ? String(row.tmdb_id) : "";
  const mt = row.media_type || fallbackMediaType || "movie";
  const iid = row.imdb_id || "";
  const title = row.Name || row.tmdb_title || row.title || "";
  const lb = row.letterboxd_uri || (row["Letterboxd URI"] && String(row["Letterboxd URI"]).startsWith("http") ? row["Letterboxd URI"] : "");
  return `tmdb_id=${encodeURIComponent(tid)}&media_type=${encodeURIComponent(mt)}&imdb_id=${encodeURIComponent(iid)}&title=${encodeURIComponent(title)}&letterboxd_uri=${encodeURIComponent(lb)}`;
}

function buildRatingLinksHtml(row, fallbackMediaType = "movie") {
  const tid = row.tmdb_id != null ? Number(row.tmdb_id) : null;
  const mt = row.media_type || fallbackMediaType || "movie";
  const iid = String(row.imdb_id || "").trim();
  const title = row.Name || row.tmdb_title || row.title || "";
  const lbRaw = row.letterboxd_uri || row["Letterboxd URI"] || "";
  const q = buildGoQuery(row, mt);

  const parts = [];
  if (row.imdb_rating != null) {
    const href = iid.startsWith("tt") ? `https://www.imdb.com/title/${encodeURIComponent(iid)}/` : `/api/go/imdb?${q}`;
    parts.push(`<a class="rating-link imdb" href="${href}" target="_blank" rel="noopener" onclick="event.stopPropagation()" title="Open on IMDb">IMDb ${Number(row.imdb_rating).toFixed(1)}</a>`);
  } else if (iid.startsWith("tt")) {
    parts.push(`<a class="rating-link imdb" href="https://www.imdb.com/title/${encodeURIComponent(iid)}/" target="_blank" rel="noopener" onclick="event.stopPropagation()" title="Open on IMDb">IMDb ↗</a>`);
  }

  if (row.rt_tomatometer != null) {
    parts.push(`<a class="rating-link rt" href="/api/go/rt?${q}" target="_blank" rel="noopener" onclick="event.stopPropagation()" title="Open on Rotten Tomatoes">RT ${Math.round(Number(row.rt_tomatometer))}%</a>`);
  }
  if (row.metacritic_score != null) {
    parts.push(`<a class="rating-link mc" href="/api/go/metacritic?${q}" target="_blank" rel="noopener" onclick="event.stopPropagation()" title="Open on Metacritic">MC ${Math.round(Number(row.metacritic_score))}</a>`);
  }
  if (row.vote_average != null && tid) {
    parts.push(`<a class="rating-link tmdb" href="https://www.themoviedb.org/${mt}/${tid}" target="_blank" rel="noopener" onclick="event.stopPropagation()" title="Open on TMDB">TMDB ${Number(row.vote_average).toFixed(1)}</a>`);
  }

  let lbHref = "";
  if (lbRaw && String(lbRaw).startsWith("http")) {
    lbHref = String(lbRaw);
  } else if (tid && mt === "movie") {
    lbHref = `https://letterboxd.com/tmdb/${tid}/`;
  } else if (title) {
    lbHref = `/api/go/letterboxd?${q}`;
  }
  if (lbHref) {
    parts.push(`<a class="rating-link lb" href="${esc(lbHref)}" target="_blank" rel="noopener" onclick="event.stopPropagation()" title="Open on Letterboxd">LB ↗</a>`);
  }

  return parts.length ? `<div class="rating-links">${parts.join("")}</div>` : "-";
}

function getRuntimeDecadePass(r, runtimeFilter, decadeFilter) {
  if (runtimeFilter) {
    const rt = r.runtime_min != null ? Number(r.runtime_min) : null;
    if (rt == null || Number.isNaN(rt)) return false;
    if (runtimeFilter === "short" && rt > 100) return false;
    if (runtimeFilter === "medium" && (rt <= 100 || rt > 130)) return false;
    if (runtimeFilter === "long" && rt <= 130) return false;
  }
  if (decadeFilter) {
    const yr = Number(r.Year || r.release_year || r.year || 0);
    if (!yr) return false;
    if (decadeFilter === "2020s" && yr < 2020) return false;
    if (decadeFilter === "2010s" && (yr < 2010 || yr >= 2020)) return false;
    if (decadeFilter === "2000s" && (yr < 2000 || yr >= 2010)) return false;
    if (decadeFilter === "1990s" && (yr < 1990 || yr >= 2000)) return false;
    if (decadeFilter === "classic" && yr >= 1990) return false;
  }
  return true;
}

function initMoodBars() {
  for (const [kind, prefix] of [["watchlist", "wl"], ["movies", "mv"], ["series", "tv"]]) {
    const wrap = document.getElementById(`${prefix}-mood-chips`);
    if (!wrap) continue;
    wrap.innerHTML = `<span class="muted" style="font-size:0.75rem">Vibes:</span>` +
      MOOD_PRESETS.map(p =>
        `<button type="button" class="mood-chip" onclick="setMoodChip(${jsArg(kind)}, ${jsArg(p)})">${esc(p)}</button>`
      ).join("");
  }
}

function setMoodChip(kind, text) {
  const prefix = kind === "watchlist" ? "wl" : (kind === "movies" ? "mv" : "tv");
  const inp = document.getElementById(`${prefix}-mood-input`);
  if (inp) inp.value = text;
  applyMoodRank(kind);
}

async function applyMoodRank(kind) {
  const prefix = kind === "watchlist" ? "wl" : (kind === "movies" ? "mv" : "tv");
  const inp = document.getElementById(`${prefix}-mood-input`);
  const mood = inp ? inp.value.trim() : "";
  if (!mood) {
    clearMoodRank(kind);
    return;
  }
  const rows = getActiveRows(kind);
  if (!rows.length) {
    showToast("No items loaded to rank by mood.");
    return;
  }
  const statusEl = document.getElementById(`${prefix}-mood-status`);
  if (statusEl) {
    statusEl.style.display = "inline-flex";
    statusEl.textContent = "Scoring mood...";
  }
  try {
    const payloadItems = rows.map(r => ({
      tmdb_id: r.tmdb_id,
      media_type: r.media_type || (kind === "series" ? "tv" : "movie"),
      title: r.Name || r.tmdb_title || r.title || "",
      genres: r.genres || [],
      directors: r.directors || [],
      overview: r.overview || "",
    })).filter(it => it.tmdb_id != null);

    const res = await fetch("/api/mood-rank", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mood, items: payloadItems }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    MOOD_SCORES[kind] = data.scores || {};
    MOOD_QUERY[kind] = mood;
    const sortEl = document.getElementById(`${prefix}-sort`);
    if (sortEl) {
      if (!sortEl.querySelector("option[value='mood_blend']")) {
        const opt = document.createElement("option");
        opt.value = "mood_blend";
        opt.textContent = "Sort: Mood + Taste Match";
        sortEl.prepend(opt);
      }
      sortEl.value = "mood_blend";
    }
    if (statusEl) {
      statusEl.textContent = `Mood: "${mood}"`;
      statusEl.className = "pill accent";
    }
    const clrBtn = document.getElementById(`${prefix}-mood-clear`);
    if (clrBtn) clrBtn.style.display = "inline-flex";
    renderTable(kind);
  } catch (e) {
    if (statusEl) statusEl.style.display = "none";
    showToast(`Mood scoring failed: ${e.message}`);
  }
}

function clearMoodRank(kind) {
  const prefix = kind === "watchlist" ? "wl" : (kind === "movies" ? "mv" : "tv");
  MOOD_SCORES[kind] = null;
  MOOD_QUERY[kind] = "";
  const inp = document.getElementById(`${prefix}-mood-input`);
  if (inp) inp.value = "";
  const statusEl = document.getElementById(`${prefix}-mood-status`);
  if (statusEl) statusEl.style.display = "none";
  const clrBtn = document.getElementById(`${prefix}-mood-clear`);
  if (clrBtn) clrBtn.style.display = "none";
  const sortEl = document.getElementById(`${prefix}-sort`);
  if (sortEl && sortEl.value === "mood_blend") {
    sortEl.value = "composite_score";
  }
  renderTable(kind);
}

function pickRandomForMe(kind) {
  const rows = typeof getFilteredSortedRows === "function" ? getFilteredSortedRows(kind) : getActiveRows(kind);
  const eligible = rows.filter(r => r.tmdb_id != null);
  if (!eligible.length) {
    showToast("No matching titles in this filter to pick from.");
    return;
  }
  const pool = eligible.slice(0, Math.min(15, eligible.length));
  // Favor top-ranked picks softly via triangular weights
  const weights = pool.map((_, idx) => pool.length - idx);
  const total = weights.reduce((a, b) => a + b, 0);
  let r = Math.random() * total;
  let chosen = pool[0];
  for (let i = 0; i < pool.length; i++) {
    r -= weights[i];
    if (r <= 0) {
      chosen = pool[i];
      break;
    }
  }
  const mt = chosen.media_type || (kind === "series" ? "tv" : "movie");
  const title = chosen.Name || chosen.tmdb_title || chosen.title || "Pick";
  showToast(`🎲 Tonight's Pick: "${title}"`);
  openTitleDetail(mt, Number(chosen.tmdb_id), title);
}

/* =========================================================================
   TRAILER LIGHTBOX (Quick-play from tables & search)
   ========================================================================= */

async function openTrailerLightbox(mediaType, tmdbId, fallbackTitle = "Trailer") {
  const lb = document.getElementById("trailer-lightbox");
  const titleEl = document.getElementById("lb-title");
  const bodyEl = document.getElementById("lb-body");
  titleEl.textContent = `▶ ${fallbackTitle}`;
  bodyEl.innerHTML = `<div class="muted" style="padding:36px;text-align:center">Loading YouTube trailer...</div>`;
  lb.classList.add("open");

  try {
    const res = await fetch(`/api/title/${encodeURIComponent(mediaType)}/${Number(tmdbId)}/trailer`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    CURRENT_LIGHTBOX_DATA = data;
    titleEl.textContent = `▶ ${data.title || fallbackTitle}${data.year ? ` (${data.year})` : ""}`;
    renderLightboxVideo(0);
  } catch (e) {
    bodyEl.innerHTML = `<div class="muted" style="padding:28px;text-align:center">Failed to load trailer: ${esc(e.message)}</div>`;
  }
}

function renderLightboxVideo(idx) {
  const data = CURRENT_LIGHTBOX_DATA;
  const bodyEl = document.getElementById("lb-body");
  if (!data) return;
  const videos = data.videos || [];
  const detailBtn = `<button type="button" class="primary" onclick="const mt=${jsArg(data.media_type)}, tid=${Number(data.tmdb_id)}, t=${jsArg(data.title || "")}; closeTrailerLightbox(); openTitleDetail(mt, tid, t)">🔎 Open Full Details</button>`;

  if (!videos.length) {
    bodyEl.innerHTML = `
      <div style="padding:26px;text-align:center">
        <p class="muted" style="margin-bottom:14px">No YouTube trailer metadata was listed on TMDB for this title.</p>
        <div class="action-group" style="justify-content:center">
          <a class="btn primary" href="${esc(data.youtube_search_url)}" target="_blank" rel="noopener">🔍 Search Trailer on YouTube ↗</a>
          ${detailBtn}
        </div>
      </div>`;
    return;
  }

  const v = videos[idx] || videos[0];
  const tabs = videos.map((vid, i) => `
    <button type="button" class="seg-btn ${i === idx ? "active" : ""}" onclick="renderLightboxVideo(${i})">
      ${esc(vid.type)}: ${esc(vid.name.slice(0, 28))}
    </button>
  `).join("");

  bodyEl.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
      <div class="seg-group" style="max-width:100%;overflow-x:auto">${tabs}</div>
      <div class="action-group">
        <a class="btn" href="${esc(v.watch_url)}" target="_blank" rel="noopener">YouTube ↗</a>
        ${detailBtn}
      </div>
    </div>
    <div class="trailer-frame-wrap">
      <iframe id="lb-iframe" src="${esc(v.embed_url)}" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen></iframe>
    </div>
    <div class="muted" style="font-size:0.74rem;margin-top:6px">If a publisher disabled embedding, click <strong>YouTube ↗</strong> above to open directly.</div>
  `;
}

function closeTrailerLightbox() {
  const lb = document.getElementById("trailer-lightbox");
  const frame = document.getElementById("lb-iframe");
  if (frame) frame.src = "";
  const bodyEl = document.getElementById("lb-body");
  if (bodyEl) bodyEl.innerHTML = "";
  lb.classList.remove("open");
  CURRENT_LIGHTBOX_DATA = null;
}

/* =========================================================================
   TITLE DETAIL MODAL
   ========================================================================= */

async function openTitleDetail(mediaType, tmdbId, fallbackTitle = "", opts = {}) {
  if (!tmdbId) {
    showToast("No TMDB ID available for this title.");
    return;
  }
  const { pushHistory = false, autoplayTrailer = false } = opts;
  if (pushHistory && CURRENT_DETAIL) {
    MODAL_HISTORY.push({
      media_type: CURRENT_DETAIL.media_type,
      tmdb_id: CURRENT_DETAIL.tmdb_id,
      title: CURRENT_DETAIL.title,
    });
  } else if (!pushHistory) {
    MODAL_HISTORY.length = 0;
  }

  const backdrop = document.getElementById("detail-modal");
  const content = document.getElementById("detail-modal-content");
  const backBtn = document.getElementById("modal-back-btn");
  const crumbEl = document.getElementById("modal-crumb");

  backBtn.style.display = MODAL_HISTORY.length ? "inline-flex" : "none";
  crumbEl.textContent = fallbackTitle || "Loading details...";
  content.innerHTML = `<div class="muted" style="padding:48px 24px;text-align:center">Loading ratings, reviews, ML taste breakdown & similar recommendations...</div>`;
  backdrop.classList.add("open");

  try {
    const res = await fetch(`/api/title/${encodeURIComponent(mediaType)}/${Number(tmdbId)}?model_mode=${encodeURIComponent(MODEL_MODE)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    CURRENT_DETAIL = d;
    CURRENT_MODAL_VIDEO_IDX = 0;
    CURRENT_SIM_TAB = "best_matches";
    renderTitleDetailModal(d, autoplayTrailer);
  } catch (e) {
    content.innerHTML = `<div class="muted" style="padding:36px 24px;text-align:center">Failed to load title details: ${esc(e.message)}</div>`;
  }
}

function goBackTitleDetail() {
  if (!MODAL_HISTORY.length) return;
  const prev = MODAL_HISTORY.pop();
  const backdrop = document.getElementById("detail-modal");
  if (!backdrop.classList.contains("open")) return;
  // Load previous without clearing remaining history
  const content = document.getElementById("detail-modal-content");
  document.getElementById("modal-back-btn").style.display = MODAL_HISTORY.length ? "inline-flex" : "none";
  document.getElementById("modal-crumb").textContent = prev.title || "Loading...";
  content.innerHTML = `<div class="muted" style="padding:48px 24px;text-align:center">Loading...</div>`;
  fetch(`/api/title/${encodeURIComponent(prev.media_type)}/${Number(prev.tmdb_id)}?model_mode=${encodeURIComponent(MODEL_MODE)}`)
    .then(r => r.json())
    .then(d => {
      CURRENT_DETAIL = d;
      CURRENT_MODAL_VIDEO_IDX = 0;
      CURRENT_SIM_TAB = "best_matches";
      renderTitleDetailModal(d, false);
    });
}

function closeTitleDetail() {
  const modalIframe = document.getElementById("modal-trailer-iframe");
  if (modalIframe) modalIframe.src = "";
  document.getElementById("detail-modal").classList.remove("open");
  CURRENT_DETAIL = null;
  MODAL_HISTORY.length = 0;
}

function renderTitleDetailModal(d, autoplayTrailer = false) {
  const content = document.getElementById("detail-modal-content");
  document.getElementById("modal-crumb").textContent = `${d.title}${d.year ? ` (${d.year})` : ""}`;
  document.getElementById("modal-back-btn").style.display = MODAL_HISTORY.length ? "inline-flex" : "none";

  const heroStyle = d.backdrop_url ? `background-image: url('${esc(d.backdrop_url)}')` : "";
  const posterHtml = d.poster_url
    ? `<img class="detail-poster" src="${esc(d.poster_url)}" alt="${esc(d.title)}" />`
    : `<div class="detail-poster-placeholder">🎬</div>`;

  const runtimeTxt = d.media_type === "tv"
    ? [
        d.number_of_seasons ? `${d.number_of_seasons} Season${d.number_of_seasons > 1 ? "s" : ""}` : "",
        d.number_of_episodes ? `${d.number_of_episodes} Eps` : "",
        d.runtime_min ? `~${Math.round(d.runtime_min)}m/ep` : "",
      ].filter(Boolean).join(" · ")
    : (d.runtime_min ? `${Math.round(d.runtime_min)} min` : "");

  const metaBits = [
    d.media_type === "tv" ? "📺 TV Series" : "🎬 Movie",
    d.year || "",
    runtimeTxt,
    d.original_language ? d.original_language.toUpperCase() : "",
    (d.production_countries || []).join(", "),
  ].filter(Boolean).map(x => `<span>${esc(x)}</span>`).join("<span>•</span>");

  const r = d.ratings || {};
  const links = d.links || {};
  const extPills = [];
  if (links.imdb) {
    const votes = r.imdb_votes ? ` · ${(r.imdb_votes >= 1000 ? `${Math.round(r.imdb_votes / 1000)}K` : r.imdb_votes)}` : "";
    extPills.push(`<a class="ext-pill imdb" href="${esc(links.imdb)}" target="_blank" rel="noopener">IMDb ${r.imdb_rating != null ? Number(r.imdb_rating).toFixed(1) : "↗"}${votes}</a>`);
  }
  if (links.rt || r.rt_tomatometer != null) {
    extPills.push(`<a class="ext-pill rt" href="${esc(links.rt || "#")}" target="_blank" rel="noopener">🍅 RT ${r.rt_tomatometer != null ? `${Math.round(r.rt_tomatometer)}%` : "Search ↗"}</a>`);
  }
  if (links.metacritic || r.metacritic_score != null) {
    extPills.push(`<a class="ext-pill mc" href="${esc(links.metacritic || "#")}" target="_blank" rel="noopener">MC ${r.metacritic_score != null ? Math.round(r.metacritic_score) : "Search ↗"}</a>`);
  }
  if (links.tmdb) {
    const tVotes = r.vote_count ? ` · ${(r.vote_count >= 1000 ? `${(r.vote_count / 1000).toFixed(1)}K` : r.vote_count)}` : "";
    extPills.push(`<a class="ext-pill tmdb" href="${esc(links.tmdb)}" target="_blank" rel="noopener">TMDB ${r.vote_average != null ? Number(r.vote_average).toFixed(1) : "↗"}${tVotes}</a>`);
  }
  if (links.letterboxd) {
    extPills.push(`<a class="ext-pill lb" href="${esc(links.letterboxd)}" target="_blank" rel="noopener">● Letterboxd ↗</a>`);
  }
  if (links.wikipedia) {
    extPills.push(`<a class="ext-pill wiki" href="${esc(links.wikipedia)}" target="_blank" rel="noopener">Wikipedia ↗</a>`);
  }

  const awardsHtml = r.awards_text
    ? `<div class="pill accent" style="margin-bottom:10px">🏆 ${esc(r.awards_text)}</div>`
    : "";

  const us = d.user_status || {};
  const videos = d.videos || [];
  const trailerBtnLabel = videos.length ? `▶ Watch Trailer (${videos.length})` : "▶ Search Trailer";
  const wlBtnHtml = us.is_rated
    ? `<span class="pill green">✓ Rated ${us.user_rating}★${us.is_liked ? " ♥" : ""}</span>`
    : `<button type="button" id="modal-wl-btn" class="${us.in_watchlist ? "success" : "primary"}" ${DEMO_READONLY ? "disabled title='Disabled in Read-Only Demo'" : ""} onclick="toggleModalWatchlist()">${us.in_watchlist ? "✓ In Watchlist" : "🔖 + Watchlist"} <kbd class="kbd">W</kbd></button>`;

  const starVals = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0];
  const inlineRateHtml = DEMO_READONLY ? "" : `
    <div class="inline-rate-row">
      <span class="muted" style="font-size:0.78rem;margin-right:4px">${us.is_rated ? "Update Rating" : "Rate"} <kbd class="kbd">1-5</kbd>:</span>
      ${starVals.map(v => `<button type="button" class="inline-rate-btn ${us.user_rating === v ? "active" : ""}" onclick="submitModalRating(${v})">${v}★</button>`).join("")}
      <label style="display:inline-flex;align-items:center;gap:4px;font-size:0.76rem;color:var(--muted);margin-left:6px">
        <input id="modal-like-chk" type="checkbox" ${us.is_liked ? "checked" : ""} /> ♥ Like <kbd class="kbd">L</kbd>
      </label>
    </div>`;

  content.innerHTML = `
    <div class="detail-hero" style="${heroStyle}">
      <div class="detail-hero-inner">
        ${posterHtml}
        <div class="detail-hero-main">
          <h2 class="detail-title">${esc(d.title)}</h2>
          ${d.original_title && d.original_title !== d.title ? `<div class="muted" style="font-size:0.84rem;margin-bottom:4px">Original: ${esc(d.original_title)}</div>` : ""}
          <div class="detail-meta">${metaBits}</div>
          ${d.tagline ? `<p class="detail-tagline">“${esc(d.tagline)}”</p>` : ""}
          <div style="margin-bottom:8px">${(d.genres || []).map(g => `<span class="tag">${esc(g)}</span>`).join("")}</div>
          <p class="detail-overview">${esc(d.overview || "No synopsis available.")}</p>
          ${awardsHtml}
          <div class="detail-ext-bar">${extPills.join("")}</div>
          <div class="action-group" style="flex-wrap:wrap">
            <button type="button" class="primary" onclick="toggleModalTrailer()">${trailerBtnLabel} <kbd class="kbd">P</kbd></button>
            ${wlBtnHtml}
            ${(!us.is_rated && !DEMO_READONLY) ? `<button type="button" class="icon-btn reject" onclick="dismissFromModal()">✕ Not Interested <kbd class="kbd">X</kbd></button>` : ""}
            <button type="button" onclick="jumpToEmbeddingSpace(${jsArg(d.media_type)}, ${Number(d.tmdb_id)}, ${jsArg(d.title)})">🌌 Map in Embedding Space <kbd class="kbd">E</kbd></button>
          </div>
          ${inlineRateHtml}
        </div>
      </div>
    </div>

    <div class="detail-body">
      <div id="modal-trailer-container" style="display:none"></div>
      <div id="modal-providers-container" class="detail-section"></div>
      <div id="modal-ml-container" class="detail-section"></div>
      <div id="modal-history-container"></div>
      <div id="modal-similar-container" class="detail-section"></div>
      <div id="modal-reviews-container" class="detail-section"></div>
      <div id="modal-credits-container" class="detail-section"></div>
    </div>
  `;

  renderWatchProvidersSection(d);
  renderMLBreakdownSection(d);
  renderHistoryAndRelatedSection(d);
  renderSimilarUnseenSection(d);
  renderReviewsSection(d);
  renderCreditsSection(d);

  if (autoplayTrailer) {
    toggleModalTrailer(true);
  }
}

function toggleModalTrailer(forceOpen = false) {
  const d = CURRENT_DETAIL;
  const box = document.getElementById("modal-trailer-container");
  if (!d || !box) return;
  if (!forceOpen && box.style.display !== "none") {
    const f = document.getElementById("modal-trailer-iframe");
    if (f) f.src = "";
    box.innerHTML = "";
    box.style.display = "none";
    return;
  }
  const videos = d.videos || [];
  box.style.display = "block";
  if (!videos.length) {
    const q = encodeURIComponent(`${d.title} ${d.year || ""} official trailer`.trim());
    box.innerHTML = `
      <div class="trailer-theater">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
          <span>No TMDB YouTube video found for this title.</span>
          <a class="btn primary" href="https://www.youtube.com/results?search_query=${q}" target="_blank" rel="noopener">🔍 Search Trailer on YouTube ↗</a>
        </div>
      </div>`;
    return;
  }
  const v = videos[CURRENT_MODAL_VIDEO_IDX] || videos[0];
  const tabs = videos.map((vid, i) => `
    <button type="button" class="seg-btn ${i === CURRENT_MODAL_VIDEO_IDX ? "active" : ""}" onclick="CURRENT_MODAL_VIDEO_IDX=${i}; toggleModalTrailer(true);">
      ${esc(vid.type)}: ${esc(vid.name.slice(0, 26))}
    </button>
  `).join("");
  box.innerHTML = `
    <div class="trailer-theater">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
        <div class="seg-group" style="max-width:100%;overflow-x:auto">${tabs}</div>
        <div class="action-group">
          <a class="btn" href="${esc(v.watch_url)}" target="_blank" rel="noopener">Open on YouTube ↗</a>
          <button type="button" onclick="toggleModalTrailer(false)">Hide Trailer</button>
        </div>
      </div>
      <div class="trailer-frame-wrap">
        <iframe id="modal-trailer-iframe" src="${esc(v.embed_url)}" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen></iframe>
      </div>
    </div>`;
}

function renderWatchProvidersSection(d) {
  const el = document.getElementById("modal-providers-container");
  if (!el) return;
  const wp = d.watch_providers || { countries: {}, available_countries: [] };
  const countries = wp.countries || {};
  const avail = wp.available_countries || [];
  const selected = getWatchCountry();

  const optionCodes = [...new Set([...Object.keys(COUNTRY_NAMES), ...avail])];
  optionCodes.sort((a, b) => (COUNTRY_NAMES[a] || a).localeCompare(COUNTRY_NAMES[b] || b));
  const optionsHtml = optionCodes.map(code => {
    const label = COUNTRY_NAMES[code] ? `${code} — ${COUNTRY_NAMES[code]}` : code;
    const has = avail.includes(code) ? " ✓" : "";
    return `<option value="${esc(code)}" ${code === selected ? "selected" : ""}>${esc(label + has)}</option>`;
  }).join("");

  const bucket = countries[selected];
  let bodyHtml = "";
  if (bucket) {
    const rows = [];
    for (const [label, list] of [["Stream", bucket.flatrate], ["Free / Ads", bucket.free], ["Rent", bucket.rent], ["Buy", bucket.buy]]) {
      if (list && list.length) {
        rows.push(`
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
            <strong style="width:82px;font-size:0.8rem;color:var(--muted)">${label}:</strong>
            ${list.map(p => `<span class="provider-chip">${p.logo_url ? `<img src="${esc(p.logo_url)}" alt="" />` : ""}${esc(p.name)}</span>`).join("")}
          </div>`);
      }
    }
    bodyHtml = rows.join("") + (bucket.link ? `<div class="muted" style="font-size:0.75rem">Powered by JustWatch / TMDB · <a href="${esc(bucket.link)}" target="_blank" rel="noopener" style="color:#93c5fd">View options on TMDB ↗</a></div>` : "");
  } else if (avail.length) {
    const quick = avail.slice(0, 10).map(c =>
      `<button type="button" class="stat-chip-btn" onclick="setWatchCountry(${jsArg(c)})">${esc(c)}</button>`
    ).join(" ");
    bodyHtml = `<div class="muted" style="font-size:0.84rem">Not currently listed on streaming/rental in <strong>${esc(selected)}</strong>. Available in: <span style="display:inline-flex;gap:4px;flex-wrap:wrap;margin-left:4px">${quick}</span></div>`;
  } else {
    bodyHtml = `<div class="muted" style="font-size:0.84rem">No JustWatch streaming or rental provider data available on TMDB for this title.</div>`;
  }

  el.innerHTML = `
    <h3>
      <span>📺 Where to Watch <span class="muted" style="font-size:0.76rem;font-weight:400">(Display only — does not affect ML recommendations)</span></span>
      <select onchange="setWatchCountry(this.value)" style="padding:4px 8px;font-size:0.8rem">${optionsHtml}</select>
    </h3>
    ${bodyHtml}
  `;
}

function renderMLBreakdownSection(d) {
  const el = document.getElementById("modal-ml-container");
  if (!el) return;
  const ml = d.ml || {};
  const models = ml.models || {};
  const probes = ml.probes || [];
  const std = models.standard;
  const dd = models.datadriven;
  const primary = models[MODEL_MODE] || std || dd;

  if (!primary && !probes.length) {
    el.innerHTML = `<h3>🤖 ML Taste Breakdown</h3><p class="muted" style="margin:0;font-size:0.85rem">Train models first to view live personalized taste predictions and vibe probes.</p>`;
    return;
  }

  const cardsHtml = [];
  if (std) {
    cardsHtml.push(`
      <div class="ml-score-box" style="${MODEL_MODE === "standard" ? "border-color:var(--accent)" : ""}">
        <div class="muted" style="font-size:0.76rem;margin-bottom:4px">Standard 8-Probe Model ${MODEL_MODE === "standard" ? "(Active)" : ""}</div>
        <div style="display:flex;align-items:center;gap:10px">
          <span class="score-badge" style="font-size:1.05rem">${std.pred_rating.toFixed(2)} ★</span>
          <span class="elite-badge">P(Elite) ${(std.p_elite * 100).toFixed(1)}%</span>
        </div>
      </div>`);
  }
  if (dd) {
    cardsHtml.push(`
      <div class="ml-score-box" style="${MODEL_MODE === "datadriven" ? "border-color:var(--purple)" : ""}">
        <div class="muted" style="font-size:0.76rem;margin-bottom:4px">🧠 Data-Driven Add-On ${MODEL_MODE === "datadriven" ? "(Active)" : ""}</div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <span class="score-badge" style="font-size:1.05rem">${dd.pred_rating.toFixed(2)} ★</span>
          <span class="elite-badge">P(Elite) ${(dd.p_elite * 100).toFixed(1)}%</span>
        </div>
        ${dd.top_cluster ? `<div class="muted" style="font-size:0.76rem;margin-top:5px">Closest Archetype: <strong style="color:#d8b4fe">${esc(dd.top_cluster)}</strong></div>` : ""}
      </div>`);
  }

  let driversHtml = "";
  if (primary) {
    const pos = primary.positive_drivers || [];
    const neg = primary.negative_drags || [];
    const maxAbs = Math.max(0.05, ...pos.map(x => Math.abs(x.contribution)), ...neg.map(x => Math.abs(x.contribution)));
    const renderBars = (list, isPos) => list.map(it => {
      const pct = Math.min(100, (Math.abs(it.contribution) / maxAbs) * 100);
      return `
        <div class="bar-row">
          <span class="bar-label" title="${esc(it.label)}">${esc(it.label)}</span>
          <div class="bar-track"><div class="${isPos ? "bar-fill-pos" : "bar-fill-neg"}" style="width:${pct.toFixed(1)}%"></div></div>
          <span style="width:48px;text-align:right;font-variant-numeric:tabular-nums;color:${isPos ? "var(--green)" : "var(--red)"}">${it.contribution > 0 ? "+" : ""}${it.contribution.toFixed(2)}</span>
        </div>`;
    }).join("") || `<div class="muted" style="font-size:0.8rem">None</div>`;

    driversHtml = `
      <div class="detail-grid-2" style="margin-top:8px">
        <div>
          <div style="font-size:0.8rem;font-weight:700;color:var(--green);margin-bottom:6px">▲ Why the model likes this for you</div>
          ${renderBars(pos, true)}
        </div>
        <div>
          <div style="font-size:0.8rem;font-weight:700;color:var(--red);margin-bottom:6px">▼ Potential drags / caveats</div>
          ${renderBars(neg, false)}
        </div>
      </div>`;
  }

  let probesHtml = "";
  if (probes.length) {
    const maxP = Math.max(0.55, ...probes.map(p => Math.max(p.score, p.elite_avg || 0)));
    probesHtml = `
      <div style="margin-top:12px">
        <div style="font-size:0.8rem;font-weight:700;margin-bottom:6px">🎛️ 8 Aesthetic Vibe Probes <span class="muted" style="font-weight:400">(white tick = your 4.5★+ film average)</span></div>
        <div class="detail-grid-2">
          ${probes.map(p => {
            const wPct = Math.max(0, Math.min(100, (p.score / maxP) * 100));
            const mPct = p.elite_avg != null ? Math.max(0, Math.min(100, (p.elite_avg / maxP) * 100)) : null;
            return `
              <div class="bar-row" style="margin-bottom:3px">
                <span class="bar-label" title="${esc(p.label)}">${esc(p.label)}</span>
                <div class="bar-track">
                  <div class="bar-fill-probe" style="width:${wPct.toFixed(1)}%"></div>
                  ${mPct != null ? `<div class="probe-marker" style="left:${mPct.toFixed(1)}%" title="Your 4.5★+ avg: ${p.elite_avg.toFixed(2)}"></div>` : ""}
                </div>
                <span style="width:42px;text-align:right;font-variant-numeric:tabular-nums" class="muted">${(p.score * 100).toFixed(0)}</span>
              </div>`;
          }).join("")}
        </div>
      </div>`;
  }

  el.innerHTML = `
    <h3><span>🤖 ML Taste Breakdown</span></h3>
    <div class="ml-score-row">${cardsHtml.join("")}</div>
    ${driversHtml}
    ${probesHtml}
  `;
}

function renderHistoryAndRelatedSection(d) {
  const el = document.getElementById("modal-history-container");
  if (!el) return;
  const crew = d.crew_history || [];
  const rel = d.related_rated || { loved: [], disliked: [] };

  const crewHtml = crew.length
    ? `
      <div class="detail-section" style="margin-bottom:16px">
        <h3>👥 Your History With This Team</h3>
        <div class="mini-list">
          ${crew.map(c => `
            <div class="mini-card" style="flex-direction:column;align-items:flex-start;gap:5px">
              <div style="display:flex;justify-content:space-between;width:100%;align-items:center;gap:8px">
                <div><span class="tag">${esc(c.role)}</span> <strong>${esc(c.name)}</strong></div>
                <span class="pill accent">${c.count} rated · avg ${c.avg_rating ?? "-"}★</span>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:5px">
                ${c.films.map(f => `<button type="button" class="stat-chip-btn" onclick="openTitleDetail(${jsArg(f.media_type)}, ${Number(f.tmdb_id)}, ${jsArg(f.title)}, {pushHistory:true})">${esc(f.title)} ${f.year ? `(${f.year})` : ""} · <strong>${f.rating}★</strong>${f.is_liked ? " ♥" : ""}</button>`).join("")}
              </div>
            </div>
          `).join("")}
        </div>
      </div>`
    : "";

  const renderRelCard = (item, warn = false) => {
    const simPct = `${(item.similarity * 100).toFixed(0)}% match`;
    const cfTxt = item.cf_similarity != null ? ` · CF ${(item.cf_similarity * 100).toFixed(0)}%` : "";
    const sharedTxt = [
      ...(item.shared_directors || []).map(x => `Dir: ${x}`),
      ...(item.shared_genres || []),
    ].slice(0, 3).join(" · ");
    return `
      <div class="mini-card">
        <div style="min-width:0">
          <button type="button" class="title-link" onclick="openTitleDetail(${jsArg(item.media_type)}, ${Number(item.tmdb_id)}, ${jsArg(item.title)}, {pushHistory:true})">${esc(item.title)}</button>
          <span class="muted" style="font-size:0.78rem">${item.year ? ` (${item.year})` : ""}</span>
          <div class="muted" style="font-size:0.75rem">${esc(sharedTxt || (item.genres || []).join(", "))}</div>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-shrink:0">
          <span class="pill ${warn ? "" : "green"}" style="${warn ? "color:#fca5a5;border-color:rgba(239,68,68,0.4)" : ""}">${simPct}${cfTxt}</span>
          <span class="score-badge">${item.rating}★${item.is_liked ? " ♥" : ""}</span>
        </div>
      </div>`;
  };

  const lovedHtml = (rel.loved || []).map(it => renderRelCard(it, false)).join("") || `<div class="muted" style="font-size:0.83rem">No rated matches found yet.</div>`;
  const dislikedHtml = (rel.disliked || []).map(it => renderRelCard(it, true)).join("") || `<div class="muted" style="font-size:0.83rem">No high-similarity overlap with lower-rated films.</div>`;

  el.innerHTML = `
    ${crewHtml}
    <div class="detail-section">
      <h3>🧭 How It Relates to Your Rated Movies</h3>
      <div class="detail-grid-2">
        <div>
          <div style="font-size:0.82rem;font-weight:700;color:var(--green);margin-bottom:7px">💚 Closest Films You Loved (4.0★+)</div>
          <div class="mini-list">${lovedHtml}</div>
        </div>
        <div>
          <div style="font-size:0.82rem;font-weight:700;color:#fca5a5;margin-bottom:7px">⚠️ Similar Lower-Rated / Mixed Films (≤3.0★)</div>
          <div class="mini-list">${dislikedHtml}</div>
        </div>
      </div>
    </div>
  `;
}

function renderSimilarUnseenSection(d) {
  const el = document.getElementById("modal-similar-container");
  if (!el) return;
  const sim = d.similar_unseen || { best_matches: [], hidden_gems: [], tmdb_similar: [] };
  const tab = CURRENT_SIM_TAB;
  const list = sim[tab] || [];

  const tabsHtml = `
    <div class="seg-group">
      <button type="button" class="seg-btn ${tab === "best_matches" ? "active" : ""}" onclick="CURRENT_SIM_TAB='best_matches'; renderSimilarUnseenSection(CURRENT_DETAIL)">Top Taste Matches (${(sim.best_matches || []).length}) <kbd class="kbd">A</kbd></button>
      <button type="button" class="seg-btn gems ${tab === "hidden_gems" ? "active" : ""}" onclick="CURRENT_SIM_TAB='hidden_gems'; renderSimilarUnseenSection(CURRENT_DETAIL)">💎 Hidden Gems (${(sim.hidden_gems || []).length}) <kbd class="kbd">G</kbd></button>
      <button type="button" class="seg-btn tmdb ${tab === "tmdb_similar" ? "active" : ""}" onclick="CURRENT_SIM_TAB='tmdb_similar'; renderSimilarUnseenSection(CURRENT_DETAIL)">TMDB Picks (${(sim.tmdb_similar || []).length}) <kbd class="kbd">T</kbd></button>
    </div>`;

  const rowsHtml = list.map(it => {
    const simBadge = it.similarity != null ? `<span class="pill green">${(it.similarity * 100).toFixed(0)}% sim</span>` : "";
    const predBadge = it.pred_rating != null ? `<span class="score-badge">${Number(it.pred_rating).toFixed(2)} ★</span>` : (it.vote_average != null ? `<span class="pill">TMDB ${Number(it.vote_average).toFixed(1)}</span>` : "");
    const statusPill = it.is_rated
      ? `<span class="pill accent">Rated ${it.user_rating}★</span>`
      : (it.in_watchlist
        ? `<span class="pill green">✓ Watchlist</span>`
        : `<button type="button" class="icon-btn wl" title="Add to Watchlist" onclick="quickAddWatchlistFromModal(this, ${jsArg(it.media_type)}, ${Number(it.tmdb_id)}, ${jsArg(it.title)}, ${it.year || "null"})">🔖</button>`);
    return `
      <div class="mini-card">
        <div style="min-width:0">
          <button type="button" class="title-link" onclick="openTitleDetail(${jsArg(it.media_type)}, ${Number(it.tmdb_id)}, ${jsArg(it.title)}, {pushHistory:true})">${esc(it.title)}</button>
          <span class="muted" style="font-size:0.78rem">${it.year ? ` (${it.year})` : ""}</span>
          <div class="muted" style="font-size:0.75rem">${esc((it.genres || []).join(", "))}${it.directors && it.directors.length ? ` · ${esc(it.directors.join(", "))}` : ""}</div>
        </div>
        <div class="action-group" style="flex-shrink:0">
          ${simBadge}
          ${predBadge}
          <button type="button" class="icon-btn play" title="Play Trailer" onclick="openTrailerLightbox(${jsArg(it.media_type)}, ${Number(it.tmdb_id)}, ${jsArg(it.title)})">▶</button>
          ${statusPill}
        </div>
      </div>`;
  }).join("") || `<div class="muted" style="font-size:0.84rem">No unseen similar recommendations in this bucket yet.</div>`;

  el.innerHTML = `
    <h3>
      <span>🎯 Recommended Similar Titles in This Category</span>
      ${tabsHtml}
    </h3>
    <div class="mini-list">${rowsHtml}</div>
  `;
}

function renderReviewsSection(d) {
  const el = document.getElementById("modal-reviews-container");
  if (!el) return;
  const rev = d.reviews || {};
  const parts = [];

  if (rev.user_review && rev.user_review.review) {
    parts.push(`
      <div style="background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.35);border-radius:10px;padding:12px;margin-bottom:10px">
        <div style="font-weight:700;color:var(--accent);font-size:0.84rem;margin-bottom:4px">✍️ Your Letterboxd Review ${rev.user_review.watched_date ? `(${esc(rev.user_review.watched_date)})` : ""}</div>
        <div style="font-size:0.88rem;line-height:1.5">${esc(rev.user_review.review)}</div>
      </div>`);
  }
  if (rev.wikipedia_reception) {
    parts.push(`
      <div style="background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px;margin-bottom:10px">
        <div style="font-weight:700;font-size:0.84rem;margin-bottom:4px;color:#93c5fd">📰 Critical Reception (Wikipedia)</div>
        <div class="muted" style="font-size:0.84rem;line-height:1.55;color:#cbd5e1">${esc(rev.wikipedia_reception)}</div>
      </div>`);
  }
  const tmdbRevs = rev.tmdb_reviews || [];
  if (tmdbRevs.length) {
    parts.push(`
      <div style="font-weight:700;font-size:0.84rem;margin-bottom:6px">💬 Community Reviews (TMDB)</div>
      <div class="mini-list">
        ${tmdbRevs.map(tr => `
          <details style="background:var(--surface);border:1px solid var(--border);border-radius:9px;padding:9px 11px">
            <summary style="cursor:pointer;font-size:0.82rem;font-weight:600">
              ${esc(tr.author)} ${tr.rating != null ? `<span class="pill accent" style="margin-left:5px">${tr.rating}/10</span>` : ""} ${tr.created_at ? `<span class="muted" style="margin-left:6px;font-weight:400">${esc(tr.created_at)}</span>` : ""}
              <span class="muted" style="font-weight:400;margin-left:6px">— ${esc(tr.content.slice(0, 120))}${tr.content.length > 120 ? "..." : ""}</span>
            </summary>
            <div style="margin-top:8px;font-size:0.83rem;line-height:1.55;color:#d1d5db;white-space:pre-line">${esc(tr.content)}</div>
          </details>
        `).join("")}
      </div>`);
  }
  el.innerHTML = `<h3>📝 Reviews & Critical Reception</h3>${parts.join("") || `<div class="muted" style="font-size:0.84rem">No written reviews cached yet for this title.</div>`}`;
}

function renderCreditsSection(d) {
  const el = document.getElementById("modal-credits-container");
  if (!el) return;
  const c = d.credits || {};
  const cast = c.cast || [];
  const castHtml = cast.length
    ? `<div class="cast-strip" style="margin-bottom:12px">
        ${cast.map(p => `
          <div class="cast-card">
            ${p.profile_url ? `<img src="${esc(p.profile_url)}" alt="" />` : `<div style="width:58px;height:58px;border-radius:50%;background:var(--bg);margin:0 auto 5px;display:flex;align-items:center;justify-content:center">👤</div>`}
            <div style="font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(p.name)}</div>
            ${p.character ? `<div class="muted" style="font-size:0.7rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(p.character)}</div>` : ""}
          </div>`).join("")}
      </div>`
    : "";

  const rows = [
    ["Directors / Creators", (c.directors || []).join(", ")],
    ["Writers", (c.writers || []).join(", ")],
    ["Cinematography", (c.cinematographers || []).join(", ")],
    ["Music / Composer", (c.composers || []).join(", ")],
    ["Editors", (c.editors || []).join(", ")],
    ["Studios", (d.production_companies || []).join(", ")],
    ["Budget / Revenue", (d.budget || d.revenue) ? `${d.budget ? `$${Number(d.budget).toLocaleString()}` : "?"} / ${d.revenue ? `$${Number(d.revenue).toLocaleString()}` : "?"}` : ""],
  ].filter(([, val]) => val);

  const keywordsHtml = (d.keywords || []).length
    ? `<div style="margin-top:10px"><span class="muted" style="font-size:0.78rem">Keywords: </span>${d.keywords.map(k => `<span class="tag">${esc(k)}</span>`).join("")}</div>`
    : "";

  el.innerHTML = `
    <h3>🎞️ Cast, Crew & Production</h3>
    ${castHtml}
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:6px;font-size:0.83rem">
      ${rows.map(([k, v]) => `<div><span class="muted">${esc(k)}:</span> <strong>${esc(v)}</strong></div>`).join("")}
    </div>
    ${keywordsHtml}
  `;
}

async function syncTitleStateUI(mediaType, tmdbId, { inWatchlist = null, rated = false, dismissed = false } = {}) {
  const tid = Number(tmdbId);
  const key = `${mediaType}:${tid}`;

  if (inWatchlist === true || rated || dismissed) {
    for (const poolKey of ["movies_tmdb", "series_tmdb"]) {
      if (Array.isArray(DATA[poolKey]) && DATA[poolKey].length) {
        const before = DATA[poolKey].length;
        DATA[poolKey] = DATA[poolKey].filter(r => !(Number(r.tmdb_id) === tid && (r.media_type || (poolKey.startsWith("series") ? "tv" : "movie")) === mediaType));
        if (DATA[poolKey].length !== before) {
          const kind = poolKey.startsWith("movies") ? "movies" : "series";
          if (MODE[kind] === "tmdb") {
            const cntEl = document.getElementById(`cnt-${kind}`);
            if (cntEl) cntEl.textContent = DATA[poolKey].length;
            renderTable(kind);
          }
        }
      }
    }
  }

  // Sync TMDB Search cards on Add Data tab
  const card = document.querySelector(`.tmdb-card[data-tmdb-key="${key}"]`);
  if (card) {
    if (rated || dismissed) {
      card.remove();
    } else if (inWatchlist !== null) {
      const wlBtn = card.querySelector(".icon-btn.wl");
      if (wlBtn) {
        if (inWatchlist) {
          wlBtn.textContent = "✓ In Watchlist";
          wlBtn.disabled = true;
          wlBtn.classList.add("saved");
        } else {
          wlBtn.textContent = "🔖 Watchlist";
          wlBtn.disabled = false;
          wlBtn.classList.remove("saved");
        }
      }
    }
  }

  // Sync Embedding Space state if loaded
  if (typeof EMB_STATE !== "undefined" && EMB_STATE.byId && EMB_STATE.byId.has(key)) {
    const pt = EMB_STATE.byId.get(key);
    if (inWatchlist !== null) pt.in_watchlist = inWatchlist;
    if (rated) {
      pt.is_watched = true;
      pt.in_watchlist = false;
    }
    const embBtn = document.getElementById(`emb-wl-btn-${key.replace(":", "-")}`);
    if (embBtn && inWatchlist === true) {
      embBtn.outerHTML = `<span class="pill green" style="font-size:0.75rem">✓ In Watchlist</span>`;
    }
  }

  await loadAll();
}

async function toggleModalWatchlist() {
  const d = CURRENT_DETAIL;
  if (!d) return;
  const us = d.user_status || {};
  if (us.in_watchlist) {
    const res = await fetch(`/api/watchlist/${d.media_type}/${d.tmdb_id}`, { method: "DELETE" });
    const data = await res.json().catch(() => ({}));
    if (typeof data.pending_changes === "number") updatePendingBadge(data.pending_changes);
    us.in_watchlist = false;
    renderTitleDetailModal(d, false);
    showToast(`Removed "${d.title}" from Watchlist`);
    await syncTitleStateUI(d.media_type, d.tmdb_id, { inWatchlist: false });
  } else {
    const primary = (d.ml && d.ml.models && (d.ml.models[MODEL_MODE] || d.ml.models.standard)) || {};
    const res = await fetch("/api/watchlist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tmdb_id: d.tmdb_id,
        media_type: d.media_type,
        name: d.title,
        year: d.year,
        pred_rating: primary.pred_rating ?? null,
        p_elite: primary.p_elite ?? null,
        vote_average: d.ratings ? d.ratings.vote_average : null,
        genres: d.genres || [],
        directors: d.credits ? d.credits.directors : [],
        original_language: d.original_language || "",
      }),
    });
    if (!res.ok) {
      showToast("Failed to add to Watchlist");
      return;
    }
    const data = await res.json().catch(() => ({}));
    if (typeof data.pending_changes === "number") updatePendingBadge(data.pending_changes);
    us.in_watchlist = true;
    renderTitleDetailModal(d, false);
    showToast(`Added "${d.title}" to Watchlist`);
    await syncTitleStateUI(d.media_type, d.tmdb_id, { inWatchlist: true });
  }
}

async function submitModalRating(rating) {
  const d = CURRENT_DETAIL;
  if (!d) return;
  const likeEl = document.getElementById("modal-like-chk");
  const liked = (likeEl && likeEl.checked) || rating >= 4.5;
  const res = await fetch("/api/rate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: d.title,
      year: d.year,
      rating,
      liked,
      tmdb_id: d.tmdb_id,
      media_type: d.media_type,
      letterboxd_uri: (d.user_status && d.user_status.letterboxd_uri) || null,
      auto_retrain: false,
    }),
  });
  if (!res.ok) {
    showToast("Failed to save rating");
    return;
  }
  const data = await res.json();
  updatePendingBadge(data.pending_changes || 0);
  d.user_status.is_rated = true;
  d.user_status.user_rating = rating;
  d.user_status.is_liked = liked;
  d.user_status.in_watchlist = false;
  RATED_LOADED = false;
  renderTitleDetailModal(d, false);
  showToast(`Saved ${rating}★ for "${d.title}"!`);
  await syncTitleStateUI(d.media_type, d.tmdb_id, { inWatchlist: false, rated: true });
}

async function dismissFromModal() {
  const d = CURRENT_DETAIL;
  if (!d) return;
  const res = await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tmdb_id: d.tmdb_id, media_type: d.media_type, action: "dismiss" }),
  });
  const data = await res.json();
  updatePendingBadge(data.pending_changes || 0);
  const title = d.title;
  const mt = d.media_type;
  const tid = d.tmdb_id;
  closeTitleDetail();
  await syncTitleStateUI(mt, tid, { dismissed: true });
  showToast(`Hidden "${title}"`, async () => {
    await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tmdb_id: tid, media_type: mt, action: "undo_dismiss" }),
    });
    loadAll();
  });
}

async function quickAddWatchlistFromModal(btn, mediaType, tmdbId, title, year) {
  btn.disabled = true;
  const res = await fetch("/api/watchlist", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tmdb_id: tmdbId, media_type: mediaType, name: title, year }),
  });
  if (res.ok) {
    const data = await res.json().catch(() => ({}));
    if (typeof data.pending_changes === "number") updatePendingBadge(data.pending_changes);
    btn.outerHTML = `<span class="pill green">✓ Watchlist</span>`;
    if (CURRENT_DETAIL && CURRENT_DETAIL.similar_unseen) {
      for (const bucket of ["best_matches", "hidden_gems", "tmdb_similar"]) {
        for (const it of CURRENT_DETAIL.similar_unseen[bucket] || []) {
          if (Number(it.tmdb_id) === Number(tmdbId) && it.media_type === mediaType) {
            it.in_watchlist = true;
          }
        }
      }
    }
    showToast(`Added "${title}" to Watchlist`);
    await syncTitleStateUI(mediaType, tmdbId, { inWatchlist: true });
  } else {
    btn.disabled = false;
  }
}

async function jumpToEmbeddingSpace(mediaType, tmdbId, title) {
  closeTitleDetail();
  switchTab("embeddings");
  const dsEl = document.getElementById("emb-dataset");
  const key = `${mediaType}:${tmdbId}`;
  if (!EMB_STATE.loaded || !EMB_STATE.byId.has(key)) {
    if (dsEl) dsEl.value = "all";
    await loadEmbeddingMap();
  }
  if (EMB_STATE.byId.has(key)) {
    selectEmbeddingMovie(key, true);
  } else {
    showToast(`"${title}" is not in the precomputed embedding map yet (run ML Update to include new items).`);
  }
}

/* =========================================================================
   MY RATED FILMS LIBRARY & PERSONAL STATS
   ========================================================================= */

async function loadRatedLibrary(force = false) {
  if (RATED_LOADED && !force) return;
  try {
    const data = await fetch("/api/rated").then(r => r.json());
    DATA.rated = data.items || [];
    DATA.ratedStats = data.stats || {};
    RATED_LOADED = true;
    RATED_TITLE_LOOKUP = new Map();
    for (const it of DATA.rated) {
      if (it.tmdb_id) {
        RATED_TITLE_LOOKUP.set(makeTitleKey(it.title, it.year), { tmdb_id: it.tmdb_id, media_type: it.media_type });
        RATED_TITLE_LOOKUP.set(makeTitleKey(it.title, null), { tmdb_id: it.tmdb_id, media_type: it.media_type });
      }
    }
    const cntEl = document.getElementById("cnt-rated");
    if (cntEl) cntEl.textContent = DATA.rated.length;
    renderRatedStats();
    populateGenreFilter("rt-genre", DATA.rated);
    renderRatedTable();
    // Refresh Taste Lab chip clickability if already rendered
    if (typeof makeTasteLabChipsClickable === "function") makeTasteLabChipsClickable();
  } catch (e) {
    console.warn("Failed to load rated library:", e);
  }
}

function renderRatedStats() {
  const st = DATA.ratedStats || {};
  const box = document.getElementById("rated-stats-box");
  if (!box) return;
  const mkChips = (arr, kind) => (arr || []).map(x =>
    `<button type="button" class="stat-chip-btn" onclick="filterRatedBy(${jsArg(kind)}, ${jsArg(x.name)})">${esc(x.name)} <span class="muted">(${x.count} · ${x.avg_rating}★)</span></button>`
  ).join("");

  box.innerHTML = `
    <div class="stats-cards">
      <div class="stat-tile"><div class="muted" style="font-size:0.78rem">Total Rated</div><div class="val">${st.total ?? 0}</div></div>
      <div class="stat-tile"><div class="muted" style="font-size:0.78rem">Average Rating</div><div class="val">${st.avg_rating != null ? `${st.avg_rating} ★` : "-"}</div></div>
      <div class="stat-tile"><div class="muted" style="font-size:0.78rem">Elite (≥4.5★ / ♥)</div><div class="val">${st.elite_count ?? 0}</div></div>
      <div class="stat-tile"><div class="muted" style="font-size:0.78rem">Liked ♥</div><div class="val">${st.liked_count ?? 0}</div></div>
    </div>
    <div class="card" style="padding:14px 16px">
      <div style="display:flex;flex-direction:column;gap:8px;font-size:0.82rem">
        ${(st.top_directors || []).length ? `<div><strong style="margin-right:6px">🎬 Top Directors:</strong>${mkChips(st.top_directors, "search")}</div>` : ""}
        ${(st.top_cinematographers || []).length ? `<div><strong style="margin-right:6px">📷 Cinematographers:</strong>${mkChips(st.top_cinematographers, "detail_hint")}</div>` : ""}
        ${(st.top_composers || []).length ? `<div><strong style="margin-right:6px">🎵 Composers:</strong>${mkChips(st.top_composers, "detail_hint")}</div>` : ""}
        ${(st.top_genres || []).length ? `<div><strong style="margin-right:6px">🏷️ Top Genres:</strong>${mkChips(st.top_genres, "genre")}</div>` : ""}
      </div>
    </div>
  `;
}

function filterRatedBy(kind, val) {
  if (kind === "genre") {
    const sel = document.getElementById("rt-genre");
    if (sel) sel.value = sel.value === val ? "" : val;
  } else {
    const inp = document.getElementById("rt-search");
    if (inp) inp.value = inp.value === val ? "" : val;
  }
  renderRatedTable();
}

function renderRatedTable() {
  const tbody = document.getElementById("tbody-rated");
  if (!tbody) return;
  const q = (document.getElementById("rt-search")?.value || "").trim().toLowerCase();
  const tier = document.getElementById("rt-tier")?.value || "all";
  const genre = document.getElementById("rt-genre")?.value || "";
  const decade = document.getElementById("rt-decade")?.value || "";
  const sortKey = document.getElementById("rt-sort")?.value || "date";

  let rows = (DATA.rated || []).filter(r => {
    if (tier === "5" && (r.rating ?? 0) < 5.0) return false;
    if (tier === "4.5" && (r.rating ?? 0) < 4.5) return false;
    if (tier === "4" && (r.rating ?? 0) < 4.0) return false;
    if (tier === "low" && (r.rating ?? 99) > 2.5) return false;
    if (tier === "liked" && !r.is_liked) return false;
    if (genre && !(r.genres || []).includes(genre)) return false;
    if (!getRuntimeDecadePass(r, "", decade)) return false;
    if (!q) return true;
    return (
      (r.title || "").toLowerCase().includes(q) ||
      (r.directors || []).join(" ").toLowerCase().includes(q) ||
      (r.genres || []).join(" ").toLowerCase().includes(q)
    );
  });

  rows = [...rows].sort((a, b) => {
    if (sortKey === "date") return String(b.date || "").localeCompare(String(a.date || ""));
    return (b[sortKey] ?? -999) - (a[sortKey] ?? -999);
  });

  tbody.innerHTML = rows.slice(0, 250).map((r, idx) => {
    const mt = r.media_type || "movie";
    const tid = r.tmdb_id ? Number(r.tmdb_id) : null;
    const titleCell = tid
      ? `<button type="button" class="title-link" onclick="openTitleDetail(${jsArg(mt)}, ${tid}, ${jsArg(r.title)})">${esc(r.title)}</button>`
      : `<strong>${esc(r.title)}</strong>`;
    const genresHtml = (r.genres || []).slice(0, 3).map(g => `<span class="tag">${esc(g)}</span>`).join("");
    const dirsHtml = (r.directors || []).slice(0, 2).join(", ");
    const ratingsHtml = buildRatingLinksHtml(r, mt);
    const playBtn = tid
      ? `<button type="button" class="icon-btn play" title="Play Trailer" onclick="openTrailerLightbox(${jsArg(mt)}, ${tid}, ${jsArg(r.title)})">▶</button>`
      : "";
    return `<tr>
      <td class="muted">${idx + 1}</td>
      <td>${titleCell} ${mt === "tv" ? `<span class="tag">TV</span>` : ""}</td>
      <td>${esc(r.year || "")}</td>
      <td><span class="score-badge">${r.rating != null ? `${Number(r.rating).toFixed(1)}★` : "-"}${r.is_liked ? " ♥" : ""}</span></td>
      <td>${ratingsHtml}</td>
      <td>${genresHtml}<div class="muted" style="font-size:0.78rem">${esc(dirsHtml)}</div></td>
      <td class="muted">${esc(r.date || "")}</td>
      <td><div class="action-group">${playBtn}</div></td>
    </tr>`;
  }).join("") || `<tr><td colspan="8" class="muted" style="padding:18px;text-align:center">No rated titles match these filters.</td></tr>`;
}

function makeTasteLabChipsClickable() {
  const box = document.getElementById("dd-clusters-box");
  if (!box) return;
  box.querySelectorAll(".tag").forEach(tag => {
    const raw = tag.textContent.trim();
    const m = raw.match(/^(.*?)\s*\(\d+(?:\.\d+)?★\)$/);
    if (!m) return;
    const key = m[1].trim().toLowerCase();
    const hit = RATED_TITLE_LOOKUP.get(key);
    if (hit && !tag.dataset.bound) {
      tag.dataset.bound = "1";
      tag.style.cursor = "pointer";
      tag.title = "Click to inspect details & similar movies";
      tag.addEventListener("click", () => openTitleDetail(hit.media_type, hit.tmdb_id, m[1].trim()));
    }
  });
}

/* =========================================================================
   KEYBOARD & KEYPAD NAVIGATION SHORTCUTS
   ========================================================================= */

const TAB_ORDER = ["watchlist", "movies", "series", "rated", "add", "tastelab", "diagnostics", "embeddings"];
const KBD_ROW_IDX = { watchlist: -1, movies: -1, series: -1, rated: -1, add: -1 };

function getActiveTabName() {
  return document.querySelector(".tab.active")?.dataset.tab || "watchlist";
}

function getNavigableItems(tab) {
  if (tab === "add") {
    return [...document.querySelectorAll("#tmdb-results .tmdb-card")];
  }
  const tbodyMap = {
    watchlist: "#tbody-watchlist tr",
    movies: "#tbody-movies tr",
    series: "#tbody-series tr",
    rated: "#tbody-rated tr",
  };
  const sel = tbodyMap[tab];
  if (!sel) return [];
  return [...document.querySelectorAll(sel)].filter(tr => tr.querySelector(".title-link"));
}

function setRowFocus(tab, idx) {
  const items = getNavigableItems(tab);
  items.forEach(el => el.classList.remove("kbd-row-active"));
  if (!items.length) {
    KBD_ROW_IDX[tab] = -1;
    return null;
  }
  const clamped = Math.max(0, Math.min(items.length - 1, idx));
  KBD_ROW_IDX[tab] = clamped;
  const el = items[clamped];
  el.classList.add("kbd-row-active");
  if (clamped === 0) {
    window.scrollTo({ top: 0, behavior: "smooth" });
  } else {
    const hdrH = (document.querySelector("header")?.offsetHeight || 96) + 16;
    const footerH = 56;
    const rect = el.getBoundingClientRect();
    if (rect.top < hdrH) {
      window.scrollBy({ top: rect.top - hdrH, behavior: "smooth" });
    } else if (rect.bottom > window.innerHeight - footerH) {
      window.scrollBy({ top: rect.bottom - (window.innerHeight - footerH), behavior: "smooth" });
    }
  }
  return el;
}

function moveRowFocus(delta) {
  const tab = getActiveTabName();
  const items = getNavigableItems(tab);
  if (!items.length) return;
  const cur = KBD_ROW_IDX[tab] ?? -1;
  const next = cur < 0 ? (delta > 0 ? 0 : items.length - 1) : cur + delta;
  setRowFocus(tab, next);
}

function getActiveRowEl() {
  const tab = getActiveTabName();
  const items = getNavigableItems(tab);
  if (!items.length) return null;
  let idx = KBD_ROW_IDX[tab] ?? -1;
  if (idx < 0 || idx >= items.length) {
    idx = 0;
    setRowFocus(tab, 0);
  }
  return items[idx] || null;
}

document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
  const typing = tag === "input" || tag === "textarea" || tag === "select";

  if (e.key === "Escape") {
    if (typing) {
      e.target.blur();
      return;
    }
    if (document.getElementById("trailer-lightbox")?.classList.contains("open")) {
      closeTrailerLightbox();
      return;
    }
    if (document.getElementById("rate-popover")?.classList.contains("open")) {
      closePopover();
      return;
    }
    if (document.getElementById("detail-modal")?.classList.contains("open")) {
      closeTitleDetail();
      return;
    }
    return;
  }

  if (typing || e.ctrlKey || e.metaKey || e.altKey) return;

  const k = e.key.toLowerCase();
  const lightboxOpen = document.getElementById("trailer-lightbox")?.classList.contains("open");
  const popoverOpen = document.getElementById("rate-popover")?.classList.contains("open");
  const modalOpen = document.getElementById("detail-modal")?.classList.contains("open");

  if (lightboxOpen) return;

  if (popoverOpen) {
    if (/^[1-5]$/.test(k)) {
      e.preventDefault();
      submitQuickRate(Number(k));
    } else if (k === "l") {
      e.preventDefault();
      const chk = document.getElementById("pop-like");
      if (chk) chk.checked = !chk.checked;
    }
    return;
  }

  if (modalOpen) {
    const modalEl = document.getElementById("detail-modal");
    if (e.key === "ArrowLeft" || e.key === "Backspace") {
      if (MODAL_HISTORY.length) {
        e.preventDefault();
        goBackTitleDetail();
      }
      return;
    }
    if (k === "j" || e.key === "ArrowDown") {
      e.preventDefault();
      modalEl.scrollBy({ top: 140, behavior: "smooth" });
      return;
    }
    if (k === "k" || e.key === "ArrowUp") {
      e.preventDefault();
      modalEl.scrollBy({ top: -140, behavior: "smooth" });
      return;
    }
    if (k === "p") { e.preventDefault(); toggleModalTrailer(); return; }
    if (k === "w") {
      if (!DEMO_READONLY && document.getElementById("modal-wl-btn")) { e.preventDefault(); toggleModalWatchlist(); }
      return;
    }
    if (k === "x") {
      if (!DEMO_READONLY && CURRENT_DETAIL && !CURRENT_DETAIL.user_status?.is_rated) { e.preventDefault(); dismissFromModal(); }
      return;
    }
    if (k === "e" && CURRENT_DETAIL) {
      e.preventDefault();
      jumpToEmbeddingSpace(CURRENT_DETAIL.media_type, CURRENT_DETAIL.tmdb_id, CURRENT_DETAIL.title);
      return;
    }
    if (k === "l") {
      e.preventDefault();
      const chk = document.getElementById("modal-like-chk");
      if (chk) chk.checked = !chk.checked;
      return;
    }
    if (/^[1-5]$/.test(k)) {
      if (!DEMO_READONLY) { e.preventDefault(); submitModalRating(Number(k)); }
      return;
    }
    if (k === "a" || k === "g" || k === "t") {
      e.preventDefault();
      CURRENT_SIM_TAB = k === "a" ? "best_matches" : (k === "g" ? "hidden_gems" : "tmdb_similar");
      if (CURRENT_DETAIL) renderSimilarUnseenSection(CURRENT_DETAIL);
      return;
    }
    return;
  }

  if (/^[1-8]$/.test(k)) {
    const idx = Number(k) - 1;
    if (TAB_ORDER[idx]) {
      e.preventDefault();
      switchTab(TAB_ORDER[idx]);
    }
    return;
  }

  const tab = getActiveTabName();

  if (e.key === "/") {
    const searchMap = {
      watchlist: "wl-search",
      movies: "mv-search",
      series: "tv-search",
      rated: "rt-search",
      add: "tmdb-q",
      embeddings: "emb-title-search",
    };
    const el = document.getElementById(searchMap[tab] || "");
    if (el) { e.preventDefault(); el.focus(); }
    return;
  }

  if (k === "v") {
    e.preventDefault();
    setModelMode(MODEL_MODE === "standard" ? "datadriven" : "standard");
    return;
  }

  if (k === "m" && (tab === "watchlist" || tab === "movies" || tab === "series")) {
    const prefix = tab === "watchlist" ? "wl" : (tab === "movies" ? "mv" : "tv");
    const el = document.getElementById(`${prefix}-mood-input`);
    if (el) { e.preventDefault(); el.focus(); }
    return;
  }

  if (k === "r" && (tab === "watchlist" || tab === "movies" || tab === "series")) {
    e.preventDefault();
    pickRandomForMe(tab);
    return;
  }

  if ((tab === "movies" || tab === "series") && (k === "a" || k === "g" || k === "t")) {
    e.preventDefault();
    setMode(tab, k === "a" ? "acclaimed" : (k === "g" ? "gems" : "tmdb"));
    return;
  }

  if ((tab === "movies" || tab === "series") && MODE[tab] === "tmdb") {
    if (k === "f") { e.preventDefault(); discoverTMDB(tab, 1); return; }
    if (e.key === "[") { e.preventDefault(); discoverTMDB(tab, Math.max(1, (DISC_PAGE[tab] || 1) - 1)); return; }
    if (e.key === "]") { e.preventDefault(); discoverTMDB(tab, (DISC_PAGE[tab] || 1) + 1); return; }
  }

  if (k === "j" || e.key === "ArrowDown") { e.preventDefault(); moveRowFocus(1); return; }
  if (k === "k" || e.key === "ArrowUp") { e.preventDefault(); moveRowFocus(-1); return; }

  if (e.key === "Enter" || k === "o") {
    const row = getActiveRowEl();
    const link = row?.querySelector(".title-link");
    if (link) { e.preventDefault(); link.click(); }
    return;
  }
  if (k === "p") {
    const row = getActiveRowEl();
    const btn = row?.querySelector(".icon-btn.play");
    if (btn) { e.preventDefault(); btn.click(); }
    return;
  }
  if (k === "w") {
    const row = getActiveRowEl();
    const btn = row?.querySelector(".icon-btn.wl:not(:disabled)");
    if (btn) { e.preventDefault(); btn.click(); }
    return;
  }
  if (k === "x") {
    const row = getActiveRowEl();
    const btn = row?.querySelector(".icon-btn.reject");
    if (btn) { e.preventDefault(); btn.click(); }
    return;
  }
  if (k === "h") {
    const row = getActiveRowEl();
    const btn = row?.querySelector(".icon-btn.like");
    if (btn) { e.preventDefault(); btn.click(); }
  }
});
