/* ==========================================================================
   TasteLens — Pure Utilities, Filters, Pagination & Crisp SVG Icons
   Dual-compatible with browser globals (window.TLUtils) and Node ESM/CJS tests
   ========================================================================== */

(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.TLUtils = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : window, function () {
  'use strict';

  function esc(val) {
    if (val === null || val === undefined) return '';
    return String(val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatRuntime(mins, mediaType) {
    const n = Number(mins);
    if (!Number.isFinite(n) || n <= 0) return '';
    const rounded = Math.round(n);
    if (mediaType === 'tv') return `${rounded}m/ep`;
    if (rounded < 60) return `${rounded}m`;
    const h = Math.floor(rounded / 60);
    const m = rounded % 60;
    return m ? `${h}h ${m}m` : `${h}h`;
  }

  function formatVotes(n) {
    const num = Number(n);
    if (!Number.isFinite(num) || num <= 0) return '';
    if (num >= 1000000) return `${(num / 1000000).toFixed(1)}M`;
    if (num >= 1000) return `${(num / 1000).toFixed(1)}k`;
    return String(Math.round(num));
  }

  function formatStars(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return '—';
    return `${n.toFixed(2)}★`;
  }

  function formatPct(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return '—';
    return `${Math.round(n * 100)}%`;
  }

  /**
   * Media-aware runtime filter:
   * - Movies: short <= 100m, medium 101-130m, long > 130m
   * - TV Series (episode runtime): short <= 45m, medium 46-65m, long > 65m
   */
  function matchesRuntimeFilter(runtimeMin, filterValue, mediaType) {
    if (!filterValue || filterValue === 'all') return true;
    const rt = Number(runtimeMin);
    if (!Number.isFinite(rt) || rt <= 0) return false;
    const isTv = mediaType === 'tv';
    const shortMax = isTv ? 45 : 100;
    const medMax = isTv ? 65 : 130;
    if (filterValue === 'short') return rt <= shortMax;
    if (filterValue === 'medium') return rt > shortMax && rt <= medMax;
    if (filterValue === 'long') return rt > medMax;
    return true;
  }

  function matchesDecadeFilter(year, decade) {
    if (!decade || decade === 'all') return true;
    const yr = Number(year);
    if (!Number.isFinite(yr) || yr <= 0) return false;
    if (decade === 'pre1980') return yr < 1980;
    if (decade === '1980s') return yr >= 1980 && yr < 1990;
    if (decade === '1990s') return yr >= 1990 && yr < 2000;
    if (decade === '2000s') return yr >= 2000 && yr < 2010;
    if (decade === '2010s') return yr >= 2010 && yr < 2020;
    if (decade === '2020s') return yr >= 2020;
    return true;
  }

  function filterCatalogRows(rows, opts) {
    const {
      query = '',
      genre = 'all',
      language = 'all',
      runtime = 'all',
      decade = 'all',
      minScore = 0,
      mediaType = 'movie',
      moodScores = null,
      sortBy = 'composite',
    } = opts || {};

    const q = query.trim().toLowerCase();
    const minVal = Number(minScore) || 0;

    const filtered = (rows || []).filter((r) => {
      const title = String(r.tmdb_title || r.Name || r.title || '').toLowerCase();
      const dirs = (Array.isArray(r.directors) ? r.directors : []).join(' ').toLowerCase();
      const genres = Array.isArray(r.genres) ? r.genres : [];
      const rowMt = r.media_type || mediaType;
      const year = r.release_year ?? r.Year ?? r.year;

      if (q && !moodScores) {
        const hay = `${title} ${dirs} ${genres.join(' ').toLowerCase()} ${String(r.top_drivers || '').toLowerCase()}`;
        if (!hay.includes(q)) return false;
      }
      if (genre && genre !== 'all' && !genres.includes(genre)) return false;
      if (language && language !== 'all' && String(r.original_language || '') !== language) return false;
      if (!matchesRuntimeFilter(r.runtime_min, runtime, rowMt)) return false;
      if (!matchesDecadeFilter(year, decade)) return false;
      if (minVal > 0 && Number(r.pred_rating || 0) < minVal) return false;
      return true;
    });

    const sorted = filtered.slice();
    sorted.sort((a, b) => {
      if (moodScores) {
        const ka = `${a.media_type || mediaType}:${a.tmdb_id}`;
        const kb = `${b.media_type || mediaType}:${b.tmdb_id}`;
        const ma = Number(moodScores[ka] ?? -1);
        const mb = Number(moodScores[kb] ?? -1);
        if (mb !== ma) return mb - ma;
      }
      if (sortBy === 'pred_rating') return Number(b.pred_rating || 0) - Number(a.pred_rating || 0);
      if (sortBy === 'p_elite') return Number(b.p_elite || 0) - Number(a.p_elite || 0);
      if (sortBy === 'imdb_rating') return Number(b.imdb_rating || 0) - Number(a.imdb_rating || 0);
      if (sortBy === 'year_desc') return Number(b.release_year || b.Year || b.year || 0) - Number(a.release_year || a.Year || a.year || 0);
      if (sortBy === 'vote_count_asc') return Number(a.vote_count || 9999999) - Number(b.vote_count || 9999999);
      const sa = Number(a.gem_score ?? a.composite_score ?? 0);
      const sb = Number(b.gem_score ?? b.composite_score ?? 0);
      return sb - sa;
    });
    return sorted;
  }

  /**
   * Filter user's Rated Library items across title, directors, cinematographers, composers, and genres.
   */
  function filterRatedItems(items, opts) {
    const {
      query = '',
      ratingBucket = 'all',
      mediaType = 'all',
      sortBy = 'date_desc',
    } = opts || {};

    const q = query.trim().toLowerCase();
    const filtered = (items || []).filter((it) => {
      if (mediaType !== 'all' && (it.media_type || 'movie') !== mediaType) return false;
      const r = Number(it.rating);
      if (ratingBucket === 'elite' && !(r >= 4.5 || it.is_liked)) return false;
      if (ratingBucket === 'high' && !(r >= 4.0)) return false;
      if (ratingBucket === 'liked' && !it.is_liked) return false;
      if (ratingBucket === 'low' && !(Number.isFinite(r) && r <= 2.5)) return false;
      if (q) {
        const hay = [
          it.title || '',
          ...(Array.isArray(it.directors) ? it.directors : []),
          ...(Array.isArray(it.cinematographers) ? it.cinematographers : []),
          ...(Array.isArray(it.composers) ? it.composers : []),
          ...(Array.isArray(it.genres) ? it.genres : []),
        ].join(' ').toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const sorted = filtered.slice();
    sorted.sort((a, b) => {
      if (sortBy === 'rating_desc') return (Number(b.rating || 0) - Number(a.rating || 0)) || String(b.date || '').localeCompare(String(a.date || ''));
      if (sortBy === 'rating_asc') return (Number(a.rating || 0) - Number(b.rating || 0)) || String(b.date || '').localeCompare(String(a.date || ''));
      if (sortBy === 'title_asc') return String(a.title || '').localeCompare(String(b.title || ''));
      if (sortBy === 'year_desc') return Number(b.year || 0) - Number(a.year || 0);
      return String(b.date || '').localeCompare(String(a.date || '')) || (Number(b.rating || 0) - Number(a.rating || 0));
    });
    return sorted;
  }

  function paginateRows(rows, page, pageSize) {
    const list = Array.isArray(rows) ? rows : [];
    const size = Math.max(1, Number(pageSize) || 24);
    const total = list.length;
    const totalPages = Math.max(1, Math.ceil(total / size));
    const currentPage = Math.min(Math.max(1, Number(page) || 1), totalPages);
    const startIdx = (currentPage - 1) * size;
    const endIdx = Math.min(startIdx + size, total);
    return {
      items: list.slice(startIdx, endIdx),
      page: currentPage,
      pageSize: size,
      total,
      totalPages,
      start: total === 0 ? 0 : startIdx + 1,
      end: endIdx,
    };
  }

  /**
   * Build rating payload WITHOUT silent auto-liking on 4.5★/5.0★.
   * Respects the user's explicit liked toggle choice.
   */
  function buildRatePayload(item, rating, likedExplicit) {
    return {
      name: String(item.tmdb_title || item.Name || item.title || ''),
      year: item.release_year ?? item.Year ?? item.year ?? null,
      rating: Number(rating),
      liked: Boolean(likedExplicit),
      tmdb_id: item.tmdb_id != null ? Number(item.tmdb_id) : null,
      media_type: String(item.media_type || 'movie'),
      letterboxd_uri: item.letterboxd_uri || item['Letterboxd URI'] || null,
      auto_retrain: false,
    };
  }

  function parseDrivers(driversStr) {
    if (!driversStr) return [];
    return String(driversStr)
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => ({
        text: s,
        negative: s.startsWith('-'),
      }));
  }

  function svgIcon(name, size) {
    const s = size || 15;
    const common = `width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"`;
    const icons = {
      film: `<svg ${common}><rect x="2" y="2" width="20" height="20" rx="2.5"/><path d="M7 2v20M17 2v20M2 12h20M2 7h5M2 17h5M17 7h5M17 17h5"/></svg>`,
      compass: `<svg ${common}><circle cx="12" cy="12" r="9"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>`,
      bookmark: `<svg ${common}><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/></svg>`,
      bookmarkFill: `<svg ${common} fill="currentColor"><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/></svg>`,
      library: `<svg ${common}><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>`,
      sliders: `<svg ${common}><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>`,
      activity: `<svg ${common}><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>`,
      search: `<svg ${common}><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>`,
      sparkle: `<svg ${common}><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/></svg>`,
      play: `<svg ${common}><polygon points="6 4 20 12 6 20 6 4"/></svg>`,
      star: `<svg ${common}><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>`,
      heart: `<svg ${common}><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg>`,
      x: `<svg ${common}><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`,
      plus: `<svg ${common}><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>`,
      refresh: `<svg ${common}><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>`,
      grid: `<svg ${common}><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>`,
      list: `<svg ${common}><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>`,
      dice: `<svg ${common}><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.2" fill="currentColor"/><circle cx="15.5" cy="8.5" r="1.2" fill="currentColor"/><circle cx="12" cy="12" r="1.2" fill="currentColor"/><circle cx="8.5" cy="15.5" r="1.2" fill="currentColor"/><circle cx="15.5" cy="15.5" r="1.2" fill="currentColor"/></svg>`,
      keyboard: `<svg ${common}><rect x="2" y="5" width="20" height="14" rx="2"/><line x1="6" y1="9" x2="6.01" y2="9"/><line x1="10" y1="9" x2="10.01" y2="9"/><line x1="14" y1="9" x2="14.01" y2="9"/><line x1="18" y1="9" x2="18.01" y2="9"/><line x1="7" y1="15" x2="17" y2="15"/></svg>`,
      download: `<svg ${common}><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`,
      external: `<svg ${common}><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>`,
      trash: `<svg ${common}><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/></svg>`,
      info: `<svg ${common}><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
      sparkles: `<svg ${common}><path d="M12 3l1.8 4.8L18.5 9.5l-4.7 1.8L12 16l-1.8-4.7-4.7-1.8 4.7-1.7L12 3z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15z"/></svg>`,
      book: `<svg ${common}><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>`,
    };
    return icons[name] || '';
  }

  return {
    esc,
    formatRuntime,
    formatVotes,
    formatStars,
    formatPct,
    matchesRuntimeFilter,
    matchesDecadeFilter,
    filterCatalogRows,
    filterRatedItems,
    paginateRows,
    buildRatePayload,
    parseDrivers,
    svgIcon,
  };
});
