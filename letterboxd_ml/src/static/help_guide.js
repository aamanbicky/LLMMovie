/* ==========================================================================
   TasteLens — Per-Tab Plain-English User Help Guide
   Context-aware manual for Discover, Watchlist, Library, Taste Lab, & Probes
   ========================================================================== */

(function (globalScope) {
  'use strict';

  const GUIDE_SECTIONS = [
    {
      id: 'discover',
      navLabel: 'Discover',
      title: 'Discover — Finding Your Next Movie or TV Show',
      intro:
        'Discover ranks hundreds of unseen movies and TV series from highest to lowest predicted enjoyment based on your unique rating history.',
      blocks: [
        {
          heading: 'Movies, TV Series & Recommendation Pools',
          items: [
            ['Acclaimed', 'Well-known, critically respected titles that match your taste profile.'],
            ['Hidden Gems', 'Under-the-radar titles with fewer votes that still score highly for your taste.'],
            ['Live TMDB', 'Search TMDB live by genre, minimum rating, or recency and score fresh titles on the spot.'],
          ],
        },
        {
          heading: 'How to Read Each Card',
          items: [
            ['Predicted ★ (Amber)', 'The star rating (out of 5★) the model expects you would give this title.'],
            ['Elite % (Green)', 'Your estimated chance of loving it enough to rate 4.5★–5★ or heart it.'],
            ['Top Drivers', 'Green reasons explain what pulls the score up; red reasons show potential drawbacks.'],
            ['Like: ...', 'Titles you already loved whose plot and feel are closest to this recommendation.'],
          ],
        },
        {
          heading: 'Search, Mood Ranking & Teaching the Model',
          items: [
            ['Title vs. Mood Toggle', 'Click "Title" in the search bar to switch to "Mood", then type any vibe (like "rainy psychological mystery" or "warm coming-of-age") and press Enter to re-rank instantly.'],
            ['Rate, Watchlist & Dismiss', 'Rating titles (with optional Heart) and choosing why you dismissed a title ("Not my taste", "Seen it", or "Not tonight") directly improves future recommendations after retraining.'],
            ['Pick For Me', 'Indecisive tonight? Click Pick For Me to spotlight a top-ranked match from your currently filtered list.'],
          ],
        },
      ],
    },
    {
      id: 'watchlist',
      navLabel: 'Watchlist',
      title: 'Watchlist — Prioritizing What You Already Saved',
      intro:
        'Your Watchlist combines titles imported from Letterboxd with anything you bookmark inside TasteLens, sorted by how strongly you are predicted to love them.',
      blocks: [
        {
          heading: 'Best Ways to Use Watchlist',
          items: [
            ['Start From the Top', 'The highest-ranked items are the safest bets for an immediate 4.5★+ experience.'],
            ['Filter for Tonight', 'Open Filters to narrow by runtime (e.g. under 100 minutes), era, genre, or language — or switch Search to Mood mode to match tonight’s energy.'],
            ['Export CSV', 'Download your prioritized watchlist anytime as a clean spreadsheet or Letterboxd-friendly CSV.'],
          ],
        },
      ],
    },
    {
      id: 'library',
      navLabel: 'Library',
      title: 'Library — Your Watch History & Favorite Crew',
      intro:
        'Library holds every movie and TV show you have rated. These ratings are the foundation the machine learning model learns from.',
      blocks: [
        {
          heading: 'Exploring Your History',
          items: [
            ['Clickable Crew & Genres', 'The top strip highlights your highest-rated Directors, Cinematographers, Composers, and Genres. Click any name to filter your library to their work.'],
            ['Stars vs. Hearts', 'Star ratings measure overall quality, while the Heart (Like) marks personal favorites. Both signals teach the recommender what counts as "Elite" for you.'],
            ['Add / Import', 'Rate individual movies or TV shows via TMDB search, or upload a fresh Letterboxd CSV/ZIP export anytime.'],
          ],
        },
      ],
    },
    {
      id: 'tastelab',
      navLabel: 'Taste Lab & DNA',
      title: 'Taste Lab — Discovering Your Hidden Tastes',
      intro:
        'Taste Lab breaks down WHY you love certain movies and TV shows, what patterns tend to turn you off, and lets you use those exact traits to discover more titles.',
      blocks: [
        {
          heading: 'Taste DNA (Movies + TV Shows)',
          items: [
            ['Taste Pillars', 'Instead of cryptic cluster numbers, each Taste Pillar groups similar favorite movies and TV shows together and explains in plain English what connects them (genres, recurring themes, atmosphere, and filmmakers).'],
            ['Qualities You Love vs. Turn-Offs', 'Compares your 4.5★+ favorites against your low-rated titles to reveal hidden motifs, pacing sweet spots, and craft qualities you consistently reward — and tropes you consistently dislike.'],
            ['Use Traits to Discover More', 'Click "Find Similar Movies & Shows" on any Taste Pillar, or click multiple Love Traits (and optional Avoid traits) to immediately surface matching unseen Movies and TV Shows!'],
          ],
        },
        {
          heading: 'Understanding Model Metrics (No Math Required)',
          items: [
            ['CV Spearman ρ', 'Measures how accurately the model ranks your favorites above your dislikes (-1 to +1). Above 0.45 is solid; above 0.55 is very strong for personal taste.'],
            ['CV RMSE', 'Average prediction error in stars. For example, 0.65 means predictions are typically within about two-thirds of a star of your real rating.'],
            ['2026 Holdout ρ', 'An honest check on your most recent ratings that were held back during model tuning.'],
            ['Elite ROC-AUC', 'How reliably the model separates your 4.5★+ favorites from ordinary watches (0.50 = random coin flip, 0.80+ = very sharp).'],
          ],
        },
        {
          heading: 'Embedding Map & Error Audit',
          items: [
            ['Embedding Map', 'A 2D visual map where movies and TV shows with similar plots or critic descriptions sit close together. Click any dot or search a vibe to see its nearest neighbors.'],
            ['Error Audit', 'Lists the biggest surprises where your actual rating disagreed with the model — helpful for spotting quirky outliers in your taste.'],
          ],
        },
      ],
    },
    {
      id: 'probes',
      navLabel: 'Vibe Probes & Models',
      title: 'What Are the "8 Aesthetic Vibe Probes"?',
      intro:
        'Genres like "Drama" or "Sci-Fi" are often too broad to capture why you loved a film. The 8 Aesthetic Vibe Probes act like automatic mood & craft lenses that read critic reception to measure HOW a movie or show feels.',
      blocks: [
        {
          heading: 'How the 8 Vibe Probes Work',
          items: [
            ['What Each Probe Does', 'Each probe is a short phrase describing a specific filmmaking quality — such as Cinematography Praise, Haunting Musical Score, Layered Storytelling, Gloomy/Bleak Atmosphere, Slow-Burn Tension, Philosophical/Arthouse tone, Gritty Realism, or Formulaic/Mainstream Style.'],
            ['How They Score Titles', 'Using semantic AI, the app compares every movie and TV show’s critical reception against those 8 descriptions. A film praised for eerie patience scores high on "Slow-Burn Tension"; a generic blockbuster scores high on "Mainstream Style".'],
            ['Do You Need to Edit Them?', 'Not at all! The 8 defaults work automatically. Only edit a probe if you want the model to track a personal obsession (for example, "witty deadpan dialogue" or "lush historical costumes"), then click Save and Retrain.'],
          ],
        },
        {
          heading: 'Unified Standard Model vs. Data-Driven Add-On',
          items: [
            ['Unified Standard Model (Recommended)', 'Uses every signal together: plot embeddings, critic reception, learned taste clusters, external ratings, AND the 8 Aesthetic Vibe Probes.'],
            ['Data-Driven Add-On', 'Turns off the 8 manually named Vibe Probes and relies strictly on unsupervised patterns learned straight from your rating history. Useful if you want a comparison baseline.'],
          ],
        },
      ],
    },
  ];

  function getSection(id) {
    return GUIDE_SECTIONS.find((s) => s.id === id) || GUIDE_SECTIONS[0];
  }

  function resolveTabToSection(activeTab, tasteSubtab) {
    if (activeTab === 'tastelab' && tasteSubtab === 'probes') return 'probes';
    if (GUIDE_SECTIONS.some((s) => s.id === activeTab)) return activeTab;
    return 'discover';
  }

  function createController() {
    let activeSectionId = 'discover';

    function render(sectionId) {
      activeSectionId = getSection(sectionId).id;
      const navEl = document.getElementById('helpGuideNav');
      const bodyEl = document.getElementById('helpGuideBody');
      if (!navEl || !bodyEl) return;

      const U = globalScope.TLUtils;
      const esc = U ? U.esc : (s) => String(s || '');

      navEl.innerHTML = GUIDE_SECTIONS.map((s) => `
        <button type="button" class="guide-tab-btn${s.id === activeSectionId ? ' active' : ''}" data-guide-tab="${esc(s.id)}">
          ${esc(s.navLabel)}
        </button>
      `).join('');

      navEl.querySelectorAll('[data-guide-tab]').forEach((btn) => {
        btn.addEventListener('click', () => render(btn.getAttribute('data-guide-tab')));
      });

      const sec = getSection(activeSectionId);
      bodyEl.innerHTML = `
        <div class="guide-hero">
          <h3>${esc(sec.title)}</h3>
          <p>${esc(sec.intro)}</p>
        </div>
        ${sec.blocks.map((blk) => `
          <div class="guide-block">
            <h4>${esc(blk.heading)}</h4>
            <dl class="guide-dl">
              ${blk.items.map(([term, desc]) => `
                <div class="guide-dl-row">
                  <dt>${esc(term)}</dt>
                  <dd>${esc(desc)}</dd>
                </div>
              `).join('')}
            </dl>
          </div>
        `).join('')}
      `;
    }

    function open(preferredSection) {
      const app = globalScope.TLApp;
      const target = preferredSection || resolveTabToSection(app?.getActiveTab?.(), app?.getTasteSubtab?.());
      render(target);
      globalScope.TLModals?.openBackdrop('helpGuideModal');
    }

    return {
      SECTIONS: GUIDE_SECTIONS,
      getSection,
      resolveTabToSection,
      open,
      render,
    };
  }

  const exported = createController();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exported;
  }
  if (globalScope) {
    globalScope.TLHelpGuide = exported;
  }
})(typeof window !== 'undefined' ? window : globalThis);
