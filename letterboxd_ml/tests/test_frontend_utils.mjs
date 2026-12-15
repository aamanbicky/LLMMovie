import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const U = require('../src/static/utils.js');

test('matchesRuntimeFilter uses TV episode thresholds for tv and movie thresholds for movie', () => {
  // TV: short <= 45, medium 46-65, long > 65
  assert.equal(U.matchesRuntimeFilter(42, 'short', 'tv'), true);
  assert.equal(U.matchesRuntimeFilter(55, 'short', 'tv'), false);
  assert.equal(U.matchesRuntimeFilter(55, 'medium', 'tv'), true);
  assert.equal(U.matchesRuntimeFilter(70, 'long', 'tv'), true);

  // Movie: short <= 100, medium 101-130, long > 130
  assert.equal(U.matchesRuntimeFilter(95, 'short', 'movie'), true);
  assert.equal(U.matchesRuntimeFilter(118, 'medium', 'movie'), true);
  assert.equal(U.matchesRuntimeFilter(152, 'long', 'movie'), true);
  assert.equal(U.matchesRuntimeFilter(152, 'short', 'movie'), false);
});

test('filterRatedItems matches cinematographers, composers, directors, genres, and titles', () => {
  const items = [
    {
      title: 'Sicario',
      year: 2015,
      rating: 4.5,
      is_liked: true,
      media_type: 'movie',
      date: '2025-05-01',
      directors: ['Denis Villeneuve'],
      cinematographers: ['Roger Deakins'],
      composers: ['Jóhann Jóhannsson'],
      genres: ['Crime', 'Thriller'],
    },
    {
      title: 'Severance',
      year: 2022,
      rating: 5.0,
      is_liked: false,
      media_type: 'tv',
      date: '2025-06-01',
      directors: ['Ben Stiller'],
      cinematographers: ['Jessica Lee Gagné'],
      composers: ['Theodore Shapiro'],
      genres: ['Drama', 'Mystery'],
    },
  ];

  const byDp = U.filterRatedItems(items, { query: 'Roger Deakins' });
  assert.equal(byDp.length, 1);
  assert.equal(byDp[0].title, 'Sicario');

  const byComp = U.filterRatedItems(items, { query: 'Theodore Shapiro' });
  assert.equal(byComp.length, 1);
  assert.equal(byComp[0].title, 'Severance');

  const onlyLiked = U.filterRatedItems(items, { ratingBucket: 'liked' });
  assert.equal(onlyLiked.length, 1);
  assert.equal(onlyLiked[0].title, 'Sicario');

  const elite = U.filterRatedItems(items, { ratingBucket: 'elite' });
  assert.equal(elite.length, 2);
});

test('buildRatePayload does NOT silently auto-like 4.5 or 5.0 star ratings', () => {
  const item = { tmdb_id: 42, media_type: 'movie', tmdb_title: 'Arrival', release_year: 2016 };
  const p1 = U.buildRatePayload(item, 5.0, false);
  assert.equal(p1.rating, 5.0);
  assert.equal(p1.liked, false);

  const p2 = U.buildRatePayload(item, 4.5, true);
  assert.equal(p2.rating, 4.5);
  assert.equal(p2.liked, true);
});

test('paginateRows slices cleanly and clamps out-of-bounds pages', () => {
  const rows = Array.from({ length: 55 }, (_, i) => ({ id: i + 1 }));
  const p1 = U.paginateRows(rows, 1, 24);
  assert.equal(p1.items.length, 24);
  assert.equal(p1.totalPages, 3);
  assert.equal(p1.start, 1);
  assert.equal(p1.end, 24);

  const pLast = U.paginateRows(rows, 99, 24);
  assert.equal(pLast.page, 3);
  assert.equal(pLast.items.length, 7);
  assert.equal(pLast.start, 49);
  assert.equal(pLast.end, 55);
});

test('filterCatalogRows respects mood score ranking when provided', () => {
  const rows = [
    { tmdb_id: 1, media_type: 'movie', tmdb_title: 'Alpha', composite_score: 2.0, genres: ['Drama'] },
    { tmdb_id: 2, media_type: 'movie', tmdb_title: 'Beta', composite_score: 0.5, genres: ['Drama'] },
  ];
  const ranked = U.filterCatalogRows(rows, {
    mediaType: 'movie',
    moodScores: { 'movie:1': 0.21, 'movie:2': 0.88 },
  });
  assert.equal(ranked[0].tmdb_title, 'Beta');
  assert.equal(ranked[1].tmdb_title, 'Alpha');
});
