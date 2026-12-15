import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const HelpGuide = require('../src/static/help_guide.js');
const TasteDNA = require('../src/static/taste_dna.js');

test('HelpGuide defines complete plain-English guides for every page and probes', () => {
  const expectedIds = ['discover', 'watchlist', 'library', 'tastelab', 'probes'];
  const actualIds = HelpGuide.SECTIONS.map((s) => s.id);
  assert.deepEqual(actualIds, expectedIds);

  for (const id of expectedIds) {
    const sec = HelpGuide.getSection(id);
    assert.ok(sec.title.length > 10, `Section ${id} should have a descriptive title`);
    assert.ok(sec.intro.length > 20, `Section ${id} should have a plain-English intro`);
    assert.ok(sec.blocks.length >= 1, `Section ${id} should have guidance blocks`);
  }

  assert.equal(HelpGuide.resolveTabToSection('discover', 'dna'), 'discover');
  assert.equal(HelpGuide.resolveTabToSection('tastelab', 'dna'), 'tastelab');
  assert.equal(HelpGuide.resolveTabToSection('tastelab', 'probes'), 'probes');
});

test('TasteDNA trait toggle, media mix formatting, and discover payload builder', () => {
  let list = [];
  const t1 = { id: 'genre:thriller', label: 'Thriller', kind: 'genre' };
  const t2 = { id: 'vibe:vibe_slowburn_tension', label: 'Slow-Burn Tension', kind: 'vibe', probe_key: 'vibe_slowburn_tension' };

  list = TasteDNA.toggleTraitInList(list, t1);
  assert.equal(list.length, 1);
  list = TasteDNA.toggleTraitInList(list, t2);
  assert.equal(list.length, 2);
  list = TasteDNA.toggleTraitInList(list, t1);
  assert.equal(list.length, 1);
  assert.equal(list[0].id, t2.id);

  assert.equal(TasteDNA.formatMediaMix(18, 3), '18 Movies · 3 TV Shows');
  assert.equal(TasteDNA.formatMediaMix(1, 1), '1 Movie · 1 TV Show');
  assert.equal(TasteDNA.formatMediaMix(0, 5), '5 TV Shows');

  const filteredVibe = TasteDNA.filterTraitsByCategory([t1, t2], 'vibe');
  assert.deepEqual(filteredVibe.map((x) => x.id), [t2.id]);

  const payload = TasteDNA.buildDiscoverPayload({
    clusterId: 'pillar_1',
    loveTraits: [t2],
    avoidTraits: [{ id: 'genre:comedy', label: 'Comedy', kind: 'genre' }],
    mediaFilter: 'all',
    modelMode: 'standard',
  });
  assert.equal(payload.cluster_id, 'pillar_1');
  assert.equal(payload.traits.length, 1);
  assert.equal(payload.exclude_traits.length, 1);
  assert.equal(payload.media_filter, 'all');
});
