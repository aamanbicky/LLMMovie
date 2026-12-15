"""Unit tests for pure-Python Taste DNA trait-lift, Movie+TV cluster explanation, and trait scoring."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.taste_dna import (
    compute_probe_contrast_traits,
    compute_trait_lift,
    describe_cluster_traits,
    score_candidate_against_traits,
)


class TasteDnaUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.loved_rows = [
            {
                "tmdb_id": 1,
                "media_type": "movie",
                "tmdb_title": "Arrival",
                "release_year": 2016,
                "Rating": 5.0,
                "is_liked": True,
                "genres": ["Science Fiction", "Drama"],
                "keywords": ["alien contact", "nonlinear timeline", "grief"],
                "directors": ["Denis Villeneuve"],
                "original_language": "en",
                "runtime_min": 116,
                "vibe_slowburn_tension": 0.62,
                "vibe_campy_formulaic": 0.14,
            },
            {
                "tmdb_id": 2,
                "media_type": "movie",
                "tmdb_title": "Blade Runner 2049",
                "release_year": 2017,
                "Rating": 5.0,
                "is_liked": True,
                "genres": ["Science Fiction", "Mystery"],
                "keywords": ["dystopia", "nonlinear timeline", "existentialism"],
                "directors": ["Denis Villeneuve"],
                "original_language": "en",
                "runtime_min": 164,
                "vibe_slowburn_tension": 0.68,
                "vibe_campy_formulaic": 0.12,
            },
            {
                "tmdb_id": 3,
                "media_type": "tv",
                "tmdb_title": "Dark",
                "release_year": 2017,
                "Rating": 5.0,
                "is_liked": True,
                "genres": ["Science Fiction", "Mystery"],
                "keywords": ["time travel", "nonlinear timeline", "existentialism"],
                "directors": ["Baran bo Odar"],
                "original_language": "de",
                "runtime_min": 55,
                "vibe_slowburn_tension": 0.71,
                "vibe_campy_formulaic": 0.15,
            },
            {
                "tmdb_id": 4,
                "media_type": "tv",
                "tmdb_title": "Severance",
                "release_year": 2022,
                "Rating": 4.5,
                "is_liked": True,
                "genres": ["Science Fiction", "Thriller"],
                "keywords": ["dystopia", "psychological thriller", "existentialism"],
                "directors": ["Ben Stiller"],
                "original_language": "en",
                "runtime_min": 52,
                "vibe_slowburn_tension": 0.66,
                "vibe_campy_formulaic": 0.16,
            },
        ]
        self.low_rows = [
            {
                "tmdb_id": 10,
                "media_type": "movie",
                "tmdb_title": "Slapstick Sequel 5",
                "release_year": 2022,
                "Rating": 1.5,
                "is_liked": False,
                "genres": ["Comedy"],
                "keywords": ["slapstick comedy", "parody"],
                "directors": ["Generic Dir"],
                "original_language": "hi",
                "runtime_min": 128,
                "vibe_slowburn_tension": 0.18,
                "vibe_campy_formulaic": 0.72,
            },
            {
                "tmdb_id": 11,
                "media_type": "movie",
                "tmdb_title": "Loud Action Cashgrab",
                "release_year": 2021,
                "Rating": 2.0,
                "is_liked": False,
                "genres": ["Action", "Comedy"],
                "keywords": ["slapstick comedy", "car chase"],
                "directors": ["Generic Dir"],
                "original_language": "hi",
                "runtime_min": 130,
                "vibe_slowburn_tension": 0.21,
                "vibe_campy_formulaic": 0.69,
            },
            {
                "tmdb_id": 12,
                "media_type": "movie",
                "tmdb_title": "Formulaic Romcom",
                "release_year": 2020,
                "Rating": 2.0,
                "is_liked": False,
                "genres": ["Comedy", "Romance"],
                "keywords": ["slapstick comedy", "wedding"],
                "directors": ["Another Dir"],
                "original_language": "en",
                "runtime_min": 96,
                "vibe_slowburn_tension": 0.19,
                "vibe_campy_formulaic": 0.65,
            },
        ]

    def test_compute_trait_lift_includes_movies_and_tv(self) -> None:
        love_kws = compute_trait_lift(
            self.loved_rows, self.low_rows, "keywords", kind="keyword", min_count=2, min_lift=1.2, polarity="love"
        )
        labels = [t["label"] for t in love_kws]
        self.assertIn("Nonlinear Timeline", labels)
        self.assertIn("Existentialism", labels)
        nl = next(t for t in love_kws if t["label"] == "Nonlinear Timeline")
        self.assertEqual(nl["movie_count"], 2)
        self.assertEqual(nl["tv_count"], 1)
        self.assertTrue(any(ex["media_type"] == "tv" for ex in nl["examples"]))

        dislike_kws = compute_trait_lift(
            self.low_rows, self.loved_rows, "keywords", kind="keyword", min_count=2, min_lift=1.2, polarity="dislike"
        )
        self.assertTrue(any(t["label"] == "Slapstick Comedy" for t in dislike_kws))

    def test_probe_contrast_surfaces_love_and_turnoff_vibes(self) -> None:
        love_v, dislike_v = compute_probe_contrast_traits(
            self.loved_rows, self.low_rows, ["vibe_slowburn_tension", "vibe_campy_formulaic"]
        )
        self.assertEqual(len(love_v), 1)
        self.assertEqual(love_v[0]["probe_key"], "vibe_slowburn_tension")
        self.assertEqual(len(dislike_v), 1)
        self.assertEqual(dislike_v[0]["probe_key"], "vibe_campy_formulaic")

    def test_describe_cluster_traits_explains_movies_and_tv_without_generic_label(self) -> None:
        other_loved = [
            {
                "tmdb_id": 20,
                "media_type": "movie",
                "tmdb_title": "Goodfellas",
                "release_year": 1990,
                "Rating": 5.0,
                "genres": ["Crime", "Drama"],
                "keywords": ["mafia", "gangster"],
                "directors": ["Martin Scorsese"],
                "original_language": "en",
                "vibe_slowburn_tension": 0.30,
            }
        ]
        pillar = describe_cluster_traits(
            "pillar_1",
            self.loved_rows,
            other_loved,
            probe_keys=["vibe_slowburn_tension"],
        )
        self.assertNotIn("Cluster 1", pillar["title"])
        self.assertEqual(pillar["movie_count"], 2)
        self.assertEqual(pillar["tv_count"], 2)
        self.assertIn("2 films & 2 TV series", pillar["why_similar"])
        self.assertTrue(any(t["media_type"] == "tv" for t in pillar["titles"]))
        self.assertTrue(len(pillar["traits"]) >= 2)

    def test_score_candidate_rewards_matches_and_penalizes_avoid(self) -> None:
        selected = [
            {"id": "genre:science fiction", "label": "Science Fiction", "kind": "genre"},
            {"id": "keyword:dystopia", "label": "Dystopia", "kind": "keyword"},
            {"id": "vibe:vibe_slowburn_tension", "label": "Slow-Burn Psychological Tension", "kind": "vibe", "probe_key": "vibe_slowburn_tension"},
        ]
        avoid = [
            {"id": "genre:comedy", "label": "Comedy", "kind": "genre"},
        ]
        strong_tv = {
            "tmdb_id": 99,
            "media_type": "tv",
            "title": "Silo",
            "genres": ["Science Fiction", "Drama"],
            "keywords": ["dystopia", "mystery"],
            "pred_rating": 4.4,
            "p_elite": 0.72,
            "vibe_slowburn_tension": 0.64,
        }
        weak_comedy = {
            "tmdb_id": 100,
            "media_type": "movie",
            "title": "Silly Space Parody",
            "genres": ["Science Fiction", "Comedy"],
            "keywords": ["parody"],
            "pred_rating": 3.0,
            "p_elite": 0.15,
            "vibe_slowburn_tension": 0.20,
        }
        s1, r1 = score_candidate_against_traits(strong_tv, selected, avoid, cluster_sim=0.72, cluster_title="Sci-Fi & Dystopia")
        s2, _ = score_candidate_against_traits(weak_comedy, selected, avoid, cluster_sim=0.20, cluster_title="Sci-Fi & Dystopia")
        self.assertGreater(s1, s2 + 0.35)
        self.assertTrue(any("Dystopia" in r for r in r1))
        self.assertTrue(any("Slow-Burn" in r for r in r1))


if __name__ == "__main__":
    unittest.main()
