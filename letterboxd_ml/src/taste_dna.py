"""Interactive Taste DNA engine: plain-English Movie + TV cluster analysis, love/dislike traits, and trait-based discovery."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Pure-Python helpers are kept dependency-free so stdlib unittest can verify all
# trait-lift, cluster-naming, and trait-matching logic without numpy/pandas.

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ko": "Korean",
    "ja": "Japanese",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "zh": "Chinese",
    "cn": "Cantonese",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "bn": "Bengali",
    "ru": "Russian",
    "pt": "Portuguese",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fa": "Persian",
    "tr": "Turkish",
    "pl": "Polish",
    "th": "Thai",
    "id": "Indonesian",
}

NOISY_KEYWORDS: set[str] = {
    "duringcreditsstinger",
    "aftercreditsstinger",
    "based on novel or book",
    "based on comic",
    "sequel",
    "remake",
    "reboot",
    "woman director",
    "independent film",
    "short film",
    "feature film",
    "anime",
    "live action",
    "3d",
    "imax",
    "biography",
    "based on true story",
}

VIBE_PLAIN_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "vibe_cinematography": (
        "Visual Craft & Cinematography",
        "Critics consistently praise the framing, lighting, and painterly visual storytelling.",
    ),
    "vibe_score_sound": (
        "Haunting Score & Sound Design",
        "Memorable music and atmospheric soundscapes elevate the emotional impact.",
    ),
    "vibe_storytelling": (
        "Layered Writing & Character Depth",
        "Rich screenplays, nuanced characters, and tightly constructed narratives.",
    ),
    "vibe_gloomy_bleak": (
        "Brooding & Melancholic Mood",
        "Somber, atmospheric, rain-soaked or existential tone that lingers afterwards.",
    ),
    "vibe_slowburn_tension": (
        "Slow-Burn Psychological Tension",
        "Patient, creeping suspense and psychological dread rather than cheap thrills.",
    ),
    "vibe_philosophical_art": (
        "Philosophical & Poetic Cinema",
        "Thought-provoking, surreal, or emotionally profound storytelling.",
    ),
    "vibe_visceral_gritty": (
        "Raw & Visceral Intensity",
        "Uncompromising realism, gritty stakes, and relentless momentum.",
    ),
    "vibe_campy_formulaic": (
        "Broad Formulaic Spectacle",
        "Predictable tropes, slapstick beats, or mainstream crowd-pleasing spectacle.",
    ),
}

_TASTE_DNA_CACHE: dict[str, tuple[tuple[int, ...], dict[str, Any]]] = {}


def _to_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    if isinstance(val, tuple):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    if hasattr(val, "tolist"):
        return [str(x).strip() for x in val.tolist() if x is not None and str(x).strip()]
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "[]"}:
        return []
    if s.startswith("[") and s.endswith("]"):
        quoted = re.findall(r"'([^']+)'|\"([^\"]+)\"", s)
        if quoted:
            return [a or b for a, b in quoted if (a or b).strip()]
    return [p.strip() for p in s.split(",") if p.strip()]


def _safe_num(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _decade_label(year: Any) -> str | None:
    y = _safe_num(year)
    if y is None or y < 1900:
        return None
    yi = int(round(y))
    if yi < 1980:
        return "Classic Cinema (Pre-1980)"
    dec = (yi // 10) * 10
    return f"{dec}s Era"


def _runtime_bucket(runtime_min: Any, media_type: str = "movie") -> str | None:
    rt = _safe_num(runtime_min)
    if rt is None or rt <= 0:
        return None
    if media_type == "tv":
        if rt <= 38:
            return "Tight Half-Hour Episodes"
        if rt <= 58:
            return "Hour-Long Prestige Drama"
        return "Feature-Length TV Episodes"
    if rt <= 100:
        return "Tight Pacing (Under 100m)"
    if rt <= 135:
        return "Classic Feature Length (100–135m)"
    return "Epic & Expansive Runtime (135m+)"


def _clean_keyword(kw: str) -> str:
    return " ".join(kw.strip().lower().split())


def _title_case_trait(label: str) -> str:
    words = label.strip().split()
    minor = {"of", "the", "and", "in", "on", "at", "to", "for", "with", "a", "an", "vs", "or"}
    out = []
    for idx, w in enumerate(words):
        lw = w.lower()
        if idx > 0 and lw in minor:
            out.append(lw)
        elif lw in {"sci-fi", "ai", "tv", "wwii"}:
            out.append(lw.upper() if lw != "sci-fi" else "Sci-Fi")
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out)


def _extract_row_tokens(row: dict[str, Any], field: str) -> list[str]:
    mt = str(row.get("media_type") or "movie").lower()
    if field == "genres":
        return list(dict.fromkeys(_to_str_list(row.get("genres"))))
    if field == "keywords":
        kws = []
        for raw in _to_str_list(row.get("keywords")):
            ck = _clean_keyword(raw)
            if not ck or len(ck) < 3 or ck in NOISY_KEYWORDS:
                continue
            kws.append(_title_case_trait(ck))
        return list(dict.fromkeys(kws))
    if field == "creators":
        people = (
            _to_str_list(row.get("directors"))
            + _to_str_list(row.get("cinematographers"))
            + _to_str_list(row.get("composers"))
        )
        return list(dict.fromkeys(people))
    if field == "language":
        code = str(row.get("original_language") or "").strip().lower()
        if not code:
            return []
        name = LANGUAGE_NAMES.get(code, code.upper())
        return [f"{name} Cinema & TV"]
    if field == "era":
        dec = _decade_label(row.get("release_year") or row.get("Year") or row.get("year"))
        return [dec] if dec else []
    if field == "pacing":
        rb = _runtime_bucket(row.get("runtime_min"), mt)
        return [rb] if rb else []
    return []


def compute_trait_lift(
    target_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    field: str,
    *,
    kind: str,
    min_count: int = 3,
    min_lift: float = 1.25,
    max_items: int = 8,
    polarity: str = "love",
) -> list[dict[str, Any]]:
    """Compute statistically over-represented traits in target_rows vs baseline_rows.

    Works identically across mixed Movies and TV Shows and returns concrete examples
    from both media types.
    """
    n_target = len(target_rows)
    n_base = len(baseline_rows)
    if n_target == 0:
        return []

    target_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    base_counts: Counter[str] = Counter()

    for r in target_rows:
        for tok in _extract_row_tokens(r, field):
            target_hits[tok].append(r)

    for r in baseline_rows:
        for tok in _extract_row_tokens(r, field):
            base_counts[tok] += 1

    # Laplace smoothing prevents divide-by-zero and suppresses 1-hit noise
    alpha = 1.0
    results: list[dict[str, Any]] = []
    for tok, rows in target_hits.items():
        cnt = len(rows)
        if cnt < min_count:
            continue
        b_cnt = base_counts.get(tok, 0)
        p_target = (cnt + alpha) / (n_target + 2.0 * alpha)
        p_base = (b_cnt + alpha) / (max(n_base, 1) + 2.0 * alpha)
        lift = p_target / p_base if p_base > 0 else 1.0
        if lift < min_lift:
            continue

        ratings = [_safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")) for r in rows]
        valid_ratings = [x for x in ratings if x is not None]
        avg_rating = round(sum(valid_ratings) / len(valid_ratings), 2) if valid_ratings else None

        movie_cnt = sum(1 for r in rows if str(r.get("media_type") or "movie").lower() != "tv")
        tv_cnt = sum(1 for r in rows if str(r.get("media_type") or "movie").lower() == "tv")

        # Sort examples: highest rating for love traits, lowest for dislike traits; preserve TV diversity
        sorted_rows = sorted(
            rows,
            key=lambda r: (
                -(_safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")) or 0.0)
                if polarity == "love"
                else (_safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")) or 5.0),
                -(_safe_num(r.get("vote_count")) or 0.0),
            ),
        )
        # Ensure at least one TV example appears if TV titles exist in this trait
        picked: list[dict[str, Any]] = []
        tv_rows = [r for r in sorted_rows if str(r.get("media_type") or "movie").lower() == "tv"]
        movie_rows = [r for r in sorted_rows if str(r.get("media_type") or "movie").lower() != "tv"]
        if tv_rows and movie_rows:
            picked.extend(movie_rows[:3])
            picked.append(tv_rows[0])
        else:
            picked.extend(sorted_rows[:4])

        examples = [
            {
                "tmdb_id": r.get("tmdb_id"),
                "media_type": str(r.get("media_type") or "movie").lower(),
                "title": str(r.get("tmdb_title") or r.get("Name") or r.get("title") or "Untitled"),
                "year": int(round(yr)) if (yr := _safe_num(r.get("release_year") or r.get("Year") or r.get("year"))) else None,
                "rating": _safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")),
            }
            for r in picked[:4]
        ]

        # Score balances lift and support so truly defining patterns surface first
        strength = round(lift * math.log1p(cnt), 3)
        pct_target = round((cnt / n_target) * 100.0, 1)
        pct_base = round((b_cnt / max(n_base, 1)) * 100.0, 1)

        if polarity == "love":
            why = (
                f"Appears in {pct_target:.0f}% of your top favorites vs {pct_base:.0f}% of lower-rated titles "
                f"({lift:.1f}× more likely in titles you love)."
            )
        else:
            why = (
                f"Appears in {pct_target:.0f}% of your low-rated titles vs {pct_base:.0f}% of your favorites "
                f"({lift:.1f}× more common in titles you disliked)."
            )

        results.append(
            {
                "id": f"{kind}:{tok.lower()}",
                "label": tok,
                "kind": kind,
                "polarity": polarity,
                "count": cnt,
                "movie_count": movie_cnt,
                "tv_count": tv_cnt,
                "avg_rating": avg_rating,
                "lift": round(lift, 2),
                "target_pct": pct_target,
                "baseline_pct": pct_base,
                "strength": strength,
                "why": why,
                "examples": examples,
            }
        )

    results.sort(key=lambda x: (-x["strength"], -x["lift"], -x["count"]))
    return results[:max_items]


def compute_probe_contrast_traits(
    loved_rows: list[dict[str, Any]],
    low_rows: list[dict[str, Any]],
    probe_keys: list[str],
    probe_labels: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare aesthetic/reception probe scores between loved vs low-rated titles."""
    love_vibes: list[dict[str, Any]] = []
    dislike_vibes: list[dict[str, Any]] = []
    labels = probe_labels or {}

    for key in probe_keys:
        l_vals = [v for r in loved_rows if (v := _safe_num(r.get(key))) is not None]
        d_vals = [v for r in low_rows if (v := _safe_num(r.get(key))) is not None]
        if len(l_vals) < 4 or len(d_vals) < 3:
            continue
        l_mean = sum(l_vals) / len(l_vals)
        d_mean = sum(d_vals) / len(d_vals)
        all_vals = l_vals + d_vals
        mean_all = sum(all_vals) / len(all_vals)
        var_all = sum((x - mean_all) ** 2 for x in all_vals) / max(len(all_vals), 1)
        std_all = math.sqrt(var_all) if var_all > 1e-8 else 0.05
        effect = (l_mean - d_mean) / std_all

        plain_title, plain_desc = VIBE_PLAIN_DESCRIPTIONS.get(
            key, (labels.get(key, key), "Distinctive atmosphere detected across critic reviews.")
        )
        # Prefer custom user label if user renamed the probe
        custom_lbl = labels.get(key)
        title = custom_lbl if custom_lbl and key not in VIBE_PLAIN_DESCRIPTIONS else plain_title

        if effect >= 0.18:
            top_rows = sorted(
                [r for r in loved_rows if _safe_num(r.get(key)) is not None],
                key=lambda r: -(_safe_num(r.get(key)) or 0.0),
            )[:4]
            love_vibes.append(
                {
                    "id": f"vibe:{key}",
                    "probe_key": key,
                    "label": title,
                    "kind": "vibe",
                    "polarity": "love",
                    "count": len(l_vals),
                    "movie_count": sum(1 for r in top_rows if str(r.get("media_type") or "movie").lower() != "tv"),
                    "tv_count": sum(1 for r in top_rows if str(r.get("media_type") or "movie").lower() == "tv"),
                    "avg_rating": round(
                        sum(_safe_num(r.get("Rating") or r.get("rating")) or 4.5 for r in top_rows) / max(len(top_rows), 1),
                        2,
                    ),
                    "lift": round(1.0 + effect, 2),
                    "effect_size": round(effect, 2),
                    "why": f"{plain_desc} Strongly elevated in your favorites (+{effect:.2f}σ vs low-rated titles).",
                    "examples": [
                        {
                            "tmdb_id": r.get("tmdb_id"),
                            "media_type": str(r.get("media_type") or "movie").lower(),
                            "title": str(r.get("tmdb_title") or r.get("Name") or r.get("title") or "Untitled"),
                            "year": int(round(yr)) if (yr := _safe_num(r.get("release_year") or r.get("Year"))) else None,
                            "rating": _safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")),
                        }
                        for r in top_rows
                    ],
                }
            )
        elif effect <= -0.18:
            top_rows = sorted(
                [r for r in low_rows if _safe_num(r.get(key)) is not None],
                key=lambda r: -(_safe_num(r.get(key)) or 0.0),
            )[:4]
            dislike_vibes.append(
                {
                    "id": f"vibe:{key}",
                    "probe_key": key,
                    "label": title,
                    "kind": "vibe",
                    "polarity": "dislike",
                    "count": len(d_vals),
                    "movie_count": sum(1 for r in top_rows if str(r.get("media_type") or "movie").lower() != "tv"),
                    "tv_count": sum(1 for r in top_rows if str(r.get("media_type") or "movie").lower() == "tv"),
                    "avg_rating": round(
                        sum(_safe_num(r.get("Rating") or r.get("rating")) or 2.0 for r in top_rows) / max(len(top_rows), 1),
                        2,
                    ),
                    "lift": round(1.0 + abs(effect), 2),
                    "effect_size": round(effect, 2),
                    "why": f"{plain_desc} Frequently triggers lower ratings from you ({effect:.2f}σ vs favorites).",
                    "examples": [
                        {
                            "tmdb_id": r.get("tmdb_id"),
                            "media_type": str(r.get("media_type") or "movie").lower(),
                            "title": str(r.get("tmdb_title") or r.get("Name") or r.get("title") or "Untitled"),
                            "year": int(round(yr)) if (yr := _safe_num(r.get("release_year") or r.get("Year"))) else None,
                            "rating": _safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")),
                        }
                        for r in top_rows
                    ],
                }
            )

    love_vibes.sort(key=lambda x: -abs(x["effect_size"]))
    dislike_vibes.sort(key=lambda x: -abs(x["effect_size"]))
    return love_vibes, dislike_vibes


def describe_cluster_traits(
    cluster_id: str,
    cluster_rows: list[dict[str, Any]],
    other_loved_rows: list[dict[str, Any]],
    *,
    probe_keys: list[str] | None = None,
    probe_labels: dict[str, str] | None = None,
    model_weight: float | None = None,
) -> dict[str, Any]:
    """Turn a raw cluster of loved Movies + TV Shows into an insightful, actionable Taste Pillar."""
    n = len(cluster_rows)
    movie_cnt = sum(1 for r in cluster_rows if str(r.get("media_type") or "movie").lower() != "tv")
    tv_cnt = sum(1 for r in cluster_rows if str(r.get("media_type") or "movie").lower() == "tv")
    ratings = [v for r in cluster_rows if (v := _safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating"))) is not None]
    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else 4.5

    # Distinctive genres vs other favorites (lower min_count so smaller clusters still get sharp themes)
    min_c = 2 if n >= 5 else 1
    top_genres = compute_trait_lift(
        cluster_rows, other_loved_rows, "genres", kind="genre", min_count=min_c, min_lift=1.15, max_items=3
    )
    if not top_genres:
        g_counts: Counter[str] = Counter()
        for r in cluster_rows:
            for g in _extract_row_tokens(r, "genres"):
                g_counts[g] += 1
        top_genres = [
            {"id": f"genre:{g.lower()}", "label": g, "kind": "genre", "count": c, "lift": 1.1}
            for g, c in g_counts.most_common(2)
        ]

    top_keywords = compute_trait_lift(
        cluster_rows, other_loved_rows, "keywords", kind="keyword", min_count=min_c, min_lift=1.35, max_items=4
    )
    top_langs = compute_trait_lift(
        cluster_rows, other_loved_rows, "language", kind="language", min_count=max(2, int(n * 0.3)), min_lift=1.5, max_items=1
    )
    top_creators = compute_trait_lift(
        cluster_rows, other_loved_rows, "creators", kind="creator", min_count=2, min_lift=1.4, max_items=2
    )
    top_eras = compute_trait_lift(
        cluster_rows, other_loved_rows, "era", kind="era", min_count=max(2, int(n * 0.35)), min_lift=1.35, max_items=1
    )

    # Distinctive aesthetic vibe(s) of this cluster vs other favorites
    vibe_traits: list[dict[str, Any]] = []
    if probe_keys:
        v_pos, _ = compute_probe_contrast_traits(cluster_rows, other_loved_rows, probe_keys, probe_labels)
        vibe_traits = v_pos[:2]

    # Build a crisp, human-readable theme title (NOT just "Cluster 1: Movie A, Movie B")
    title_parts: list[str] = []
    if top_langs and not top_langs[0]["label"].startswith("English"):
        title_parts.append(top_langs[0]["label"].replace(" Cinema & TV", ""))
    if top_genres:
        title_parts.append(top_genres[0]["label"])
    if top_keywords:
        kw_lbl = top_keywords[0]["label"]
        if kw_lbl.lower() not in " ".join(title_parts).lower():
            title_parts.append(kw_lbl)
    elif len(top_genres) > 1:
        title_parts.append(top_genres[1]["label"])
    elif vibe_traits:
        title_parts.append(vibe_traits[0]["label"].split("&")[0].strip())

    if len(title_parts) >= 2:
        theme_title = f"{title_parts[0]} & {title_parts[1]}"
    elif title_parts:
        theme_title = f"{title_parts[0]} Favorites"
    else:
        theme_title = f"Signature Taste Pillar {cluster_id}"

    # Plain-English "Why these belong together" narrative
    media_phrase = (
        f"{movie_cnt} films & {tv_cnt} TV series"
        if (movie_cnt > 0 and tv_cnt > 0)
        else (f"{tv_cnt} TV series" if tv_cnt > 0 else f"{movie_cnt} films")
    )
    reason_bits: list[str] = []
    if top_genres:
        g_str = " / ".join(g["label"] for g in top_genres[:2])
        reason_bits.append(f"anchored in {g_str}")
    if top_keywords:
        kw_str = ", ".join(k["label"].lower() for k in top_keywords[:3])
        reason_bits.append(f"connected by recurring motifs like {kw_str}")
    if vibe_traits:
        reason_bits.append(f"defined by {vibe_traits[0]['label'].lower()}")
    elif top_langs and not top_langs[0]["label"].startswith("English"):
        reason_bits.append(f"centered on {top_langs[0]['label']}")
    if top_creators:
        reason_bits.append(f"with repeat voices like {top_creators[0]['label']}")

    if reason_bits:
        why_similar = f"Brings together {media_phrase} (avg {avg_rating:.2f}★), " + "; ".join(reason_bits[:3]) + "."
    else:
        why_similar = f"Brings together {media_phrase} (avg {avg_rating:.2f}★) that share closely aligned storytelling and critical reception."

    # Assemble clickable defining traits for discovery
    traits: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for grp in (top_genres[:2], top_keywords[:3], vibe_traits[:2], top_langs[:1], top_creators[:1], top_eras[:1]):
        for t in grp:
            tid = t["id"]
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            traits.append(
                {
                    "id": tid,
                    "label": t["label"],
                    "kind": t["kind"],
                    "probe_key": t.get("probe_key"),
                    "lift": t.get("lift"),
                }
            )

    # Surface representative titles — explicitly including TV shows when present
    sorted_titles = sorted(
        cluster_rows,
        key=lambda r: (
            -(_safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")) or 0.0),
            -(_safe_num(r.get("_centroid_sim")) or 0.0),
            -(_safe_num(r.get("vote_count")) or 0.0),
        ),
    )
    tv_titles = [r for r in sorted_titles if str(r.get("media_type") or "movie").lower() == "tv"]
    movie_titles = [r for r in sorted_titles if str(r.get("media_type") or "movie").lower() != "tv"]
    chosen_titles: list[dict[str, Any]] = []
    if tv_titles and movie_titles:
        chosen_titles.extend(movie_titles[:4])
        chosen_titles.extend(tv_titles[:2])
    else:
        chosen_titles.extend(sorted_titles[:6])

    def _fmt_title(r: dict[str, Any]) -> dict[str, Any]:
        yr = _safe_num(r.get("release_year") or r.get("Year") or r.get("year"))
        return {
            "tmdb_id": r.get("tmdb_id"),
            "media_type": str(r.get("media_type") or "movie").lower(),
            "title": str(r.get("tmdb_title") or r.get("Name") or r.get("title") or "Untitled"),
            "year": int(round(yr)) if yr else None,
            "rating": _safe_num(r.get("Rating") if r.get("Rating") is not None else r.get("rating")),
            "is_liked": bool(r.get("is_liked")),
            "poster_url": r.get("poster_url"),
        }

    # Plain-English strength tag instead of cryptic negative/positive Ridge weights
    if n >= 25 or avg_rating >= 4.75:
        signal_label = "Core Taste Pillar"
    elif n >= 12:
        signal_label = "Strong Favorite Niche"
    else:
        signal_label = "Distinctive Pocket"

    return {
        "id": cluster_id,
        "title": theme_title,
        "why_similar": why_similar,
        "signal_label": signal_label,
        "count": n,
        "movie_count": movie_cnt,
        "tv_count": tv_cnt,
        "avg_rating": avg_rating,
        "model_weight": round(float(model_weight), 4) if model_weight is not None else None,
        "traits": traits[:7],
        "titles": [_fmt_title(r) for r in chosen_titles[:6]],
    }


def score_candidate_against_traits(
    candidate: dict[str, Any],
    selected_traits: list[dict[str, Any]],
    exclude_traits: list[dict[str, Any]] | None = None,
    *,
    cluster_sim: float | None = None,
    query_sim: float | None = None,
    cluster_title: str | None = None,
) -> tuple[float, list[str]]:
    """Pure-Python explainable trait-matching score for an unseen movie or TV show."""
    reasons: list[str] = []
    trait_hits = 0.0
    trait_possible = max(len(selected_traits), 1)

    cand_genres = {g.lower() for g in _extract_row_tokens(candidate, "genres")}
    cand_kws = {k.lower() for k in _extract_row_tokens(candidate, "keywords")}
    cand_creators = {c.lower() for c in _extract_row_tokens(candidate, "creators")}
    cand_langs = {l.lower() for l in _extract_row_tokens(candidate, "language")}
    cand_eras = {e.lower() for e in _extract_row_tokens(candidate, "era")}
    cand_pacing = {p.lower() for p in _extract_row_tokens(candidate, "pacing")}
    overview_low = str(candidate.get("overview") or "").lower()

    def _matches_trait(t: dict[str, Any]) -> tuple[bool, float]:
        kind = str(t.get("kind") or "").lower()
        lbl = str(t.get("label") or "").strip()
        lbl_low = lbl.lower()
        if not lbl_low:
            return False, 0.0
        if kind == "genre":
            return (lbl_low in cand_genres), 1.0
        if kind == "keyword":
            if lbl_low in cand_kws:
                return True, 1.0
            # Soft match in overview text if keyword is not tagged verbatim
            if len(lbl_low) >= 4 and lbl_low in overview_low:
                return True, 0.65
            return False, 0.0
        if kind == "creator":
            return (lbl_low in cand_creators), 1.25
        if kind == "language":
            return (lbl_low in cand_langs), 0.95
        if kind == "era":
            return (lbl_low in cand_eras), 0.85
        if kind == "pacing":
            return (lbl_low in cand_pacing), 0.75
        if kind == "vibe":
            pk = str(t.get("probe_key") or "").strip()
            if not pk and str(t.get("id") or "").startswith("vibe:"):
                pk = str(t["id"]).split(":", 1)[1]
            val = _safe_num(candidate.get(pk)) if pk else None
            if val is not None and val >= 0.42:
                return True, min(1.2, 0.6 + (val - 0.42) * 2.5)
            return False, 0.0
        return False, 0.0

    for t in selected_traits:
        hit, w = _matches_trait(t)
        if hit:
            trait_hits += w
            kind = str(t.get("kind") or "")
            prefix = {
                "genre": "Genre",
                "keyword": "Theme",
                "creator": "Filmmaker",
                "vibe": "Vibe",
                "language": "Origin",
                "era": "Era",
                "pacing": "Pacing",
            }.get(kind, "Trait")
            reasons.append(f"{prefix}: {t.get('label')}")

    avoid_penalty = 0.0
    for ex in exclude_traits or []:
        hit, w = _matches_trait(ex)
        if hit:
            avoid_penalty += 0.45 * w

    pred = _safe_num(candidate.get("pred_rating")) or 3.5
    p_elite = _safe_num(candidate.get("p_elite")) or 0.25
    pred_norm = max(0.0, min(1.0, (pred - 2.0) / 3.0))

    trait_ratio = min(1.25, trait_hits / trait_possible) if selected_traits else 0.0
    c_sim = max(0.0, min(1.0, (cluster_sim + 0.1) / 0.85)) if cluster_sim is not None else 0.0
    q_sim = max(0.0, min(1.0, (query_sim + 0.1) / 0.85)) if query_sim is not None else 0.0

    if cluster_sim is not None and cluster_sim >= 0.45 and cluster_title:
        reasons.insert(0, f"Closely fits \"{cluster_title}\"")

    if selected_traits and cluster_sim is not None:
        score = 0.40 * trait_ratio + 0.30 * c_sim + 0.10 * q_sim + 0.20 * (0.65 * pred_norm + 0.35 * p_elite)
    elif cluster_sim is not None:
        score = 0.62 * c_sim + 0.38 * (0.65 * pred_norm + 0.35 * p_elite)
    else:
        score = 0.52 * trait_ratio + 0.22 * q_sim + 0.26 * (0.65 * pred_norm + 0.35 * p_elite)

    score = max(0.0, score - avoid_penalty)
    return round(score, 4), reasons[:4]


# ---------------------------------------------------------------------------
# Runtime ML / Data Integration (lazy imports of numpy / pandas / sklearn)
# ---------------------------------------------------------------------------

def _load_rated_corpus_with_vectors(cfg: Any) -> tuple[list[dict[str, Any]], Any, Any]:
    """Load all rated Movies + TV Shows with full TMDB metadata, embeddings, and probe scores."""
    import numpy as np
    import pandas as pd
    from src.features import PROBE_COLS, load_aesthetic_probes
    from src.title_details import _build_local_index, _clean_json_val

    enriched_path = cfg.data_dir / "tmdb_enriched.parquet"
    if not enriched_path.exists():
        return [], None, None

    df = pd.read_parquet(enriched_path)
    idx = _build_local_index(cfg)
    by_key = idx.get("by_key") or {}

    emb_path = cfg.data_dir / "embeddings_ratings.npy"
    rec_path = cfg.data_dir / "embeddings_ratings_rec.npy"
    probe_path = cfg.data_dir / "embeddings_ratings_probes.npy"

    emb_plot = np.load(emb_path) if emb_path.exists() else None
    emb_rec = np.load(rec_path) if rec_path.exists() else None
    probes = np.load(probe_path) if probe_path.exists() else None

    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    probe_cols = list(PROBE_COLS)

    for i, raw_row in df.iterrows():
        rec = {k: _clean_json_val(v) for k, v in raw_row.to_dict().items()}
        mt = str(rec.get("media_type") or "movie").lower()
        tid = rec.get("tmdb_id")
        if tid is not None:
            tid_int = int(tid)
            seen_keys.add((mt, tid_int))
            meta = by_key.get((mt, tid_int))
            if meta:
                for col in ("poster_path", "keywords", "genres", "directors", "cinematographers", "composers", "overview"):
                    if not rec.get(col) and meta.get(col):
                        rec[col] = meta[col]
        if rec.get("poster_path") and not rec.get("poster_url"):
            rec["poster_url"] = f"https://image.tmdb.org/t/p/w342{rec['poster_path']}"
        if probes is not None and i < len(probes):
            for j, pk in enumerate(probe_cols):
                if j < probes.shape[1]:
                    rec[pk] = float(probes[i, j])
        rec["_row_idx"] = int(i)
        rows.append(rec)

    # Also merge recently rated Movies & TV Shows from user_ratings.csv so newly rated TV shows
    # immediately appear in Taste DNA even before the next Retrain!
    ur_path = cfg.data_dir / "user_ratings.csv"
    if ur_path.exists():
        try:
            udf = pd.read_csv(ur_path)
            for _, urow in udf.iterrows():
                uri = str(urow.get("Letterboxd URI") or "")
                m = re.match(r"^tmdb:(movie|tv):(\d+)$", uri)
                if not m:
                    continue
                mt, tid_int = m.group(1), int(m.group(2))
                if (mt, tid_int) in seen_keys:
                    continue
                seen_keys.add((mt, tid_int))
                meta = dict(by_key.get((mt, tid_int)) or {})
                meta["tmdb_id"] = tid_int
                meta["media_type"] = mt
                meta["Name"] = meta.get("tmdb_title") or str(urow.get("Name") or "Untitled")
                meta["tmdb_title"] = meta["Name"]
                meta["Rating"] = _safe_num(urow.get("Rating"))
                meta["is_liked"] = bool(str(urow.get("Liked") or "").strip().lower() in {"1", "true", "yes"})
                if meta.get("poster_path") and not meta.get("poster_url"):
                    meta["poster_url"] = f"https://image.tmdb.org/t/p/w342{meta['poster_path']}"
                meta["_row_idx"] = None
                rows.append(meta)
        except Exception:
            pass

    # Combine plot + reception vectors when aligned with rows
    combined_vecs = None
    if emb_plot is not None and len(emb_plot) > 0:
        if emb_rec is not None and len(emb_rec) == len(emb_plot):
            combined = np.hstack([emb_plot * 0.72, emb_rec * 0.68]).astype(np.float32)
        else:
            combined = emb_plot.astype(np.float32)
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        combined_vecs = combined / np.maximum(norms, 1e-8)

    probe_labels = {p["key"]: p["label"] for p in load_aesthetic_probes(cfg)}
    return rows, combined_vecs, probe_labels


def _compute_clusters_from_corpus(
    rows: list[dict[str, Any]],
    combined_vecs: Any,
    probe_keys: list[str],
    probe_labels: dict[str, str],
    random_seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Cluster loved Movies + TV Shows into 4–6 rich, human-explained Taste Pillars."""
    import numpy as np
    from sklearn.cluster import KMeans

    loved_indices: list[int] = []
    for pos, r in enumerate(rows):
        rat = _safe_num(r.get("Rating"))
        is_elite = (rat is not None and rat >= 4.5) or bool(r.get("is_liked"))
        if is_elite:
            loved_indices.append(pos)

    if len(loved_indices) < 6:
        # Fallback to top-rated 4.0+ titles if user has few 4.5+ ratings
        loved_indices = [
            pos for pos, r in enumerate(rows)
            if (_safe_num(r.get("Rating")) or 0.0) >= 4.0
        ]

    if len(loved_indices) < 4:
        return [], {}

    # Separate rows that have embeddings vs newly added rows without embeddings yet
    with_vec = [pos for pos in loved_indices if rows[pos].get("_row_idx") is not None and combined_vecs is not None and rows[pos]["_row_idx"] < len(combined_vecs)]
    without_vec = [pos for pos in loved_indices if pos not in set(with_vec)]

    clusters_out: list[dict[str, Any]] = []
    centroids_out: dict[str, list[float]] = {}

    if len(with_vec) >= 8 and combined_vecs is not None:
        vec_mat = np.vstack([combined_vecs[rows[pos]["_row_idx"]] for pos in with_vec])
        n_clusters = min(6, max(4, len(with_vec) // 18))
        if len(with_vec) < 16:
            n_clusters = min(3, max(2, len(with_vec) // 4))
        km = KMeans(n_clusters=n_clusters, random_state=random_seed, n_init=10)
        labels = km.fit_predict(vec_mat)

        # Assign cluster membership
        cluster_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for local_i, pos in enumerate(with_vec):
            cid = int(labels[local_i])
            c_vec = km.cluster_centers_[cid]
            c_norm = float(np.linalg.norm(c_vec)) or 1.0
            c_unit = c_vec / c_norm
            sim = float(np.dot(vec_mat[local_i], c_unit))
            r_copy = dict(rows[pos])
            r_copy["_centroid_sim"] = sim
            cluster_buckets[cid].append(r_copy)

        # Attach newly-rated items without embeddings (e.g., recently rated TV shows) by genre overlap
        for pos in without_vec:
            r = rows[pos]
            r_genres = set(_extract_row_tokens(r, "genres"))
            best_cid = 0
            best_overlap = -1
            for cid, members in cluster_buckets.items():
                c_genres = Counter(g for m in members for g in _extract_row_tokens(m, "genres"))
                overlap = sum(c_genres.get(g, 0) for g in r_genres)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_cid = cid
            cluster_buckets[best_cid].append(dict(r))

        all_loved_rows = [rows[pos] for pos in loved_indices]
        for cid in sorted(cluster_buckets.keys(), key=lambda k: -len(cluster_buckets[k])):
            c_rows = cluster_buckets[cid]
            if len(c_rows) < 2:
                continue
            c_keys = {(str(r.get("media_type") or "movie"), r.get("tmdb_id"), r.get("Name")) for r in c_rows}
            other_rows = [
                r for r in all_loved_rows
                if (str(r.get("media_type") or "movie"), r.get("tmdb_id"), r.get("Name")) not in c_keys
            ]
            cluster_key = f"pillar_{len(clusters_out) + 1}"
            desc = describe_cluster_traits(
                cluster_key,
                c_rows,
                other_rows,
                probe_keys=probe_keys,
                probe_labels=probe_labels,
            )
            clusters_out.append(desc)
            c_vec = km.cluster_centers_[cid]
            c_unit = c_vec / max(float(np.linalg.norm(c_vec)), 1e-8)
            centroids_out[cluster_key] = c_unit.astype(float).tolist()
    else:
        # Pure genre fallback when no embedding matrix exists yet
        by_genre: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for pos in loved_indices:
            gs = _extract_row_tokens(rows[pos], "genres")
            primary = gs[0] if gs else "Favorites"
            by_genre[primary].append(rows[pos])
        all_loved_rows = [rows[pos] for pos in loved_indices]
        for g_name, c_rows in sorted(by_genre.items(), key=lambda kv: -len(kv[1]))[:5]:
            if len(c_rows) < 2:
                continue
            other_rows = [r for r in all_loved_rows if r not in c_rows]
            cluster_key = f"pillar_{len(clusters_out) + 1}"
            clusters_out.append(
                describe_cluster_traits(
                    cluster_key,
                    c_rows,
                    other_rows,
                    probe_keys=probe_keys,
                    probe_labels=probe_labels,
                )
            )

    return clusters_out, centroids_out


def build_taste_dna(cfg: Any, mode: str = "standard", force: bool = False) -> dict[str, Any]:
    """Build (or load cached) rich Movie + TV Taste DNA profile for the user."""
    from src.features import PROBE_COLS

    watch_files = [
        cfg.data_dir / "tmdb_enriched.parquet",
        cfg.data_dir / "embeddings_ratings.npy",
        cfg.data_dir / "embeddings_ratings_rec.npy",
        cfg.data_dir / "embeddings_ratings_probes.npy",
        cfg.data_dir / "user_ratings.csv",
        cfg.data_dir / "custom_probes.json",
    ]
    sig = tuple((p.stat().st_mtime_ns if p.exists() else 0) for p in watch_files)
    cache_key = f"{cfg.data_dir}:{mode}"
    if not force and cache_key in _TASTE_DNA_CACHE:
        prev_sig, prev_payload = _TASTE_DNA_CACHE[cache_key]
        if prev_sig == sig:
            return prev_payload

    rows, combined_vecs, probe_labels = _load_rated_corpus_with_vectors(cfg)
    if not rows:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": {"total_rated": 0, "movie_count": 0, "tv_count": 0, "elite_count": 0, "elite_movies": 0, "elite_tv": 0, "avg_rating": None},
            "clusters": [],
            "love_traits": [],
            "dislike_traits": [],
            "love_vs_dislike_poles": {"top_loved": [], "top_disliked": []},
        }

    loved_rows = [
        r for r in rows
        if ((_safe_num(r.get("Rating")) or 0.0) >= 4.5) or bool(r.get("is_liked"))
    ]
    non_loved_rows = [
        r for r in rows
        if ((_safe_num(r.get("Rating")) or 0.0) <= 3.5) and not bool(r.get("is_liked"))
    ]
    low_rows = [
        r for r in rows
        if (_safe_num(r.get("Rating")) is not None) and ((_safe_num(r.get("Rating")) or 5.0) <= 2.5)
    ]
    high_rows = [
        r for r in rows
        if (_safe_num(r.get("Rating")) or 0.0) >= 4.0
    ]

    # Summary stats (explicitly breaking down Movies vs TV Shows)
    ratings_all = [v for r in rows if (v := _safe_num(r.get("Rating"))) is not None]
    movie_cnt = sum(1 for r in rows if str(r.get("media_type") or "movie").lower() != "tv")
    tv_cnt = sum(1 for r in rows if str(r.get("media_type") or "movie").lower() == "tv")
    elite_movies = sum(1 for r in loved_rows if str(r.get("media_type") or "movie").lower() != "tv")
    elite_tv = sum(1 for r in loved_rows if str(r.get("media_type") or "movie").lower() == "tv")

    # 1. Taste Pillars (Clusters) across Movies + TV Shows
    clusters, centroids = _compute_clusters_from_corpus(
        rows, combined_vecs, list(PROBE_COLS), probe_labels or {}, random_seed=cfg.random_seed
    )

    # 2. Hidden Qualities You Love (Themes, Craft/Vibe, Genres, Filmmakers, Languages, Era/Pacing)
    love_vibes, dislike_vibes = compute_probe_contrast_traits(
        loved_rows, low_rows if len(low_rows) >= 5 else non_loved_rows, list(PROBE_COLS), probe_labels
    )
    love_traits: list[dict[str, Any]] = []
    love_traits.extend(love_vibes[:4])
    love_traits.extend(
        compute_trait_lift(loved_rows, non_loved_rows, "keywords", kind="keyword", min_count=3, min_lift=1.35, max_items=7, polarity="love")
    )
    love_traits.extend(
        compute_trait_lift(loved_rows, non_loved_rows, "genres", kind="genre", min_count=4, min_lift=1.18, max_items=4, polarity="love")
    )
    love_traits.extend(
        compute_trait_lift(loved_rows, non_loved_rows, "creators", kind="creator", min_count=2, min_lift=1.45, max_items=4, polarity="love")
    )
    love_traits.extend(
        compute_trait_lift(loved_rows, non_loved_rows, "language", kind="language", min_count=4, min_lift=1.25, max_items=2, polarity="love")
    )
    love_traits.extend(
        compute_trait_lift(loved_rows, non_loved_rows, "pacing", kind="pacing", min_count=5, min_lift=1.2, max_items=2, polarity="love")
    )
    love_traits.extend(
        compute_trait_lift(loved_rows, non_loved_rows, "era", kind="era", min_count=5, min_lift=1.2, max_items=2, polarity="love")
    )

    # 3. Patterns That Turn You Off (Dislike Traits)
    dislike_traits: list[dict[str, Any]] = []
    dislike_traits.extend(dislike_vibes[:3])
    if len(low_rows) >= 4:
        dislike_traits.extend(
            compute_trait_lift(low_rows, high_rows, "keywords", kind="keyword", min_count=2, min_lift=1.4, max_items=5, polarity="dislike")
        )
        dislike_traits.extend(
            compute_trait_lift(low_rows, high_rows, "genres", kind="genre", min_count=3, min_lift=1.2, max_items=4, polarity="dislike")
        )
        dislike_traits.extend(
            compute_trait_lift(low_rows, high_rows, "language", kind="language", min_count=3, min_lift=1.3, max_items=2, polarity="dislike")
        )
        dislike_traits.extend(
            compute_trait_lift(low_rows, high_rows, "pacing", kind="pacing", min_count=3, min_lift=1.2, max_items=2, polarity="dislike")
        )

    # 4. Pure-You vs Anti-You poles (plain-English upgrade of the cryptic polarity strip)
    def _pole_item(r: dict[str, Any]) -> dict[str, Any]:
        yr = _safe_num(r.get("release_year") or r.get("Year"))
        return {
            "tmdb_id": r.get("tmdb_id"),
            "media_type": str(r.get("media_type") or "movie").lower(),
            "title": str(r.get("tmdb_title") or r.get("Name") or "Untitled"),
            "year": int(round(yr)) if yr else None,
            "rating": _safe_num(r.get("Rating")),
        }

    top_loved_sorted = sorted(
        loved_rows,
        key=lambda r: (-(_safe_num(r.get("Rating")) or 0.0), -int(bool(r.get("is_liked"))), -(_safe_num(r.get("vote_count")) or 0.0)),
    )
    top_disliked_sorted = sorted(
        low_rows,
        key=lambda r: ((_safe_num(r.get("Rating")) or 5.0), -(_safe_num(r.get("vote_count")) or 0.0)),
    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "summary": {
            "total_rated": len(rows),
            "movie_count": movie_cnt,
            "tv_count": tv_cnt,
            "elite_count": len(loved_rows),
            "elite_movies": elite_movies,
            "elite_tv": elite_tv,
            "low_rated_count": len(low_rows),
            "avg_rating": round(sum(ratings_all) / len(ratings_all), 2) if ratings_all else None,
        },
        "clusters": clusters,
        "love_traits": love_traits[:18],
        "dislike_traits": dislike_traits[:12],
        "love_vs_dislike_poles": {
            "top_loved": [_pole_item(r) for r in top_loved_sorted[:6]],
            "top_disliked": [_pole_item(r) for r in top_disliked_sorted[:6]],
        },
        "_centroids": centroids,
    }

    _TASTE_DNA_CACHE[cache_key] = (sig, payload)
    # Persist public JSON (without bulky centroid arrays) to outputs for fast inspection
    try:
        public_copy = {k: v for k, v in payload.items() if not k.startswith("_")}
        (cfg.outputs_dir / "taste_dna.json").write_text(json.dumps(public_copy, indent=2), encoding="utf-8")
    except Exception:
        pass

    return payload


def discover_by_taste_traits(
    cfg: Any,
    *,
    cluster_id: str | None = None,
    traits: list[dict[str, Any]] | None = None,
    exclude_traits: list[dict[str, Any]] | None = None,
    media_filter: str = "all",
    limit: int = 24,
    mode: str = "standard",
) -> dict[str, Any]:
    """Find unseen Movies & TV Shows matching a Taste Pillar and/or clicked Taste DNA traits."""
    import numpy as np
    import pandas as pd
    from src.config import get_mode_paths
    from src.features import PROBE_COLS, _get_sentence_transformer
    from src.feedback import hidden_ids
    from src.title_details import _build_local_index, _clean_json_val, enrich_table_rows
    from src.user_data import get_user_rated_keys

    selected_traits = list(traits or [])
    avoid_traits = list(exclude_traits or [])
    dna = build_taste_dna(cfg, mode=mode)

    cluster_obj = next((c for c in dna.get("clusters", []) if c["id"] == cluster_id), None) if cluster_id else None
    centroids = dna.get("_centroids") or {}
    centroid_vec = np.asarray(centroids[cluster_id], dtype=np.float32) if (cluster_id and cluster_id in centroids) else None

    # If a cluster is clicked with no extra manual traits, seed its top defining traits for transparent matching
    effective_traits = list(selected_traits)
    if cluster_obj and not effective_traits:
        effective_traits = list(cluster_obj.get("traits") or [])[:4]

    # Build semantic query vector if traits are selected and SentenceTransformer is available
    query_vec = None
    if effective_traits:
        query_text = ", ".join(str(t.get("label") or "") for t in effective_traits if t.get("label"))
        if query_text:
            try:
                st = _get_sentence_transformer(cfg.embedding_model)
                q_emb = np.asarray(st.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0], dtype=np.float32)
                query_vec = q_emb
            except Exception:
                query_vec = None

    paths = get_mode_paths(cfg, mode)
    idx = _build_local_index(cfg)
    by_key = idx.get("by_key") or {}
    dismissed = hidden_ids(cfg)
    rated_uris, rated_titles = get_user_rated_keys(cfg)

    pool_specs = [
        ("movies", paths["movies"], "movie", False, False, "embeddings_movies", "tmdb_movie_candidates.parquet"),
        ("movie_gems", paths["movie_gems"], "movie", True, False, "embeddings_movie_gems", "tmdb_movie_gems.parquet"),
        ("series", paths["series"], "tv", False, False, "embeddings_tv", "tmdb_tv_candidates.parquet"),
        ("series_gems", paths["series_gems"], "tv", True, False, "embeddings_tv_gems", "tmdb_tv_gems.parquet"),
        ("watchlist", paths["watchlist"], "movie", False, True, "embeddings_watchlist", "tmdb_watchlist.parquet"),
    ]

    # Preload pool embeddings & probe matrices mapped by (media_type, tmdb_id)
    vec_lookup: dict[tuple[str, int], tuple[Any, Any]] = {}
    probe_lookup: dict[tuple[str, int], dict[str, float]] = {}

    for _, _, default_mt, _, _, emb_stem, pq_name in pool_specs:
        if media_filter == "movie" and default_mt == "tv":
            continue
        if media_filter == "tv" and default_mt == "movie":
            continue
        pq_path = cfg.data_dir / pq_name
        ep_path = cfg.data_dir / f"{emb_stem}.npy"
        er_path = cfg.data_dir / f"{emb_stem}_rec.npy"
        pr_path = cfg.data_dir / f"{emb_stem}_probes.npy"
        if not pq_path.exists():
            continue
        try:
            pq_df = pd.read_parquet(pq_path)
            ep = np.load(ep_path) if ep_path.exists() else None
            er = np.load(er_path) if er_path.exists() else None
            pr = np.load(pr_path) if pr_path.exists() else None
            for i, row in pq_df.iterrows():
                tid = row.get("tmdb_id")
                if pd.isna(tid):
                    continue
                mt = str(row.get("media_type") or default_mt).lower()
                k = (mt, int(tid))
                if ep is not None and i < len(ep):
                    v_plot = ep[i].astype(np.float32)
                    if er is not None and i < len(er):
                        comb = np.concatenate([v_plot * 0.72, er[i].astype(np.float32) * 0.68])
                        comb = comb / max(float(np.linalg.norm(comb)), 1e-8)
                    else:
                        comb = v_plot
                    vec_lookup[k] = (v_plot, comb)
                if pr is not None and i < len(pr):
                    probe_lookup[k] = {pk: float(pr[i, j]) for j, pk in enumerate(PROBE_COLS) if j < pr.shape[1]}
        except Exception:
            continue

    # Gather unique unseen candidates across Movies + TV Shows
    candidates: dict[tuple[str, int], dict[str, Any]] = {}
    for _, csv_path, default_mt, is_gem, is_wl, _, _ in pool_specs:
        if not Path(csv_path).exists():
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        for raw in df.to_dict(orient="records"):
            tid_val = _safe_num(raw.get("tmdb_id"))
            if tid_val is None:
                continue
            tid = int(tid_val)
            mt = str(raw.get("media_type") or default_mt).lower()
            if media_filter in {"movie", "tv"} and mt != media_filter:
                continue
            if (mt, tid) in dismissed or f"tmdb:{mt}:{tid}" in rated_uris:
                continue
            raw_title = str(raw.get("tmdb_title") or raw.get("Name") or "").strip().lower()
            if raw_title and raw_title in rated_titles:
                continue

            k = (mt, tid)
            if k in candidates:
                if is_wl:
                    candidates[k]["in_watchlist"] = True
                if is_gem:
                    candidates[k]["is_hidden_gem"] = True
                continue

            meta = by_key.get(k) or {}
            rec: dict[str, Any] = {}
            for col, val in raw.items():
                rec[col] = _clean_json_val(val)
            rec["tmdb_id"] = tid
            rec["media_type"] = mt
            rec["title"] = str(rec.get("tmdb_title") or rec.get("Name") or meta.get("tmdb_title") or "Untitled")
            rec["year"] = int(round(yr)) if (yr := _safe_num(rec.get("release_year") or rec.get("Year") or meta.get("release_year"))) else None
            rec["genres"] = _to_str_list(rec.get("genres") or meta.get("genres"))
            rec["keywords"] = _to_str_list(meta.get("keywords"))
            rec["directors"] = _to_str_list(rec.get("directors") or meta.get("directors"))
            rec["cinematographers"] = _to_str_list(meta.get("cinematographers"))
            rec["composers"] = _to_str_list(meta.get("composers"))
            rec["original_language"] = str(rec.get("original_language") or meta.get("original_language") or "")
            rec["runtime_min"] = _safe_num(rec.get("runtime_min") or meta.get("runtime_min"))
            rec["overview"] = str(meta.get("overview") or rec.get("overview") or "")
            rec["in_watchlist"] = is_wl
            rec["is_hidden_gem"] = is_gem
            if meta.get("poster_path"):
                rec["poster_url"] = f"https://image.tmdb.org/t/p/w342{meta['poster_path']}"

            if k in probe_lookup:
                rec.update(probe_lookup[k])
            candidates[k] = rec

    scored_matches: list[dict[str, Any]] = []
    for k, cand in candidates.items():
        v_pair = vec_lookup.get(k)
        c_sim = None
        q_sim = None
        if v_pair is not None:
            v_plot, v_comb = v_pair
            if centroid_vec is not None and len(centroid_vec) == len(v_comb):
                c_sim = float(np.dot(v_comb, centroid_vec))
            if query_vec is not None and len(query_vec) == len(v_plot):
                q_sim = float(np.dot(v_plot, query_vec))

        score, reasons = score_candidate_against_traits(
            cand,
            effective_traits,
            avoid_traits,
            cluster_sim=c_sim,
            query_sim=q_sim,
            cluster_title=cluster_obj["title"] if cluster_obj else None,
        )
        if not reasons and c_sim is not None and c_sim > 0.35 and cluster_obj:
            reasons.append(f"Aligned with \"{cluster_obj['title']}\"")
        elif not reasons and q_sim is not None and q_sim > 0.35:
            reasons.append("Strong semantic vibe match")

        # Strip internal keyword/probe fields before returning clean UI record
        out = {
            "tmdb_id": cand["tmdb_id"],
            "media_type": cand["media_type"],
            "title": cand["title"],
            "tmdb_title": cand["title"],
            "year": cand["year"],
            "release_year": cand["year"],
            "genres": cand["genres"],
            "directors": cand["directors"],
            "original_language": cand["original_language"],
            "runtime_min": cand["runtime_min"],
            "pred_rating": cand.get("pred_rating"),
            "p_elite": cand.get("p_elite"),
            "composite_score": cand.get("composite_score"),
            "imdb_rating": cand.get("imdb_rating"),
            "rt_tomatometer": cand.get("rt_tomatometer"),
            "metacritic_score": cand.get("metacritic_score"),
            "vote_average": cand.get("vote_average"),
            "top_drivers": cand.get("top_drivers") or "",
            "because_you_loved": cand.get("because_you_loved") or "",
            "poster_url": cand.get("poster_url"),
            "in_watchlist": bool(cand.get("in_watchlist")),
            "is_hidden_gem": bool(cand.get("is_hidden_gem")),
            "trait_match_score": round(min(99.0, max(10.0, score * 100.0)), 1),
            "match_reasons": reasons,
            "_raw_score": score,
        }
        scored_matches.append(out)

    scored_matches.sort(
        key=lambda x: (
            -x["_raw_score"],
            -(_safe_num(x.get("pred_rating")) or 0.0),
        )
    )

    # When media_filter == "all", ensure TV shows aren't crowded out if movies have a larger pool
    if media_filter == "all":
        movies_only = [m for m in scored_matches if m["media_type"] != "tv"]
        tv_only = [m for m in scored_matches if m["media_type"] == "tv"]
        top_slice = scored_matches[:limit]
        tv_in_top = sum(1 for m in top_slice if m["media_type"] == "tv")
        if tv_only and tv_in_top < min(6, len(tv_only)) and limit >= 12:
            want_tv = min(6, len(tv_only))
            top_ids = {(m["media_type"], m["tmdb_id"]) for m in top_slice}
            extras = [m for m in tv_only if (m["media_type"], m["tmdb_id"]) not in top_ids][: want_tv - tv_in_top]
            if extras:
                top_slice = top_slice[: max(0, limit - len(extras))] + extras
                top_slice.sort(key=lambda x: (-x["_raw_score"], -(_safe_num(x.get("pred_rating")) or 0.0)))
        final_matches = top_slice
    else:
        final_matches = scored_matches[:limit]

    for m in final_matches:
        m.pop("_raw_score", None)

    enriched = enrich_table_rows(final_matches, cfg)
    movie_matches = sum(1 for m in enriched if m.get("media_type") != "tv")
    tv_matches = sum(1 for m in enriched if m.get("media_type") == "tv")

    summary_parts: list[str] = []
    if cluster_obj:
        summary_parts.append(f"Taste Pillar: {cluster_obj['title']}")
    if selected_traits:
        summary_parts.append("Traits: " + ", ".join(str(t.get("label") or "") for t in selected_traits[:5]))
    if avoid_traits:
        summary_parts.append("Avoiding: " + ", ".join(str(t.get("label") or "") for t in avoid_traits[:3]))

    return {
        "active_summary": " · ".join(summary_parts) if summary_parts else "Top overall matches",
        "total_scanned": len(candidates),
        "movie_matches": movie_matches,
        "tv_matches": tv_matches,
        "matches": enriched,
    }
