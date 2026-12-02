"""Cross-lingual duplicate grievance detection using Multilingual BERT cosine, TF-IDF, entity overlap, and GPS proximity."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .bert_engine import get_bert_engine


def _token_set(text: str) -> set:
    return {t for t in re.findall(r"[a-z]{3,}", (text or "").lower())}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def find_duplicate_candidates(
    target_canonical: str,
    target_entities: Dict[str, Any],
    target_category: str,
    existing_records: List[Dict[str, Any]],
    exclude_id: Optional[int] = None,
    target_gps: Optional[tuple] = None,
    top_k: int = 3,
    target_raw: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare a complaint against existing active grievances to detect duplicates.

    Supports cross-lingual matching via Multilingual BERT semantic embeddings, canonical
    TF-IDF similarity, normalized location/asset entities, and GPS proximity.
    """
    candidates = [r for r in existing_records if r.get("id") != exclude_id]
    if not candidates or not target_canonical.strip():
        return {
            "is_duplicate": False,
            "match_status": "Unique",
            "best_similarity": 0.0,
            "parent_grievance_id": None,
            "parent_reference_id": None,
            "matches": [],
        }

    corpus = [target_canonical] + [c.get("canonical_text", "") or c.get("description", "") for c in candidates]
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)

    word_matrix = word_vec.fit_transform(corpus)
    char_matrix = char_vec.fit_transform(corpus)

    word_sims = cosine_similarity(word_matrix[0:1], word_matrix[1:])[0]
    char_sims = cosine_similarity(char_matrix[0:1], char_matrix[1:])[0]

    bert_engine = get_bert_engine()
    bert_sims = None
    if bert_engine.available:
        query_raw = (target_raw or target_canonical).strip()
        cand_raws = [
            f"{c.get('title', '').strip()}. {c.get('description', '').strip()}".strip(". ")
            or c.get("canonical_text", "")
            for c in candidates
        ]
        bert_sims = bert_engine.cosine_similarities(query_raw, cand_raws)

    target_tokens = _token_set(target_canonical)
    target_locs = {x.lower() for x in (target_entities.get("locations") or [])}
    target_wards = {x.lower() for x in (target_entities.get("wards") or [])}
    target_assets = {x.lower() for x in (target_entities.get("infrastructure_assets") or [])}

    scored: List[Dict[str, Any]] = []
    for idx, rec in enumerate(candidates):
        rec_entities = rec.get("entities") or {}
        rec_canonical = rec.get("canonical_text", "") or ""
        rec_tokens = _token_set(rec_canonical)
        rec_locs = {x.lower() for x in (rec_entities.get("locations") or [])}
        rec_wards = {x.lower() for x in (rec_entities.get("wards") or [])}
        rec_assets = {x.lower() for x in (rec_entities.get("infrastructure_assets") or [])}

        lexical_sim = 0.65 * float(word_sims[idx]) + 0.35 * float(char_sims[idx])
        bert_sim = float(bert_sims[idx]) if bert_sims is not None else lexical_sim
        semantic_sim = (0.50 * bert_sim + 0.50 * lexical_sim) if bert_sims is not None else lexical_sim
        token_jaccard = _jaccard(target_tokens, rec_tokens)

        loc_overlap = _jaccard(target_locs | target_wards, rec_locs | rec_wards)
        asset_overlap = _jaccard(target_assets, rec_assets)
        same_dept_bonus = 0.08 if rec.get("category") == target_category else 0.0

        geo_bonus = 0.0
        distance_m: Optional[int] = None
        if (
            target_gps
            and target_gps[0] is not None
            and target_gps[1] is not None
            and rec.get("gps_latitude") is not None
            and rec.get("gps_longitude") is not None
        ):
            dist = _haversine_meters(
                float(target_gps[0]),
                float(target_gps[1]),
                float(rec["gps_latitude"]),
                float(rec["gps_longitude"]),
            )
            distance_m = int(round(dist))
            if dist <= 120:
                geo_bonus = 0.18
            elif dist <= 350:
                geo_bonus = 0.10

        combined = (
            0.55 * semantic_sim
            + 0.18 * token_jaccard
            + 0.17 * loc_overlap
            + 0.10 * asset_overlap
            + same_dept_bonus
            + geo_bonus
        )
        combined = round(min(0.99, max(0.0, combined)), 3)

        if combined >= 0.36:
            shared_terms = sorted((target_tokens & rec_tokens))[:6]
            shared_locations = sorted((target_locs & rec_locs) | (target_wards & rec_wards))
            scored.append(
                {
                    "id": rec["id"],
                    "reference_id": rec["reference_id"],
                    "title": rec.get("title") or rec["description"][:80],
                    "category": rec.get("category"),
                    "status": rec.get("status"),
                    "language_name": rec.get("language_name"),
                    "similarity": combined,
                    "bert_similarity": round(bert_sim, 3),
                    "match_type": "Duplicate" if combined >= 0.58 else "Related",
                    "shared_terms": shared_terms,
                    "shared_locations": shared_locations,
                    "distance_meters": distance_m,
                }
            )

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    top_matches = scored[:top_k]

    if not top_matches:
        return {
            "is_duplicate": False,
            "match_status": "Unique",
            "best_similarity": 0.0,
            "parent_grievance_id": None,
            "parent_reference_id": None,
            "matches": [],
        }

    best = top_matches[0]
    is_dup = best["similarity"] >= 0.58
    is_related = 0.40 <= best["similarity"] < 0.58

    return {
        "is_duplicate": is_dup,
        "match_status": "Duplicate" if is_dup else ("Related" if is_related else "Unique"),
        "best_similarity": best["similarity"],
        "parent_grievance_id": best["id"] if (is_dup or is_related) else None,
        "parent_reference_id": best["reference_id"] if (is_dup or is_related) else None,
        "matches": top_matches,
    }
