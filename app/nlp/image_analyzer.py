"""Offline photographic evidence analyzer: EXIF GPS, image quality, perceptual dHash, and civic category hinting."""

from __future__ import annotations

import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import ExifTags, Image


FILENAME_CATEGORY_HINTS: Dict[str, List[str]] = {
    "Water Supply & Sewerage": ["water", "pipe", "leak", "sewage", "manhole", "drain", "tap", "tank", "flood"],
    "Roads & Public Works": ["road", "pothole", "crater", "footpath", "bridge", "asphalt", "street", "crack"],
    "Electricity & Street Lighting": ["wire", "pole", "transformer", "light", "streetlight", "spark", "cable", "dark", "power"],
    "Sanitation & Solid Waste": ["garbage", "trash", "waste", "dump", "bin", "rubbish", "filth", "litter"],
    "Public Health & Hospitals": ["hospital", "clinic", "medicine", "ambulance", "ward", "doctor"],
    "Public Transport & Traffic": ["traffic", "signal", "bus", "shelter", "jam", "parking"],
    "Public Safety & Enforcement": ["encroach", "stall", "construction", "gate", "cctv", "crime"],
    "Revenue, Ration & Civic Records": ["ration", "certificate", "receipt", "bill", "tax", "document", "form"],
}


def _rational_to_float(val: Any) -> float:
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator"):
            return float(val.numerator) / float(val.denominator or 1)
        if isinstance(val, tuple) and len(val) == 2:
            return float(val[0]) / float(val[1] or 1)
        return float(val)
    except Exception:
        return 0.0


def _extract_exif_gps(img: Image.Image) -> Optional[Dict[str, float]]:
    """Extract decimal GPS lat/lon from image EXIF metadata if present."""
    try:
        exif = img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(34853)  # GPSInfo IFD
        if not gps_ifd:
            return None
        gps_data = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat_dms = gps_data.get("GPSLatitude")
        lat_ref = gps_data.get("GPSLatitudeRef", "N")
        lon_dms = gps_data.get("GPSLongitude")
        lon_ref = gps_data.get("GPSLongitudeRef", "E")
        if not lat_dms or not lon_dms or len(lat_dms) < 3 or len(lon_dms) < 3:
            return None

        lat = _rational_to_float(lat_dms[0]) + _rational_to_float(lat_dms[1]) / 60.0 + _rational_to_float(lat_dms[2]) / 3600.0
        lon = _rational_to_float(lon_dms[0]) + _rational_to_float(lon_dms[1]) / 60.0 + _rational_to_float(lon_dms[2]) / 3600.0
        if str(lat_ref).upper() == "S":
            lat = -lat
        if str(lon_ref).upper() == "W":
            lon = -lon
        if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat != 0.0 or lon != 0.0):
            return {"lat": round(lat, 6), "lon": round(lon, 6)}
    except Exception:
        return None
    return None


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) hex string for image deduplication."""
    resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")
    except Exception:
        return 64


def analyze_uploaded_image(
    raw_bytes: bytes,
    original_name: str,
    existing_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Inspect uploaded photo for quality, EXIF GPS, duplicate hash, and civic category cues."""
    img = Image.open(io.BytesIO(raw_bytes))
    width, height = img.size
    exif_gps = _extract_exif_gps(img)
    dhash = compute_dhash(img)

    # Downsample for fast CV analysis
    small_rgb = img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(small_rgb, dtype=np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    mean_bright = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    # Discrete 2D Laplacian variance for sharpness
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    sharpness = float(np.var(lap))

    # Quality classification
    quality_warnings: List[str] = []
    if contrast_std < 8.0:
        quality_status = "Warning: Blank or Uniform Image"
        quality_warnings.append("Uploaded image lacks visual detail (appears blank or single-color). Please attach an actual site photo.")
    elif mean_bright < 24.0:
        quality_status = "Warning: Very Dark Image"
        quality_warnings.append("Photo is extremely dark; if reporting a non-working streetlight, mention the pole/road landmark clearly.")
    elif sharpness < 18.0:
        quality_status = "Warning: Blurry Image"
        quality_warnings.append("Photo appears blurry; clearer framing helps field engineers diagnose the defect faster.")
    else:
        quality_status = "Verified Site Photo"

    # Visual scene & filename feature scoring
    scores: Dict[str, float] = {cat: 0.05 for cat in FILENAME_CATEGORY_HINTS}
    lower_name = os.path.splitext(original_name or "")[0].lower()
    name_tokens = set(re.findall(r"[a-z]+", lower_name))
    matched_fn_terms: List[str] = []

    for cat, kws in FILENAME_CATEGORY_HINTS.items():
        hits = [kw for kw in kws if kw in lower_name or kw in name_tokens]
        if hits:
            scores[cat] += 0.55 + 0.12 * len(hits)
            matched_fn_terms.extend(hits)

    # Color & texture heuristics from RGB matrix
    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    blue_dom_ratio = float(np.mean((b_ch > r_ch + 12) & (b_ch > g_ch + 4)))
    gray_asphalt_ratio = float(np.mean((np.abs(r_ch - g_ch) < 16) & (np.abs(g_ch - b_ch) < 16) & (gray > 45) & (gray < 145)))
    bright_orange_ratio = float(np.mean((r_ch > 200) & (g_ch > 90) & (g_ch < 210) & (b_ch < 90)))
    color_diversity = float(np.mean(np.std(rgb, axis=2)))
    edge_density = float(np.mean(np.abs(lap) > 22.0))

    scene_observations: List[str] = []
    if contrast_std >= 8.0:
        if mean_bright < 52 and np.max(gray) > 195:
            scores["Electricity & Street Lighting"] += 0.42
            scene_observations.append("Night/low-light scene with isolated light sources")
        if bright_orange_ratio > 0.06 and mean_bright < 110:
            scores["Electricity & Street Lighting"] += 0.38
            scene_observations.append("High-intensity orange/amber flare detected")
        if blue_dom_ratio > 0.18:
            scores["Water Supply & Sewerage"] += 0.36
            scene_observations.append("Surface water / cool reflective area detected")
        if gray_asphalt_ratio > 0.42 and edge_density > 0.18:
            scores["Roads & Public Works"] += 0.38
            scene_observations.append("Textured grey asphalt / masonry surface with structural edges")
        if color_diversity > 24.0 and edge_density > 0.25:
            scores["Sanitation & Solid Waste"] += 0.34
            scene_observations.append("High multi-color clutter and dense surface debris")

    best_cat, best_score = max(scores.items(), key=lambda x: x[1])
    total_score = sum(scores.values())
    visual_conf = round(min(0.95, best_score / max(total_score, 1e-6) + 0.22), 2)

    if matched_fn_terms:
        scene_observations.insert(0, f"Filename cues: {', '.join(dict.fromkeys(matched_fn_terms))}")

    # Check perceptual duplicate against existing grievance attachments
    dup_photo_match: Optional[Dict[str, Any]] = None
    if existing_records:
        for rec in existing_records:
            for att in rec.get("attachments") or []:
                old_hash = att.get("dhash")
                if old_hash and hamming_distance_hex(dhash, old_hash) <= 5:
                    dup_photo_match = {
                        "reference_id": rec["reference_id"],
                        "grievance_id": rec["id"],
                        "original_name": att.get("original_name"),
                    }
                    break
            if dup_photo_match:
                break

    return {
        "dimensions": f"{width}x{height}",
        "mean_brightness": round(mean_bright, 1),
        "sharpness_score": round(sharpness, 1),
        "quality_status": quality_status,
        "quality_warnings": quality_warnings,
        "dhash": dhash,
        "exif_gps": exif_gps,
        "suggested_category": best_cat if best_score >= 0.30 else None,
        "visual_confidence": visual_conf if best_score >= 0.30 else 0.0,
        "visual_observations": scene_observations or [f"Valid {width}x{height} outdoor/site image"],
        "duplicate_photo_match": dup_photo_match,
    }
