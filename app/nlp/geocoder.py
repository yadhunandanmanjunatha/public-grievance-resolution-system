"""Offline civic geocoder resolving wards, localities, PIN codes, and GPS coordinates for grievance mapping."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Tuple


# Curated Indian municipal locality & ward gazetteer: key -> (lat, lng, canonical_area, city)
LOCALITY_GAZETTEER: Dict[str, Tuple[float, float, str, str]] = {
    # Bengaluru Metro & Municipal Wards
    "indiranagar 2nd stage": (12.9784, 77.6408, "Indiranagar 2nd Stage", "Bengaluru"),
    "indiranagar": (12.9784, 77.6408, "Indiranagar", "Bengaluru"),
    "jayanagar 4th block": (12.9250, 77.5938, "Jayanagar 4th Block", "Bengaluru"),
    "jayanagar": (12.9308, 77.5838, "Jayanagar", "Bengaluru"),
    "mg road": (12.9756, 77.6066, "MG Road", "Bengaluru"),
    "shivaji nagar": (12.9857, 77.6057, "Shivaji Nagar", "Bengaluru"),
    "shivajinagar": (12.9857, 77.6057, "Shivaji Nagar", "Bengaluru"),
    "koramangala": (12.9352, 77.6245, "Koramangala", "Bengaluru"),
    "malleswaram": (13.0055, 77.5692, "Malleswaram", "Bengaluru"),
    "whitefield": (12.9698, 77.7500, "Whitefield", "Bengaluru"),
    "hsr layout": (12.9121, 77.6446, "HSR Layout", "Bengaluru"),
    "btm layout": (12.9166, 77.6101, "BTM Layout", "Bengaluru"),
    "electronic city": (12.8452, 77.6602, "Electronic City", "Bengaluru"),
    "silk board": (12.9177, 77.6238, "Silk Board Junction", "Bengaluru"),
    "jp nagar": (12.9063, 77.5857, "JP Nagar", "Bengaluru"),
    "rajajinagar": (12.9982, 77.5530, "Rajajinagar", "Bengaluru"),
    "basavanagudi": (12.9406, 77.5738, "Basavanagudi", "Bengaluru"),
    "yelahanka": (13.1007, 77.5963, "Yelahanka", "Bengaluru"),
    "hebbal": (13.0358, 77.5970, "Hebbal", "Bengaluru"),
    "marathahalli": (12.9592, 77.6974, "Marathahalli", "Bengaluru"),
    "bellandur": (12.9304, 77.6784, "Bellandur", "Bengaluru"),
    "station road": (12.9781, 77.5712, "Station Road", "Bengaluru"),
    "market road": (12.9635, 77.5762, "Market Road", "Bengaluru"),
    "central college": (12.9765, 77.5861, "Central College", "Bengaluru"),
    "bengaluru": (12.9716, 77.5946, "Bengaluru Central", "Bengaluru"),
    "bangalore": (12.9716, 77.5946, "Bengaluru Central", "Bengaluru"),
    # Delhi NCR
    "gandhi nagar": (28.6562, 77.2690, "Gandhi Nagar", "Delhi NCR"),
    "rajendra nagar": (28.6366, 77.1856, "Rajendra Nagar", "Delhi NCR"),
    "laxmi nagar": (28.6304, 77.2777, "Laxmi Nagar", "Delhi NCR"),
    "connaught place": (28.6315, 77.2167, "Connaught Place", "Delhi NCR"),
    "karol bagh": (28.6514, 77.1907, "Karol Bagh", "Delhi NCR"),
    "dwarka": (28.5921, 77.0460, "Dwarka", "Delhi NCR"),
    "rohini": (28.7383, 77.0822, "Rohini", "Delhi NCR"),
    "saket": (28.5246, 77.2066, "Saket", "Delhi NCR"),
    "lajpat nagar": (28.5677, 77.2433, "Lajpat Nagar", "Delhi NCR"),
    "delhi": (28.6139, 77.2090, "New Delhi", "Delhi NCR"),
    "new delhi": (28.6139, 77.2090, "New Delhi", "Delhi NCR"),
    "noida": (28.5355, 77.3910, "Noida", "Delhi NCR"),
    "gurgaon": (28.4595, 77.0266, "Gurugram", "Delhi NCR"),
    "gurugram": (28.4595, 77.0266, "Gurugram", "Delhi NCR"),
    # Chennai
    "anna nagar": (13.0850, 80.2101, "Anna Nagar", "Chennai"),
    "t nagar": (13.0418, 80.2341, "T. Nagar", "Chennai"),
    "adyar": (13.0012, 80.2565, "Adyar", "Chennai"),
    "velachery": (12.9815, 80.2180, "Velachery", "Chennai"),
    "tambaram": (12.9249, 80.1000, "Tambaram", "Chennai"),
    "mylapore": (13.0368, 80.2676, "Mylapore", "Chennai"),
    "chennai": (13.0827, 80.2707, "Chennai Central", "Chennai"),
    # Hyderabad
    "madhapur": (17.4486, 78.3908, "Madhapur", "Hyderabad"),
    "gachibowli": (17.4401, 78.3489, "Gachibowli", "Hyderabad"),
    "banjara hills": (17.4156, 78.4347, "Banjara Hills", "Hyderabad"),
    "kukatpally": (17.4948, 78.3996, "Kukatpally", "Hyderabad"),
    "secunderabad": (17.4399, 78.4983, "Secunderabad", "Hyderabad"),
    "hyderabad": (17.3850, 78.4867, "Hyderabad Central", "Hyderabad"),
    # Kolkata
    "salt lake sector 3": (22.5735, 88.4331, "Salt Lake Sector 3", "Kolkata"),
    "salt lake": (22.5867, 88.4171, "Salt Lake", "Kolkata"),
    "behala": (22.4955, 88.3106, "Behala", "Kolkata"),
    "park street": (22.5529, 88.3532, "Park Street", "Kolkata"),
    "ballygunge": (22.5280, 88.3659, "Ballygunge", "Kolkata"),
    "howrah": (22.5958, 88.2636, "Howrah", "Kolkata"),
    "kolkata": (22.5726, 88.3639, "Kolkata Central", "Kolkata"),
    # Pune
    "kothrud": (18.5074, 73.8077, "Kothrud", "Pune"),
    "wakad": (18.5987, 73.7604, "Wakad", "Pune"),
    "hinjewadi": (18.5913, 73.7389, "Hinjewadi", "Pune"),
    "viman nagar": (18.5679, 73.9143, "Viman Nagar", "Pune"),
    "pune": (18.5204, 73.8567, "Pune Central", "Pune"),
    # Mumbai
    "andheri": (19.1136, 72.8697, "Andheri", "Mumbai"),
    "bandra": (19.0596, 72.8295, "Bandra", "Mumbai"),
    "dadar": (19.0178, 72.8478, "Dadar", "Mumbai"),
    "powai": (19.1176, 72.9060, "Powai", "Mumbai"),
    "mumbai": (19.0760, 72.8777, "Mumbai Central", "Mumbai"),
}

# Exact PIN code -> (lat, lng, area, city)
EXACT_PIN_CENTERS: Dict[str, Tuple[float, float, str, str]] = {
    "560038": (12.9784, 77.6408, "Indiranagar", "Bengaluru"),
    "560011": (12.9250, 77.5938, "Jayanagar", "Bengaluru"),
    "600040": (13.0850, 80.2101, "Anna Nagar", "Chennai"),
    "110031": (28.6562, 77.2690, "Gandhi Nagar", "Delhi NCR"),
    "700016": (22.5529, 88.3532, "Park Street / MG Road", "Kolkata"),
    "411038": (18.5074, 73.8077, "Kothrud", "Pune"),
    "500081": (17.4486, 78.3908, "Madhapur", "Hyderabad"),
}

# 3-digit PIN prefix -> (lat, lng, city)
PIN_PREFIX_CENTERS: Dict[str, Tuple[float, float, str]] = {
    "560": (12.9716, 77.5946, "Bengaluru"),
    "110": (28.6139, 77.2090, "Delhi NCR"),
    "201": (28.5355, 77.3910, "Delhi NCR"),
    "122": (28.4595, 77.0266, "Delhi NCR"),
    "600": (13.0827, 80.2707, "Chennai"),
    "500": (17.3850, 78.4867, "Hyderabad"),
    "700": (22.5726, 88.3639, "Kolkata"),
    "411": (18.5204, 73.8567, "Pune"),
    "400": (19.0760, 72.8777, "Mumbai"),
}

_SORTED_LOCALITY_KEYS: List[str] = sorted(LOCALITY_GAZETTEER.keys(), key=len, reverse=True)


def _deterministic_jitter(seed_key: str, radius_meters: float = 55.0) -> Tuple[float, float]:
    """Return small deterministic (dlat, dlng) offset so colocated items don't overlap on one pixel."""
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    angle = (int.from_bytes(digest[:2], "big") / 65535.0) * (2.0 * math.pi)
    dist_ratio = 0.3 + 0.7 * (int.from_bytes(digest[2:4], "big") / 65535.0)
    dist_m = radius_meters * dist_ratio
    dlat = (dist_m * math.cos(angle)) / 111111.0
    dlng = (dist_m * math.sin(angle)) / 105000.0
    return dlat, dlng


def resolve_coordinates(
    submitted_location: Optional[str] = None,
    entities: Optional[Dict[str, Any]] = None,
    gps_latitude: Optional[float] = None,
    gps_longitude: Optional[float] = None,
    text: Optional[str] = None,
    seed_key: str = "",
) -> Dict[str, Any]:
    """Resolve coordinates from exact GPS or fall back to PIN code / locality / ward gazetteer."""
    ents = entities or {}
    loc_text = " ".join(
        part for part in [
            submitted_location or "",
            " ".join(ents.get("locations") or []),
            text or "",
        ]
        if part
    )
    loc_lower = re.sub(r"\s+", " ", loc_text.lower()).strip()

    # Infer city & area metadata even when exact device GPS was supplied
    matched_area = ""
    matched_city = "Municipal Region"

    pins = list(ents.get("pin_codes") or []) + re.findall(r"\b[1-9]\d{5}\b", loc_text)
    for pin in pins:
        if pin in EXACT_PIN_CENTERS:
            _, _, p_area, p_city = EXACT_PIN_CENTERS[pin]
            matched_area = p_area
            matched_city = p_city
            break
        if pin[:3] in PIN_PREFIX_CENTERS:
            _, _, p_city = PIN_PREFIX_CENTERS[pin[:3]]
            matched_city = p_city
            break

    gaz_match: Optional[Tuple[float, float, str, str]] = None
    for key in _SORTED_LOCALITY_KEYS:
        if re.search(rf"\b{re.escape(key)}\b", loc_lower):
            gaz_match = LOCALITY_GAZETTEER[key]
            matched_area = gaz_match[2]
            if matched_city == "Municipal Region":
                matched_city = gaz_match[3]
            break

    # 1. Exact device or EXIF GPS takes highest precedence
    if gps_latitude is not None and gps_longitude is not None:
        return {
            "lat": round(float(gps_latitude), 6),
            "lng": round(float(gps_longitude), 6),
            "area": matched_area or (submitted_location or "GPS Pin").split(",")[0].strip(),
            "city": matched_city,
            "geo_source": "gps",
        }

    # 2. Exact PIN + locality reconciliation (e.g., 700016 Park Street/MG Road Kolkata vs MG Road BLR)
    for pin in pins:
        if pin in EXACT_PIN_CENTERS:
            lat, lng, p_area, p_city = EXACT_PIN_CENTERS[pin]
            dlat, dlng = _deterministic_jitter(seed_key or loc_lower or pin, radius_meters=90.0)
            return {
                "lat": round(lat + dlat, 6),
                "lng": round(lng + dlng, 6),
                "area": matched_area or p_area,
                "city": p_city,
                "geo_source": "pincode",
            }

    # 3. Locality gazetteer match
    if gaz_match:
        lat, lng, g_area, g_city = gaz_match
        dlat, dlng = _deterministic_jitter(seed_key or loc_lower or g_area, radius_meters=110.0)
        return {
            "lat": round(lat + dlat, 6),
            "lng": round(lng + dlng, 6),
            "area": g_area,
            "city": g_city,
            "geo_source": "gazetteer",
        }

    # 4. 3-digit PIN prefix centroid
    for pin in pins:
        if pin[:3] in PIN_PREFIX_CENTERS:
            lat, lng, p_city = PIN_PREFIX_CENTERS[pin[:3]]
            dlat, dlng = _deterministic_jitter(seed_key or pin, radius_meters=450.0)
            return {
                "lat": round(lat + dlat, 6),
                "lng": round(lng + dlng, 6),
                "area": (submitted_location or f"PIN {pin}").split(",")[0].strip(),
                "city": p_city,
                "geo_source": "pincode_prefix",
            }

    # 5. Fallback ward offset around primary municipal center (Bengaluru civic center)
    ward_match = re.search(r"(?:ward|प्रभाग|वार्ड|ವಾರ್ಡ್)\s*[-:#]?\s*(\d{1,3})", loc_lower)
    ward_num = int(ward_match.group(1)) if ward_match else 0
    base_lat, base_lng = 12.9716, 77.5946
    dlat, dlng = _deterministic_jitter(f"ward:{ward_num}:{seed_key}", radius_meters=1400.0)
    return {
        "lat": round(base_lat + dlat, 6),
        "lng": round(base_lng + dlng, 6),
        "area": (submitted_location or (f"Ward {ward_num}" if ward_num else "Municipal Ward")).split(",")[0].strip(),
        "city": matched_city if matched_city != "Municipal Region" else "Municipal Zone",
        "geo_source": "ward_centroid",
    }
