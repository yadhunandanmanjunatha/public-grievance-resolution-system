"""Named Entity Recognition (NER) and structured information extraction for civic grievances."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .languages import LanguageNormalizationResult


# Gazetteer of common civic localities (supports normalized cross-lingual matching)
KNOWN_LOCALITIES = [
    "indiranagar", "rajendra nagar", "anna nagar", "mg road", "jayanagar",
    "gandhi nagar", "shivaji nagar", "laxmi nagar", "koramangala", "whitefield",
    "t nagar", "adyar", "mylapore", "banjara hills", "jubilee hills",
    "dadar", "andheri", "kothrud", "salt lake", "park street", "karol bagh",
    "lajpat nagar", "dwarka", "rohini", "malviya nagar", "hsr layout",
    "btm layout", "malleshwaram", "yelahanka", "velachery", "tambaram",
    "madhapur", "kukatpally", "ameerpet", "powai", "bandra", "borivali",
    "howrah", "new town", "behala", "station road", "market road", "civil lines",
]

ASSET_KEYWORDS: Dict[str, List[str]] = {
    "water pipeline": ["pipeline", "water pipe", "water main", "pipe", "पाइप", "ಪೈಪ್", "குழாய்", "పైపు", "পাইপ"],
    "overhead tank / sump": ["overhead tank", "water tank", "borewell", "pump house", "tank"],
    "transformer": ["transformer", "substation", "ट्रांसफार्मर", "ಟ್ರಾನ್ಸ್‌ಫಾರ್ಮರ್", "டிரான்ஸ்பார்மர்", "ట్రాన్స్‌ఫార్మర్", "ট্রান্সফরমার"],
    "electric pole / live wire": ["electric pole", "power line", "live wire", "cable", "wire", "खंभा", "तार", "ಕಂಬ", "ತಂತಿ", "மின்கம்பம்", "கம்பி", "స్తంభం", "తీగ", "খুঁটি", "তার"],
    "streetlight": ["streetlight", "street light", "lamp post", "स्ट्रीटलाइट", "ಬೀದಿ ದೀಪ", "தெருவிளக்கு", "వీధి దీపం", "পথবাতি"],
    "road / carriageway": ["road", "highway", "street", "junction", "bridge", "flyover", "सड़क", "ರಸ್ತೆ", "சாலை", "రోడ్డు", "রাস্তা"],
    "pothole / crater": ["pothole", "crater", "sinkhole", "गड्ढा", "गड्ढे", "खड्डा", "ಗುಂಡಿ", "பள்ளம்", "గుంత", "গর্ত"],
    "stormwater drain / sewer": ["drain", "sewer", "manhole", "sewage", "gutter", "culvert", "नाली", "नाला", "सीवर", "गटार", "ಚರಂಡಿ", "ಒಳಚರಂಡಿ", "சாக்கடை", "డ్రైనేజీ", "নর্দমা"],
    "garbage bin / dump": ["garbage", "waste", "dumpster", "bin", "landfill", "कचरा", "कूड़ा", "ಕಸ", "குப்பை", "చెత్త", "ময়লা"],
    "traffic signal": ["traffic signal", "signal", "zebra crossing", "सिग्नल", "ಸಿಗ್ನಲ್", "சிக்னல்", "సిగ్నల్"],
    "bus stop / public bus": ["bus stop", "bus shelter", "bus", "बस", "ಬಸ್", "பேருந்து", "బస్సు", "বাস"],
    "public hospital / clinic": ["hospital", "clinic", "phc", "ambulance", "ward", "अस्पताल", "ಆಸ್ಪತ್ರೆ", "மருத்துவமனை", "ఆసుపత్రి", "হাসপাতাল"],
    "government school": ["school", "classroom", "school toilet", "स्कूल", "विद्यालय", "शाळा", "ಶಾಲೆ", "பள்ளி", "పాఠశాల", "স্কুল"],
    "ration shop / office": ["ration", "fair price shop", "tehsil", "municipal office", "राशन", "ಪಡಿತರ", "ரேஷன்", "రేషన్", "রেশন"],
}

VULNERABLE_GROUPS: Dict[str, List[str]] = {
    "children / students": ["child", "children", "kids", "student", "students", "schoolchildren", "school", "बच्चे", "छात्र", "ಮಕ್ಕಳು", "ವಿದ್ಯಾರ್ಥಿ", "குழந்தைகள்", "పిల్లలు", "শিশু"],
    "elderly citizens": ["elderly", "senior citizen", "senior citizens", "old age", "बुजुर्ग", "ವೃದ್ಧರು"],
    "hospital patients": ["patient", "patients", "pregnant", "maternity", "icu", "मरीज", "रोगी"],
}


def _extract_durations(text: str) -> Dict[str, Any]:
    """Extract duration expressions and convert to approximate hours."""
    patterns = [
        # English: "for 3 days", "past 2 weeks", "since 5 hours", "48 hours", "2 months"
        (r"(?:for|past|last|since|over)?\s*(\d+)\s*(hour|hours|hr|hrs|day|days|week|weeks|month|months)\b", "en"),
        # Hindi / Marathi Devanagari: "3 दिनों से", "4 दिन", "2 हफ्ते", "5 घंटे"
        (r"(\d+)\s*(घंटे|घंटों|दिन|दिनों|दिवसांपासून|हफ्ते|सप्ताह|महीने|महीनों)", "dev"),
        # Kannada: "3 ದಿನಗಳಿಂದ", "4 ಗಂಟೆ", "2 ವಾರ"
        (r"(\d+)\s*(ಗಂಟೆ|ದಿನ|ದಿನಗಳಿಂದ|ವಾರ|ತಿಂಗಳು)", "kn"),
        # Tamil: "3 நாட்களாக", "4 மணி", "2 வாரம்"
        (r"(\d+)\s*(மணி|நாள்|நாட்களாக|வாரம்|மாதம்)", "ta"),
        # Telugu: "3 రోజులుగా", "4 గంటలు", "2 వారం"
        (r"(\d+)\s*(గంట|గంటలు|రోజు|రోజులుగా|వారం|నెల)", "te"),
        # Bengali: "3 দিন ধরে", "4 ঘন্টা", "2 সপ্তাহ"
        (r"(\d+)\s*(ঘন্টা|দিন|সপ্তাহ|মাস)", "bn"),
    ]

    matches: List[str] = []
    max_hours = 0.0

    unit_hours = {
        "hour": 1, "hours": 1, "hr": 1, "hrs": 1, "घंटे": 1, "घंटों": 1, "ಗಂಟೆ": 1, "மணி": 1, "గంట": 1, "గంటలు": 1, "ঘন্টা": 1,
        "day": 24, "days": 24, "दिन": 24, "दिनों": 24, "दिवसांपासून": 24, "ದಿನ": 24, "ದಿನಗಳಿಂದ": 24, "நாள்": 24, "நாட்களாக": 24, "రోజు": 24, "రోజులుగా": 24, "দিন": 24,
        "week": 168, "weeks": 168, "हफ्ते": 168, "सप्ताह": 168, "ವಾರ": 168, "வாரம்": 168, "వారం": 168, "সপ্তাহ": 168,
        "month": 720, "months": 720, "महीने": 720, "महीनों": 720, "ತಿಂಗಳು": 720, "மாதம்": 720, "నెల": 720, "মাস": 720,
    }

    for pattern, _ in patterns:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            val = int(m.group(1))
            unit = m.group(2).lower()
            snippet = m.group(0).strip()
            if snippet not in matches:
                matches.append(snippet)
            hours = val * unit_hours.get(unit, 24)
            if hours > max_hours:
                max_hours = float(hours)

    return {"mentions": matches, "max_duration_hours": max_hours}


def extract_entities(
    text: str,
    norm: Optional[LanguageNormalizationResult] = None,
    submitted_location: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract structured civic entities from complaint text."""
    raw = text or ""
    canonical = norm.canonical_text.lower() if norm else raw.lower()
    combined_lower = f"{raw.lower()} {canonical}"

    # 1. Ward / Zone / Sector / Block identifiers
    wards: List[str] = []
    ward_patterns = [
        r"\b(?:ward|zone|sector|phase|stage|block|division)\s*(?:no\.?|number|#|-)?\s*([A-Za-z0-9-]+)\b",
        r"(?:वार्ड|प्रभाग|सेक्टर|ವಾರ್ಡ್|வார்டு|వార్డు|ওয়ার্ড)\s*(?:नं\.?|ಸಂ\.?)?\s*(\d+[A-Za-z]?)",
    ]
    for pat in ward_patterns:
        for m in re.finditer(pat, raw, flags=re.IGNORECASE):
            label = m.group(0).strip()
            if label and label not in wards:
                wards.append(label)

    # 2. Locations: known localities + regex street/road/landmark phrases + submitted location
    locations: List[str] = []
    if submitted_location and submitted_location.strip():
        locations.append(submitted_location.strip())

    for loc in KNOWN_LOCALITIES:
        if loc in combined_lower:
            title_loc = loc.title()
            if title_loc.lower() not in [x.lower() for x in locations]:
                locations.append(title_loc)

    street_pattern = r"\b([A-Z][a-zA-Z0-9.'-]+(?:\s+[A-Z0-9][a-zA-Z0-9.'-]+){0,3}\s+(?:Road|Rd|Street|St|Nagar|Colony|Layout|Cross|Main|Avenue|Lane|Marg|Chauk|Chowk|Circle|Junction|Bridge|Market|Park|Extension|Enclave|Vihar|Puram))\b"
    for m in re.finditer(street_pattern, raw):
        cand = m.group(1).strip()
        if cand.lower() not in [x.lower() for x in locations]:
            locations.append(cand)

    landmark_pattern = r"\b(?:near|opposite|opp\.?|behind|beside|outside|at)\s+([A-Z][a-zA-Z0-9&' -]{2,35})"
    for m in re.finditer(landmark_pattern, raw):
        cand = m.group(1).strip(" .,;:")
        if len(cand) >= 3 and cand.lower() not in [x.lower() for x in locations]:
            locations.append(cand)

    # 3. Postal / PIN codes (6-digit Indian PIN starting with 1-8)
    postal_codes = list(dict.fromkeys(re.findall(r"\b[1-8]\d{5}\b", raw)))

    # 4. Phone numbers & emails
    phone_numbers = list(
        dict.fromkeys(
            re.findall(r"(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b", raw)
        )
    )
    emails = list(
        dict.fromkeys(
            re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", raw)
        )
    )

    # 5. Reference / Ticket / Meter / Bill IDs
    reference_ids = list(
        dict.fromkeys(
            re.findall(r"\b(?:GRV|TKT|REF|CASE|COMP|MTR|BILL)[-/#]?\d{3,10}\b", raw, flags=re.IGNORECASE)
        )
    )

    # 6. Infrastructure assets
    assets: List[str] = []
    for asset_name, keywords in ASSET_KEYWORDS.items():
        if any(kw in combined_lower for kw in keywords):
            assets.append(asset_name)

    # 7. Vulnerable groups
    vulnerable: List[str] = []
    for group_name, keywords in VULNERABLE_GROUPS.items():
        if any(kw in combined_lower for kw in keywords):
            vulnerable.append(group_name)

    # 8. Duration extraction
    duration_info = _extract_durations(raw)

    return {
        "locations": locations[:6],
        "wards": wards[:4],
        "postal_codes": postal_codes,
        "phone_numbers": phone_numbers,
        "emails": emails,
        "reference_ids": reference_ids,
        "infrastructure_assets": assets,
        "vulnerable_groups": vulnerable,
        "duration_mentions": duration_info["mentions"],
        "max_duration_hours": duration_info["max_duration_hours"],
    }
