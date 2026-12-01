"""Multilingual sentiment analysis and civic urgency / SLA scoring."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .languages import LanguageNormalizationResult


CRITICAL_HAZARD_CUES = {
    "live wire", "electric shock", "sparking", "short circuit", "electrocution",
    "fire", "burning", "explosion", "gas leak", "collapsed", "collapse", "flooding",
    "flooded", "sewage overflow", "contaminated", "sewage mixed", "open manhole",
    "accident", "fatal", "injured", "injury", "life-threatening", "emergency",
    "dengue", "cholera", "epidemic", "unconscious", "ambulance", "bribe", "extortion",
    "threat", "assault", "unsafe bridge", "deep sinkhole",
    # Regional equivalents
    "करंट", "आग", "विस्फोट", "दुर्घटना", "खतरा", "आपातकाल", "दूषित", "रिश्वत",
    "ಅಪಾಯ", "ಬೆಂಕಿ", "ತುರ್ತು", "ಅಪಘಾತ", "ಕಲುಷಿತ", "ಲಂಚ",
    "ஆபத்து", "தீ", "விபத்து", "அவசர", "லஞ்சம்",
    "ప్రమాదం", "మంట", "అత్యవసర", "కలుషిత", "లంచం",
    "বিপদ", "আগুন", "দুর্ঘটনা", "জরুরি", "দূষিত", "ঘুষ",
    "धोका", "तातडीने",
}

HIGH_URGENCY_CUES = {
    "burst", "broken", "no water", "no electricity", "power cut", "blackout",
    "outage", "overflowing", "blocked", "stagnant", "foul smell", "mosquitoes",
    "darkness", "pitch dark", "harassment", "theft", "crime", "urgent", "immediately",
    "hospital", "school", "elderly", "children", "patients", "pothole", "potholes",
    "signal not working", "traffic jam", "encroachment", "unhygienic",
    "तुरंत", "तत्काल", "बदबू", "कचरा", "गड्ढा", "मच्छर", "चोरी", "अंधेरा",
    "ಒಡೆದ", "ದುರ್ವಾಸನೆ", "ಗುಂಡಿ", "ಕತ್ತಲೆ", "ತಕ್ಷಣ", "ಕಳ್ಳತನ",
    "உடைப்பு", "துர்நாற்றம்", "பள்ளம்", "இருட்டு", "உடனடியாக",
    "పగిలి", "దుర్వాసన", "గుంత", "చీకటి", "తక్షణమే",
    "দুর্গন্ধ", "গর্ত", "অন্ধকার", "অবিলম্বে",
}

NEGATIVE_LEXICON = {
    "broken": -0.65, "burst": -0.75, "leak": -0.5, "leakage": -0.5, "leaking": -0.55,
    "dirty": -0.6, "filth": -0.75, "contaminated": -0.9, "stinking": -0.75, "foul": -0.7,
    "smell": -0.45, "dark": -0.45, "darkness": -0.55, "unsafe": -0.8, "danger": -0.85,
    "dangerous": -0.85, "hazard": -0.85, "hazardous": -0.85, "damaged": -0.6,
    "collapsed": -0.9, "overflowing": -0.75, "blocked": -0.6, "clogged": -0.6,
    "delay": -0.5, "delayed": -0.55, "ignored": -0.75, "negligence": -0.8,
    "pathetic": -0.85, "worst": -0.9, "horrible": -0.85, "terrible": -0.85,
    "unbearable": -0.85, "suffering": -0.8, "helpless": -0.8, "frustrated": -0.75,
    "angry": -0.75, "bribe": -0.9, "corrupt": -0.9, "corruption": -0.9,
    "harassment": -0.85, "accident": -0.9, "injured": -0.9, "sick": -0.75,
    "disease": -0.8, "pothole": -0.6, "potholes": -0.65, "outage": -0.65,
    "blackout": -0.75, "cut": -0.45, "missing": -0.5, "failed": -0.65,
    "complaint": -0.35, "problem": -0.45, "issue": -0.35, "poor": -0.6,
    "slow": -0.45, "uncollected": -0.6, "stagnant": -0.65, "infested": -0.75,
    "shortage": -0.65, "unavailable": -0.6, "rude": -0.7, "refused": -0.7,
}

POSITIVE_LEXICON = {
    "thank": 0.65, "thanks": 0.65, "appreciated": 0.7, "appreciate": 0.7,
    "resolved": 0.75, "clean": 0.55, "repaired": 0.65, "helpful": 0.65,
    "prompt": 0.6, "good": 0.5, "improved": 0.6, "restored": 0.7,
}

NEGATION_WORDS = {"no", "not", "never", "neither", "without", "none", "hardly", "n't", "नहीं", "नाही", "ಇಲ್ಲ", "இல்லை", "లేదు", "নেই"}
INTENSIFIERS = {"very", "extremely", "severely", "completely", "totally", "repeatedly", "multiple", "deeply", "highly", "बहुत", "अत्यधिक", "ತುಂಬಾ", "மிகவும்", "చాలా", "খুব"}


def analyze_sentiment_and_urgency(
    raw_text: str,
    norm: LanguageNormalizationResult,
    entities: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute sentiment polarity, distress level, urgency tier, SLA hours, and explanations."""
    combined_lower = f"{raw_text.lower()} {norm.canonical_text.lower()}"
    tokens = re.findall(r"[a-z']+", combined_lower)

    score_sum = 0.0
    hits = 0

    for idx, tok in enumerate(tokens):
        base = NEGATIVE_LEXICON.get(tok, POSITIVE_LEXICON.get(tok, 0.0))
        if base == 0.0:
            continue
        window = tokens[max(0, idx - 2):idx]
        if any(neg in window for neg in NEGATION_WORDS) and base > 0:
            base = -0.65
        elif any(neg in window for neg in NEGATION_WORDS) and tok in {"working", "responding", "available", "collected", "repaired", "cleaned"}:
            base = -0.65
        if any(inten in window for inten in INTENSIFIERS):
            base *= 1.25
        score_sum += base
        hits += 1

    # Handle phrases like "not working", "no water", "no response", "never cleaned"
    phrase_penalties = [
        (r"\bnot\s+(?:working|functioning|cleaned|collected|repaired|available|responding)\b", -0.75),
        (r"\bno\s+(?:water|electricity|power|light|lights|doctor|medicine|bus|response|action)\b", -0.75),
        (r"\bnever\s+(?:cleaned|repaired|attended|resolved)\b", -0.75),
    ]
    for pat, val in phrase_penalties:
        if re.search(pat, combined_lower):
            score_sum += val
            hits += 1

    # Normalize polarity to [-1.0, 1.0]
    if hits == 0:
        polarity = -0.25  # default civic grievance is mildly negative/factual
    else:
        raw_avg = score_sum / max(1, hits ** 0.7)
        polarity = max(-1.0, min(1.0, round(raw_avg, 2)))

    # Exclamation & capitalization emphasis
    exclamations = raw_text.count("!")
    ascii_letters = [c for c in raw_text if c.isascii() and c.isalpha()]
    caps_ratio = (sum(1 for c in ascii_letters if c.isupper()) / len(ascii_letters)) if ascii_letters else 0.0
    emphasis_boost = min(0.15, exclamations * 0.04 + (0.08 if caps_ratio > 0.35 else 0.0))

    distress_score = round(min(1.0, max(0.0, (-polarity + 0.15) * 0.72 + emphasis_boost)), 2)

    if polarity <= -0.6:
        sentiment_label = "Severe Distress"
    elif polarity <= -0.2:
        sentiment_label = "Negative / Dissatisfied"
    elif polarity < 0.2:
        sentiment_label = "Neutral / Factual"
    else:
        sentiment_label = "Positive / Feedback"

    # --- Urgency Scoring (0 - 100) ---
    urgency_score = 18
    drivers: List[str] = []

    critical_matches = sorted({cue for cue in CRITICAL_HAZARD_CUES if cue in combined_lower})
    if critical_matches:
        urgency_score += min(48, 34 + 7 * len(critical_matches))
        drivers.append(f"Safety/health hazard indicator: {', '.join(critical_matches[:3])}")
        if len(critical_matches) >= 2:
            urgency_score = max(urgency_score, 78)

    high_matches = sorted({cue for cue in HIGH_URGENCY_CUES if cue in combined_lower})
    if high_matches:
        urgency_score += min(22, 10 + 3 * len(high_matches))
        drivers.append(f"Essential service disruption: {', '.join(high_matches[:3])}")

    duration_hours = float(entities.get("max_duration_hours") or 0.0)
    if duration_hours >= 168:  # >= 1 week
        urgency_score += 14
        drivers.append("Prolonged unresolved duration (7+ days)")
    elif duration_hours >= 48:  # >= 2 days
        urgency_score += 8
        drivers.append("Extended disruption (48+ hours)")
    elif duration_hours >= 12:
        urgency_score += 4
        drivers.append("Ongoing issue (12+ hours)")

    vulnerable = entities.get("vulnerable_groups") or []
    if vulnerable:
        urgency_score += 12
        drivers.append(f"Impacts vulnerable group: {', '.join(vulnerable)}")

    if distress_score >= 0.72:
        urgency_score += 8
        drivers.append("High citizen distress / escalation tone")

    urgency_score = max(10, min(99, urgency_score))

    if urgency_score >= 76:
        urgency_level = "Critical"
        sla_hours = 4
    elif urgency_score >= 50:
        urgency_level = "High"
        sla_hours = 24
    elif urgency_score >= 30:
        urgency_level = "Medium"
        sla_hours = 72
    else:
        urgency_level = "Low"
        sla_hours = 120

    if not drivers:
        drivers.append("Standard civic maintenance request within normal SLA")

    return {
        "polarity": polarity,
        "sentiment_label": sentiment_label,
        "distress_score": distress_score,
        "urgency_score": urgency_score,
        "urgency_level": urgency_level,
        "sla_hours": sla_hours,
        "urgency_drivers": drivers,
    }
