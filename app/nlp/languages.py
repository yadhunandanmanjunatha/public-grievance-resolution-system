"""Language detection, script normalization, and cross-lingual civic lexicon mapping."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Tuple


LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi (हिन्दी)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "mr": "Marathi (मराठी)",
    "bn": "Bengali (বাংলা)",
}

# Unicode script ranges
SCRIPT_RANGES: Dict[str, Tuple[int, int]] = {
    "devanagari": (0x0900, 0x097F),
    "bengali": (0x0980, 0x09FF),
    "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF),
}

# Disambiguate Devanagari languages: Marathi vs Hindi
MARATHI_MARKERS = {
    "आहे", "आहेत", "नाही", "नाहीत", "येथे", "पासून", "साठी", "झाले", "झाली",
    "झाला", "रस्ता", "रस्त्यावर", "पाणी", "वीज", "कचरा", "गटार", "तातडीने",
    "कृपया", "माहिती", "करण्यात", "असून", "त्यामुळे", "दिवसांपासून", "प्रभाग",
    "मोठा", "खड्डा", "तुटला", "वाहत", "समस्या", "मदत", "धोका", "लवकर",
}

HINDI_MARKERS = {
    "है", "हैं", "नहीं", "यहाँ", "यहां", "से", "के लिए", "हो गया", "हो गई",
    "सड़क", "पानी", "बिजली", "कचरा", "नाली", "कृपया", "तुरंत", "तत्काल",
    "समस्या", "दिनों से", "वार्ड", "मोहल्ला", "बदबू", "खतरा", "टूट", "गया",
    "आ रहा", "आ रही", "परेशानी", "शिकायत", "अधिकारी", "मरम्मत",
}

ROMANIZED_MARKERS: Dict[str, set] = {
    "hi": {"paani", "pani", "bijli", "sadak", "kachra", "naali", "nala", "badbu", "jaldi", "bahut", "samasya", "shikayat", "khamba", "gaddha", "dinon", "nahi", "kripaya"},
    "kn": {"neeru", "raste", "kasa", "gundi", "vidyut", "mane", "thumba", "beega", "samasye", "illada", "illa", "olage", "dinagalu"},
    "ta": {"thanni", "thanneer", "kuppai", "saalai", "minsaram", "pallam", "seekiram", "illai", "romba", "naal"},
    "te": {"neellu", "roddlu", "chetha", "karentu", "guntalu", "samasya", "ledu", "twaraga", "rojulu"},
    "mr": {"paani", "rasta", "vij", "kachra", "gatar", "khadda", "lavkar", "nahi", "krupaya"},
    "bn": {"jol", "rasta", "biddut", "moyla", "gorto", "taratari", "nei", "khub", "somossa"},
}

# Cross-lingual civic concept lexicon: regional stem/term -> canonical English concept(s)
# Ordered / matched cleanly for agglutinative and inflected regional scripts
CIVIC_LEXICON: Dict[str, str] = {
    # --- Water Supply & Sanitation ---
    "पानी": "water", "जल": "water", "पेयजल": "drinking water", "पाणी": "water", "पिण्याचे पाणी": "drinking water",
    "ನೀರು": "water", "ನೀರಿನ": "water", "ಕುಡಿಯುವ ನೀರು": "drinking water",
    "தண்ணீர்": "water", "குடிநீர்": "drinking water", "நீர்": "water",
    "నీరు": "water", "నీళ్లు": "water", "త్రాగునీరు": "drinking water", "మంచినీరు": "drinking water",
    "জল": "water", "পানীয় জল": "drinking water", "পানি": "water",
    "paani": "water", "pani": "water", "neeru": "water", "thanni": "water", "thanneer": "water", "neellu": "water", "jol": "water",

    "पाइप": "pipe", "पाइपलाइन": "pipeline", "जलवाहिनी": "pipeline",
    "ಪೈಪ್": "pipe", "ಪೈಪ್‌ಲೈನ್": "pipeline", "ಕೊಳವೆ": "pipe",
    "குழாய்": "pipe", "பைப்பு": "pipe",
    "పైపు": "pipe", "పైప్‌లైన్": "pipeline",
    "পাইপ": "pipe", "পাইপলাইন": "pipeline",

    "रिसाव": "leakage", "लीकेज": "leakage", "बहाव": "overflow", "गळती": "leakage",
    "ಸೋರಿಕೆ": "leakage", "ಒಡೆದ": "broken burst", "ಒಡೆದು": "broken burst", "फूट": "burst", "टूटा": "broken", "तुटलेली": "broken",
    "கசிவு": "leakage", "உடைப்பு": "burst broken", "உடைந்து": "broken",
    "లీకేజీ": "leakage", "పగిలి": "burst broken", "పగిలిపోయింది": "burst",
    "লিক": "leakage", "ফেটে": "burst", "ভাঙা": "broken",

    "गंदा": "dirty contaminated", "दूषित": "contaminated", "अस्वच्छ": "unhygienic", "घाण": "dirty filth",
    "ಕಲುಷಿತ": "contaminated", "ಗಲೀಜು": "dirty", "ಅಶುದ್ಧ": "contaminated",
    "அசுத்தமான": "contaminated", "கலங்கிய": "muddy contaminated", "துர்நாற்றம்": "foul smell sewage",
    "కలుషిత": "contaminated", "మురికి": "dirty", "దుర్వాసన": "foul smell",
    "নোংরা": "dirty", "দূষিত": "contaminated", "দুর্গন্ধ": "foul smell",

    # --- Roads, Potholes & Infrastructure ---
    "सड़क": "road", "रास्ता": "road", "रस्ता": "road", "रस्त्यावर": "road", "मार्ग": "road",
    "ರಸ್ತೆ": "road", "ದಾರಿ": "road", "ಮಾರ್ಗ": "road",
    "சாலை": "road", "ரோடு": "road", "தெரு": "street",
    "రోడ్డు": "road", "వీధి": "street", "దారి": "road",
    "রাস্তা": "road", "সড়ক": "road",
    "sadak": "road", "rasta": "road", "raste": "road", "saalai": "road", "roddlu": "road",

    "गड्ढा": "pothole", "गड्ढे": "potholes", "खड्डा": "pothole", "खड्डे": "potholes",
    "ಗುಂಡಿ": "pothole", "ಹೊಂಡ": "pothole",
    "குழி": "pothole", "பள்ளம்": "pothole",
    "గుంత": "pothole", "గుంతలు": "potholes",
    "গর্ত": "pothole", "খাদ": "pothole",
    "gaddha": "pothole", "khadda": "pothole", "gundi": "pothole", "pallam": "pothole", "guntalu": "pothole", "gorto": "pothole",

    "फुटपाथ": "footpath sidewalk", "पुल": "bridge", "निर्माण": "construction", "मरम्मत": "repair", "दुरुस्ती": "repair",
    "ಪಾದಚಾರಿ": "footpath", "ಸೇತುವೆ": "bridge", "ದುರಸ್ತಿ": "repair",
    "நடைபாதை": "footpath", "பாலம்": "bridge", "பழுது": "repair",
    "ఫుట్‌పాత్": "footpath", "వంతెన": "bridge", "మరమ్మత్తు": "repair",
    "ফুটপাত": "footpath", "সেতু": "bridge", "মেরামত": "repair",

    # --- Electricity & Streetlights ---
    "बिजली": "electricity power", "विद्युत": "electricity power", "करंट": "electric current live wire", "वीज": "electricity power",
    "ವಿದ್ಯುತ್": "electricity power", "ಕರೆಂಟ್": "electricity power", "ಬೆಳಕು": "light",
    "மின்சாரம்": "electricity power", "கரண்ட்": "electricity power", "மின்": "electric",
    "విద్యుత్": "electricity power", "కరెంట్": "electricity power",
    "বিদ্যুৎ": "electricity power", "কারেন্ট": "electricity power",
    "bijli": "electricity power", "vij": "electricity power", "vidyut": "electricity power", "minsaram": "electricity power", "karentu": "electricity power", "biddut": "electricity power",

    "ट्रांसफार्मर": "transformer", "खंभा": "electric pole", "तार": "wire cable", "स्ट्रीटलाइट": "streetlight", "बत्ती": "light streetlight",
    "ಟ್ರಾನ್ಸ್‌ಫಾರ್ಮರ್": "transformer", "ಕಂಬ": "electric pole", "ತಂತಿ": "wire", "ಬೀದಿ ದೀಪ": "streetlight", "ದೀಪ": "light",
    "டிரான்ஸ்பார்மர்": "transformer", "மின்கம்பம்": "electric pole", "தெருவிளக்கு": "streetlight", "கம்பி": "wire",
    "ట్రాన్స్‌ఫార్మర్": "transformer", "స్తంభం": "electric pole", "వీధి దీపం": "streetlight", "తీగ": "wire",
    "ট্রান্সফরমার": "transformer", "খুঁটি": "electric pole", "তার": "wire", "পথবাতি": "streetlight",
    "khamba": "pole", "jal gaya": "burned fire", "कटौती": "power cut outage", "अंधेरा": "darkness", "ಕತ್ತಲೆ": "darkness", "இருட்டு": "darkness", "చీకటి": "darkness", "অন্ধকার": "darkness",

    # --- Sanitation, Waste & Drainage ---
    "कचरा": "garbage waste", "कूड़ा": "garbage waste", "गंदगी": "filth garbage", "बदबू": "foul smell",
    "ಕಸ": "garbage waste", "ತ್ಯಾಜ್ಯ": "waste", "ದುರ್ವಾಸನೆ": "foul smell",
    "குப்பை": "garbage waste", "கழிவு": "waste",
    "చెత్త": "garbage waste", "వ్యర్థాలు": "waste",
    "ময়লা": "garbage waste", "আবর্জনা": "garbage waste",
    "kachra": "garbage", "kasa": "garbage", "kuppai": "garbage", "chetha": "garbage", "moyla": "garbage", "badbu": "foul smell",

    "नाली": "drain", "नाला": "drain sewer", "सीवर": "sewerage", "गटर": "sewer drain", "गटार": "sewer drain",
    "तुंबून": "blocked clogged", "दुर्गंधी": "foul smell", "पथदिवे": "streetlight", "खंडित": "power outage cut",
    "चिंगारी": "sparking fire", "लटक": "hanging wire", "जला": "burned fire",
    "ಚರಂಡಿ": "drain sewage", "ಮೋರಿ": "drain", "ಒಳಚರಂಡಿ": "sewerage", "ಪಾದಚಾರಿ ಮಾರ್ಗ": "footpath", "ಮುರಿದಿದೆ": "broken",
    "சாக்கடை": "sewage drain", "வடிகால்": "drainage", "அடைப்பு": "blocked clogged", "சாய்ந்து": "leaning pole",
    "డ్రైనేజీ": "drainage", "మురుగు": "sewage", "కాలువ": "drain", "కొరత": "shortage", "కాలిపోయింది": "burned fire",
    "নর্দমা": "drain sewage", "ড্রেন": "drain", "নষ্ট": "broken faulty", "অনিয়মিত": "irregular",
    "naali": "drain", "nala": "drain", "gatar": "sewer drain",

    "सफाई": "cleaning sanitation", "स्वच्छता": "sanitation", "मच्छर": "mosquitoes", "ಕೀಟ": "insects", "ಸೊಳ್ಳೆ": "mosquitoes", "கொசு": "mosquitoes", "దోమలు": "mosquitoes", "মশা": "mosquitoes",

    # --- Public Health & Hospitals ---
    "अस्पताल": "hospital", "दवा": "medicine", "डॉक्टर": "doctor", "एम्बुलेंस": "ambulance", "बीमारी": "disease illness", "डेंगू": "dengue", "मलेरिया": "malaria",
    "टीकाकरण": "vaccination vaccine", "खून": "blood bank", "जांच": "lab test", "दवाइयां": "medicine",
    "रुग्णालय": "hospital", "औषधे": "medicine", "लसीकरण": "vaccination",
    "ರುಗ್ಣಾಲಯ": "hospital", "ಆಸ್ಪತ್ರೆ": "hospital", "ಔಷಧಿ": "medicine", "ವೈದ್ಯರು": "doctor", "ಆಂಬ್ಯುಲೆನ್ಸ್": "ambulance", "ರೋಗ": "disease", "ಲಸಿಕೆ": "vaccination", "ಡೆಂಗ್ಯೂ": "dengue",
    "மருத்துவமனை": "hospital", "மருந்து": "medicine", "மருத்துவர்": "doctor", "ஆம்புலன்ஸ்": "ambulance", "தடுப்பூசி": "vaccination", "டெங்கு": "dengue",
    "ఆసుపత్రి": "hospital", "మందులు": "medicine", "డాక్టర్": "doctor", "అంబులెన్స్": "ambulance", "టీకా": "vaccination", "డెంగ్యూ": "dengue",
    "হাসপাতাল": "hospital", "ওষুধ": "medicine", "ডাক্তার": "doctor", "অ্যাম্বুলেন্স": "ambulance", "টিকা": "vaccination", "ডেঙ্গু": "dengue",

    # --- Public Transport & Traffic ---
    "बस": "bus", "ट्रैफिक": "traffic", "जाम": "traffic jam", "सिग्नल": "traffic signal", "ऑटो": "auto rickshaw", "स्टेशन": "station", "पार्किंग": "parking", "ट्रॅफिक": "traffic", "जेब्रा क्रॉसिंग": "zebra crossing", "बस स्टॉप": "bus stop",
    "ಬಸ್": "bus", "ಟ್ರಾಫಿಕ್": "traffic", "ಸಿಗ್ನಲ್": "traffic signal", "ನಿಲ್ದಾಣ": "bus stop station", "ಆಟೋ": "auto rickshaw", "ಪಾರ್ಕಿಂಗ್": "parking",
    "பேருந்து": "bus", "போக்குவரத்து": "traffic", "சிக்னல்": "signal", "ஆட்டோ": "auto rickshaw", "நிறுத்தம்": "bus stop",
    "బస్సు": "bus", "ట్రాఫిక్": "traffic", "సిగ్నల్": "signal", "ఆటో": "auto rickshaw", "స్టాప్": "bus stop",
    "বাস": "bus", "যানজট": "traffic jam", "সিগন্যাল": "signal", "অটো": "auto rickshaw", "বাস স্টপ": "bus stop",

    # --- Public Safety, Police & Law/Order ---
    "पुलिस": "police", "पोलिस": "police", "चोरी": "theft", "अपराध": "crime", "सुरक्षा": "safety security", "छेड़छाड़": "harassment", "अवैध": "illegal", "अतिक्रमण": "encroachment", "गश्त": "police patrol", "लाउडस्पीकर": "loudspeaker noise", "शोर": "noise", "सीसीटीवी": "cctv camera", "आवारा कुत्ते": "stray dogs",
    "ಪೊಲೀಸ್": "police", "ಕಳ್ಳತನ": "theft", "ಭದ್ರತೆ": "security safety", "ಅಕ್ರಮ": "illegal", "ಒತ್ತುವರಿ": "encroachment", "ಗಸ್ತು": "police patrol", "ಸಿಸಿಟಿವಿ": "cctv camera", "ನಾಯಿ": "stray dogs",
    "காவல்துறை": "police", "திருட்டு": "theft", "பாதுகாப்பு": "safety", "ஆக்கிரமிப்பு": "encroachment", "ரோந்து": "police patrol", "சிசிடிவி": "cctv camera",
    "పోలీసు": "police", "దొంగతనం": "theft", "భద్రత": "safety", "ఆక్రమణ": "encroachment", "గస్తీ": "police patrol", "సిసిటివి": "cctv camera",
    "পুলিশ": "police", "চুরি": "theft", "নিরাপত্তা": "safety", "অবৈধ": "illegal", "দখল": "encroachment", "টহল": "police patrol", "সিসিটিভি": "cctv camera",

    # --- Revenue, Ration, Governance & Corruption ---
    "रिश्वत": "bribe corruption", "भ्रष्टाचार": "corruption", "राशन": "ration pds", "रेशन": "ration pds", "लाच": "bribe corruption", "दाखला": "certificate", "दाखल्यासाठी": "certificate", "धान्य": "ration grain", "प्रमाणपत्र": "certificate", "लाइसेंस": "license", "पेंशन": "pension", "संपत्ति कर": "property tax", "टैक्स": "tax", "खसरा": "land record", "जन्म": "birth", "मृत्यु": "death",
    "ಲಂಚ": "bribe corruption", "ಭ್ರಷ್ಟಾಚಾರ": "corruption", "ಪಡಿತರ": "ration", "ಪ್ರಮಾಣಪತ್ರ": "certificate", "ಪಿಂಚಣಿ": "pension", "ತೆರಿಗೆ": "tax", "ಖಾತಾ": "land record", "ಪರವಾನಗಿ": "license",
    "லஞ்சம்": "bribe corruption", "ஊழல்": "corruption", "ரேஷன்": "ration", "சான்றிதழ்": "certificate", "ஓய்வூதியம்": "pension", "வரி": "tax",
    "లంచం": "bribe corruption", "అవినీతి": "corruption", "రేషన్": "ration", "సర్టిఫికెట్": "certificate", "పెన్షన్": "pension", "పన్ను": "tax",
    "ঘুষ": "bribe corruption", "দুর্নীতি": "corruption", "রেশন": "ration", "সার্টিফিকেট": "certificate", "পেনশন": "pension", "কর": "tax",

    # --- Education & Schools ---
    "स्कूल": "school", "विद्यालय": "school", "शिक्षक": "teacher", "छात्र": "student", "शौचालय": "toilet", "शाळा": "school",
    "ಶಾಲೆ": "school", "ಶಿಕ್ಷಕ": "teacher", "ವಿದ್ಯಾರ್ಥಿ": "student", "ಶೌಚಾಲಯ": "toilet",
    "பள்ளி": "school", "ஆசிரியர்": "teacher", "மாணவர்": "student", "கழிப்பறை": "toilet",
    "పాఠశాల": "school", "బడి": "school", "ఉపాధ్యాయుడు": "teacher", "విద్యార్థి": "student",
    "স্কুল": "school", "বিদ্যালয়": "school", "শিক্ষক": "teacher", "ছাত্র": "student",

    # --- Urgency, Hazard & Duration ---
    "खतरा": "danger hazard", "खतरनाक": "dangerous", "आपातकाल": "emergency", "तुरंत": "urgent immediately", "तत्काल": "urgent immediately", "जल्दी": "urgent", "दुर्घटना": "accident", "धोका": "danger", "तातडीने": "urgent immediately",
    "ಅಪಾಯ": "danger hazard", "ತುರ್ತು": "emergency urgent", "ಅಪಘಾತ": "accident", "ತಕ್ಷಣ": "immediately",
    "ஆபத்து": "danger hazard", "அவசர": "emergency urgent", "விபத்து": "accident", "உடனடியாக": "immediately",
    "ప్రమాదం": "danger accident", "అత్యవసర": "emergency urgent", "తక్షణమే": "immediately",
    "বিপদ": "danger hazard", "জরুরি": "emergency urgent", "দুর্ঘটনা": "accident", "অবিলম্বে": "immediately",
    "दिनों से": "days", "हफ्ते": "week", "महीने": "month", "घंटे": "hours", "आग": "fire", "ಬೆಂಕಿ": "fire", "தீ": "fire", "మంట": "fire", "আগুন": "fire",
    "ದಿನಗಳಿಂದ": "days", "ವಾರ": "week", "ತಿಂಗಳು": "month", "ಗಂಟೆ": "hours",
    "நாட்களாக": "days", "வாரம்": "week", "மாதம்": "month",
    "రోజులుగా": "days", "వారం": "week", "నెల": "month",
    "দিন ধরে": "days", "সপ্তাহ": "week", "মাস": "month",
    "बच्चे": "children", "बुजुर्ग": "elderly", "मरीज": "patient", "ಮಕ್ಕಳು": "children", "ವೃದ್ಧರು": "elderly", "குழந்தைகள்": "children", "పిల్లలు": "children", "শিশু": "children",

    # --- Common Locality Transliterations (cross-lingual normalization) ---
    "इंदिरानगर": "indiranagar", "ಇಂದಿರಾನಗರ": "indiranagar", "இந்திரா நகர்": "indiranagar",
    "राजेंद्र नगर": "rajendra nagar", "राजेन्द्र नगर": "rajendra nagar",
    "अन्ना नगर": "anna nagar", "அண்ணா நகர்": "anna nagar",
    "एमजी रोड": "mg road", "ಎಂಜಿ ರೋಡ್": "mg road", "ಎಂ.ಜಿ. ರಸ್ತೆ": "mg road",
    "जयनगर": "jayanagar", "ಜಯನಗರ": "jayanagar",
    "गांधी नगर": "gandhi nagar", "गांधीनगर": "gandhi nagar", "ಗಾಂಧಿನಗರ": "gandhi nagar", "காந்தி நகர்": "gandhi nagar", "గాంధీ నగర్": "gandhi nagar", "গান্ধী নগর": "gandhi nagar",
    "शिवाजी नगर": "shivaji nagar", "शिवाजीनगर": "shivaji nagar", "ಶಿವಾಜಿನಗರ": "shivaji nagar",
    "लक्ष्मी नगर": "laxmi nagar", "लक्ष्मीनगर": "laxmi nagar",
    "वार्ड": "ward", "प्रभाग": "ward", "ವಾರ್ಡ್": "ward", "வார்டு": "ward", "వార్డు": "ward", "ওয়ার্ড": "ward",
    "हंत": "stage", "ಹಂತ": "stage", "फेज": "phase", "सेक्टर": "sector", "ಬ್ಲಾಕ್": "block", "ब्लॉक": "block", "मेन": "main", "ಕ್ರಾಸ್": "cross",
}

# Pre-sort lexicon keys by length descending so multi-word phrases match before single words
_SORTED_LEXICON_KEYS: List[str] = sorted(CIVIC_LEXICON.keys(), key=len, reverse=True)
_ASCII_LEXICON: Dict[str, str] = {k: v for k, v in CIVIC_LEXICON.items() if k.isascii()}
_NON_ASCII_LEXICON: List[Tuple[str, str]] = [(k, CIVIC_LEXICON[k]) for k in _SORTED_LEXICON_KEYS if not k.isascii()]


@dataclass
class LanguageNormalizationResult:
    """Result of language detection and cross-lingual normalization."""

    language_code: str
    language_name: str
    confidence: float
    is_romanized: bool
    normalized_english_tokens: List[str]
    matched_concepts: List[Dict[str, str]]
    canonical_text: str


def detect_language(text: str) -> Tuple[str, float, bool]:
    """Detect language from Unicode script counts and stopword/transliteration markers.

    Returns (language_code, confidence, is_romanized).
    """
    if not text or not text.strip():
        return "en", 0.5, False

    counts: Dict[str, int] = {k: 0 for k in SCRIPT_RANGES}
    latin_count = 0

    for ch in text:
        code = ord(ch)
        matched_script = False
        for script, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= code <= hi:
                counts[script] += 1
                matched_script = True
                break
        if not matched_script and (("a" <= ch.lower() <= "z")):
            latin_count += 1

    total_alpha = sum(counts.values()) + latin_count
    if total_alpha == 0:
        return "en", 0.5, False

    dominant_script, max_script_chars = max(counts.items(), key=lambda item: item[1])
    if max_script_chars >= 3 and (max_script_chars / total_alpha) >= 0.15:
        conf = round(min(0.99, 0.72 + 0.27 * (max_script_chars / total_alpha)), 2)
        if dominant_script == "kannada":
            return "kn", conf, False
        if dominant_script == "tamil":
            return "ta", conf, False
        if dominant_script == "telugu":
            return "te", conf, False
        if dominant_script == "bengali":
            return "bn", conf, False
        if dominant_script == "devanagari":
            tokens = set(re.findall(r"[\u0900-\u097F]+", text))
            mr_hits = len(tokens & MARATHI_MARKERS)
            hi_hits = len(tokens & HINDI_MARKERS)
            if mr_hits > hi_hits:
                return "mr", conf, False
            return "hi", conf, False

    # Latin script: check for Romanized regional complaints vs English
    lower_words = set(re.findall(r"[a-z]+", text.lower()))
    best_lang = "en"
    best_hits = 0
    for lang, markers in ROMANIZED_MARKERS.items():
        hits = len(lower_words & markers)
        if hits > best_hits:
            best_hits = hits
            best_lang = lang

    if best_hits >= 2:
        conf = round(min(0.92, 0.65 + 0.06 * best_hits), 2)
        return best_lang, conf, True

    return "en", 0.96, False


def normalize_for_nlp(text: str) -> LanguageNormalizationResult:
    """Detect language and map regional civic terms into canonical English tokens."""
    clean_text = unicodedata.normalize("NFC", text or "").strip()
    lang_code, conf, is_romanized = detect_language(clean_text)
    lang_name = LANGUAGE_NAMES.get(lang_code, "English")

    matched_concepts: List[Dict[str, str]] = []
    canonical_additions: List[str] = []
    seen_pairs = set()

    # 1. Match non-ASCII regional terms (substring/stem matching for agglutinative scripts)
    for src_term, en_gloss in _NON_ASCII_LEXICON:
        if src_term in clean_text:
            pair = (src_term, en_gloss)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                matched_concepts.append({"source": src_term, "concept": en_gloss})
                canonical_additions.extend(en_gloss.split())

    # 2. Match ASCII / Romanized regional terms on word boundaries
    lower_text = clean_text.lower()
    ascii_words = re.findall(r"[a-z0-9]+", lower_text)
    for word in ascii_words:
        if word in _ASCII_LEXICON:
            en_gloss = _ASCII_LEXICON[word]
            pair = (word, en_gloss)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                matched_concepts.append({"source": word, "concept": en_gloss})
                canonical_additions.extend(en_gloss.split())

    # 3. Extract ASCII words + mapped concepts into unified canonical representation
    # Also keep original tokens so classifier & duplicate detector benefit from both native and canonical signals
    ascii_tokens = [w for w in ascii_words if len(w) > 1]
    # Replace mapped regional terms inside a copy of text with English glosses to preserve word order signals
    translated_surface = clean_text
    for item in matched_concepts:
        translated_surface = translated_surface.replace(item["source"], f" {item['concept']} ")

    # Deduplicate canonical concept list while preserving order
    ordered_concepts: List[str] = []
    seen_c = set()
    for tok in canonical_additions:
        if tok not in seen_c:
            seen_c.add(tok)
            ordered_concepts.append(tok)

    canonical_text = " ".join(
        part for part in [
            " ".join(ascii_tokens),
            " ".join(canonical_additions),
            re.sub(r"\s+", " ", translated_surface).strip(),
        ]
        if part
    )

    return LanguageNormalizationResult(
        language_code=lang_code,
        language_name=lang_name,
        confidence=conf,
        is_romanized=is_romanized,
        normalized_english_tokens=ordered_concepts,
        matched_concepts=matched_concepts,
        canonical_text=canonical_text,
    )
