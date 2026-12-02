"""Multilingual BERT + Ensemble text classification and government department routing."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .bert_engine import BASE_DIR as PROJECT_BASE_DIR, get_bert_engine
from .languages import normalize_for_nlp


DEPARTMENTS: Dict[str, Dict[str, str]] = {
    "Water Supply & Sewerage": {
        "code": "DEPT-WSS",
        "office": "Municipal Water Supply & Sewerage Board",
        "desk": "Hydraulic Maintenance & Pipeline Division",
        "helpline": "1916",
        "escalation_officer": "Chief Engineer (Water Works)",
        "sla_standard": "4h (Contamination/Burst) / 24h (No Supply)",
    },
    "Roads & Public Works": {
        "code": "DEPT-PWD",
        "office": "Public Works & Road Engineering Dept.",
        "desk": "Carriageway, Pothole & Structural Cell",
        "helpline": "1533",
        "escalation_officer": "Superintending Engineer (Roads)",
        "sla_standard": "4h (Unsafe Sinkhole/Bridge) / 24h–72h (Potholes)",
    },
    "Electricity & Street Lighting": {
        "code": "DEPT-ELC",
        "office": "Urban Electricity & Streetlight Utility",
        "desk": "Feeder, Transformer & Illumination Wing",
        "helpline": "1912",
        "escalation_officer": "Executive Engineer (Electrical Distribution)",
        "sla_standard": "4h (Live Wire/Fire) / 24h (Outage) / 72h (Streetlight)",
    },
    "Sanitation & Solid Waste": {
        "code": "DEPT-SWM",
        "office": "Solid Waste Management & Sanitation Dept.",
        "desk": "Ward Conservancy & Vector Control Unit",
        "helpline": "14420",
        "escalation_officer": "Joint Commissioner (Solid Waste & Health)",
        "sla_standard": "24h (Overflowing Waste/Drain) / 72h (Routine Cleaning)",
    },
    "Public Health & Hospitals": {
        "code": "DEPT-HLT",
        "office": "Directorate of Municipal Health Services",
        "desk": "PHC Operations & Epidemic Control Desk",
        "helpline": "104",
        "escalation_officer": "Chief Medical Health Officer (CMHO)",
        "sla_standard": "4h (Medicine/Doctor/Ambulance Emergency)",
    },
    "Public Transport & Traffic": {
        "code": "DEPT-TRN",
        "office": "Urban Transport & Traffic Engineering Cell",
        "desk": "Signal Control & Bus Operations Division",
        "helpline": "1095",
        "escalation_officer": "Deputy Commissioner (Traffic & Mobility)",
        "sla_standard": "24h (Signal Fault) / 72h (Bus Route & Shelter)",
    },
    "Public Safety & Enforcement": {
        "code": "DEPT-ENF",
        "office": "Civic Enforcement & Police Liaison Unit",
        "desk": "Encroachment, Safety & Patrol Coordination",
        "helpline": "112",
        "escalation_officer": "Zonal Vigilance & Enforcement Officer",
        "sla_standard": "4h (Immediate Threat) / 24h–72h (Encroachment)",
    },
    "Revenue, Ration & Civic Records": {
        "code": "DEPT-REV",
        "office": "Revenue, PDS Ration & Citizen Services",
        "desk": "Certificates, Pensions & Vigilance Desk",
        "helpline": "1967",
        "escalation_officer": "Additional District Magistrate (Citizen Services)",
        "sla_standard": "4h (Bribery/Vigilance) / 72h (Certificates & PDS)",
    },
}


DOMAIN_KEYWORDS: List[Tuple[str, set]] = [
    ("Water Supply & Sewerage", {"water", "drinking", "pipeline", "pipe", "tap", "borewell", "tank", "sump", "valve", "sewage", "sewer", "sewerage", "manhole", "contaminated", "handpump", "pressure", "paani", "neeru", "thanni", "neellu", "jol"}),
    ("Roads & Public Works", {"road", "pothole", "potholes", "asphalt", "tar", "footpath", "sidewalk", "pavement", "slabs", "bridge", "flyover", "culvert", "trench", "crater", "craters", "carriageway", "gravel", "resurfacing", "sadak", "raste", "gundi", "khadda"}),
    ("Electricity & Street Lighting", {"electricity", "power", "outage", "blackout", "transformer", "substation", "wire", "cable", "pole", "streetlight", "streetlights", "darkness", "voltage", "fluctuation", "sparking", "feeder", "bijli", "vidyut", "minsaram", "karentu", "biddut"}),
    ("Sanitation & Solid Waste", {"garbage", "waste", "trash", "dustbin", "bin", "filth", "filthy", "foul", "smell", "stinking", "drain", "drainage", "clogged", "mosquito", "mosquitoes", "toilet", "toilets", "carcass", "sweeping", "cleaning", "sanitation", "kachra", "kasa", "kuppai", "chetha", "moyla"}),
    ("Public Health & Hospitals", {"hospital", "clinic", "phc", "doctor", "doctors", "nurse", "medicine", "medicines", "pharmacy", "ambulance", "dengue", "malaria", "epidemic", "fogging", "maternity", "patient", "patients", "vaccination", "vaccine", "blood", "adulterated", "poisoning"}),
    ("Public Transport & Traffic", {"bus", "buses", "route", "commuter", "commuters", "shelter", "traffic", "signal", "signals", "gridlock", "congestion", "parking", "zebra", "crossing", "speed", "breaker", "auto", "rickshaw", "overcharging", "metro", "feeder", "depot"}),
    ("Public Safety & Enforcement", {"encroachment", "encroached", "stalls", "hawkers", "theft", "snatching", "robbery", "crime", "police", "patrol", "unauthorized", "illegal", "loudspeaker", "decibel", "noise", "cctv", "surveillance", "stray", "dogs", "cattle", "harassment", "security"}),
    ("Revenue, Ration & Civic Records", {"bribe", "bribery", "corruption", "ration", "pds", "grain", "rice", "quota", "weighing", "pension", "biometric", "certificate", "birth", "death", "tax", "assessment", "arrears", "license", "renewal", "khata", "mutation", "land", "clerk"}),
]


class DomainSignalVectorizer(BaseEstimator, TransformerMixin):
    """Transforms canonical grievance text into normalized civic domain signal features."""

    def fit(self, X: Any, y: Any = None) -> "DomainSignalVectorizer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        rows = []
        for text in X:
            tokens = re.findall(r"[a-z]+", (text or "").lower())
            tok_set = set(tokens)
            total_tok = max(1.0, float(len(tokens)) ** 0.5)
            vec = []
            for _, kw_set in DOMAIN_KEYWORDS:
                hits = sum(1 for t in tokens if t in kw_set)
                uniq_hits = len(tok_set & kw_set)
                vec.append((hits + 1.5 * uniq_hits) / total_tok)
            rows.append(vec)
        return np.asarray(rows, dtype=np.float64)


# Rich, diverse multilingual training corpus (~30+ distinct cases per department)
TRAINING_SAMPLES: List[Tuple[str, str]] = [
    # ==================== Water Supply & Sewerage (32) ====================
    ("No drinking water supply in our lane for 4 days, overhead tank valve is broken", "Water Supply & Sewerage"),
    ("Main drinking water pipeline burst near junction, thousands of liters wasting on street", "Water Supply & Sewerage"),
    ("Tap water coming muddy and contaminated with sewage smell since yesterday morning", "Water Supply & Sewerage"),
    ("Low water pressure in upper floors and borewell motor pump has stopped working", "Water Supply & Sewerage"),
    ("Sewage water overflowing from open manhole into residential ground floor", "Water Supply & Sewerage"),
    ("Sewerage line blocked and dirty water entering drinking water sump", "Water Supply & Sewerage"),
    ("Tap water has foul smell and zero water supply in residential apartments for 3 days", "Water Supply & Sewerage"),
    ("Borewell pump motor damaged and overhead water tank leaking continuously", "Water Supply & Sewerage"),
    ("Public handpump in colony broken for weeks leaving families without water", "Water Supply & Sewerage"),
    ("Underground water pipe joint leaking below pavement causing water wastage", "Water Supply & Sewerage"),
    ("Irregular municipal tap water schedule once every five days with poor pressure", "Water Supply & Sewerage"),
    ("Broken manhole cover on main sewer line overflowing raw sewage onto road", "Water Supply & Sewerage"),
    ("Municipal water tanker not arriving on scheduled days in dry ward", "Water Supply & Sewerage"),
    ("Drinking water supply mixed with yellow rust and worms from corroded main pipe", "Water Supply & Sewerage"),
    ("Sewerage pumping station motor tripped causing sewage backup inside homes", "Water Supply & Sewerage"),
    ("Water meter box flooded and service valve leaking nonstop outside gate", "Water Supply & Sewerage"),
    ("Community borewell dry and overhead tank pipeline valve needs replacement", "Water Supply & Sewerage"),
    ("Sewage chamber choked on cross street flooding basements with dirty water", "Water Supply & Sewerage"),
    ("Excessive water bill raised despite broken water connection and zero tap flow", "Water Supply & Sewerage"),
    ("पिछले चार दिनों से वार्ड में पीने का पानी नहीं आ रहा है और पाइपलाइन फूट गई है", "Water Supply & Sewerage"),
    ("नल से गंदा और बदबूदार पानी आ रहा है सीवर लाइन का पानी मिल गया है", "Water Supply & Sewerage"),
    ("ಕುಡಿಯುವ ನೀರು ಬರುತ್ತಿಲ್ಲ ಮತ್ತು ಪೈಪ್ ಒಡೆದು ನೀರು ವ್ಯರ್ಥವಾಗುತ್ತಿದೆ", "Water Supply & Sewerage"),
    ("ನಲ್ಲಿಯಲ್ಲಿ ಕಲುಷಿತ ನೀರು ಬರುತ್ತಿದೆ ಮತ್ತು ಒಳಚರಂಡಿ ಮ್ಯಾನ್‌ಹೋಲ್ ತುಂಬಿ ಹರಿಯುತ್ತಿದೆ", "Water Supply & Sewerage"),
    ("குடிநீர் குழாய் உடைந்து அசுத்தமான நீர் கலக்கிறது", "Water Supply & Sewerage"),
    ("கடந்த நான்கு நாட்களாக குடிநீர் வரவில்லை குழாய் பழுதடைந்துள்ளது", "Water Supply & Sewerage"),
    ("త్రాగునీరు రావడం లేదు పైప్‌లైన్ పగిలిపోయింది", "Water Supply & Sewerage"),
    ("మంచినీటి సరఫరా నిలిచిపోయింది డ్రైనేజీ మురుగు నీరు కలుస్తోంది", "Water Supply & Sewerage"),
    ("পানীয় জল আসছে না এবং পাইপ ফেটে জল নষ্ট হচ্ছে", "Water Supply & Sewerage"),
    ("পাড়ার কলের জল নোংরা ও দুর্গন্ধযুক্ত আসছে, পাইপলাইন মেরামত দরকার", "Water Supply & Sewerage"),
    ("पाण्याची पाइपलाइन फुटली असून घाण पाणी येत आहे", "Water Supply & Sewerage"),
    ("paani nahi aa raha hai 3 din se pipe line tut gaya hai", "Water Supply & Sewerage"),
    ("neeru barthilla pipe odedu hogide ward office repair madi", "Water Supply & Sewerage"),

    # ==================== Roads & Public Works (32) ====================
    ("Huge deep potholes on main road causing two wheeler accidents every evening", "Roads & Public Works"),
    ("Road surface completely washed away after rain, gravel and craters everywhere", "Roads & Public Works"),
    ("Broken concrete slabs on footpath making it impossible for pedestrians and elderly", "Roads & Public Works"),
    ("Bridge expansion joint cracked and vibrating dangerously when heavy trucks pass", "Roads & Public Works"),
    ("Incomplete road digging left open trench without barricades or warning signs", "Roads & Public Works"),
    ("Waterlogging on main carriageway because roadside culvert and road slope are damaged", "Roads & Public Works"),
    ("Asphalt road full of deep craters and loose gravel causing accidents", "Roads & Public Works"),
    ("Sidewalk pavement tiles broken and road repair work left incomplete", "Roads & Public Works"),
    ("Flyover approach road sunken creating severe potholes and structural cracks", "Roads & Public Works"),
    ("Freshly tarred road crumbling within two weeks with deep ruts and gravel", "Roads & Public Works"),
    ("Pedestrian footpath concrete pavement collapsed near school compound wall", "Roads & Public Works"),
    ("Unfinished utility trench cut across main road causing vehicles to topple", "Roads & Public Works"),
    ("Bridge retaining wall cracked and road tarmac eroding during monsoon", "Roads & Public Works"),
    ("Deep sinkhole opened in the middle of arterial carriageway near circle", "Roads & Public Works"),
    ("Damaged roadside culvert slab and broken pavement blocks injuring walkers", "Roads & Public Works"),
    ("Main bazaar road needs urgent asphalt resurfacing due to large potholes", "Roads & Public Works"),
    ("Footpath slabs missing and uneven concrete pavers causing elderly falls", "Roads & Public Works"),
    ("Railway overbridge surface worn out with exposed iron rods and potholes", "Roads & Public Works"),
    ("Roadside trench dug for cable work never restored, mud and potholes remain", "Roads & Public Works"),
    ("मुख्य सड़क पर बहुत बड़े गड्ढे हो गए हैं जिससे रोज दुर्घटना हो रही है", "Roads & Public Works"),
    ("सड़क की मरम्मत अधूरी छोड़ी गई है और फुटपाथ की टाइलें टूट गई हैं", "Roads & Public Works"),
    ("ರಸ್ತೆಯಲ್ಲಿ ದೊಡ್ಡ ಗುಂಡಿಗಳು ಬಿದ್ದು ವಾಹನ ಸವಾರರಿಗೆ ಅಪಾಯವಾಗಿದೆ", "Roads & Public Works"),
    ("ಪಾದಚಾರಿ ಮಾರ್ಗದ ಕಾಂಕ್ರೀಟ್ ಸ್ಲ್ಯಾಬ್ ಮುರಿದಿದ್ದು ಸೇತುವೆ ರಸ್ತೆ ಹಾಳಾಗಿದೆ", "Roads & Public Works"),
    ("சாலையில் பெரிய பள்ளங்கள் இருப்பதால் விபத்து ஏற்படுகிறது", "Roads & Public Works"),
    ("நடைபாதை கற்கள் உடைந்து சாலை முழுவதும் குழிகளாக உள்ளது", "Roads & Public Works"),
    ("రోడ్డుపై పెద్ద గుంతలు పడి ప్రయాణం కష్టంగా ఉంది", "Roads & Public Works"),
    ("వంతెన రోడ్డు పగిలిపోయి ఫుట్‌పాత్ స్లాబ్‌లు విరిగిపోయాయి", "Roads & Public Works"),
    ("রাস্তায় বড় বড় গর্ত তৈরি হয়েছে, মেরামত দরকার", "Roads & Public Works"),
    ("ভাঙা ফুটপাত এবং রাস্তার পিচ উঠে গিয়ে গর্ত তৈরি হয়েছে", "Roads & Public Works"),
    ("रस्त्यावर मोठे खड्डे पडले असून अपघात होत आहेत", "Roads & Public Works"),
    ("sadak par bahut bada gaddha hai road repair karwaye", "Roads & Public Works"),
    ("raste tumba gundi ide tar hakisi repair madi", "Roads & Public Works"),

    # ==================== Electricity & Street Lighting (32) ====================
    ("Frequent unscheduled power cuts lasting 8 hours daily in our residential block", "Electricity & Street Lighting"),
    ("Electric transformer sparking loudly and caught fire near corner house", "Electricity & Street Lighting"),
    ("High tension live wire snapped and hanging dangerously low over the street", "Electricity & Street Lighting"),
    ("All streetlights on the stretch have been off for two weeks leaving road pitch dark", "Electricity & Street Lighting"),
    ("Leaning rusted electric pole about to collapse after heavy wind", "Electricity & Street Lighting"),
    ("Severe voltage fluctuation damaged household appliances and electric meters", "Electricity & Street Lighting"),
    ("Streetlights off for days causing total darkness and electric pole wires hanging", "Electricity & Street Lighting"),
    ("Substation power outage and sparking electric cable near apartment gate", "Electricity & Street Lighting"),
    ("Transformer oil leaking and humming loudly with risk of short circuit", "Electricity & Street Lighting"),
    ("Broken streetlight fixture and dark blind spot along main lane", "Electricity & Street Lighting"),
    ("Electric feeder tripped six times overnight causing blackout across block", "Electricity & Street Lighting"),
    ("Low voltage problem preventing lights and fans from working in evening", "Electricity & Street Lighting"),
    ("Exposed live electrical junction box unlocked on street corner", "Electricity & Street Lighting"),
    ("Wooden electric pole tilted over street after storm pulling power cables", "Electricity & Street Lighting"),
    ("LED streetlight lamps flickering and dead along entire avenue", "Electricity & Street Lighting"),
    ("Overhead electric phase wire snapped sparking near residential gate", "Electricity & Street Lighting"),
    ("Electricity supply outage for 14 hours after transformer fuse blew", "Electricity & Street Lighting"),
    ("Unstable grid voltage and burnt electricity pole cable near market", "Electricity & Street Lighting"),
    ("Faulty electricity billing meter sparking inside distribution panel", "Electricity & Street Lighting"),
    ("मोहल्ले में बिजली नहीं आ रही है और ट्रांसफार्मर जल गया है तार टूटकर गिरा है", "Electricity & Street Lighting"),
    ("स्ट्रीटलाइट महीनों से बंद है और बिजली के खंभे से करंट उतर रहा है", "Electricity & Street Lighting"),
    ("ಬೀದಿ ದೀಪಗಳು ಉರಿಯುತ್ತಿಲ್ಲ ಮತ್ತು ಟ್ರಾನ್ಸ್‌ಫಾರ್ಮರ್‌ನಲ್ಲಿ ಬೆಂಕಿ ಕಾಣಿಸಿದೆ", "Electricity & Street Lighting"),
    ("ವಿದ್ಯುತ್ ಕಡಿತ ಮತ್ತು ಕಂಬದ ತಂತಿ ತುಂಡಾಗಿ ಕೆಳಗೆ ಬಿದ್ದಿದೆ", "Electricity & Street Lighting"),
    ("தெருவிளக்கு எரியவில்லை மற்றும் மின்கம்பம் சாய்ந்து ஆபத்தாக உள்ளது", "Electricity & Street Lighting"),
    ("டிரான்ஸ்பார்மர் தீப்பிடித்து மின்சாரம் துண்டிக்கப்பட்டுள்ளது", "Electricity & Street Lighting"),
    ("వీధి దీపాలు వెలగడం లేదు మరియు ట్రాన్స్‌ఫార్మర్ కాలిపోయింది", "Electricity & Street Lighting"),
    ("కరెంట్ లేదు స్తంభం తీగ తెగి పడింది", "Electricity & Street Lighting"),
    ("বিদ্যুৎ নেই এবং পথবাতি বন্ধ হয়ে অন্ধকার হয়ে আছে", "Electricity & Street Lighting"),
    ("ট্রান্সফরমার পুড়ে গেছে ও বিদ্যুতের তার ছিঁড়ে ঝুলছে", "Electricity & Street Lighting"),
    ("वीज पुरवठा खंडित झाला असून रस्त्यावरील पथदिवे बंद आहेत", "Electricity & Street Lighting"),
    ("bijli nahi hai 2 din se transformer jal gaya hai", "Electricity & Street Lighting"),
    ("current illa street light kelasa madthilla wire cut agide", "Electricity & Street Lighting"),

    # ==================== Sanitation & Solid Waste (32) ====================
    ("Garbage collection truck has not visited our street for a week, waste piling up", "Sanitation & Solid Waste"),
    ("Overflowing municipal dustbin emitting unbearable foul smell and attracting stray dogs", "Sanitation & Solid Waste"),
    ("Stagnant open drain clogged with plastic waste causing heavy mosquito breeding", "Sanitation & Solid Waste"),
    ("Public toilet complex is choked, filthy, and has no cleaning staff", "Sanitation & Solid Waste"),
    ("Dead animal carcass lying unattended near market corner for two days", "Sanitation & Solid Waste"),
    ("Illegal dumping of commercial garbage and rotting waste in empty plot", "Sanitation & Solid Waste"),
    ("Waste bin overflowing with filth and uncollected garbage causing foul smell", "Sanitation & Solid Waste"),
    ("Open drainage clogged with trash and solid waste breeding mosquitoes", "Sanitation & Solid Waste"),
    ("Street sweepers absent for two weeks leaving dry leaves and filth piled up", "Sanitation & Solid Waste"),
    ("Rotting vegetable waste dumped behind market emitting terrible stench", "Sanitation & Solid Waste"),
    ("Stormwater gutter silted with plastic rubbish causing mosquito menace", "Sanitation & Solid Waste"),
    ("Community garbage bin damaged and scattered waste blocking alley", "Sanitation & Solid Waste"),
    ("Public lavatory uncleaned for days with choked drains and foul odor", "Sanitation & Solid Waste"),
    ("Door to door waste segregation van irregular for last ten days", "Sanitation & Solid Waste"),
    ("Biomedical and commercial trash illegally dumped near residential lane", "Sanitation & Solid Waste"),
    ("Stinking stagnant drain water overflowing due to uncleaned silt and plastic", "Sanitation & Solid Waste"),
    ("Sanitation staff not clearing overflowing community dustbins in ward", "Sanitation & Solid Waste"),
    ("Dead stray dog carcass rotting near park boundary creating health hazard", "Sanitation & Solid Waste"),
    ("Open drain never desilted before rains causing garbage blockage and flies", "Sanitation & Solid Waste"),
    ("कई दिनों से कचरा नहीं उठाया गया है नाली जाम है और बहुत बदबू आ रही है", "Sanitation & Solid Waste"),
    ("मोहल्ले का कूड़ादान भरा पड़ा है और गंदगी से मच्छर फैल रहे हैं", "Sanitation & Solid Waste"),
    ("ಕಸದ ರಾಶಿ ಬಿದ್ದಿದ್ದು ದುರ್ವಾಸನೆ ಮತ್ತು ಸೊಳ್ಳೆ ಕಾಟ ಹೆಚ್ಚಾಗಿದೆ", "Sanitation & Solid Waste"),
    ("ಚರಂಡಿ ಕಸದಿಂದ ತುಂಬಿ ಹೋಗಿದ್ದು ಸ್ವಚ್ಛತೆ ಇಲ್ಲದೆ ದುರ್ವಾಸನೆ ಬರುತ್ತಿದೆ", "Sanitation & Solid Waste"),
    ("குப்பை அள்ளப்படாமல் துர்நாற்றம் வீசுகிறது கொசு தொல்லை அதிகம்", "Sanitation & Solid Waste"),
    ("வடிகால் கழிவுகளால் அடைபட்டு பொது கழிப்பறை அசுத்தமாக உள்ளது", "Sanitation & Solid Waste"),
    ("చెత్త కుప్పలు పేరుకుపోయి దుర్వాసన వస్తోంది దోమలు పెరిగాయి", "Sanitation & Solid Waste"),
    ("డ్రైనేజీ కాలువ చెత్తతో నిండిపోయింది శుభ్రం చేయడం లేదు", "Sanitation & Solid Waste"),
    ("ময়লা আবর্জনা জমে দুর্গন্ধ ছড়াচ্ছে এবং মশা বাড়ছে", "Sanitation & Solid Waste"),
    ("নর্দমা প্লাস্টিক আবর্জনায় বন্ধ হয়ে গেছে ও পচা গন্ধ বেরোচ্ছে", "Sanitation & Solid Waste"),
    ("कचरा उचलला नसल्यामुळे गटार तुंबून दुर्गंधी पसरली आहे", "Sanitation & Solid Waste"),
    ("kachra aur naali safai nahi ho rahi hai bahut badbu aa rahi hai", "Sanitation & Solid Waste"),
    ("kasa yettilla charandi block agi smell barthide", "Sanitation & Solid Waste"),

    # ==================== Public Health & Hospitals (32) ====================
    ("Primary health center has no doctor on duty and essential fever medicines out of stock", "Public Health & Hospitals"),
    ("108 ambulance delayed by over 90 minutes during medical emergency", "Public Health & Hospitals"),
    ("Rising dengue and malaria cases in ward, urgent fogging and blood testing camp needed", "Public Health & Hospitals"),
    ("Government hospital maternity ward lacks clean beds and medical staff for patients", "Public Health & Hospitals"),
    ("Spoiled and adulterated food being sold near school causing food poisoning illness", "Public Health & Hospitals"),
    ("Vaccination clinic closed during working hours without notice to mothers", "Public Health & Hospitals"),
    ("Hospital outpatient clinic has medicine shortage and no doctor available for patients", "Public Health & Hospitals"),
    ("Dengue malaria outbreak needs medical health camp and ambulance service", "Public Health & Hospitals"),
    ("Municipal hospital blood bank and X-ray lab closed leaving emergency patients helpless", "Public Health & Hospitals"),
    ("Child immunization vaccine stock exhausted at community health center", "Public Health & Hospitals"),
    ("Doctor absent from urban primary health center for three consecutive days", "Public Health & Hospitals"),
    ("Adulterated milk and stale food causing diarrhea illness outbreak in hostel", "Public Health & Hospitals"),
    ("Government dispensary pharmacy refusing free essential diabetes medicines", "Public Health & Hospitals"),
    ("Emergency ward at taluk hospital lacks oxygen cylinders and duty nurses", "Public Health & Hospitals"),
    ("Fever testing and malaria screening camp urgently needed in slum cluster", "Public Health & Hospitals"),
    ("Ambulance helpline 108 unreachable when pregnant patient needed hospital transfer", "Public Health & Hospitals"),
    ("Expired medicines distributed at public health center pharmacy counter", "Public Health & Hospitals"),
    ("Hospital laboratory diagnostic equipment non-functional for two weeks", "Public Health & Hospitals"),
    ("Vector control fogging and dengue medical team required urgently in block", "Public Health & Hospitals"),
    ("सरकारी अस्पताल में डॉक्टर और दवाइयां उपलब्ध नहीं हैं डेंगू फैल रहा है", "Public Health & Hospitals"),
    ("स्वास्थ्य केंद्र में टीकाकरण और एम्बुलेंस सेवा समय पर नहीं मिल रही है", "Public Health & Hospitals"),
    ("ಸರ್ಕಾರಿ ಆಸ್ಪತ್ರೆಯಲ್ಲಿ ವೈದ್ಯರು ಮತ್ತು ಔಷಧಿ ಇಲ್ಲದೆ ರೋಗಿಗಳು ಪರದಾಡುತ್ತಿದ್ದಾರೆ", "Public Health & Hospitals"),
    ("ಡೆಂಗ್ಯೂ ಪ್ರಕರಣ ಹೆಚ್ಚಾಗಿದ್ದು ಆಂಬ್ಯುಲೆನ್ಸ್ ಮತ್ತು ಲಸಿಕೆ ಸೌಲಭ್ಯ ಬೇಕು", "Public Health & Hospitals"),
    ("அரசு மருத்துவமனையில் மருத்துவர் மற்றும் மருந்துகள் இல்லை", "Public Health & Hospitals"),
    ("டெங்கு காய்ச்சல் பரவுகிறது தடுப்பூசி மற்றும் ஆம்புலன்ஸ் உதவி தேவை", "Public Health & Hospitals"),
    ("ప్రభుత్వ ఆసుపత్రిలో డాక్టర్లు మరియు మందులు అందుబాటులో లేవు", "Public Health & Hospitals"),
    ("డెంగ్యూ జ్వరం పెరుగుతోంది అంబులెన్స్ మరియు టీకాలు అందుబాటులో లేవు", "Public Health & Hospitals"),
    ("সরকারি হাসপাতালে ডাক্তার ও ওষুধ নেই রোগীরা কষ্ট পাচ্ছে", "Public Health & Hospitals"),
    ("ডেঙ্গু বাড়ছে এবং হাসপাতালে রক্ত পরীক্ষা ও টিকা মিলছে না", "Public Health & Hospitals"),
    ("सरकारी रुग्णालयात डॉक्टर, औषधे आणि लसीकरण उपलब्ध नाही", "Public Health & Hospitals"),
    ("hospital mein doctor nahi hai aur dawai out of stock hai", "Public Health & Hospitals"),
    ("aspatre li doctor illa medicine kottilla ambulance late", "Public Health & Hospitals"),

    # ==================== Public Transport & Traffic (32) ====================
    ("Traffic signal at main circle malfunctioning causing severe gridlock during peak hours", "Public Transport & Traffic"),
    ("Morning city bus route cancelled without notice, commuters and students stranded", "Public Transport & Traffic"),
    ("Damaged bus shelter roof leaking and broken benches for waiting passengers", "Public Transport & Traffic"),
    ("Illegal commercial truck parking blocking entire highway lane causing traffic jam", "Public Transport & Traffic"),
    ("Missing zebra crossing and speed breaker near highway intersection creating traffic risk", "Public Transport & Traffic"),
    ("Auto rickshaw drivers overcharging and refusing meter rides outside bus station", "Public Transport & Traffic"),
    ("City bus service irregular and traffic signal junction jammed daily", "Public Transport & Traffic"),
    ("Broken bus stop shelter and faulty traffic signal causing severe traffic jam", "Public Transport & Traffic"),
    ("Traffic jam at signal crossing and city bus commuter route delayed daily", "Public Transport & Traffic"),
    ("No traffic police or working signal at highway intersection, vehicles gridlocked", "Public Transport & Traffic"),
    ("Metro feeder bus frequency reduced leaving office commuters stranded for an hour", "Public Transport & Traffic"),
    ("Traffic signal timer stuck on red causing 40 minute vehicle congestion", "Public Transport & Traffic"),
    ("Buses skipping designated city bus stop leaving elderly commuters behind", "Public Transport & Traffic"),
    ("Auto rickshaw stand blocking traffic turning lane outside railway station", "Public Transport & Traffic"),
    ("School zone needs traffic signal blinkers, speed breaker, and painted zebra crossing", "Public Transport & Traffic"),
    ("Public transport depot cancelled evening bus trips without passenger alert", "Public Transport & Traffic"),
    ("Heavy vehicle no-entry timing violated causing severe evening traffic jam", "Public Transport & Traffic"),
    ("Broken bus shelter seating and missing route timetable board at terminal", "Public Transport & Traffic"),
    ("Faulty traffic light at ring road junction causing daily vehicular gridlock", "Public Transport & Traffic"),
    ("मुख्य चौराहे का ट्रैफिक सिग्नल खराब है और बस समय पर नहीं आ रही है", "Public Transport & Traffic"),
    ("बस स्टॉप का शेड टूटा है और ऑटो वाले मनमाना किराया वसूल रहे हैं", "Public Transport & Traffic"),
    ("ಸಿಗ್ನಲ್ ಕೆಟ್ಟು ಹೋಗಿದ್ದು ಟ್ರಾಫಿಕ್ ಜಾಮ್ ಆಗಿದೆ ಬಸ್ ಬರುತ್ತಿಲ್ಲ", "Public Transport & Traffic"),
    ("ಬಸ್ ನಿಲ್ದಾಣ ಹಾಳಾಗಿದ್ದು ಆಟೋ ಚಾಲಕರು ಹೆಚ್ಚಿನ ಬಾಡಿಗೆ ಕೇಳುತ್ತಿದ್ದಾರೆ", "Public Transport & Traffic"),
    ("போக்குவரத்து சிக்னல் வேலை செய்யவில்லை பேருந்து வரவில்லை", "Public Transport & Traffic"),
    ("பேருந்து நிறுத்தம் சேதமடைந்துள்ளது ஆட்டோ கட்டணம் அதிகமாக உள்ளது", "Public Transport & Traffic"),
    ("ట్రాఫిక్ సిగ్నల్ పనిచేయడం లేదు బస్సు సమయానికి రావడం లేదు", "Public Transport & Traffic"),
    ("బస్ స్టాప్ వద్ద ఆటోలు ట్రాఫిక్ జామ్ చేస్తున్నాయి", "Public Transport & Traffic"),
    ("ট্রাফিক সিগন্যাল খারাপ এবং বাস অনিয়মিত চলছে", "Public Transport & Traffic"),
    ("বাস স্টপ ভেঙে গেছে এবং রাস্তায় তীব্র যানজট হচ্ছে", "Public Transport & Traffic"),
    ("बस सेवा वेळेवर नाही आणि चौकातील ट्रॅफिक सिग्नल बंद पडला आहे", "Public Transport & Traffic"),
    ("traffic signal kharab hai bahut jam laga hai bus nahi aa rahi", "Public Transport & Traffic"),
    ("bus barthilla signal work agthilla full traffic jam", "Public Transport & Traffic"),

    # ==================== Public Safety & Enforcement (32) ====================
    ("Footpath completely encroached by illegal stalls forcing pedestrians onto busy road", "Public Safety & Enforcement"),
    ("Repeated chain snatching and theft incidents near park gate, police patrol needed", "Public Safety & Enforcement"),
    ("Unauthorized illegal building construction violating bylaws and blocking fire engine access", "Public Safety & Enforcement"),
    ("Loudspeaker noise beyond midnight violating decibel rules, police action needed", "Public Safety & Enforcement"),
    ("Stray cattle and aggressive stray dogs attacking residents in lane, enforcement needed", "Public Safety & Enforcement"),
    ("Market CCTV security cameras non-functional raising theft and safety concerns", "Public Safety & Enforcement"),
    ("Illegal shop encroachment on sidewalk and theft crime requires police patrol", "Public Safety & Enforcement"),
    ("Public security threat with theft incidents and unauthorized construction", "Public Safety & Enforcement"),
    ("Hawkers and illegal vendors encroaching pedestrian walkway near market", "Public Safety & Enforcement"),
    ("Late night DJ loudspeaker blaring past midnight violating noise pollution norms", "Public Safety & Enforcement"),
    ("Night burglary and mobile snatching gang active, increase police patrolling", "Public Safety & Enforcement"),
    ("Illegal multi-storey construction without setback threatening neighbor building safety", "Public Safety & Enforcement"),
    ("Street harassment and unsafe conditions near college gate requiring police beat", "Public Safety & Enforcement"),
    ("Pack of aggressive stray dogs biting residents inside colony park", "Public Safety & Enforcement"),
    ("Public CCTV surveillance poles disconnected in high-crime commercial alley", "Public Safety & Enforcement"),
    ("Unauthorized commercial shed encroaching municipal park land and walkway", "Public Safety & Enforcement"),
    ("Loudspeaker noise pollution from banquet hall continuing at 1 AM", "Public Safety & Enforcement"),
    ("Two-wheeler theft surge in residential layout, urgent night police patrol requested", "Public Safety & Enforcement"),
    ("Encroachment by illegal roadside sheds blocking fire brigade entry lane", "Public Safety & Enforcement"),
    ("फुटपाथ पर अवैध अतिक्रमण है और चोरी की घटनाएं बढ़ रही हैं पुलिस गश्त चाहिए", "Public Safety & Enforcement"),
    ("रात में तेज लाउडस्पीकर शोर और अवैध निर्माण के खिलाफ पुलिस कार्रवाई करें", "Public Safety & Enforcement"),
    ("ಪಾದಚಾರಿ ಮಾರ್ಗ ಒತ್ತುವರಿಯಾಗಿದ್ದು ಕಳ್ಳತನ ಹೆಚ್ಚಾಗಿದೆ ಪೊಲೀಸ್ ಭದ್ರತೆ ಬೇಕು", "Public Safety & Enforcement"),
    ("ಅಕ್ರಮ ಕಟ್ಟಡ ನಿರ್ಮಾಣ ಮತ್ತು ಬೀದಿ ನಾಯಿಗಳ ಕಾಟ ಹೆಚ್ಚಾಗಿದೆ ಗಸ್ತು ಬೇಕು", "Public Safety & Enforcement"),
    ("நடைபாதை ஆக்கிரமிப்பு மற்றும் திருட்டு சம்பவங்கள் அதிகரித்துள்ளன", "Public Safety & Enforcement"),
    ("காவல்துறை ரோந்து இல்லை சிசிடிவி கேமராக்கள் செயல்படவில்லை", "Public Safety & Enforcement"),
    ("ఫుట్‌పాత్ ఆక్రమణ మరియు దొంగతనాలు పెరిగాయి పోలీసు గస్తీ అవసరం", "Public Safety & Enforcement"),
    ("అక్రమ నిర్మాణం మరియు సిసిటివి కెమెరాలు పనిచేయడం లేదు భద్రత కల్పించండి", "Public Safety & Enforcement"),
    ("ফুটপাত দখল হয়ে গেছে এবং চুরি বাড়ছে পুলিশ টহল দরকার", "Public Safety & Enforcement"),
    ("অবৈধ নির্মাণ ও সিসিটিভি নষ্ট থাকায় নিরাপত্তা ঝুঁকি বেড়েছে", "Public Safety & Enforcement"),
    ("पोलिस गस्त नाही आणि पदपथावर अतिक्रमण व चोरीच्या घटना वाढल्या आहेत", "Public Safety & Enforcement"),
    ("chori badh gayi hai police patrol aur cctv camera chahiye", "Public Safety & Enforcement"),
    ("footpath encroachment agide theft jasthi agide police patrol beku", "Public Safety & Enforcement"),

    # ==================== Revenue, Ration & Civic Records (32) ====================
    ("Clerk at municipal ward office demanded bribe to issue birth certificate", "Revenue, Ration & Civic Records"),
    ("Fair price ration shop dealer denying monthly rice quota and short-weighing", "Revenue, Ration & Civic Records"),
    ("Senior citizen pension stopped for three months due to biometric verification error", "Revenue, Ration & Civic Records"),
    ("Property tax assessment portal showing wrong arrears even after online payment receipt", "Revenue, Ration & Civic Records"),
    ("Delay of over four months in correcting name spelling on death certificate", "Revenue, Ration & Civic Records"),
    ("Trade license renewal application stuck without reason or status update", "Revenue, Ration & Civic Records"),
    ("Bribe demanded by office clerk for ration card and pension certificate", "Revenue, Ration & Civic Records"),
    ("PDS ration dealer refusing grain quota and demanding corruption money", "Revenue, Ration & Civic Records"),
    ("Municipal property tax portal error and birth certificate correction pending", "Revenue, Ration & Civic Records"),
    ("Trade license renewal and senior citizen pension verification delayed at office", "Revenue, Ration & Civic Records"),
    ("Land record khata mutation application pending for 6 months with revenue clerk", "Revenue, Ration & Civic Records"),
    ("Widow pension disbursement stopped after bank account seeding error at office", "Revenue, Ration & Civic Records"),
    ("Fair price PDS shop closed during distribution hours refusing subsidized grain", "Revenue, Ration & Civic Records"),
    ("Official demanding illegal corruption fee to approve building plan license", "Revenue, Ration & Civic Records"),
    ("Online birth certificate download showing wrong father name after fee payment", "Revenue, Ration & Civic Records"),
    ("Property tax receipt not updated in municipal assessment ledger", "Revenue, Ration & Civic Records"),
    ("Ration card biometric eKYC failing for elderly citizens denying food grain", "Revenue, Ration & Civic Records"),
    ("Death certificate issuance delayed beyond statutory limit at registrar desk", "Revenue, Ration & Civic Records"),
    ("Revenue inspector harassing applicant with bribe demand for income certificate", "Revenue, Ration & Civic Records"),
    ("राशन दुकान पर पूरा राशन नहीं मिल रहा और प्रमाणपत्र के लिए रिश्वत मांगी जा रही है", "Revenue, Ration & Civic Records"),
    ("वरिष्ठ नागरिक पेंशन और संपत्ति कर पोर्टल की गलती कई महीनों से लंबित है", "Revenue, Ration & Civic Records"),
    ("ಪಡಿತರ ಅಂಗಡಿಯಲ್ಲಿ ಸರಿಯಾಗಿ ಆಹಾರ ಧಾನ್ಯ ನೀಡುತ್ತಿಲ್ಲ ಮತ್ತು ಪ್ರಮಾಣಪತ್ರಕ್ಕೆ ಲಂಚ ಕೇಳುತ್ತಿದ್ದಾರೆ", "Revenue, Ration & Civic Records"),
    ("ಪಿಂಚಣಿ ವಿಳಂಬ ಮತ್ತು ಆಸ್ತಿ ತೆರಿಗೆ ಹಾಗೂ ಖಾತಾ ಪ್ರಮಾಣಪತ್ರ ತಿದ್ದುಪಡಿ ಬಾಕಿ ಇದೆ", "Revenue, Ration & Civic Records"),
    ("ரேஷன் கடையில் பொருட்கள் வழங்கவில்லை சான்றிதழுக்கு லஞ்சம் கேட்கிறார்கள்", "Revenue, Ration & Civic Records"),
    ("ஓய்வூதியம் நிறுத்தப்பட்டுள்ளது சொத்து வரி மற்றும் சான்றிதழ் தாமதம்", "Revenue, Ration & Civic Records"),
    ("రేషన్ దుకాణంలో బియ్యం ఇవ్వడం లేదు సర్టిఫికెట్ కోసం లంచం అడుగుతున్నారు", "Revenue, Ration & Civic Records"),
    ("పెన్షన్ నిలిచిపోయింది ఆస్తి పన్ను మరియు సర్టిఫికెట్ జారీ ఆలస్యం", "Revenue, Ration & Civic Records"),
    ("রেশন দোকানে সঠিক পরিমাণ মাল দিচ্ছে না এবং সার্টিফিকেটের জন্য ঘুষ চাইছে", "Revenue, Ration & Civic Records"),
    ("পেনশন বন্ধ হয়ে আছে ও সম্পত্তি কর ও জন্ম সার্টিফিকেট সংশোধন আটকে আছে", "Revenue, Ration & Civic Records"),
    ("रेशन दुकानात धान्य मिळत नाही आणि दाखल्यासाठी लाच मागितली जात आहे", "Revenue, Ration & Civic Records"),
    ("ration nahi mil raha hai clerk rishwat maang raha hai certificate ke liye", "Revenue, Ration & Civic Records"),
    ("ration shop rice kodthilla birth certificate bribe kelthidare", "Revenue, Ration & Civic Records"),
]


@dataclass
class ClassificationResult:
    category: str
    confidence: float
    department_code: str
    department_office: str
    department_desk: str
    helpline: str
    top_predictions: List[Dict[str, Any]]


class GrievanceClassifier:
    """Dual-view Multilingual BERT + subword/domain soft-voting ensemble classifier."""

    def __init__(self) -> None:
        word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
        )
        domain_feats = DomainSignalVectorizer()

        ensemble = VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(C=6.0, max_iter=1500, class_weight="balanced", random_state=42)),
                ("svc", CalibratedClassifierCV(LinearSVC(C=1.2, class_weight="balanced", random_state=42), cv=3)),
                ("cnb", ComplementNB(alpha=0.35)),
            ],
            voting="soft",
            weights=[2.0, 2.0, 1.0],
        )

        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("word_tfidf", word_tfidf),
                            ("char_tfidf", char_tfidf),
                            ("domain_signals", domain_feats),
                        ],
                        transformer_weights={"word_tfidf": 1.0, "char_tfidf": 0.8, "domain_signals": 1.35},
                    ),
                ),
                ("clf", ensemble),
            ]
        )
        self.bert_engine = get_bert_engine()
        self.bert_clf: Optional[LogisticRegression] = None
        self.bert_weight: float = 0.50
        self.bert_active_: bool = False
        self.bert_only_cv_accuracy_: float = 0.0
        self.classes_: List[str] = []
        self.cv_accuracy_: float = 0.0
        self.cv_f1_macro_: float = 0.0
        self._fit()

    def _get_dual_bert_matrix(self, raw_texts: List[str], canon_texts: List[str]) -> Optional[np.ndarray]:
        if not self.bert_engine.available:
            return None

        cache_dir = os.path.join(PROJECT_BASE_DIR, ".model_cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "training_bert_emb.npz")
        corpus_sig = hashlib.sha256(
            json.dumps({"raw": raw_texts, "canon": canon_texts, "model": self.bert_engine.model_name}, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        if os.path.exists(cache_path):
            try:
                loaded = np.load(cache_path, allow_pickle=False)
                if str(loaded["sig"]) == corpus_sig:
                    return loaded["X_dual"].astype(np.float32)
            except Exception:
                pass

        emb_raw = self.bert_engine.encode_texts(raw_texts)
        emb_canon = self.bert_engine.encode_texts(canon_texts)
        if emb_raw is None or emb_canon is None:
            return None

        dual = np.hstack([emb_raw, emb_canon])
        norms = np.linalg.norm(dual, axis=1, keepdims=True)
        X_dual = (dual / np.clip(norms, 1e-9, None)).astype(np.float32)
        try:
            np.savez_compressed(cache_path, X_dual=X_dual, sig=np.array(corpus_sig))
        except Exception:
            pass
        return X_dual

    def _encode_single_dual(self, raw_text: str, canonical_text: str) -> Optional[np.ndarray]:
        if not self.bert_engine.available:
            return None
        embs = self.bert_engine.encode_texts([raw_text, canonical_text])
        if embs is None or len(embs) != 2:
            return None
        vec = np.concatenate([embs[0], embs[1]])
        norm = float(np.linalg.norm(vec))
        return (vec / max(norm, 1e-9)).reshape(1, -1)

    def _fit(self) -> None:
        raw_texts = [text for text, _ in TRAINING_SAMPLES]
        canon_texts = [normalize_for_nlp(text).canonical_text for text in raw_texts]
        labels = np.array([label for _, label in TRAINING_SAMPLES])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        X_dual = self._get_dual_bert_matrix(raw_texts, canon_texts)

        if X_dual is not None:
            canon_arr = np.array(canon_texts)
            oof_bert: List[np.ndarray] = []
            oof_lex: List[np.ndarray] = []
            oof_true: List[np.ndarray] = []
            fold_classes: Optional[np.ndarray] = None

            for tr_idx, va_idx in skf.split(canon_arr, labels):
                b_clf = LogisticRegression(C=12.0, max_iter=2000, class_weight="balanced", random_state=42)
                b_clf.fit(X_dual[tr_idx], labels[tr_idx])
                oof_bert.append(b_clf.predict_proba(X_dual[va_idx]))

                self.pipeline.fit(canon_arr[tr_idx].tolist(), labels[tr_idx])
                oof_lex.append(self.pipeline.predict_proba(canon_arr[va_idx].tolist()))
                oof_true.append(labels[va_idx])
                fold_classes = b_clf.classes_

            assert fold_classes is not None
            probs_b = np.vstack(oof_bert)
            probs_l = np.vstack(oof_lex)
            y_true = np.concatenate(oof_true)
            probs_fused = self.bert_weight * probs_b + (1.0 - self.bert_weight) * probs_l

            preds_b = fold_classes[np.argmax(probs_b, axis=1)]
            preds_fused = fold_classes[np.argmax(probs_fused, axis=1)]
            self.bert_only_cv_accuracy_ = round(float(accuracy_score(y_true, preds_b)), 4)
            self.cv_accuracy_ = round(float(accuracy_score(y_true, preds_fused)), 4)
            self.cv_f1_macro_ = round(float(f1_score(y_true, preds_fused, average="macro")), 4)

            self.bert_clf = LogisticRegression(C=12.0, max_iter=2000, class_weight="balanced", random_state=42)
            self.bert_clf.fit(X_dual, labels)
            self.pipeline.fit(canon_texts, labels)
            self.bert_active_ = True
        else:
            acc_scores = cross_val_score(self.pipeline, canon_texts, labels, cv=skf, scoring="accuracy")
            f1_scores = cross_val_score(self.pipeline, canon_texts, labels, cv=skf, scoring="f1_macro")
            self.cv_accuracy_ = round(float(np.mean(acc_scores)), 4)
            self.cv_f1_macro_ = round(float(np.mean(f1_scores)), 4)
            self.pipeline.fit(canon_texts, labels)
            self.bert_active_ = False

        self.classes_ = list(self.pipeline.classes_)

    def predict(self, canonical_text: str, raw_text: Optional[str] = None) -> ClassificationResult:
        """Classify grievance text via Multilingual BERT + hybrid ensemble and return routing details."""
        lex_probs = self.pipeline.predict_proba([canonical_text])[0]
        probs = lex_probs

        if self.bert_active_ and self.bert_clf is not None:
            dual_vec = self._encode_single_dual((raw_text or canonical_text).strip(), canonical_text)
            if dual_vec is not None:
                bert_probs = self.bert_clf.predict_proba(dual_vec)[0]
                probs = self.bert_weight * bert_probs + (1.0 - self.bert_weight) * lex_probs

        ranked_idx = np.argsort(probs)[::-1]

        best_idx = int(ranked_idx[0])
        best_label = self.classes_[best_idx]
        best_conf = round(float(probs[best_idx]), 3)

        top_predictions = [
            {
                "category": self.classes_[int(i)],
                "confidence": round(float(probs[int(i)]), 3),
                "department_code": DEPARTMENTS[self.classes_[int(i)]]["code"],
            }
            for i in ranked_idx[:3]
        ]

        dept = DEPARTMENTS[best_label]
        return ClassificationResult(
            category=best_label,
            confidence=best_conf,
            department_code=dept["code"],
            department_office=dept["office"],
            department_desk=dept["desk"],
            helpline=dept["helpline"],
            top_predictions=top_predictions,
        )

    def get_model_summary(self) -> Dict[str, Any]:
        return {
            "algorithm": (
                "Dual-View Multilingual BERT (paraphrase-multilingual-MiniLM-L12-v2) + Subword/Domain Hybrid Ensemble"
                if self.bert_active_
                else "FeatureUnion(Word TF-IDF + Char-wb TF-IDF + Domain Signals) + VotingEnsemble"
            ),
            "bert_active": self.bert_active_,
            "bert_model": self.bert_engine.model_name if self.bert_active_ else None,
            "bert_only_cv_accuracy": self.bert_only_cv_accuracy_,
            "training_samples": len(TRAINING_SAMPLES),
            "num_departments": len(self.classes_),
            "cv_5fold_accuracy": self.cv_accuracy_,
            "cv_5fold_f1_macro": self.cv_f1_macro_,
            "departments": [
                {"name": name, **info} for name, info in DEPARTMENTS.items()
            ],
        }
