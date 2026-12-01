"""Scikit-learn text classification and government department routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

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

# Curated training corpus (English + regional languages) for department classification
TRAINING_SAMPLES: List[Tuple[str, str]] = [
    # Water Supply & Sewerage
    ("No drinking water supply in our lane for 4 days, overhead tank valve is broken", "Water Supply & Sewerage"),
    ("Main drinking water pipeline burst near junction, thousands of liters wasting on street", "Water Supply & Sewerage"),
    ("Tap water coming muddy and contaminated with sewage smell since yesterday morning", "Water Supply & Sewerage"),
    ("Low water pressure in upper floors and borewell motor pump has stopped working", "Water Supply & Sewerage"),
    ("Sewage water overflowing from open manhole into residential ground floor", "Water Supply & Sewerage"),
    ("Sewerage line blocked and dirty water entering drinking water sump", "Water Supply & Sewerage"),
    ("पिछले चार दिनों से वार्ड में पीने का पानी नहीं आ रहा है और पाइपलाइन फूट गई है", "Water Supply & Sewerage"),
    ("कुಡಿಯುವ ನೀರು ಬರುತ್ತಿಲ್ಲ ಮತ್ತು ಪೈಪ್ ಒಡೆದು ನೀರು ವ್ಯರ್ಥವಾಗುತ್ತಿದೆ", "Water Supply & Sewerage"),
    ("குடிநீர் குழாய் உடைந்து அசுத்தமான நீர் கலக்கிறது", "Water Supply & Sewerage"),
    ("త్రాగునీరు రావడం లేదు పైప్‌లైన్ పగిలిపోయింది", "Water Supply & Sewerage"),
    ("পানীয় জল আসছে না এবং পাইপ ফেটে জল নষ্ট হচ্ছে", "Water Supply & Sewerage"),
    ("पाण्याची पाइपलाइन फुटली असून घाण पाणी येत आहे", "Water Supply & Sewerage"),
    ("Tap water has foul smell and zero water supply in residential apartments for 3 days", "Water Supply & Sewerage"),
    ("Borewell pump motor damaged and overhead water tank leaking continuously", "Water Supply & Sewerage"),
    ("paani nahi aa raha hai 3 din se pipe line tut gaya hai", "Water Supply & Sewerage"),

    # Roads & Public Works
    ("Huge deep potholes on main road causing two wheeler accidents every evening", "Roads & Public Works"),
    ("Road surface completely washed away after rain, gravel and craters everywhere", "Roads & Public Works"),
    ("Broken concrete slabs on footpath making it impossible for pedestrians and elderly", "Roads & Public Works"),
    ("Bridge expansion joint cracked and vibrating dangerously when heavy trucks pass", "Roads & Public Works"),
    ("Incomplete road digging left open trench without barricades or warning signs", "Roads & Public Works"),
    ("Waterlogging on main carriageway because roadside culvert and road slope are damaged", "Roads & Public Works"),
    ("मुख्य सड़क पर बहुत बड़े गड्ढे हो गए हैं जिससे रोज दुर्घटना हो रही है", "Roads & Public Works"),
    ("ರಸ್ತೆಯಲ್ಲಿ ದೊಡ್ಡ ಗುಂಡಿಗಳು ಬಿದ್ದು ವಾಹನ ಸವಾರರಿಗೆ ಅಪಾಯವಾಗಿದೆ", "Roads & Public Works"),
    ("சாலையில் பெரிய பள்ளங்கள் இருப்பதால் விபத்து ஏற்படுகிறது", "Roads & Public Works"),
    ("రోడ్డుపై పెద్ద గుంతలు పడి ప్రయాణం కష్టంగా ఉంది", "Roads & Public Works"),
    ("রাস্তায় বড় বড় গর্ত তৈরি হয়েছে, মেরামত দরকার", "Roads & Public Works"),
    ("रस्त्यावर मोठे खड्डे पडले असून अपघात होत आहेत", "Roads & Public Works"),
    ("Asphalt road full of deep craters and loose gravel causing accidents", "Roads & Public Works"),
    ("sadak par bahut bada gaddha hai repair karwaye", "Roads & Public Works"),
    ("Sidewalk pavement tiles broken and road repair work left incomplete", "Roads & Public Works"),

    # Electricity & Street Lighting
    ("Frequent unscheduled power cuts lasting 8 hours daily in our residential block", "Electricity & Street Lighting"),
    ("Electric transformer sparking loudly and caught fire near corner house", "Electricity & Street Lighting"),
    ("High tension live wire snapped and hanging dangerously low over the street", "Electricity & Street Lighting"),
    ("All streetlights on the stretch have been off for two weeks leaving road pitch dark", "Electricity & Street Lighting"),
    ("Leaning rusted electric pole about to collapse after heavy wind", "Electricity & Public Works" if False else "Electricity & Street Lighting"),
    ("Severe voltage fluctuation damaged household refrigerators and water pumps", "Electricity & Street Lighting"),
    ("मोहल्ले में बिजली नहीं आ रही है और ट्रांसफार्मर जल गया है तार टूटकर गिरा है", "Electricity & Street Lighting"),
    ("ಬೀದಿ ದೀಪಗಳು ಉರಿಯುತ್ತಿಲ್ಲ ಮತ್ತು ಟ್ರಾನ್ಸ್‌ಫಾರ್ಮರ್‌ನಲ್ಲಿ ಬೆಂಕಿ ಕಾಣಿಸಿದೆ", "Electricity & Street Lighting"),
    ("தெருவிளக்கு எரியவில்லை மற்றும் மின்கம்பம் சாய்ந்து ஆபத்தாக உள்ளது", "Electricity & Street Lighting"),
    ("వీధి దీపాలు వెలగడం లేదు మరియు ట్రాన్స్‌ఫార్మర్ కాలిపోయింది", "Electricity & Street Lighting"),
    ("বিদ্যুৎ নেই এবং পথবাতি বন্ধ হয়ে অন্ধকার হয়ে আছে", "Electricity & Street Lighting"),
    ("वीज पुरवठा खंडित झाला असून रस्त्यावरील दिवे बंद आहेत", "Electricity & Street Lighting"),
    ("Streetlights off for days causing total darkness and electric pole wires hanging", "Electricity & Street Lighting"),
    ("bijli nahi hai 2 din se transformer kharab ho gaya hai", "Electricity & Street Lighting"),
    ("Substation power outage and sparking electric cable near apartment gate", "Electricity & Street Lighting"),

    # Sanitation & Solid Waste
    ("Garbage collection truck has not visited our street for a week, waste piling up", "Sanitation & Solid Waste"),
    ("Overflowing municipal dustbin emitting unbearable foul smell and attracting stray dogs", "Sanitation & Solid Waste"),
    ("Stagnant open drain clogged with plastic waste causing heavy mosquito breeding", "Sanitation & Solid Waste"),
    ("Public toilet near bus stand is choked, filthy, and has no cleaning staff", "Sanitation & Solid Waste"),
    ("Dead animal carcass lying unattended near market corner for two days", "Sanitation & Solid Waste"),
    ("Illegal dumping of commercial waste and debris in empty neighborhood plot", "Sanitation & Solid Waste"),
    ("कई दिनों से कचरा नहीं उठाया गया है नाली जाम है और बहुत बदबू आ रही है", "Sanitation & Solid Waste"),
    ("ಕಸದ ರಾಶಿ ಬಿದ್ದಿದ್ದು ದುರ್ವಾಸನೆ ಮತ್ತು ಸೊಳ್ಳೆ ಕಾಟ ಹೆಚ್ಚಾಗಿದೆ", "Sanitation & Solid Waste"),
    ("குப்பை அள்ளப்படாமல் துர்நாற்றம் வீசுகிறது கொசு தொல்லை அதிகம்", "Sanitation & Solid Waste"),
    ("చెత్త కుప్పలు పేరుకుపోయి దుర్వాసన వస్తోంది దోమలు పెరిగాయి", "Sanitation & Solid Waste"),
    ("ময়লা আবর্জনা জমে দুর্গন্ধ ছড়াচ্ছে এবং মশা বাড়ছে", "Sanitation & Solid Waste"),
    ("कचरा उचलला नसल्यामुळे गटार तुंबून दुर्गंधी पसरली आहे", "Sanitation & Solid Waste"),
    ("Waste bin overflowing with filth and uncollected garbage causing foul smell", "Sanitation & Solid Waste"),
    ("kachra aur naali safai nahi ho rahi hai bahut badbu aa rahi hai", "Sanitation & Solid Waste"),
    ("Open drainage clogged with trash and solid waste breeding mosquitoes", "Sanitation & Solid Waste"),

    # Public Health & Hospitals
    ("Primary health center has no doctor on duty and essential fever medicines out of stock", "Public Health & Hospitals"),
    ("108 ambulance delayed by over 90 minutes during medical emergency", "Public Health & Hospitals"),
    ("Rising dengue and malaria cases in ward, urgent fogging and blood testing camp needed", "Public Health & Hospitals"),
    ("Government hospital maternity ward lacks clean beds and drinking water for patients", "Public Health & Hospitals"),
    ("Spoiled and adulterated food being sold near school gate causing food poisoning", "Public Health & Hospitals"),
    ("Vaccination clinic closed during working hours without notice to parents", "Public Health & Hospitals"),
    ("सरकारी अस्पताल में डॉक्टर और दवाइयां उपलब्ध नहीं हैं डेंगू फैल रहा है", "Public Health & Hospitals"),
    ("ಸರ್ಕಾರಿ ಆಸ್ಪತ್ರೆಯಲ್ಲಿ ವೈದ್ಯರು ಮತ್ತು ಔಷಧಿ ಇಲ್ಲದೆ ರೋಗಿಗಳು ಪರದಾಡುತ್ತಿದ್ದಾರೆ", "Public Health & Hospitals"),
    ("அரசு மருத்துவமனையில் மருத்துவர் மற்றும் மருந்துகள் இல்லை", "Public Health & Hospitals"),
    ("ప్రభుత్వ ఆసుపత్రిలో డాక్టర్లు మరియు మందులు అందుబాటులో లేవు", "Public Health & Hospitals"),
    ("সরকারি হাসপাতালে ডাক্তার ও ওষুধ নেই রোগীরা কষ্ট পাচ্ছে", "Public Health & Hospitals"),
    ("सरकारी रुग्णालयात डॉक्टर आणि औषधे उपलब्ध नाहीत डेंग्यू वाढला आहे", "Public Health & Hospitals"),
    ("Hospital outpatient clinic has medicine shortage and no doctor available for patients", "Public Health & Hospitals"),
    ("Dengue malaria outbreak needs medical health camp and ambulance service", "Public Health & Hospitals"),

    # Public Transport & Traffic
    ("Traffic signal at main circle malfunctioning causing severe gridlock during peak hours", "Public Transport & Traffic"),
    ("Morning city bus route cancelled without notice, office goers and students stranded", "Public Transport & Traffic"),
    ("Damaged bus shelter roof leaking and broken benches for commuters", "Public Transport & Traffic"),
    ("Illegal commercial truck parking blocking entire left lane near railway crossing", "Public Transport & Traffic"),
    ("Missing zebra crossing and speed breaker outside school creating accident risk", "Public Transport & Traffic"),
    ("Auto rickshaw overcharging and refusing short distance rides at station stand", "Public Transport & Traffic"),
    ("मुख्य चौराहे का ट्रैफिक सिग्नल खराब है और बस समय पर नहीं आ रही है", "Public Transport & Traffic"),
    ("ಸಿಗ್ನಲ್ ಕೆಟ್ಟು ಹೋಗಿದ್ದು ಟ್ರಾಫಿಕ್ ಜಾಮ್ ಆಗಿದೆ ಬಸ್ ಬರುತ್ತಿಲ್ಲ", "Public Transport & Traffic"),
    ("போக்குவரத்து சிக்னல் வேலை செய்யவில்லை பேருந்து வரவில்லை", "Public Transport & Traffic"),
    ("ట్రాఫిక్ సిగ్నల్ పనిచేయడం లేదు బస్సు సమయానికి రావడం లేదు", "Public Transport & Traffic"),
    ("ট্রাফিক সিগন্যাল খারাপ এবং বাস অনিয়মিত চলছে", "Public Transport & Traffic"),
    ("बस सेवा वेळेवर नाही आणि चौकातील ट्रॅफिक सिग्नल बंद पडला आहे", "Public Transport & Traffic"),
    ("City bus service irregular and traffic signal junction jammed daily", "Public Transport & Traffic"),
    ("Broken bus stop shelter and faulty traffic signal causing severe traffic jam", "Public Transport & Traffic"),
    ("Traffic jam at signal crossing and city bus commuter route delayed daily", "Public Transport & Traffic"),
    ("No traffic police or working signal at highway intersection, vehicles gridlocked", "Public Transport & Traffic"),

    # Public Safety & Enforcement
    ("Footpath completely encroached by illegal stalls forcing pedestrians onto busy road", "Public Safety & Enforcement"),
    ("Repeated chain snatching and theft incidents near dark park gate, police patrol needed", "Public Safety & Enforcement"),
    ("Unauthorized construction blocking fire engine access and residential ventilation", "Public Safety & Enforcement"),
    ("Loudspeaker noise beyond midnight violating permissible decibel limits near hospital", "Public Safety & Enforcement"),
    ("Stray cattle and aggressive dogs chasing schoolchildren in residential lane", "Public Safety & Enforcement"),
    ("CCTV cameras at market intersection non-functional raising security concerns", "Public Safety & Enforcement"),
    ("फुटपाथ पर अवैध अतिक्रमण है और चोरी की घटनाएं बढ़ रही हैं पुलिस गश्त चाहिए", "Public Safety & Enforcement"),
    ("ಪಾದಚಾರಿ ಮಾರ್ಗ ಒತ್ತುವರಿಯಾಗಿದ್ದು ಕಳ್ಳತನ ಹೆಚ್ಚಾಗಿದೆ ಪೊಲೀಸ್ ಭದ್ರತೆ ಬೇಕು", "Public Safety & Enforcement"),
    ("நடைபாதை ஆக்கிரமிப்பு மற்றும் திருட்டு சம்பவங்கள் அதிகரித்துள்ளன", "Public Safety & Enforcement"),
    ("ఫుట్‌పాత్ ఆక్రమణ మరియు దొంగతనాలు పెరిగాయి పోలీసు గస్తీ అవసరం", "Public Safety & Enforcement"),
    ("ফুটপাত দখল হয়ে গেছে এবং চুরি বাড়ছে পুলিশ টহল দরকার", "Public Safety & Enforcement"),
    ("पोलिस गस्त नाही आणि पदपथावर अतिक्रमण व चोरीच्या घटना वाढल्या आहेत", "Public Safety & Enforcement"),
    ("Illegal shop encroachment on sidewalk and theft crime requires police patrol", "Public Safety & Enforcement"),
    ("Public security threat with theft incidents and unauthorized construction", "Public Safety & Enforcement"),

    # Revenue, Ration & Civic Records
    ("Clerk at municipal ward office demanded bribe to issue birth certificate", "Revenue, Ration & Civic Records"),
    ("Fair price ration shop dealer denying monthly rice quota and short-weighing", "Revenue, Ration & Civic Records"),
    ("Senior citizen pension stopped for three months due to biometric verification error", "Revenue, Ration & Civic Records"),
    ("Property tax assessment portal showing wrong arrears even after online payment receipt", "Revenue, Ration & Civic Records"),
    ("Delay of over four months in correcting name spelling on death certificate", "Revenue, Ration & Civic Records"),
    ("Trade license renewal application stuck without reason or status update", "Revenue, Ration & Civic Records"),
    ("राशन दुकान पर पूरा राशन नहीं मिल रहा और प्रमाणपत्र के लिए रिश्वत मांगी जा रही है", "Revenue, Ration & Civic Records"),
    ("ಪಡಿತರ ಅಂಗಡಿಯಲ್ಲಿ ಸರಿಯಾಗಿ ಆಹಾರ ಧಾನ್ಯ ನೀಡುತ್ತಿಲ್ಲ ಮತ್ತು ಪ್ರಮಾಣಪತ್ರಕ್ಕೆ ಲಂಚ ಕೇಳುತ್ತಿದ್ದಾರೆ", "Revenue, Ration & Civic Records"),
    ("ரேஷன் கடையில் பொருட்கள் வழங்கவில்லை சான்றிதழுக்கு லஞ்சம் கேட்கிறார்கள்", "Revenue, Ration & Civic Records"),
    ("రేషన్ దుకాణంలో బియ్యం ఇవ్వడం లేదు సర్టిఫికెట్ కోసం లంచం అడుగుతున్నారు", "Revenue, Ration & Civic Records"),
    ("রেশন দোকানে সঠিক পরিমাণ মাল দিচ্ছে না এবং সার্টিফিকেটের জন্য ঘুষ চাইছে", "Revenue, Ration & Civic Records"),
    ("रेशन दुकानात धान्य मिळत नाही आणि दाखल्यासाठी लाच मागितली जात आहे", "Revenue, Ration & Civic Records"),
    ("Bribe demanded by office clerk for ration card and pension certificate", "Revenue, Ration & Civic Records"),
    ("PDS ration dealer refusing grain quota and demanding corruption money", "Revenue, Ration & Civic Records"),
    ("Municipal property tax portal error and birth certificate correction pending", "Revenue, Ration & Civic Records"),
    ("Trade license renewal and senior citizen pension verification delayed at office", "Revenue, Ration & Civic Records"),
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
    """TF-IDF + LogisticRegression department & category classifier."""

    def __init__(self) -> None:
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                            ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(C=6.0, max_iter=1000, class_weight="balanced", random_state=42),
                ),
            ]
        )
        self.classes_: List[str] = []
        self.cv_accuracy_: float = 0.0
        self.cv_f1_macro_: float = 0.0
        self._fit()

    def _fit(self) -> None:
        texts = [normalize_for_nlp(text).canonical_text for text, _ in TRAINING_SAMPLES]
        labels = [label for _, label in TRAINING_SAMPLES]

        # Evaluate with 5-fold stratified CV so metrics are honest and observed
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        acc_scores = cross_val_score(self.pipeline, texts, labels, cv=skf, scoring="accuracy")
        f1_scores = cross_val_score(self.pipeline, texts, labels, cv=skf, scoring="f1_macro")
        self.cv_accuracy_ = round(float(np.mean(acc_scores)), 3)
        self.cv_f1_macro_ = round(float(np.mean(f1_scores)), 3)

        # Fit final model on full curated corpus
        self.pipeline.fit(texts, labels)
        self.classes_ = list(self.pipeline.classes_)

    def predict(self, canonical_text: str) -> ClassificationResult:
        """Classify normalized grievance text and return routing details."""
        probs = self.pipeline.predict_proba([canonical_text])[0]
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
            "algorithm": "FeatureUnion(Word TF-IDF 1-2gram + Char-wb TF-IDF 3-5gram) + LogisticRegression",
            "training_samples": len(TRAINING_SAMPLES),
            "num_departments": len(self.classes_),
            "cv_5fold_accuracy": self.cv_accuracy_,
            "cv_5fold_f1_macro": self.cv_f1_macro_,
            "departments": [
                {"name": name, **info} for name, info in DEPARTMENTS.items()
            ],
        }
