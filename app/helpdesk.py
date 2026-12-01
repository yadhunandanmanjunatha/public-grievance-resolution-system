"""Stateful, knowledgeable multilingual Citizen Helpdesk (Sahayata Desk)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .database import GrievanceRepository
from .nlp.classifier import DEPARTMENTS
from .nlp.languages import detect_language
from .nlp.pipeline import GrievanceNLPAnalyzer


GREETING_WORDS = {
    "hi", "hello", "hey", "namaste", "namaskara", "vanakkam", "namaskar",
    "help", "start", "menu", "नमस्ते", "मदद", "ನಮಸ್ಕಾರ", "ಸಹಾಯ",
    "வணக்கம்", "உதவி", "నమస్కారం", "సహాయం", "নমস্কার", "সাহায্য",
}

CHAT_STRINGS: Dict[str, Dict[str, str]] = {
    "en": {
        "greeting": (
            "Welcome to the Official Citizen Helpdesk ({total} grievances tracked, {open_cnt} active).\n"
            "I can assist you directly with:\n"
            "• Status & Updates: Send a Reference ID (e.g., GRV-2026-0001), phone number, name, or locality\n"
            "• Live Escalation: Say 'Escalate GRV-2026-0005' to forward an unresolved case to the Appellate Authority\n"
            "• Issue Routing: Describe any civic problem in English or regional languages to identify the department & helpline\n"
            "• Portal Rules: Ask about SLA timelines, Appellate levels, duplicate merging, photo/GPS upload, or department checklists."
        ),
        "not_found": "No grievance record matched '{query}'. Verify the Reference ID (format: GRV-2026-0001) or search by locality/name.",
        "status_header": "Live Status — {ref_id}",
        "lbl_status": "Status",
        "lbl_dept": "Department",
        "lbl_priority": "Priority / SLA",
        "lbl_officer": "Assigned Officer",
        "lbl_authority": "Authority Level",
        "lbl_remarks": "Latest Remarks",
        "lbl_updates": "Recent Updates",
        "pending_officer": "Auto-dispatch pending",
        "default_remarks": "Under active review by field division.",
        "escalate_ok": "Grievance {ref_id} has been escalated to {authority}. High-priority notification has been logged for departmental action.",
        "escalate_resolved": "Grievance {ref_id} is already marked Resolved. If the work is unsatisfactory, open its docket and submit feedback (rating 1–2) to reopen it.",
        "search_header": "Matching Grievances Found ({cnt}):",
        "updates_header": "Latest Citizen Grievance Updates:",
        "no_updates": "No recent notifications found for that query.",
        "appellate_guide": (
            "Three-Tier Grievance Redressal & Appellate Hierarchy:\n"
            "• Level 0 — Designated Officer: Initial field engineer / ward inspector assigned immediately at registration.\n"
            "• Level 1 — First Appellate Authority: Executive Engineer / Zonal Head (auto-escalated if SLA expires or requested).\n"
            "• Level 2 — Second Appellate Authority: Chief Engineer / Additional Commissioner for final oversight."
        ),
        "dup_guide": (
            "How Duplicate Consolidation Works:\n"
            "When multiple citizens report the same issue (matched across regional languages, locality, GPS coordinates, or site photos), "
            "reports are linked together. Each additional report raises the issue's urgency score so multi-citizen problems get fixed faster, "
            "and every reporter receives resolution updates automatically."
        ),
        "checklist_guide": (
            "Recommended Details & Photo Checklist:\n"
            "• Water/Sewer: Mention street/valve, duration of no supply/leakage, and upload a photo of the pipe or water quality.\n"
            "• Roads/Potholes: Share GPS coordinates or landmark and a wide-angle photo showing traffic impact.\n"
            "• Electricity: Note pole/transformer number and whether wires are sparking (4h Critical SLA).\n"
            "• Revenue/Ration: Include your application/ration card reference number."
        ),
        "sla_reply": (
            "Citizen Charter SLA Standards:\n"
            "• Critical (4 Hours): Live electric wires, fire/sparking, sewage in drinking water, medical emergencies, bribery.\n"
            "• High (24 Hours): Prolonged water/power cuts, blocked drains, uncollected waste, dangerous potholes.\n"
            "• Medium (72 Hours): Streetlight maintenance, footpath repairs, irregular bus services.\n"
            "• Low (120 Hours): Routine civic inspections and certificate corrections."
        ),
        "helpline_intro": "Official Department Helplines (Central Toll-Free Desk: 1902 / 1533):",
        "upload_guide": (
            "Submission, Photo & GPS Location Guidelines:\n"
            "• Photo Validation: Attach up to 4 site photos (JPEG/PNG/WebP, max 5 MB). Our system verifies sharpness, reads camera GPS EXIF if available, and checks category alignment.\n"
            "• GPS Location: Click 'Use Current GPS Location' in Section B for exact field dispatch.\n"
            "• Languages: English, Hindi, Kannada, Tamil, Telugu, Marathi, and Bengali."
        ),
        "stats_reply": (
            "Live Portal Summary:\n"
            "• Total Tracked: {total} | Active Queue: {open_cnt} | Resolved: {resolved_cnt}\n"
            "• Critical (4h SLA): {crit_cnt} | SLA Overdue: {overdue_cnt} | Consolidated Duplicates: {dup_cnt}"
        ),
        "status_prompt": "Share a Reference ID (e.g., GRV-2026-0001), citizen name, phone number, or locality to look up status.",
        "triage_header": "Department Routing Assessment ({lang_name}):",
        "triage_dept": "Responsible Department",
        "triage_helpline": "Direct Helpline",
        "triage_sla": "Estimated Priority",
        "triage_loc": "Identified Location",
        "triage_dup": "Similar Active Report",
        "triage_cta": "Click below to pre-fill the official grievance form with these details.",
        "btn_prefill": "Pre-fill Grievance Form",
        "btn_inspect": "Inspect {ref_id}",
        "btn_escalate": "Escalate {ref_id}",
        "btn_file": "Lodge Grievance",
        "btn_charter": "Citizen Charter & Helplines",
        "btn_queue": "Open Grievance Register",
        "fallback": "Ask me to check any Reference ID (GRV-2026-0001), search by locality/phone, escalate an overdue case, check SLA rules, or describe your problem in your language.",
    },
    "hi": {
        "greeting": (
            "आधिकारिक नागरिक सहायता डेस्क में आपका स्वागत है ({total} शिकायतें दर्ज, {open_cnt} सक्रिय)।\n"
            "मैं आपकी इन कार्यों में सहायता कर सकता हूँ:\n"
            "• स्थिति और अपडेट: संदर्भ संख्या (GRV-2026-0001), फोन नंबर, नाम या मोहल्ला लिखें\n"
            "• त्वरित एस्केलेशन: लंबित शिकायत आगे बढ़ाने के लिए 'Escalate GRV-2026-0005' लिखें\n"
            "• विभाग मार्गदर्शन: अपनी समस्या लिखें — सही विभाग, हेल्पलाइन और SLA जानें\n"
            "• नियम और चेकलिस्ट: SLA समय-सीमा, अपीलीय स्तर, फोटो/GPS अपलोड के बारे में पूछें।"
        ),
        "not_found": "'{query}' से संबंधित कोई शिकायत नहीं मिली। कृपया सही संदर्भ संख्या (जैसे GRV-2026-0001) या स्थान जांचें।",
        "status_header": "लाइव शिकायत स्थिति — {ref_id}",
        "lbl_status": "स्थिति",
        "lbl_dept": "विभाग",
        "lbl_priority": "प्राथमिकता / SLA",
        "lbl_officer": "नियुक्त अधिकारी",
        "lbl_authority": "अपीलीय स्तर",
        "lbl_remarks": "नवीनतम टिप्पणी",
        "lbl_updates": "ताजा अपडेट",
        "pending_officer": "अधिकारी नियुक्ति प्रक्रियाधीन",
        "default_remarks": "संबंधित विभाग द्वारा जांच जारी है।",
        "escalate_ok": "शिकायत {ref_id} को {authority} के पास आगे बढ़ा दिया गया है। त्वरित कार्रवाई हेतु सूचना दर्ज कर ली गई है।",
        "escalate_resolved": "शिकायत {ref_id} पहले ही निस्तारित है। असंतुष्ट होने पर रिकॉर्ड खोलकर फीडबैक (रेटिंग 1-2) से पुनः खोलें।",
        "search_header": "मिलती-जुलती शिकायतें ({cnt}):",
        "updates_header": "नागरिक शिकायत अपडेट:",
        "no_updates": "इस खोज के लिए कोई नया अपडेट नहीं मिला।",
        "appellate_guide": (
            "त्रि-स्तरीय शिकायत निवारण एवं अपीलीय प्रणाली:\n"
            "• स्तर 0 — नामित अधिकारी: पंजीकरण पर तुरंत वार्ड/फील्ड इंजीनियर की नियुक्ति।\n"
            "• स्तर 1 — प्रथम अपीलीय प्राधिकारी: कार्यपालन अभियंता / जोनल प्रमुख (SLA अवधि पार होने पर स्वतः प्रेषित)।\n"
            "• स्तर 2 — द्वितीय अपीलीय प्राधिकारी: मुख्य अभियंता / अपर आयुक्त।"
        ),
        "dup_guide": (
            "समान शिकायत एकीकरण नियम:\n"
            "जब कई नागरिक एक ही समस्या (विभिन्न भाषाओं, GPS या फोटो द्वारा मिलान) की रिपोर्ट करते हैं, तो शिकायतें जुड़ जाती हैं और प्राथमिकता बढ़ जाती है। समाधान होने पर सभी शिकायतकर्ताओं को अपडेट मिलता है।"
        ),
        "checklist_guide": (
            "शिकायत हेतु उपयोगी विवरण:\n"
            "• पानी/सीवर: सड़क/वाल्व और समस्या के दिन लिखें, पाइप या गंदे पानी की फोटो लगाएं।\n"
            "• सड़क/गड्ढे: GPS लोकेशन जोड़ें और सड़क की स्पष्ट फोटो लगाएं।\n"
            "• बिजली: खंभे/ट्रांसफार्मर का स्थान लिखें (खुले तार पर 4 घंटे का Critical SLA)।"
        ),
        "sla_reply": (
            "नागरिक चार्टर SLA समय-सीमा:\n"
            "• अति-आवश्यक (4 घंटे): बिजली का खुला तार/आग, दूषित पेयजल, अस्पताल आपातकाल, रिश्वत।\n"
            "• उच्च (24 घंटे): पानी/बिजली संकट, जाम नाली, कचरा, खतरनाक गड्ढे।\n"
            "• मध्यम (72 घंटे): स्ट्रीटलाइट, फुटपाथ, बस सेवा।\n"
            "• सामान्य (120 घंटे): सामान्य नगर रखरखाव।"
        ),
        "helpline_intro": "विभाग हेल्पलाइन नंबर (केंद्रीय टोल-फ्री: 1902 / 1533):",
        "upload_guide": (
            "फोटो एवं GPS लोकेशन निर्देश:\n"
            "• फोटो: अनुभाग ग में 4 फोटो (JPEG/PNG/WebP) जोड़ें। सिस्टम फोटो की स्पष्टता और GPS EXIF स्वतः जांचता है।\n"
            "• GPS: सटीक लोकेशन के लिए 'वर्तमान GPS लोकेशन जोड़ें' बटन दबाएं।"
        ),
        "stats_reply": "लाइव पोर्टल सारांश: कुल {total} | सक्रिय {open_cnt} | निस्तारित {resolved_cnt} | Critical {crit_cnt} | SLA लंबित {overdue_cnt}",
        "status_prompt": "स्थिति देखने के लिए संदर्भ संख्या (GRV-2026-0001), नाम, मोबाइल या मोहल्ले का नाम लिखें।",
        "triage_header": "विभाग आवंटन मूल्यांकन ({lang_name}):",
        "triage_dept": "संबंधित विभाग",
        "triage_helpline": "हेल्पलाइन",
        "triage_sla": "अनुमानित प्राथमिकता",
        "triage_loc": "पहचाना गया स्थान",
        "triage_dup": "समान सक्रिय शिकायत",
        "triage_cta": "इन विवरणों से शिकायत फॉर्म भरने के लिए नीचे क्लिक करें।",
        "btn_prefill": "शिकायत फॉर्म भरें",
        "btn_inspect": "रिकॉर्ड देखें {ref_id}",
        "btn_escalate": "आगे बढ़ाएं {ref_id}",
        "btn_file": "शिकायत दर्ज करें",
        "btn_charter": "नागरिक चार्टर देखें",
        "btn_queue": "शिकायत रजिस्टर खोलें",
        "fallback": "संदर्भ संख्या (GRV-2026-0001) भेजें, क्षेत्र/नाम से खोजें, एस्केलेशन या SLA नियम पूछें, या अपनी समस्या लिखें।",
    },
    "kn": {
        "greeting": (
            "ಅಧಿಕೃತ ನಾಗರಿಕ ಸಹಾಯ ಕೇಂದ್ರಕ್ಕೆ ಸ್ವಾಗತ ({total} ದೂರುಗಳು ದಾಖಲಾಗಿವೆ, {open_cnt} ಸಕ್ರಿಯ).\n"
            "• ಸ್ಥಿತಿ ಮತ್ತು ಅಪ್‌ಡೇಟ್‌ಗಳು: ಉಲ್ಲೇಖ ಸಂಖ್ಯೆ (GRV-2026-0001), ಫೋನ್ ಅಥವಾ ಪ್ರದೇಶದ ಹೆಸರು ಕಳುಹಿಸಿ\n"
            "• ಮೇಲ್ಮನವಿ (Escalate): 'Escalate GRV-2026-0005' ಎಂದು ಕಳುಹಿಸಿ\n"
            "• ಇಲಾಖೆ ಮಾರ್ಗದರ್ಶನ: ನಿಮ್ಮ ಸಮಸ್ಯೆಯನ್ನು ಕನ್ನಡದಲ್ಲಿ ಬರೆಯಿರಿ."
        ),
        "not_found": "'{query}' ಗಾಗಿ ಯಾವುದೇ ದೂರು ಕಂಡುಬಂದಿಲ್ಲ.",
        "status_header": "ಲೈವ್ ದೂರು ಸ್ಥಿತಿ — {ref_id}",
        "lbl_status": "ಸ್ಥಿತಿ",
        "lbl_dept": "ಇಲಾಖೆ",
        "lbl_priority": "ಆದ್ಯತೆ / SLA",
        "lbl_officer": "ನಿಯೋಜಿತ ಅಧಿಕಾರಿ",
        "lbl_authority": "ಅಧಿಕಾರ ಮಟ್ಟ",
        "lbl_remarks": "ಇತ್ತೀಚಿನ ಟಿಪ್ಪಣಿ",
        "lbl_updates": "ಇತ್ತೀಚಿನ ಅಪ್‌ಡೇಟ್‌ಗಳು",
        "pending_officer": "ಅಧಿಕಾರಿ ನಿಯೋಜನೆ ಬಾಕಿ",
        "default_remarks": "ಇಲಾಖಾ ಪರಿಶೀಲನೆ ನಡೆಯುತ್ತಿದೆ.",
        "escalate_ok": "ದೂರು {ref_id} ಅನ್ನು {authority} ಗೆ ಮೇಲ್ಮನವಿ ಸಲ್ಲಿಸಲಾಗಿದೆ.",
        "escalate_resolved": "ದೂರು {ref_id} ಈಗಾಗಲೇ ಇತ್ಯರ್ಥವಾಗಿದೆ.",
        "search_header": "ಕಂಡುಬಂದ ದೂರುಗಳು ({cnt}):",
        "updates_header": "ಇತ್ತೀಚಿನ ನಾಗರಿಕ ಅಪ್‌ಡೇಟ್‌ಗಳು:",
        "no_updates": "ಯಾವುದೇ ಹೊಸ ಅಪ್‌ಡೇಟ್‌ಗಳು ಕಂಡುಬಂದಿಲ್ಲ.",
        "appellate_guide": "ಮೂರು ಹಂತದ ಮೇಲ್ಮನವಿ ವ್ಯವಸ್ಥೆ: ಹಂತ 0 (ನಿಯೋಜಿತ ಅಧಿಕಾರಿ) -> ಹಂತ 1 (ಮೊದಲ ಮೇಲ್ಮನವಿ ಪ್ರಾಧಿಕಾರ) -> ಹಂತ 2 (ಎರಡನೇ ಮೇಲ್ಮನವಿ ಪ್ರಾಧಿಕಾರ).",
        "dup_guide": "ಒಂದೇ ಸಮಸ್ಯೆಗೆ ಅನೇಕ ನಾಗರಿಕರು ದೂರು ನೀಡಿದಾಗ ಅವುಗಳನ್ನು ಒಟ್ಟುಗೂಡಿಸಿ ಆದ್ಯತೆಯನ್ನು ಹೆಚ್ಚಿಸಲಾಗುತ್ತದೆ ಮತ್ತು ಎಲ್ಲರಿಗೂ ಮಾಹಿತಿ ನೀಡಲಾಗುತ್ತದೆ.",
        "checklist_guide": "ಸಲಹೆ: ನೀರು/ರಸ್ತೆ/ವಿದ್ಯುತ್ ಸಮಸ್ಯೆಗಳಿಗೆ ಸ್ಪಷ್ಟ ಫೋಟೋ ಮತ್ತು GPS ಸ್ಥಳವನ್ನು ಲಗತ್ತಿಸಿ.",
        "sla_reply": "SLA ಕಾಲಮಿತಿ: ಅತಿ ತುರ್ತು (4 ಗಂಟೆ), ಹೆಚ್ಚು (24 ಗಂಟೆ), ಮಧ್ಯಮ (72 ಗಂಟೆ), ಸಾಮಾನ್ಯ (120 ಗಂಟೆ).",
        "helpline_intro": "ಇಲಾಖಾ ಸಹಾಯವಾಣಿಗಳು (ಕೇಂದ್ರ ಸಂಖ್ಯೆ: 1902 / 1533):",
        "upload_guide": "ಫೋಟೋ & GPS ಮಾರ್ಗದರ್ಶಿ: ವಿಭಾಗ C ನಲ್ಲಿ 4 ಫೋಟೋಗಳನ್ನು (JPEG/PNG/WebP) ಸೇರಿಸಿ ಮತ್ತು ವಿಭಾಗ B ನಲ್ಲಿ GPS ಸ್ಥಳ ಬಳಸಿ.",
        "stats_reply": "ಒಟ್ಟು: {total} | ಸಕ್ರಿಯ: {open_cnt} | ಇತ್ಯರ್ಥ: {resolved_cnt} | ತುರ್ತು: {crit_cnt} | SLA ಮೀರಿದೆ: {overdue_cnt}",
        "status_prompt": "ಉಲ್ಲೇಖ ಸಂಖ್ಯೆ (GRV-2026-0001), ಹೆಸರು ಅಥವಾ ಸ್ಥಳವನ್ನು ನಮೂದಿಸಿ.",
        "triage_header": "ಇಲಾಖಾ ಹಂಚಿಕೆ ({lang_name}):",
        "triage_dept": "ಸಂಬಂಧಿತ ಇಲಾಖೆ",
        "triage_helpline": "ಸಹಾಯವಾಣಿ",
        "triage_sla": "ಆದ್ಯತೆ",
        "triage_loc": "ಸ್ಥಳ",
        "triage_dup": "ಸಮಾನ ಸಕ್ರಿಯ ದೂರು",
        "triage_cta": "ದೂರು ಅರ್ಜಿಯನ್ನು ಭರ್ತಿ ಮಾಡಲು ಕೆಳಗೆ ಕ್ಲಿಕ್ ಮಾಡಿ.",
        "btn_prefill": "ದೂರು ಅರ್ಜಿ ಭರ್ತಿ ಮಾಡಿ",
        "btn_inspect": "ದಾಖಲೆ ನೋಡಿ {ref_id}",
        "btn_escalate": "ಮೇಲ್ಮನವಿ {ref_id}",
        "btn_file": "ದೂರು ದಾಖಲಿಸಿ",
        "btn_charter": "ನಾಗರಿಕ ಸನ್ನದು",
        "btn_queue": "ದೂರು ನೋಂದಣಿ ತೆರೆಯಿರಿ",
        "fallback": "ಉಲ್ಲೇಖ ಸಂಖ್ಯೆ (GRV-2026-0001), ಪ್ರದೇಶದ ಹೆಸರು ಅಥವಾ ನಿಮ್ಮ ಸಮಸ್ಯೆಯನ್ನು ಕನ್ನಡದಲ್ಲಿ ಕಳುಹಿಸಿ.",
    },
    "ta": {
        "greeting": "குடிமக்கள் உதவி மையம் ({total} புகார்கள், {open_cnt} செயலில்). குறிப்பு எண் (GRV-2026-0001), பெயர், இடம் அல்லது உங்கள் புகாரை அனுப்பவும்.",
        "not_found": "'{query}' க்கான பதிவு இல்லை.",
        "status_header": "புகார் நிலை — {ref_id}",
        "lbl_status": "நிலை",
        "lbl_dept": "துறை",
        "lbl_priority": "முன்னுரிமை / SLA",
        "lbl_officer": "அதிகாரி",
        "lbl_authority": "மேல்முறையீட்டு நிலை",
        "lbl_remarks": "குறிப்பு",
        "lbl_updates": "சமீபத்திய தகவல்கள்",
        "pending_officer": "நியமனம் நிலுவையில்",
        "default_remarks": "துறை ஆய்வு நடைபெறுகிறது.",
        "escalate_ok": "புகார் {ref_id} {authority} க்கு மேல்முறையீடு செய்யப்பட்டது.",
        "escalate_resolved": "{ref_id} ஏற்கனவே தீர்க்கப்பட்டது.",
        "search_header": "கண்டறியப்பட்ட புகார்கள் ({cnt}):",
        "updates_header": "சமீபத்திய புகார் தகவல்கள்:",
        "no_updates": "புதிய தகவல்கள் இல்லை.",
        "appellate_guide": "3-நிலை மேல்முறையீடு: நிலை 0 (பொறுப்பு அதிகாரி) -> நிலை 1 (முதல் மேல்முறையீட்டு அதிகாரி) -> நிலை 2 (இரண்டாம் மேல்முறையீட்டு அதிகாரி).",
        "dup_guide": "ஒரே பிரச்சனைக்கு பலர் புகார் அளித்தால் முன்னுரிமை உயர்த்தப்பட்டு அனைவருக்கும் தகவல் அனுப்பப்படும்.",
        "checklist_guide": "குறிப்பு: தெளிவான புகைப்படம் மற்றும் GPS இடத்தை இணைக்கவும்.",
        "sla_reply": "SLA கால அளவு: அவசரம் (4 மணி), அதிகம் (24 மணி), நடுத்தரம் (72 மணி), சாதாரணம் (120 மணி).",
        "helpline_intro": "துறை உதவி எண்கள் (1902 / 1533):",
        "upload_guide": "பிரிவு C-ல் 4 படங்கள் வரை மற்றும் பிரிவு B-ல் GPS இடத்தை இணைக்கலாம்.",
        "stats_reply": "மொத்தம்: {total} | செயலில்: {open_cnt} | தீர்க்கப்பட்டது: {resolved_cnt}",
        "status_prompt": "குறிப்பு எண் (GRV-2026-0001) அல்லது இடத்தை உள்ளிடவும்.",
        "triage_header": "துறை மதிப்பீடு ({lang_name}):",
        "triage_dept": "துறை",
        "triage_helpline": "உதவி எண்",
        "triage_sla": "முன்னுரிமை",
        "triage_loc": "இடம்",
        "triage_dup": "ஒத்த புகார்",
        "triage_cta": "படிவத்தை நிரப்ப கீழே கிளிக் செய்யவும்.",
        "btn_prefill": "படிவத்தில் நிரப்புக",
        "btn_inspect": "காண்க {ref_id}",
        "btn_escalate": "மேல்முறையீடு {ref_id}",
        "btn_file": "புகார் பதிவு",
        "btn_charter": "குடிமக்கள் சாசனம்",
        "btn_queue": "புகார் பதிவேடு",
        "fallback": "குறிப்பு எண் (GRV-2026-0001) அல்லது உங்கள் புகாரை தமிழில் உள்ளிடவும்.",
    },
    "te": {
        "greeting": "పౌర సహాయ కేంద్రం ({total} ఫిర్యాదులు, {open_cnt} యాక్టివ్). రిఫరెన్స్ ID (GRV-2026-0001), ప్రాంతం లేదా మీ సమస్యను పంపండి.",
        "not_found": "'{query}' కు సంబంధించిన ఫిర్యాదు కనుగొనబడలేదు.",
        "status_header": "ఫిర్యాదు స్థితి — {ref_id}",
        "lbl_status": "స్థితి",
        "lbl_dept": "విభాగం",
        "lbl_priority": "ప్రాధాన్యత / SLA",
        "lbl_officer": "అధికారి",
        "lbl_authority": "అప్పీల్ స్థాయి",
        "lbl_remarks": "వ్యాఖ్య",
        "lbl_updates": "తాజా అప్‌డేట్‌లు",
        "pending_officer": "అధికారి కేటాయింపు పెండింగ్",
        "default_remarks": "పరిశీలన కొనసాగుతోంది.",
        "escalate_ok": "ఫిర్యాదు {ref_id} {authority} కు పంపబడింది.",
        "escalate_resolved": "{ref_id} ఇప్పటికే పరిష్కరించబడింది.",
        "search_header": "గుర్తించిన ఫిర్యాదులు ({cnt}):",
        "updates_header": "తాజా పౌర అప్‌డేట్‌లు:",
        "no_updates": "కొత్త అప్‌డేట్‌లు లేవు.",
        "appellate_guide": "స్థాయి 0 (అధికారి) -> స్థాయి 1 (మొదటి అప్పీల్ అథారిటీ) -> స్థాయి 2 (రెండవ అప్పీల్ అథారిటీ).",
        "dup_guide": "ఒకే సమస్యపై ఎక్కువ మంది ఫిర్యాదు చేస్తే ప్రాధాన్యత పెంచబడుతుంది.",
        "checklist_guide": "ఫోటో మరియు GPS లొకేషన్ జతచేయండి.",
        "sla_reply": "SLA గడువులు: అత్యవసరం (4 గంటలు), అధికం (24 గంటలు), మధ్యస్థం (72 గంటలు), సాధారణం (120 గంటలు).",
        "helpline_intro": "హెల్ప్‌లైన్ నంబర్లు (1902 / 1533):",
        "upload_guide": "విభాగం C లో 4 ఫోటోలు మరియు విభాగం B లో GPS లొకేషన్ ఉపయోగించండి.",
        "stats_reply": "మొత్తం: {total} | యాక్టివ్: {open_cnt} | పరిష్కారం: {resolved_cnt}",
        "status_prompt": "రిఫరెన్స్ ID (GRV-2026-0001) లేదా ప్రాంతం నమోదు చేయండి.",
        "triage_header": "విభాగ కేటాయింపు ({lang_name}):",
        "triage_dept": "విభాగం",
        "triage_helpline": "హెల్ప్‌లైన్",
        "triage_sla": "ప్రాధాన్యత",
        "triage_loc": "ప్రాంతం",
        "triage_dup": "సరిపోలే ఫిర్యాదు",
        "triage_cta": "ఫారమ్ నింపడానికి క్రింద క్లిక్ చేయండి.",
        "btn_prefill": "ఫారమ్ నింపండి",
        "btn_inspect": "చూడండి {ref_id}",
        "btn_escalate": "అప్పీల్ {ref_id}",
        "btn_file": "ఫిర్యాదు నమోదు",
        "btn_charter": "పౌర చార్టర్",
        "btn_queue": "రిజిస్టర్ తెరవండి",
        "fallback": "దయచేసి రిఫరెన్స్ ID లేదా మీ సమస్యను తెలుగులో నమోదు చేయండి.",
    },
    "mr": {
        "greeting": "अधिकृत नागरी मदत केंद्र ({total} तक्रारी, {open_cnt} सक्रिय). संदर्भ क्रमांक (GRV-2026-0001), परिसर किंवा तुमची समस्या लिहा.",
        "not_found": "'{query}' साठी कोणतीही तक्रार सापडली नाही.",
        "status_header": "तक्रार स्थिती — {ref_id}",
        "lbl_status": "स्थिती",
        "lbl_dept": "विभाग",
        "lbl_priority": "प्राधान्य / SLA",
        "lbl_officer": "अधिकारी",
        "lbl_authority": "अपील स्तर",
        "lbl_remarks": "शेरा",
        "lbl_updates": "ताज्या घडामोडी",
        "pending_officer": "अधिकारी नेमणूक बाकी",
        "default_remarks": "विभागीय तपासणी सुरू आहे.",
        "escalate_ok": "तक्रार {ref_id} {authority} कडे पाठवण्यात आली आहे.",
        "escalate_resolved": "{ref_id} आधीच निकाली निघाली आहे.",
        "search_header": "सापडलेल्या तक्रारी ({cnt}):",
        "updates_header": "ताजे नागरी अपडेट्स:",
        "no_updates": "नवीन अपडेट्स नाहीत.",
        "appellate_guide": "स्तर 0 (अधिकारी) -> स्तर 1 (प्रथम अपील प्राधिकारी) -> स्तर 2 (द्वितीय अपील प्राधिकारी).",
        "dup_guide": "एकाच समस्येवर अनेक तक्रारी आल्यास प्राधान्य वाढवले जाते आणि सर्वांना अपडेट मिळतात.",
        "checklist_guide": "स्पष्ट फोटो व GPS लोकेशन जोडा.",
        "sla_reply": "SLA: अतितातडीचे (4 तास), उच्च (24 तास), मध्यम (72 तास), सामान्य (120 तास).",
        "helpline_intro": "विभाग हेल्पलाइन क्रमांक (1902 / 1533):",
        "upload_guide": "विभाग C मध्ये 4 फोटो आणि विभाग B मध्ये GPS लोकेशन वापरा.",
        "stats_reply": "एकूण: {total} | सक्रिय: {open_cnt} | निकाली: {resolved_cnt}",
        "status_prompt": "संदर्भ क्रमांक (GRV-2026-0001) किंवा ठिकाण लिहा.",
        "triage_header": "विभाग वाटप ({lang_name}):",
        "triage_dept": "विभाग",
        "triage_helpline": "हेल्पलाइन",
        "triage_sla": "प्राधान्य",
        "triage_loc": "ठिकाण",
        "triage_dup": "समान तक्रार",
        "triage_cta": "तक्रार अर्ज भरण्यासाठी खाली क्लिक करा.",
        "btn_prefill": "अर्ज भरा",
        "btn_inspect": "पहा {ref_id}",
        "btn_escalate": "वरिष्ठांकडे पाठवा {ref_id}",
        "btn_file": "तक्रार नोंदवा",
        "btn_charter": "नागरी सनद",
        "btn_queue": "नोंदवही पहा",
        "fallback": "संदर्भ क्रमांक (GRV-2026-0001) पाठवा किंवा तुमची तक्रार मराठीत लिहा.",
    },
    "bn": {
        "greeting": "সরকারি নাগরিক সহায়তা ডেস্ক ({total}টি অভিযোগ, {open_cnt}টি সক্রিয়)। রেফারেন্স নম্বর (GRV-2026-0001), এলাকা বা আপনার সমস্যার বিবরণ লিখুন।",
        "not_found": "'{query}'-এর জন্য কোনো অভিযোগ পাওয়া যায়নি।",
        "status_header": "অভিযোগের অবস্থা — {ref_id}",
        "lbl_status": "অবস্থা",
        "lbl_dept": "দপ্তর",
        "lbl_priority": "অগ্রাধিকার / SLA",
        "lbl_officer": "আধিকারিক",
        "lbl_authority": "আপিল স্তর",
        "lbl_remarks": "মন্তব্য",
        "lbl_updates": "সাম্প্রতিক আপডেট",
        "pending_officer": "আধিকারিক নিয়োগ বাকি",
        "default_remarks": "দপ্তরের পর্যালোচনা চলছে।",
        "escalate_ok": "অভিযোগ {ref_id} {authority}-এর কাছে পাঠানো হয়েছে।",
        "escalate_resolved": "{ref_id} ইতিমধ্যেই নিষ্পত্তি হয়েছে।",
        "search_header": "প্রাপ্ত অভিযোগ ({cnt}):",
        "updates_header": "সাম্প্রতিক নাগরিক আপডেট:",
        "no_updates": "কোনো নতুন আপডেট নেই।",
        "appellate_guide": "স্তর 0 (মনোনীত আধিকারিক) -> স্তর 1 (প্রথম আপিল কর্তৃপক্ষ) -> স্তর 2 (দ্বিতীয় আপিল কর্তৃপক্ষ)।",
        "dup_guide": "একই সমস্যায় একাধিক অভিযোগ এলে অগ্রাধিকার বাড়ানো হয় এবং সবাইকে আপডেট পাঠানো হয়।",
        "checklist_guide": "স্পষ্ট ছবি ও GPS অবস্থান যুক্ত করুন।",
        "sla_reply": "SLA সময়সীমা: জরুরি (4 ঘণ্টা), উচ্চ (24 ঘণ্টা), মাঝারি (72 ঘণ্টা), সাধারণ (120 ঘণ্টা)।",
        "helpline_intro": "দপ্তর হেল্পলাইন (1902 / 1533):",
        "upload_guide": "বিভাগ C-তে ৪টি ছবি এবং বিভাগ B-তে GPS অবস্থান যুক্ত করুন।",
        "stats_reply": "মোট: {total} | সক্রিয়: {open_cnt} | নিষ্পত্তি: {resolved_cnt}",
        "status_prompt": "রেফারেন্স নম্বর (GRV-2026-0001) বা এলাকার নাম লিখুন।",
        "triage_header": "দপ্তর মূল্যায়ন ({lang_name}):",
        "triage_dept": "দপ্তর",
        "triage_helpline": "হেল্পলাইন",
        "triage_sla": "অগ্রাধিকার",
        "triage_loc": "স্থান",
        "triage_dup": "অনুরূপ অভিযোগ",
        "triage_cta": "ফর্ম পূরণ করতে নিচে ক্লিক করুন।",
        "btn_prefill": "ফর্ম পূরণ করুন",
        "btn_inspect": "দেখুন {ref_id}",
        "btn_escalate": "আপিল করুন {ref_id}",
        "btn_file": "অভিযোগ দায়ের",
        "btn_charter": "নাগরিক সনদ",
        "btn_queue": "তালিকা দেখুন",
        "fallback": "রেফারেন্স নম্বর (GRV-2026-0001) লিখুন অথবা বাংলায় আপনার সমস্যার কথা জানান।",
    },
}


def _choose_reply_lang(text: str, ui_language: str) -> str:
    detected, _, _ = detect_language(text)
    if detected != "en":
        return detected
    if ui_language in CHAT_STRINGS:
        ascii_words = re.findall(r"[a-zA-Z]{3,}", text)
        non_ref_words = [w for w in ascii_words if w.lower() not in {"grv", "status"}]
        if not non_ref_words:
            return ui_language
        return "en" if ui_language == "en" else ("en" if len(non_ref_words) >= 2 else ui_language)
    return "en"


def _format_record_reply(record: Dict[str, Any], t: Dict[str, str]) -> str:
    officer = record.get("assigned_officer") or t["pending_officer"]
    notes = record.get("resolution_notes") or t["default_remarks"]
    authority = record.get("appellate_authority") or "Designated Officer (Level 0)"
    notifs = record.get("notifications") or []
    latest_update = notifs[0]["message"] if notifs else ""
    update_line = f"\n• {t['lbl_updates']}: {latest_update}" if latest_update else ""
    return (
        f"{t['status_header'].format(ref_id=record['reference_id'])}\n"
        f"• {t['lbl_status']}: {record['status']}\n"
        f"• {t['lbl_dept']}: {record['category']} ({record['department_code']})\n"
        f"• {t['lbl_priority']}: {record['urgency_level']} ({record['sla_hours']}h SLA)\n"
        f"• {t['lbl_authority']}: {authority}\n"
        f"• {t['lbl_officer']}: {officer}\n"
        f"• {t['lbl_remarks']}: {notes}"
        f"{update_line}"
    )


def process_helpdesk_query(
    message: str,
    repo: GrievanceRepository,
    analyzer: GrievanceNLPAnalyzer,
    ui_language: str = "en",
    last_reference_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Stateful, knowledgeable multilingual helpdesk query processor."""
    text = (message or "").strip()
    lower = text.lower()
    reply_lang = _choose_reply_lang(text, ui_language)
    t = CHAT_STRINGS.get(reply_lang, CHAT_STRINGS["en"])

    # Extract explicit Reference ID or fall back to session context when user references "it/this"
    ref_match = re.search(r"\bGRV-\d{4}-\d{1,6}\b", text, flags=re.IGNORECASE)
    explicit_ref = ref_match.group(0).upper() if ref_match else None
    contextual_ref = explicit_ref or (
        last_reference_id
        if any(w in lower for w in ["it", "this", "that", "officer", "update", "escalat", "status", "time", "remarks", "अधिकारी", "अपडेट", "ಸ್ಥಿತಿ", "ಅಧಿಕಾರಿ"])
        else None
    )

    # 1. Live Escalation command from chat
    esc_kws = ["escalat", "appellate", "appeal", "एस्केलेट", "अपील", "वरिष्ठ", "ಮೇಲ್ಮನವಿ", "மேல்முறையீடு", "అప్పీల్"]
    if any(k in lower or k in text for k in esc_kws) and contextual_ref and not any(k in lower for k in ["how", "what", "level", "hierarchy", "कैसे", "क्या"]):
        rec = repo.get_by_reference_id(contextual_ref)
        if rec:
            if rec["status"] == "Resolved":
                return {
                    "reply": t["escalate_resolved"].format(ref_id=rec["reference_id"]),
                    "intent": "escalate_blocked",
                    "reply_language": reply_lang,
                    "active_reference_id": rec["reference_id"],
                    "actions": [{"type": "select_record", "record_id": rec["id"], "label": t["btn_inspect"].format(ref_id=rec["reference_id"])}],
                }
            next_level = min(2, int(rec.get("escalation_level") or 0) + 1)
            updated = repo.update_grievance(
                int(rec["id"]),
                {
                    "escalated": 1,
                    "escalation_level": next_level,
                    "escalation_reason": "Escalated by citizen via Helpdesk Assistant.",
                    "urgency_level": "Critical" if rec["urgency_level"] in {"High", "Medium"} else rec["urgency_level"],
                },
                actor="Citizen Helpdesk Escalation",
            )
            auth = (updated or rec).get("appellate_authority", "First Appellate Authority")
            return {
                "reply": t["escalate_ok"].format(ref_id=rec["reference_id"], authority=auth),
                "intent": "escalated",
                "reply_language": reply_lang,
                "active_reference_id": rec["reference_id"],
                "actions": [{"type": "select_record", "record_id": rec["id"], "label": t["btn_inspect"].format(ref_id=rec["reference_id"])}],
            }

    # 2. Updates / Notifications lookup
    upd_kws = ["update", "updates", "notification", "alert", "अपडेट", "सूचना", "ಅಪ್‌ಡೇಟ್", "மாற்றம்"]
    if any(k in lower or k in text for k in upd_kws):
        notifs = repo.list_notifications(reference_id=contextual_ref, limit=4)
        if not notifs:
            return {"reply": t["no_updates"], "intent": "updates_empty", "reply_language": reply_lang, "actions": []}
        lines = [f"• [{n['reference_id']}] {n['title']} — {n['message']}" for n in notifs]
        return {
            "reply": f"{t['updates_header']}\n" + "\n".join(lines),
            "intent": "updates_list",
            "reply_language": reply_lang,
            "active_reference_id": contextual_ref,
            "actions": [],
        }

    # 3. Reference ID lookup (explicit or contextual follow-up)
    if explicit_ref or (contextual_ref and any(w in lower or w in text for w in ["officer", "who", "remarks", "time", "sla", "status", "अधिकारी", "स्थिति", "ಸ್ಥಿತಿ", "ಅಧಿಕಾರಿ"])):
        target_ref = explicit_ref or contextual_ref
        record = repo.get_by_reference_id(target_ref)  # type: ignore[arg-type]
        if not record:
            return {
                "reply": t["not_found"].format(query=target_ref),
                "intent": "status_lookup_not_found",
                "reply_language": reply_lang,
                "actions": [{"type": "switch_tab", "tab": "queue", "label": t["btn_queue"]}],
            }
        actions = [{"type": "select_record", "record_id": record["id"], "label": t["btn_inspect"].format(ref_id=record["reference_id"])}]
        if record["status"] != "Resolved" and int(record.get("escalation_level") or 0) < 2:
            actions.append({"type": "chat_command", "command": f"Escalate {record['reference_id']}", "label": t["btn_escalate"].format(ref_id=record["reference_id"])})
        return {
            "reply": _format_record_reply(record, t),
            "intent": "status_lookup",
            "reply_language": reply_lang,
            "active_reference_id": record["reference_id"],
            "record_id": record["id"],
            "reference_id": record["reference_id"],
            "actions": actions,
        }

    # 4. Greeting / Menu
    tokens = set(re.findall(r"[^\s.,!?]+", lower))
    if len(text) <= 24 and (tokens & GREETING_WORDS):
        all_recs = repo.list_all()
        open_cnt = sum(1 for r in all_recs if r["status"] != "Resolved")
        return {
            "reply": t["greeting"].format(total=len(all_recs), open_cnt=open_cnt),
            "intent": "greeting",
            "reply_language": reply_lang,
            "actions": [{"type": "switch_tab", "tab": "intake", "label": t["btn_file"]}],
        }

    # 5. Live Portal Statistics / Overdue Query
    if any(k in lower for k in ["stats", "statistics", "overdue", "summary", "how many", "pending count", "आंकड़े", "अंक", "ಸಂಖ್ಯೆ"]):
        all_recs = repo.list_all()
        return {
            "reply": t["stats_reply"].format(
                total=len(all_recs),
                open_cnt=sum(1 for r in all_recs if r["status"] != "Resolved"),
                resolved_cnt=sum(1 for r in all_recs if r["status"] == "Resolved"),
                crit_cnt=sum(1 for r in all_recs if r["urgency_level"] == "Critical"),
                overdue_cnt=sum(1 for r in all_recs if r.get("is_sla_breached")),
                dup_cnt=sum(1 for r in all_recs if r.get("is_duplicate")),
            ),
            "intent": "portal_stats",
            "reply_language": reply_lang,
            "actions": [{"type": "switch_tab", "tab": "analytics", "label": t["btn_queue"]}],
        }

    # 6. Civic Knowledge Base: Appellate Hierarchy, Duplicates, Checklist, SLA, Helplines, Photo/GPS
    if any(k in lower or k in text for k in ["appellate", "escalation", "hierarchy", "level", "अपीलीय", "स्तर", "ಮೇಲ್ಮನವಿ"]):
        return {"reply": t["appellate_guide"], "intent": "appellate_policy", "reply_language": reply_lang, "actions": []}

    if any(k in lower or k in text for k in ["duplicate", "merge", "consolidat", "similar", "डुप्लिकेट", "समान", "ನಕಲಿ"]):
        return {"reply": t["dup_guide"], "intent": "duplicate_policy", "reply_language": reply_lang, "actions": []}

    if any(k in lower or k in text for k in ["checklist", "document", "what details", "what should i include", "चेकलिस्ट", "विवरण"]):
        return {"reply": t["checklist_guide"], "intent": "checklist_guide", "reply_language": reply_lang, "actions": [{"type": "switch_tab", "tab": "intake", "label": t["btn_file"]}]}

    sla_kws = ["sla", "how long", "timeline", "hours", "deadline", "charter", "समय", "वेळ", "ಸಮಯ", "ಕಾಲಮಿತಿ", "நேரம்", "సమయం", "সময়"]
    if any(k in lower or k in text for k in sla_kws):
        return {"reply": t["sla_reply"], "intent": "sla_policy", "reply_language": reply_lang, "actions": []}

    help_kws = ["helpline", "toll free", "phone", "contact", "directory", "departments", "office", "हेल्पलाइन", "संपर्क", "ವಿಭಾಗ", "ಸಹಾಯವಾಣಿ", "உதவி எண்", "துறை", "హెల్ప్‌లైన్", "విభాగం", "হেল্পলাইন", "দপ্তর"]
    if any(k in lower or k in text for k in help_kws) and not re.search(r"\d{5,}", text):
        lines = [f"• {name}: {meta['helpline']} ({meta['code']})" for name, meta in DEPARTMENTS.items()]
        return {
            "reply": f"{t['helpline_intro']}\n" + "\n".join(lines),
            "intent": "helplines",
            "reply_language": reply_lang,
            "actions": [{"type": "switch_tab", "tab": "charter", "label": t["btn_charter"]}],
        }

    guide_kws = ["photo", "image", "picture", "upload", "attach", "gps", "location", "language", "regional", "फोटो", "तस्वीर", "लोकेशन", "जीपीएस", "भाषा", "ಫೋಟೋ", "ಸ್ಥಳ", "ಭಾಷೆ", "புகைப்படம்", "மொழி", "ఫోటో", "భాష", "ছবি", "ভাষা"]
    if any(k in lower or k in text for k in guide_kws) and len(text) < 55:
        return {
            "reply": t["upload_guide"],
            "intent": "submission_help",
            "reply_language": reply_lang,
            "actions": [{"type": "switch_tab", "tab": "intake", "label": t["btn_file"]}],
        }

    # 7. Search by Citizen Phone, Name, or Locality (e.g. "find Indiranagar", "phone 98450", "search Gandhi Nagar")
    phone_match = re.search(r"[6-9]\d{4,9}", re.sub(r"[\s-]", "", text))
    search_trigger = any(k in lower for k in ["find ", "search ", "check ", "show ", "track ", "my complaint"])
    if phone_match or search_trigger:
        q_term = phone_match.group(0) if phone_match else re.sub(r"^(find|search|check|show|track|my complaint|complaints in|status of)\s+", "", text, flags=re.IGNORECASE).strip()
        if q_term:
            matches = repo.list_all(search=q_term)[:4]
            if matches:
                lines = [f"• {m['reference_id']} ({m['status']}, {m['urgency_level']}): {m['title'] or m['description'][:55]}" for m in matches]
                actions = [{"type": "select_record", "record_id": matches[0]["id"], "label": t["btn_inspect"].format(ref_id=matches[0]["reference_id"])}]
                return {
                    "reply": f"{t['search_header'].format(cnt=len(matches))}\n" + "\n".join(lines),
                    "intent": "search_results",
                    "reply_language": reply_lang,
                    "active_reference_id": matches[0]["reference_id"],
                    "actions": actions,
                }
            if phone_match:
                return {"reply": t["not_found"].format(query=q_term), "intent": "search_empty", "reply_language": reply_lang, "actions": []}

    status_kws = ["status", "track", "स्थिति", "स्थिती", "ಸ್ಥಿತಿ", "நிலை", "స్థితి", "অবস্থা"]
    if any(k in lower or k in text for k in status_kws) and len(text) < 40:
        return {"reply": t["status_prompt"], "intent": "status_prompt", "reply_language": reply_lang, "actions": [{"type": "switch_tab", "tab": "queue", "label": t["btn_queue"]}]}

    # 8. Multilingual Civic Issue Pre-Triage & Routing Assessment
    if len(text) >= 10:
        existing = repo.list_all()
        analysis = analyzer.analyze(text=text, existing_records=existing)
        cls_info = analysis["classification"]
        sent = analysis["sentiment_urgency"]
        dups = analysis["duplicates"]
        lang_info = analysis["language"]

        locs = analysis["entities"].get("locations") or []
        loc_line = f"\n• {t['triage_loc']}: {', '.join(locs)}" if locs else ""

        dup_line = ""
        if dups["matches"]:
            top = dups["matches"][0]
            dup_line = f"\n• {t['triage_dup']}: {top['reference_id']} ({round(top['similarity'] * 100)}%, {top['status']}) — {top['title']}"

        reply = (
            f"{t['triage_header'].format(lang_name=lang_info['name'])}\n"
            f"• {t['triage_dept']}: {cls_info['category']} ({cls_info['department_code']})\n"
            f"• {t['triage_helpline']}: {cls_info['helpline']}\n"
            f"• {t['triage_sla']}: {sent['urgency_level']} ({sent['sla_hours']}h SLA)"
            f"{loc_line}"
            f"{dup_line}\n\n"
            f"{t['triage_cta']}"
        )
        return {
            "reply": reply,
            "intent": "issue_pre_triage",
            "reply_language": reply_lang,
            "prefill": {
                "description": text,
                "submitted_location": ", ".join(locs),
            },
            "actions": [{"type": "prefill_intake", "label": t["btn_prefill"]}],
        }

    return {"reply": t["fallback"], "intent": "fallback", "reply_language": reply_lang, "actions": []}
