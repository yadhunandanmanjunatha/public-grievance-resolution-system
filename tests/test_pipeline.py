"""Unit and API integration tests for the Public Grievance Analysis & Resolution System."""

from __future__ import annotations

import io
import os
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from app.database import GrievanceRepository
from app.main import app
from app.nlp.languages import detect_language, normalize_for_nlp
from app.nlp.pipeline import GrievanceNLPAnalyzer


class TestMultilingualNLP(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.analyzer = GrievanceNLPAnalyzer()

    def test_language_detection_regional_scripts(self) -> None:
        samples = [
            ("Water pipe burst near MG Road Ward 4", "en"),
            ("पिछले चार दिनों से बिजली नहीं आ रही है और ट्रांसफार्मर जल गया है", "hi"),
            ("ಇಂದಿರಾನಗರ 2ನೇ ಹಂತದಲ್ಲಿ ಕುಡಿಯುವ ನೀರು ಬರುತ್ತಿಲ್ಲ", "kn"),
            ("அண்ணா நகர் மெயின் ரோட்டில் குப்பை அள்ளப்படாமல் துர்நாற்றம் வீசுகிறது", "ta"),
            ("మాదాపూర్ ప్రభుత్వ ఆసుపత్రిలో డాక్టర్లు మరియు మందులు లేవు", "te"),
            ("कोथरूड प्रभाग 18 मधील मुख्य रस्त्यावर मोठे खड्डे पडले आहेत", "mr"),
            ("সল্টলেক রাস্তায় বড় গর্ত এবং পথবাতি বন্ধ হয়ে আছে", "bn"),
        ]
        for text, expected in samples:
            code, conf, _ = detect_language(text)
            self.assertEqual(code, expected, msg=f"Expected {expected} for: {text}")
            self.assertGreater(conf, 0.7)

    def test_cross_lingual_classification_and_ner(self) -> None:
        # Kannada water complaint
        kn_res = self.analyzer.analyze(
            text="ಕಳೆದ 3 ದಿನಗಳಿಂದ ಇಂದಿರಾನಗರ 2ನೇ ಹಂತದ ವಾರ್ಡ್ 80 ರಲ್ಲಿ ಕುಡಿಯುವ ನೀರಿನ ಪೈಪ್ ಒಡೆದು ನೀರು ವ್ಯರ್ಥವಾಗುತ್ತಿದೆ.",
            submitted_location="Indiranagar 2nd Stage, Ward 80",
        )
        self.assertEqual(kn_res["classification"]["category"], "Water Supply & Sewerage")
        self.assertIn("Indiranagar", kn_res["entities"]["locations"])
        self.assertGreaterEqual(kn_res["entities"]["max_duration_hours"], 72)

        # Hindi electricity emergency near school
        hi_res = self.analyzer.analyze(
            text="राजेंद्र नगर वार्ड 12 में स्कूल के पास बिजली का तार टूटकर चिंगारी निकल रही है, बच्चों के लिए खतरा है!",
            submitted_location="Rajendra Nagar, Ward 12",
        )
        self.assertEqual(hi_res["classification"]["category"], "Electricity & Street Lighting")
        self.assertEqual(hi_res["sentiment_urgency"]["urgency_level"], "Critical")
        self.assertEqual(hi_res["sentiment_urgency"]["sla_hours"], 4)

    def test_cross_lingual_duplicate_detection(self) -> None:
        existing_en = self.analyzer.analyze(
            text="Main drinking water pipeline burst in Indiranagar 2nd Stage Ward 80 for 3 days.",
            submitted_location="Indiranagar 2nd Stage, Ward 80",
        )
        existing_record = {
            "id": 1,
            "reference_id": "GRV-2026-0001",
            "title": "Burst water pipe in Indiranagar 2nd Stage",
            "description": "Main drinking water pipeline burst in Indiranagar 2nd Stage Ward 80 for 3 days.",
            "canonical_text": existing_en["canonical_text"],
            "entities": existing_en["entities"],
            "category": existing_en["classification"]["category"],
            "status": "Open",
            "language_name": "English",
        }
        dup_kn = self.analyzer.analyze(
            text="ಇಂದಿರಾನಗರ 2ನೇ ಹಂತ ವಾರ್ಡ್ 80 ರಲ್ಲಿ ಕುಡಿಯುವ ನೀರಿನ ಪೈಪ್ ಒಡೆದಿದೆ 3 ದಿನಗಳಿಂದ ನೀರು ಬರುತ್ತಿಲ್ಲ",
            submitted_location="Indiranagar 2nd Stage, Ward 80",
            existing_records=[existing_record],
        )
        self.assertTrue(len(dup_kn["duplicates"]["matches"]) >= 1)
        self.assertEqual(dup_kn["duplicates"]["matches"][0]["reference_id"], "GRV-2026-0001")
        self.assertGreaterEqual(dup_kn["duplicates"]["best_similarity"], 0.45)

    def test_topic_modeling_corpus(self) -> None:
        docs = [
            {"canonical_text": "drinking water pipeline burst street leak supply", "category": "Water Supply & Sewerage"},
            {"canonical_text": "contaminated tap water sewage smell ward", "category": "Water Supply & Sewerage"},
            {"canonical_text": "deep potholes main road two wheeler accident repair", "category": "Roads & Public Works"},
            {"canonical_text": "road damaged craters footpath broken", "category": "Roads & Public Works"},
            {"canonical_text": "transformer fire electric live wire power outage", "category": "Electricity & Street Lighting"},
            {"canonical_text": "streetlights dark power cut transformer", "category": "Electricity & Street Lighting"},
        ]
        topics = self.analyzer.refit_topics(docs)
        self.assertGreaterEqual(len(topics), 2)
        self.assertTrue(all("keywords" in t and len(t["keywords"]) > 0 for t in topics))

    def test_classifier_accuracy_above_95_and_unseen_holdout(self) -> None:
        self.assertGreaterEqual(self.analyzer.classifier.cv_accuracy_, 0.95)
        self.assertGreaterEqual(self.analyzer.classifier.cv_f1_macro_, 0.95)

        unseen_cases = [
            ("Foul yellow water coming through household taps near Malleswaram 8th Cross", "Water Supply & Sewerage"),
            ("ನಮ್ಮ ಬಡಾವಣೆಯಲ್ಲಿ ಮೂರು ದಿನಗಳಿಂದ ಕುಡಿಯುವ ನೀರಿನ ಪೂರೈಕೆ ಸಂಪೂರ್ಣ ಸ್ಥಗಿತಗೊಂಡಿದೆ", "Water Supply & Sewerage"),
            ("Severe potholes along Koramangala 80 Feet Road causing bikers to skid daily", "Roads & Public Works"),
            ("बाजार के मुख्य रास्ते पर बड़ा गड्ढा है और फुटपाथ टूटा हुआ है", "Roads & Public Works"),
            ("Feeder trip and dangling snapped power cable near school compound causing sparks", "Electricity & Street Lighting"),
            ("எங்கள் தெருவில் மின்மாற்றி பழுதாகி இரவு முழுவதும் மின்சாரம் இல்லை", "Electricity & Street Lighting"),
            ("Overflowing municipal garbage bins and choked stormwater drain behind vegetable mandi", "Sanitation & Solid Waste"),
            ("রাস্তার ধারে আবর্জনা জমে দুর্গন্ধ ছড়াচ্ছে ও মশার উপদ্রব বেড়েছে", "Sanitation & Solid Waste"),
            ("Ward Primary Health Centre out of insulin vials and dengue fever testing kits", "Public Health & Hospitals"),
            ("सरकारी अस्पताल की इमरजेंसी में डॉक्टर और एंबुलेंस उपलब्ध नहीं हैं", "Public Health & Hospitals"),
            ("Traffic signal stuck on red at Silk Board junction with missing BMTC bus frequency", "Public Transport & Traffic"),
            ("ప్రధాన బస్ స్టాప్ వద్ద ట్రాఫిక్ సిగ్నల్ పనిచేయడం లేదు మరియు బస్సులు రావడం లేదు", "Public Transport & Traffic"),
            ("Illegal commercial kiosks blocking pedestrian lane and defunct street CCTV cameras", "Public Safety & Enforcement"),
            ("रस्त्याच्या कडेला अनधिकृत अतिक्रमण असून रात्री पोलीस गस्त नाही", "Public Safety & Enforcement"),
            ("Birth certificate portal rejection and widow pension arrears pending for six months", "Revenue, Ration & Civic Records"),
            ("राशन कार्ड में नाम सुधार और संपत्ति कर रसीद के लिए कार्यालय में रिश्वत मांगी गई", "Revenue, Ration & Civic Records"),
        ]
        correct = 0
        for text, expected in unseen_cases:
            predicted = self.analyzer.analyze(text=text)["classification"]["category"]
            if predicted == expected:
                correct += 1
        accuracy = correct / len(unseen_cases)
        self.assertGreaterEqual(accuracy, 0.9375, msg=f"Unseen holdout got {correct}/{len(unseen_cases)}")

    def test_bert_model_active_and_semantic_duplicate(self) -> None:
        summary = self.analyzer.classifier.get_model_summary()
        if summary["bert_active"]:
            self.assertGreaterEqual(summary["bert_only_cv_accuracy"], 0.95)
            self.assertIn("BERT", summary["algorithm"])
            # Cross-lingual semantic duplicate paraphrase in Hindi vs English
            base = self.analyzer.analyze(
                text="Overhead electrical feeder sparking badly outside school gate in Rajendra Nagar",
                submitted_location="Rajendra Nagar, Ward 12",
            )
            paraphrase_hi = self.analyzer.analyze(
                text="राजेंद्र नगर में स्कूल के बाहर खंभे से चिंगारियां निकल रही हैं",
                submitted_location="Rajendra Nagar, Ward 12",
                existing_records=[
                    {
                        "id": 501,
                        "reference_id": "GRV-2026-0501",
                        "title": "Electrical sparking outside school",
                        "description": "Overhead electrical feeder sparking badly outside school gate in Rajendra Nagar",
                        "canonical_text": base["canonical_text"],
                        "entities": base["entities"],
                        "category": base["classification"]["category"],
                        "status": "Open",
                        "language_name": "English",
                    }
                ],
            )
            self.assertTrue(len(paraphrase_hi["duplicates"]["matches"]) >= 1)
            self.assertGreaterEqual(paraphrase_hi["duplicates"]["matches"][0]["bert_similarity"], 0.35)


class TestFastAPIEndpoints(unittest.TestCase):
    def test_end_to_end_api_flow(self) -> None:
        import app.main as main_mod
        orig_repo = main_mod.repo
        tmp_db = tempfile.NamedTemporaryFile(suffix=".db")
        main_mod.repo = GrievanceRepository(db_path=tmp_db.name)
        try:
            with TestClient(app) as client:
                health = client.get("/api/health")
                self.assertEqual(health.status_code, 200)
                self.assertGreaterEqual(health.json()["grievances_count"], 20)

                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("Public Grievance Redressal Portal", home.text)
                self.assertIn("Citizen Helpdesk (Sahayata Desk)", home.text)
                self.assertIn("Citizen Updates &amp; Alerts", home.text)
                self.assertIn("btn-voice-desc", home.text)
                self.assertIn("btn-voice-chat", home.text)
                self.assertIn("voice-lang-desc", home.text)
                self.assertIn("voice-lang-chat", home.text)

                app_js_res = client.get("/static/app.js")
                self.assertEqual(app_js_res.status_code, 200)
                self.assertIn("startSpeechDictation", app_js_res.text)
                self.assertIn("SpeechRecognition", app_js_res.text)
                # Ensure technical ML internals & loud classes are NOT exposed in the public HTML
                self.assertNotIn("FeatureUnion", home.text)
                self.assertNotIn("5-Fold CV", home.text)
                self.assertNotIn("NMF Topic Modeling", home.text)
                self.assertNotIn("btn-saffron", home.text)

                csv_res = client.get("/api/grievances/export.csv")
                self.assertEqual(csv_res.status_code, 200)
                self.assertIn("Reference ID,Created At,Citizen Name", csv_res.text)

                drill = client.get("/api/analytics?timeframe=7d")
                self.assertEqual(drill.status_code, 200)
                self.assertIn("resolution_rate_pct", drill.json()["summary"])

                notifs = client.get("/api/notifications")
                self.assertEqual(notifs.status_code, 200)
                self.assertIn("items", notifs.json())

                sweep = client.post("/api/dispatch/sla-sweep")
                self.assertEqual(sweep.status_code, 200)
                self.assertIn("auto_escalated", sweep.json())

                charter = client.get("/api/charter")
                self.assertEqual(charter.status_code, 200)
                self.assertEqual(len(charter.json()["departments"]), 8)
                self.assertEqual(len(charter.json()["sla_tiers"]), 4)

                track_res = client.get("/api/grievances/track/GRV-2026-0001")
                self.assertEqual(track_res.status_code, 200)
                self.assertEqual(track_res.json()["reference_id"], "GRV-2026-0001")
                self.assertNotIn("+91-", track_res.json()["citizen_contact"])

                # Test image attachment upload + CV analysis + static retrieval + invalid MIME rejection
                buf = io.BytesIO()
                Image.new("RGB", (80, 80), color=(90, 92, 95)).save(buf, format="PNG")
                tiny_png = buf.getvalue()
                up_res = client.post(
                    "/api/attachments",
                    files=[("files", ("pothole_evidence.png", tiny_png, "image/png"))],
                )
                self.assertEqual(up_res.status_code, 200)
                atts = up_res.json()["attachments"]
                self.assertEqual(len(atts), 1)
                self.assertTrue(atts[0]["url"].startswith("/uploads/"))
                self.assertIn("dhash", atts[0])
                self.assertEqual(atts[0]["suggested_category"], "Roads & Public Works")

                # Verify preview includes image consistency check
                prev_img = client.post(
                    "/api/grievances/preview",
                    json={
                        "title": "Deep pothole",
                        "description": "Large pothole on main road causing traffic hazard",
                        "attachments": atts,
                    },
                )
                self.assertEqual(prev_img.status_code, 200)
                self.assertIn("image_verification", prev_img.json())
                self.assertIn("Roads & Public Works", prev_img.json()["image_verification"]["consistency_note"])

                fetched_img = client.get(atts[0]["url"])
                self.assertEqual(fetched_img.status_code, 200)
                # Clean up uploaded test file
                uploaded_disk_path = os.path.join(main_mod.UPLOADS_DIR, atts[0]["filename"])
                if os.path.exists(uploaded_disk_path):
                    os.remove(uploaded_disk_path)

                bad_up = client.post(
                    "/api/attachments",
                    files=[("files", ("script.txt", b"hello", "text/plain"))],
                )
                self.assertEqual(bad_up.status_code, 400)

                # Test Helpdesk Chatbot: Reference ID lookup, SLA query, and multilingual issue routing
                chat_status = client.post("/api/helpdesk/chat", json={"message": "Status of GRV-2026-0001"})
                self.assertEqual(chat_status.status_code, 200)
                self.assertEqual(chat_status.json()["intent"], "status_lookup")
                self.assertIn("GRV-2026-0001", chat_status.json()["reply"])

                chat_sla = client.post("/api/helpdesk/chat", json={"message": "What are the SLA timelines?"})
                self.assertEqual(chat_sla.status_code, 200)
                self.assertEqual(chat_sla.json()["intent"], "sla_policy")

                chat_issue = client.post(
                    "/api/helpdesk/chat",
                    json={"message": "राजेंद्र नगर में बिजली नहीं आ रही है और ट्रांसफार्मर जल गया है"},
                )
                self.assertEqual(chat_issue.status_code, 200)
                self.assertEqual(chat_issue.json()["intent"], "issue_pre_triage")
                self.assertEqual(chat_issue.json()["reply_language"], "hi")
                self.assertIn("Electricity", chat_issue.json()["reply"])

                chat_kn = client.post(
                    "/api/helpdesk/chat",
                    json={"message": "GRV-2026-0001", "ui_language": "kn"},
                )
                self.assertEqual(chat_kn.status_code, 200)
                self.assertEqual(chat_kn.json()["reply_language"], "kn")
                self.assertIn("ಲೈವ್ ದೂರು ಸ್ಥಿತಿ", chat_kn.json()["reply"])
                self.assertEqual(chat_kn.json()["active_reference_id"], "GRV-2026-0001")

                # Test stateful follow-up and locality search in chatbot
                chat_followup = client.post(
                    "/api/helpdesk/chat",
                    json={"message": "Who is the officer assigned?", "last_reference_id": "GRV-2026-0001"},
                )
                self.assertEqual(chat_followup.status_code, 200)
                self.assertEqual(chat_followup.json()["intent"], "status_lookup")

                chat_search = client.post(
                    "/api/helpdesk/chat",
                    json={"message": "find Indiranagar"},
                )
                self.assertEqual(chat_search.status_code, 200)
                self.assertEqual(chat_search.json()["intent"], "search_results")

                # Test auto-dispatch, PII contact masking, & notification generation via POST /api/grievances
                post_grv = client.post(
                    "/api/grievances",
                    json={
                        "citizen_name": "Kiran Rao",
                        "citizen_contact": "+91-99887-76655",
                        "title": "Live electric wire sparking on road",
                        "description": "High tension live wire snapped and sparking outside school gate in Rajendra Nagar Ward 12!",
                        "submitted_location": "Rajendra Nagar, Ward 12",
                    },
                )
                self.assertEqual(post_grv.status_code, 201)
                created_json = post_grv.json()
                self.assertEqual(created_json["status"], "In Progress")
                self.assertTrue(len(created_json["assigned_officer"]) > 0)
                self.assertGreaterEqual(len(created_json["notifications"]), 1)
                # Ensure raw mobile number is masked in API and notifications
                self.assertEqual(created_json["citizen_contact"], "******6655")
                self.assertEqual(created_json["notifications"][0]["recipient_contact"], "******6655")
                self.assertNotIn("99887", str(created_json))

                # Test Resolve Cluster cascading closure to linked duplicate reports
                all_items = client.get("/api/grievances").json()["items"]
                dup_child = next((x for x in all_items if x["is_duplicate"] and x["parent_grievance_id"] and x["status"] != "Resolved"), None)
                if dup_child:
                    cluster_res = client.post(
                        f"/api/grievances/{dup_child['parent_grievance_id']}/resolve-cluster",
                        json={"resolution_notes": "Pipeline replaced and pressure restored."},
                    )
                    self.assertEqual(cluster_res.status_code, 200)
                    self.assertGreaterEqual(cluster_res.json()["linked_closed_count"], 1)

                # Test GPS proximity duplicate detection
                gps_analyzer = GrievanceNLPAnalyzer()
                gps_a = gps_analyzer.analyze(
                    text="Streetlight pole damaged on corner lane",
                    gps_latitude=12.97160,
                    gps_longitude=77.59460,
                )
                rec_a = {
                    "id": 99,
                    "reference_id": "GRV-2026-0099",
                    "title": "Damaged streetlight pole",
                    "description": "Streetlight pole damaged on corner lane",
                    "canonical_text": gps_a["canonical_text"],
                    "entities": gps_a["entities"],
                    "category": gps_a["classification"]["category"],
                    "status": "Open",
                    "language_name": "English",
                    "gps_latitude": 12.97162,
                    "gps_longitude": 77.59462,
                }
                gps_b = gps_analyzer.analyze(
                    text="ಬೀದಿ ದೀಪದ ಕಂಬ ಮುರಿದಿದೆ",
                    gps_latitude=12.97161,
                    gps_longitude=77.59461,
                    existing_records=[rec_a],
                )
                self.assertTrue(len(gps_b["duplicates"]["matches"]) >= 1)
                self.assertLessEqual(gps_b["duplicates"]["matches"][0]["distance_meters"], 15)

                analytics = client.get("/api/analytics")
                self.assertEqual(analytics.status_code, 200)
                a_json = analytics.json()
                self.assertGreaterEqual(len(a_json["topics"]), 3)
                self.assertGreaterEqual(a_json["summary"]["regional_language_count"], 6)
                self.assertNotIn("geospatial", a_json)

                preview = client.post(
                    "/api/grievances/preview",
                    json={
                        "title": "Garbage overflow",
                        "description": "Garbage has not been collected for 5 days in Gandhi Nagar Ward 9, foul smell and mosquitoes.",
                        "submitted_location": "Gandhi Nagar, Ward 9",
                    },
                )
                self.assertEqual(preview.status_code, 200)
                p_json = preview.json()
                self.assertEqual(p_json["classification"]["category"], "Sanitation & Solid Waste")

                # Create and update grievance in an isolated repository test as well
                with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
                    repo = GrievanceRepository(db_path=tmp.name)
                    analyzer = GrievanceNLPAnalyzer()
                    analysis = analyzer.analyze(
                        text="Streetlights are off in Salt Lake Sector 3 for 6 days",
                        submitted_location="Salt Lake Sector 3",
                    )
                    created = repo.create_grievance(
                        payload={
                            "citizen_name": "Test Citizen",
                            "citizen_contact": "9876543210",
                            "title": "Streetlights out",
                            "description": "Streetlights are off in Salt Lake Sector 3 for 6 days",
                            "submitted_location": "Salt Lake Sector 3",
                            "attachments": atts,
                        },
                        analysis=analysis,
                    )
                    self.assertEqual(created["status"], "Open")
                    self.assertEqual(created["citizen_contact"], "******3210")
                    self.assertEqual(len(created["attachments"]), 1)
                    self.assertGreaterEqual(len(created["history"]), 1)

                    updated = repo.update_grievance(created["id"], {"status": "Resolved", "assigned_officer": "Eng. Roy"})
                    self.assertIsNotNone(updated)
                    self.assertEqual(updated["status"], "Resolved")
                    self.assertGreaterEqual(len(updated["history"]), 2)

                    # Test citizen dissatisfaction reopening & escalating
                    reopened = repo.update_grievance(
                        created["id"],
                        {
                            "citizen_rating": 1,
                            "citizen_feedback": "Light still not working",
                            "status": "Open",
                            "escalated": 1,
                            "escalation_level": 1,
                        },
                        actor="Test Citizen",
                    )
                    self.assertEqual(reopened["status"], "Open")
                    self.assertEqual(reopened["escalation_level"], 1)
        finally:
            main_mod.repo = orig_repo
            tmp_db.close()

    def test_google_smtp_email_otp_flow(self) -> None:
        import re
        from unittest import mock
        import app.main as main_mod

        orig_repo = main_mod.repo
        tmp_db = tempfile.NamedTemporaryFile(suffix=".db")
        main_mod.repo = GrievanceRepository(db_path=tmp_db.name)
        sent_messages = []

        class FakeSMTP:
            def __init__(self, host, port, timeout=15):
                self.host = host
                self.port = port
                self.logged_in = None

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def ehlo(self):
                pass

            def starttls(self, context=None):
                pass

            def login(self, user, password):
                self.logged_in = (user, password)

            def send_message(self, msg):
                sent_messages.append((self.host, self.port, self.logged_in, msg))

        try:
            with TestClient(app) as client:
                with mock.patch.dict(
                    os.environ,
                    {
                        "SMTP_HOST": "smtp.gmail.com",
                        "SMTP_PORT": "587",
                        "SMTP_USER": "portal.sender@gmail.com",
                        "SMTP_PASSWORD": "abcd efgh ijkl mnop",
                    },
                    clear=False,
                ):
                    st = client.get("/api/otp/status")
                    self.assertEqual(st.status_code, 200)
                    self.assertTrue(st.json()["smtp_configured"])

                    bad_email = client.post("/api/otp/send", json={"email": "not-an-email"})
                    self.assertEqual(bad_email.status_code, 400)

                    with mock.patch("smtplib.SMTP", FakeSMTP):
                        send_res = client.post(
                            "/api/otp/send",
                            json={"email": "citizen.otp@example.com", "citizen_name": "Kiran Rao"},
                        )
                    self.assertEqual(send_res.status_code, 200)
                    self.assertEqual(send_res.json()["masked_email"], "c***@example.com")
                    self.assertEqual(len(sent_messages), 1)
                    host, port, creds, email_msg = sent_messages[0]
                    self.assertEqual(host, "smtp.gmail.com")
                    self.assertEqual(port, 587)
                    self.assertEqual(creds, ("portal.sender@gmail.com", "abcdefghijklmnop"))

                    code_match = re.search(r"\b(\d{6})\b", email_msg["Subject"])
                    self.assertIsNotNone(code_match)
                    otp_code = code_match.group(1)

                    wrong = client.post(
                        "/api/otp/verify",
                        json={"email": "citizen.otp@example.com", "otp_code": "999999" if otp_code != "999999" else "000000"},
                    )
                    self.assertEqual(wrong.status_code, 400)

                    ok = client.post(
                        "/api/otp/verify",
                        json={"email": "citizen.otp@example.com", "otp_code": otp_code},
                    )
                    self.assertEqual(ok.status_code, 200)
                    token = ok.json()["otp_verification_token"]

                    # Submitting with email WITHOUT token must be blocked when SMTP is configured
                    unverified = client.post(
                        "/api/grievances",
                        json={
                            "citizen_name": "Kiran Rao",
                            "citizen_email": "citizen.otp@example.com",
                            "description": "Main streetlight pole broken and sparking in Ward 14",
                        },
                    )
                    self.assertEqual(unverified.status_code, 400)

                    # Submitting with verified token succeeds and masks email
                    created = client.post(
                        "/api/grievances",
                        json={
                            "citizen_name": "Kiran Rao",
                            "citizen_email": "citizen.otp@example.com",
                            "description": "Main streetlight pole broken and sparking in Ward 14",
                            "submitted_location": "Anna Nagar, Ward 14",
                            "otp_verification_token": token,
                        },
                    )
                    self.assertEqual(created.status_code, 201)
                    body = created.json()
                    self.assertTrue(body["email_verified"])
                    self.assertEqual(body["citizen_contact"], "c***@example.com")

                    # Token is single-use
                    reused = client.post(
                        "/api/grievances",
                        json={
                            "citizen_name": "Kiran Rao",
                            "citizen_email": "citizen.otp@example.com",
                            "description": "Another report attempting token reuse in Ward 14",
                            "otp_verification_token": token,
                        },
                    )
                    self.assertEqual(reused.status_code, 400)
        finally:
            main_mod.repo = orig_repo
            tmp_db.close()


if __name__ == "__main__":
    unittest.main()
