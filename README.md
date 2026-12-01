# AI-Powered Public Grievance Analysis and Resolution System

A multilingual civic grievance redressal portal designed for municipal and public administration workflows. Citizens can lodge complaints in English or regional languages with photographic evidence and optional GPS coordinates, while departments receive automated routing, urgency prioritization, duplicate consolidation, live notifications, and appellate SLA tracking.

## Key Capabilities

- **Text Classification & Department Routing** (`app/nlp/classifier.py`): Routes complaints across 8 government departments using word and character n-gram TF-IDF features with balanced Logistic Regression.
- **Topic Modeling** (`app/nlp/topic_model.py`): Discovers recurring civic issue clusters and dominant keywords across the complaint corpus using Non-negative Matrix Factorization (NMF).
- **Sentiment Analysis & Urgency / SLA Scoring** (`app/nlp/sentiment.py`): Computes negation- and intensifier-aware distress polarity alongside safety hazard, vulnerable-group, and duration cues (`Critical` 4h, `High` 24h, `Medium` 72h, `Low` 120h SLA).
- **Cross-Lingual, GPS & Visual Duplicate Detection** (`app/nlp/duplicate.py`, `app/nlp/image_analyzer.py`): Matches duplicate reports across languages, normalized locality/asset entities, Haversine GPS proximity, and perceptual image hashing (`dHash`).
- **NER & Information Extraction** (`app/nlp/ner.py`): Extracts wards, localities, PIN codes, phone numbers, emails, reference IDs, durations, infrastructure assets, and vulnerable groups.
- **Image Evidence Verification** (`app/nlp/image_analyzer.py`): Validates sharpness/exposure, extracts camera EXIF GPS coordinates when present, and checks alignment against complaint text during registration.
- **Fast Auto-Dispatch, Notifications & Appellate Escalation** (`app/dispatch.py`, `app/database.py`): Automatically assigns duty officers upon registration, maintains an Action Taken Report (ATR) audit trail, sends Portal/SMS alerts, supports 3-tier appellate escalation, and includes a citizen feedback/reopen loop.
- **Stateful Multilingual Citizen Helpdesk** (`app/helpdesk.py`): Built-in conversational assistant supporting Reference ID lookup, phone/locality search, live escalation, SLA/helpline queries, and complaint pre-triage in **English, Hindi (हिन्दी), Kannada (ಕನ್ನಡ), Tamil (தமிழ்), Telugu (తెలుగు), Marathi (मराठी), and Bengali (বাংলা)**.

## Running Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
