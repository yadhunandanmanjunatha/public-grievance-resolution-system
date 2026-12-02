"""Unified NLP pipeline orchestrating all 5 civic grievance analysis techniques."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .classifier import GrievanceClassifier
from .duplicate import find_duplicate_candidates
from .languages import normalize_for_nlp
from .ner import extract_entities
from .sentiment import analyze_sentiment_and_urgency
from .topic_model import GrievanceTopicModeler


class GrievanceNLPAnalyzer:
    """End-to-end NLP analysis engine for multilingual public grievances."""

    def __init__(self) -> None:
        self.classifier = GrievanceClassifier()
        self.topic_modeler = GrievanceTopicModeler(n_topics=6)

    def analyze(
        self,
        text: str,
        title: Optional[str] = None,
        submitted_location: Optional[str] = None,
        existing_records: Optional[List[Dict[str, Any]]] = None,
        exclude_id: Optional[int] = None,
        gps_latitude: Optional[float] = None,
        gps_longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run full NLP pipeline on a single grievance."""
        combined_input = f"{title.strip()}. {text.strip()}" if title and title.strip() else text.strip()
        if submitted_location and submitted_location.strip():
            combined_with_loc = f"{combined_input} Location: {submitted_location.strip()}"
        else:
            combined_with_loc = combined_input

        # 1. Language detection & cross-lingual normalization
        norm = normalize_for_nlp(combined_with_loc)

        # 2. NER & structured information extraction
        entities = extract_entities(
            combined_input,
            norm=norm,
            submitted_location=submitted_location,
        )

        # 3. Text classification & department routing (Multilingual BERT + Ensemble)
        cls_res = self.classifier.predict(norm.canonical_text, raw_text=combined_input)

        # 4. Sentiment analysis & urgency scoring
        sent_res = analyze_sentiment_and_urgency(combined_input, norm=norm, entities=entities)

        # 5. Topic modeling inference
        topic_res = self.topic_modeler.infer_single(norm.canonical_text)

        # 6. Duplicate detection against active grievances
        dup_res = find_duplicate_candidates(
            target_canonical=norm.canonical_text,
            target_entities=entities,
            target_category=cls_res.category,
            existing_records=existing_records or [],
            exclude_id=exclude_id,
            target_gps=(gps_latitude, gps_longitude) if gps_latitude is not None and gps_longitude is not None else None,
            target_raw=combined_input,
        )

        # Build concise English concept gloss for regional complaints
        concept_gloss = ", ".join(norm.normalized_english_tokens[:12])

        return {
            "language": {
                "code": norm.language_code,
                "name": norm.language_name,
                "confidence": norm.confidence,
                "is_romanized": norm.is_romanized,
                "matched_concepts": norm.matched_concepts,
                "english_concept_gloss": concept_gloss,
            },
            "canonical_text": norm.canonical_text,
            "classification": {
                "category": cls_res.category,
                "confidence": cls_res.confidence,
                "department_code": cls_res.department_code,
                "department_office": cls_res.department_office,
                "department_desk": cls_res.department_desk,
                "helpline": cls_res.helpline,
                "top_predictions": cls_res.top_predictions,
            },
            "sentiment_urgency": sent_res,
            "entities": entities,
            "topic": topic_res,
            "duplicates": dup_res,
        }

    def refit_topics(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Recompute NMF topics across all stored grievances and return topic summaries."""
        if not records:
            return []
        texts = [r.get("canonical_text") or r.get("description", "") for r in records]
        categories = [r.get("category", "") for r in records]
        return self.topic_modeler.fit_corpus(texts, categories=categories)
