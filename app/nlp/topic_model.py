"""Topic modeling over citizen grievances using TF-IDF + NMF."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


CIVIC_EXTRA_STOPWORDS = {
    "ward", "stage", "phase", "block", "sector", "road", "street", "nagar",
    "layout", "near", "since", "days", "day", "hours", "week", "weeks",
    "month", "months", "please", "kindly", "request", "immediate", "urgent",
    "immediately", "area", "residents", "citizens", "complaint", "issue",
    "problem", "facing", "past", "last", "causing", "many", "people", "lot",
    "still", "yet", "already", "nothing", "done", "action", "taken", "need",
    "needed", "help", "sir", "madam", "department", "authorities", "location",
}


class GrievanceTopicModeler:
    """Discovers latent civic issue topics across the grievance corpus using NMF."""

    def __init__(self, n_topics: int = 6) -> None:
        self.requested_topics = n_topics
        self.vectorizer = TfidfVectorizer(
            stop_words=list(ENGLISH_STOP_WORDS | CIVIC_EXTRA_STOPWORDS),
            token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
            ngram_range=(1, 2),
            max_df=0.85,
            min_df=1,
            max_features=800,
        )
        self.nmf: NMF | None = None
        self.topics: List[Dict[str, Any]] = []
        self.doc_topic_assignments: List[Dict[str, Any]] = []

    def fit_corpus(self, canonical_texts: List[str], categories: List[str] | None = None) -> List[Dict[str, Any]]:
        """Fit NMF topic model on canonicalized complaint corpus."""
        n_docs = len(canonical_texts)
        if n_docs < 3:
            self.topics = []
            self.doc_topic_assignments = [
                {"topic_id": 0, "topic_label": "General Civic Issues", "topic_score": 1.0, "keywords": []}
                for _ in canonical_texts
            ]
            return self.topics

        clean_docs = [re.sub(r"[^a-zA-Z\s]", " ", t.lower()) for t in canonical_texts]
        tfidf = self.vectorizer.fit_transform(clean_docs)
        vocab = self.vectorizer.get_feature_names_out()

        if len(vocab) < 4:
            self.topics = []
            self.doc_topic_assignments = [
                {"topic_id": 0, "topic_label": "General Civic Issues", "topic_score": 1.0, "keywords": []}
                for _ in canonical_texts
            ]
            return self.topics

        k = min(self.requested_topics, max(2, n_docs // 3), len(vocab) // 2)
        self.nmf = NMF(n_components=k, random_state=42, init="nndsvda", max_iter=400)
        W = self.nmf.fit_transform(tfidf)
        H = self.nmf.components_

        # Build topic descriptors
        topics_meta: List[Dict[str, Any]] = []
        primary_indices = np.argmax(W, axis=1)

        for idx in range(k):
            top_term_idx = np.argsort(H[idx])[::-1][:6]
            keywords = [str(vocab[j]) for j in top_term_idx if H[idx][j] > 0]
            label = self._derive_topic_label(keywords, idx)
            doc_indices = [i for i, p in enumerate(primary_indices) if p == idx]

            dominant_dept = ""
            if categories and doc_indices:
                dept_counts: Dict[str, int] = {}
                for di in doc_indices:
                    dept_counts[categories[di]] = dept_counts.get(categories[di], 0) + 1
                dominant_dept = max(dept_counts.items(), key=lambda x: x[1])[0]

            topics_meta.append(
                {
                    "topic_id": idx,
                    "label": label,
                    "keywords": keywords,
                    "document_count": len(doc_indices),
                    "share_pct": round((len(doc_indices) / n_docs) * 100, 1),
                    "dominant_department": dominant_dept,
                }
            )

        self.topics = sorted(topics_meta, key=lambda t: t["document_count"], reverse=True)
        id_to_meta = {t["topic_id"]: t for t in topics_meta}

        assignments: List[Dict[str, Any]] = []
        for i in range(n_docs):
            row = W[i]
            row_sum = float(np.sum(row))
            best_t = int(primary_indices[i])
            conf = round(float(row[best_t] / row_sum), 2) if row_sum > 0 else round(1.0 / k, 2)
            meta = id_to_meta[best_t]
            assignments.append(
                {
                    "topic_id": best_t,
                    "topic_label": meta["label"],
                    "topic_score": conf,
                    "keywords": meta["keywords"][:4],
                }
            )
        self.doc_topic_assignments = assignments
        return self.topics

    def infer_single(self, canonical_text: str) -> Dict[str, Any]:
        """Infer topic assignment for a single new complaint against the fitted NMF model."""
        if self.nmf is None or not self.topics:
            return {"topic_id": 0, "topic_label": "General Civic Issues", "topic_score": 1.0, "keywords": []}

        clean = re.sub(r"[^a-zA-Z\s]", " ", canonical_text.lower())
        vec = self.vectorizer.transform([clean])
        weights = self.nmf.transform(vec)[0]
        total = float(np.sum(weights))
        if total <= 1e-8:
            fallback = self.topics[0]
            return {
                "topic_id": fallback["topic_id"],
                "topic_label": fallback["label"],
                "topic_score": 0.25,
                "keywords": fallback["keywords"][:4],
            }

        best_t = int(np.argmax(weights))
        meta = next((t for t in self.topics if t["topic_id"] == best_t), self.topics[0])
        return {
            "topic_id": best_t,
            "topic_label": meta["label"],
            "topic_score": round(float(weights[best_t] / total), 2),
            "keywords": meta["keywords"][:4],
        }

    @staticmethod
    def _derive_topic_label(keywords: List[str], topic_id: int) -> str:
        if not keywords:
            return f"Topic {topic_id + 1}"
        # Pick 2-3 non-overlapping descriptive keywords for a clean civic label
        selected: List[str] = []
        for kw in keywords:
            if not any(kw in existing or existing in kw for existing in selected):
                selected.append(kw.title())
            if len(selected) == 3:
                break
        return " / ".join(selected) if selected else f"Topic {topic_id + 1}"
