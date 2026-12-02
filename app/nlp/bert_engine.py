"""Offline 12-layer Multilingual BERT encoder for semantic classification and duplicate matching."""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Dict, List, Optional

import numpy as np

try:
    import torch
    from transformers import AutoModel, AutoTokenizer

    _HAS_TRANSFORMERS = True
except Exception:
    torch = None  # type: ignore
    AutoModel = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    _HAS_TRANSFORMERS = False


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL_BERT_DIR = os.path.join(BASE_DIR, ".model_cache", "mbert-minilm")


class MultilingualBertEngine:
    """Thread-safe wrapper around cached 12-layer Multilingual BERT (384-d L2 embeddings)."""

    def __init__(self, model_dir: str = LOCAL_BERT_DIR) -> None:
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device = "cpu"
        self._cache: Dict[str, np.ndarray] = {}
        self.available: bool = False
        self.model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self._try_load()

    def _try_load(self) -> None:
        if not _HAS_TRANSFORMERS or not os.path.isdir(self.model_dir):
            self.available = False
            return
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            self._model = AutoModel.from_pretrained(self.model_dir, local_files_only=True)
            self._model.eval()
            if torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self._device = "mps"
                self._model = self._model.to(self._device)
            else:
                self._device = "cpu"
            self.available = True
        except Exception:
            self._tokenizer = None
            self._model = None
            self.available = False

    def encode_texts(self, texts: List[str], batch_size: int = 32, max_length: int = 128) -> Optional[np.ndarray]:
        """Encode texts into L2-normalized 384-d float32 BERT embeddings."""
        if not self.available or self._tokenizer is None or self._model is None or torch is None:
            return None
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        cleaned = [(t or "").strip() or "empty" for t in texts]
        keys = [hashlib.sha256(txt.encode("utf-8")).hexdigest() for txt in cleaned]

        missing_indices: List[int] = []
        missing_texts: List[str] = []
        for idx, (k, txt) in enumerate(zip(keys, cleaned)):
            if k not in self._cache:
                missing_indices.append(idx)
                missing_texts.append(txt)

        if missing_texts:
            computed: List[np.ndarray] = []
            with self._lock:
                with torch.no_grad():
                    for i in range(0, len(missing_texts), batch_size):
                        chunk = missing_texts[i : i + batch_size]
                        encoded = self._tokenizer(
                            chunk,
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                            return_tensors="pt",
                        )
                        if self._device != "cpu":
                            encoded = {k: v.to(self._device) for k, v in encoded.items()}
                        outputs = self._model(**encoded)
                        mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                        pooled = (outputs.last_hidden_state * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                        normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                        computed.append(normed.detach().cpu().numpy().astype(np.float32))
            stacked = np.vstack(computed)
            if len(self._cache) > 4096:
                self._cache.clear()
            for idx, vec in zip(missing_indices, stacked):
                self._cache[keys[idx]] = vec

        return np.vstack([self._cache[k] for k in keys])

    def cosine_similarities(self, query: str, candidates: List[str]) -> Optional[np.ndarray]:
        """Compute cosine similarities between query and candidate texts using Multilingual BERT."""
        if not self.available or not candidates:
            return None
        embs = self.encode_texts([query] + candidates)
        if embs is None or len(embs) < 2:
            return None
        q_vec = embs[0]
        c_mat = embs[1:]
        sims = np.dot(c_mat, q_vec)
        return np.clip(sims, 0.0, 1.0)


_ENGINE_SINGLETON: Optional[MultilingualBertEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_bert_engine() -> MultilingualBertEngine:
    """Return shared MultilingualBertEngine singleton."""
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        with _ENGINE_LOCK:
            if _ENGINE_SINGLETON is None:
                _ENGINE_SINGLETON = MultilingualBertEngine()
    return _ENGINE_SINGLETON
