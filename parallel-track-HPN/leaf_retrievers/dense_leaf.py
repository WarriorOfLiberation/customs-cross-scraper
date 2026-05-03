"""Dense (BGE-M3) over HTSUS leaf text.

Encodes each leaf's text once, caches to .cache/dense_leaves_{model_slug}_{field}.npy.
Compared to BM25-over-leaf-text the dense baseline should help (semantic
matching for short descriptions), but the lexical-mismatch ceiling remains —
the discriminating signal between sibling leaves is often non-textual.

Variants:
  field='leaf'   — encode the description string only
  field='notes'  — encode the breadcrumb-augmented description (default)
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from data import HPNData  # noqa: E402
from leaf_retrievers.base import LeafRetriever  # noqa: E402

CACHE_DIR = _HERE.parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)


def _slug(name: str) -> str:
    return name.replace("/", "_").replace("-", "_").replace(".", "_")


def _text_hash(s: str) -> str:
    return hashlib.md5(s.encode("utf-8", errors="ignore")).hexdigest()


class DenseLeafRetriever(LeafRetriever):
    def __init__(self, *, field: str = "notes",
                 model_name: str = "BAAI/bge-m3",
                 normalize: bool = True,
                 device: Optional[str] = None,
                 batch_size: int = 16,
                 max_seq_length: int = 512,
                 fp16: bool = True,
                 name: Optional[str] = None):
        if field not in ("leaf", "notes"):
            raise ValueError(f"field must be 'leaf' or 'notes', got {field!r}")
        self.field = field
        self.model_name = model_name
        self.normalize = normalize
        self.device = device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.fp16 = fp16
        self.name = name or f"dense_{field}"
        self._model = None
        self._embeddings: Optional[np.ndarray] = None  # (n_leaves, D) float32
        self._leaf_ids: list[str] = []
        self._query_cache: dict[str, np.ndarray] = {}

    def _load_model(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        import torch
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {}
        if self.fp16 and self.device != "cpu":
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        print(f"  [dense_leaf] loading {self.model_name} on {self.device} "
              f"(fp16={self.fp16 and self.device != 'cpu'}, "
              f"max_seq_length={self.max_seq_length})...", flush=True)
        self._model = SentenceTransformer(self.model_name, device=self.device, **kwargs)
        if self.max_seq_length is not None:
            self._model.max_seq_length = self.max_seq_length

    def index(self, data: HPNData) -> None:
        self._leaf_ids = list(data.leaf_ids)
        if self.field == "leaf":
            texts = [data.leaf_text.get(h8, h8) for h8 in self._leaf_ids]
        else:
            texts = [data.leaf_notes_text.get(h8, data.leaf_text.get(h8, h8))
                     for h8 in self._leaf_ids]

        cache = CACHE_DIR / f"dense_leaves_{_slug(self.model_name)}_{self.field}.npy"
        if cache.exists():
            arr = np.load(cache)
            if arr.shape[0] == len(self._leaf_ids):
                self._embeddings = arr.astype(np.float32, copy=False)
                print(f"  [dense_leaf] loaded cached embeddings {arr.shape} from "
                      f"{cache.name}", flush=True)
                return
            print(f"  [dense_leaf] stale cache (got {arr.shape[0]} rows, expected "
                  f"{len(self._leaf_ids)}); re-encoding", flush=True)

        self._load_model()
        print(f"  [dense_leaf] encoding {len(texts):,} leaf texts (field={self.field}, "
              f"batch={self.batch_size})...", flush=True)
        embs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32, copy=False)
        np.save(cache, embs)
        self._embeddings = embs
        print(f"  [dense_leaf] cached {embs.shape} → {cache.name}", flush=True)

    def warmup(self, query_texts: list[str]) -> None:
        if not query_texts:
            return
        self._load_model()
        print(f"  [dense_leaf] warming up: encoding {len(query_texts):,} queries...",
              flush=True)
        embs = self._model.encode(
            query_texts,
            batch_size=max(self.batch_size, 16),
            normalize_embeddings=self.normalize,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32, copy=False)
        for q, e in zip(query_texts, embs):
            self._query_cache[_text_hash(q)] = e

    def score_leaves(self, query_text: str) -> np.ndarray:
        h = _text_hash(query_text)
        q_emb = self._query_cache.get(h)
        if q_emb is None:
            self._load_model()
            q_emb = self._model.encode(
                [query_text],
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0].astype(np.float32, copy=False)
            self._query_cache[h] = q_emb
        return (self._embeddings @ q_emb).astype(np.float64, copy=False)
