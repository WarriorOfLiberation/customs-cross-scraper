"""Dense embedding retriever; defaults to BAAI/bge-m3 (1024-dim, 8192-token context).

Pipeline:
  index(split):
    - load model on auto-detected device (cuda if available, else cpu)
    - encode every corpus document (no prefix for bge-m3, normalized)
    - cache embeddings to disk (~38 MB for 9304 × 1024 × float32)
  warmup(query_texts):
    - batch-encode all queries in one forward pass; cache by hash for fast
      score_all
  score_all(query_text):
    - return cosine similarity over the corpus = dot product (both normalized)

Why BGE-M3 (instead of BGE-large-en-v1.5):
  - **8192-token context** (vs 512 for bge-large). Our corpus docs are
    capped at 30K chars (~7-8K tokens) and queries are ~1100 chars (~300 tokens);
    bge-large would silently truncate documents to ~2K chars, losing most of
    the body. M3 handles them in a single pass.
  - 1024-dim float32 (same as bge-large; cache shape unchanged).
  - **Symmetric** — no query prefix required (the bge-large
    "Represent this sentence for searching relevant passages: " prefix is
    bge-large-specific and explicitly NOT recommended for bge-m3).
  - Slower to encode per token (8192-context attention is heavier), but
    one-time and cached.

To switch back to bge-large, pass `model_name="BAAI/bge-large-en-v1.5"` to
the constructor; we auto-set the query prefix based on model name.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))

from data import Split  # noqa: E402
from retrievers.base import Retriever  # noqa: E402

CACHE_DIR = _HERE.parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)


def _slug(model_name: str) -> str:
    return model_name.replace("/", "_").replace("-", "_").replace(".", "_")


def _text_hash(s: str) -> str:
    return hashlib.md5(s.encode("utf-8", errors="ignore")).hexdigest()


def _default_query_prefix(model_name: str) -> str:
    """Pick the query prefix that matches each model's training convention.

    - bge-large/base/small (English v1.5): asymmetric, requires the
      "Represent this sentence for searching relevant passages: " prefix
    - bge-m3: symmetric, no prefix
    - e5 / bge-en-icl (newer BGE): different conventions; documented per-model
    """
    name = model_name.lower()
    asymmetric_bge = ("bge-large-en", "bge-base-en", "bge-small-en")
    if any(s in name for s in asymmetric_bge):
        return "Represent this sentence for searching relevant passages: "
    # bge-m3 and most newer encoders: symmetric
    return ""


class DenseRetriever(Retriever):
    def __init__(self, *, name: str = "dense",
                 model_name: str = "BAAI/bge-m3",
                 normalize: bool = True,
                 device: Optional[str] = None,
                 batch_size: int = 4,
                 max_seq_length: int = 4096,
                 fp16: bool = True,
                 query_prefix: Optional[str] = None):
        """
        Defaults are tuned for an A100 MIG slice sharing memory with vLLM:
          - batch_size=4: keeps attention buffers small
          - max_seq_length=4096: still 8× bge-large's 512; covers >95% of our
            corpus docs without truncation (median ~1.5K tokens)
          - fp16=True: halves model + activation memory at the cost of a
            negligible recall drop on retrieval tasks

        Increase batch_size to 16-32 if running on a dedicated GPU.
        """
        self.name = name
        self.model_name = model_name
        self.normalize = normalize
        self.device = device  # auto-detected at first model load if None
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.fp16 = fp16
        self.query_prefix = (query_prefix
                              if query_prefix is not None
                              else _default_query_prefix(model_name))
        self._model = None  # lazy
        self._embeddings: Optional[np.ndarray] = None  # (N, D) float32
        self._ids: list[str] = []
        self._id_to_idx: dict[str, int] = {}
        # Cache from query-text-hash → query embedding (filled by warmup)
        self._query_emb_cache: dict[str, np.ndarray] = {}

    # ----- Lazy model load -----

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
        print(f"  [dense] loading {self.model_name} on {self.device} "
              f"(fp16={self.fp16 and self.device != 'cpu'}, "
              f"max_seq_length={self.max_seq_length}, batch_size={self.batch_size})...",
              flush=True)
        self._model = SentenceTransformer(self.model_name, device=self.device, **kwargs)
        if self.max_seq_length is not None:
            self._model.max_seq_length = self.max_seq_length

    # ----- Indexing -----

    def index(self, split: Split) -> None:
        self._ids = list(split.corpus_ids)
        self._id_to_idx = {rn: i for i, rn in enumerate(self._ids)}

        cache_path = CACHE_DIR / f"dense_{_slug(self.model_name)}_corpus.npy"
        if cache_path.exists():
            arr = np.load(cache_path)
            if arr.shape[0] == len(self._ids):
                self._embeddings = arr.astype(np.float32, copy=False)
                print(f"  [dense] loaded cached embeddings {arr.shape} from {cache_path.name}",
                      flush=True)
                return
            # Stale cache (corpus size changed) — fall through and re-encode
            print(f"  [dense] stale cache (got {arr.shape[0]} rows, expected "
                  f"{len(self._ids)}); re-encoding", flush=True)

        self._load_model()
        texts = [split.corpus_text[rn] for rn in self._ids]
        print(f"  [dense] encoding {len(texts):,} corpus docs (batch={self.batch_size})...",
              flush=True)
        embs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32, copy=False)
        np.save(cache_path, embs)
        self._embeddings = embs
        print(f"  [dense] cached {embs.shape} → {cache_path.name}", flush=True)

    # ----- Warmup: batch-encode queries -----

    def warmup(self, query_texts: list[str]) -> None:
        if not query_texts:
            return
        self._load_model()
        prefixed = [self.query_prefix + q for q in query_texts]
        print(f"  [dense] warming up: encoding {len(prefixed):,} queries"
              f"{' with prefix' if self.query_prefix else ''}...", flush=True)
        embs = self._model.encode(
            prefixed,
            batch_size=max(self.batch_size, 16),
            normalize_embeddings=self.normalize,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32, copy=False)
        for q, e in zip(query_texts, embs):
            self._query_emb_cache[_text_hash(q)] = e

    # ----- Per-query scoring -----

    def score_all(self, query_text: str) -> np.ndarray:
        """Cosine similarity over corpus, indexed in self._ids order.

        Both sides are unit-normalized so cosine = dot product. Result is a
        float32 ndarray of shape (n_corpus,).
        """
        h = _text_hash(query_text)
        q_emb = self._query_emb_cache.get(h)
        if q_emb is None:
            self._load_model()
            q_emb = self._model.encode(
                [self.query_prefix + query_text],
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0].astype(np.float32, copy=False)
            self._query_emb_cache[h] = q_emb
        # (N, D) @ (D,) → (N,)
        return self._embeddings @ q_emb

    # ----- Top-K retrieval (mirrors BM25Retriever pattern) -----

    def retrieve(self, query_id: str, k: int,
                 query_text: Optional[str] = None) -> list[tuple[str, float]]:
        if query_text is None:
            raise ValueError(f"{self.name} needs query_text.")
        scores = self.score_all(query_text).astype(np.float64, copy=True)
        if query_id in self._id_to_idx:
            scores[self._id_to_idx[query_id]] = -np.inf
        top = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top
                if scores[i] > -np.inf]
