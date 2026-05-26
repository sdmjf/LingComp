"""Lightweight embedding-based semantic similarity with baseline normalization.

Provides a cheap, dense signal for evaluating compression quality without
LLM calls.

Key insight: raw cosine similarity is misleading because even unrelated
sentence pairs score 0.3-0.5. We pre-compute a baseline from random sample
pairs, then normalize:
    normalized_sim = (actual - baseline) / (1.0 - baseline)
This gives:
    ~0.0 = no better than random pairs (no semantic preservation)
    ~1.0 = near-identical meaning (perfect preservation)
    <0.0 = worse than random (actively corrupted — penalize)
"""

from __future__ import annotations

import random
from typing import Optional

# ---------------------------------------------------------------------------
# Lazy-loaded embedding model
# ---------------------------------------------------------------------------

_embed_model = None
_embed_mode: Optional[str] = None  # "transformer" | "tfidf" | "none"


def _init_embedder():
    """Try sentence-transformers, fall back to TF-IDF, then token overlap."""
    global _embed_model, _embed_mode

    if _embed_mode is not None:
        return

    # Try sklearn TF-IDF first (lighter, more reliable)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        _embed_model = TfidfVectorizer(max_features=5000, stop_words="english")
        _embed_mode = "tfidf"
        return
    except ImportError:
        pass

    # Try sentence-transformers (heavier but higher quality)
    try:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        _embed_mode = "transformer"
        return
    except (ImportError, Exception):
        pass

    _embed_mode = "none"


# ---------------------------------------------------------------------------
# Raw similarity
# ---------------------------------------------------------------------------

def _raw_similarity(text_a: str, text_b: str) -> float:
    """Compute raw cosine similarity between two texts. Returns [0, 1]."""
    _init_embedder()

    if not text_a.strip() or not text_b.strip():
        return 0.0

    if _embed_mode == "transformer":
        import numpy as np
        embeddings = _embed_model.encode([text_a, text_b], normalize_embeddings=True)
        sim = float(np.dot(embeddings[0], embeddings[1]))
        return max(0.0, min(1.0, sim))

    if _embed_mode == "tfidf":
        import numpy as np
        try:
            tfidf_matrix = _embed_model.fit_transform([text_a, text_b])
            sim = float((tfidf_matrix[0] @ tfidf_matrix[1].T).toarray()[0, 0])
            return max(0.0, min(1.0, sim))
        except Exception:
            return _token_overlap(text_a, text_b)

    return _token_overlap(text_a, text_b)


def _token_overlap(text_a: str, text_b: str) -> float:
    """Simple token-level Jaccard similarity as last-resort fallback."""
    a = set(text_a.lower().split())
    b = set(text_b.lower().split())
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


# ---------------------------------------------------------------------------
# Baseline computation
# ---------------------------------------------------------------------------

_baseline_sim: Optional[float] = None


def compute_baseline(texts: list[str], n_pairs: int = 50) -> float:
    """Compute baseline similarity from random unrelated text pairs.

    Should be called once during initialization (e.g., in precompute_anchors).
    The baseline represents "how similar are random, unrelated texts?"
    Any meaningful compression should score above this.

    Args:
        texts: list of original texts from the dataset
        n_pairs: number of random pairs to sample

    Returns:
        mean similarity of random (unrelated) pairs
    """
    global _baseline_sim

    if len(texts) < 2:
        _baseline_sim = 0.0
        return 0.0

    rng = random.Random(42)  # deterministic for reproducibility
    pairs = []
    for _ in range(min(n_pairs, len(texts) * (len(texts) - 1) // 2)):
        i, j = rng.sample(range(len(texts)), 2)
        pairs.append((texts[i], texts[j]))

    sims = [_raw_similarity(a, b) for a, b in pairs]
    _baseline_sim = sum(sims) / max(len(sims), 1)
    return _baseline_sim


def get_baseline() -> float:
    """Get the pre-computed baseline, or a reasonable default."""
    if _baseline_sim is not None:
        return _baseline_sim
    # Default: typical baseline for sentence-transformers on diverse text
    return 0.35


# ---------------------------------------------------------------------------
# Normalized similarity (the public API)
# ---------------------------------------------------------------------------

def semantic_similarity(text_a: str, text_b: str) -> float:
    """Compute baseline-normalized semantic similarity.

    Returns a float where:
        ~0.0 = no better than random pairs (no semantic preservation)
        ~1.0 = near-identical meaning
        <0.0 = worse than random (clamped to -0.5 to avoid extreme penalties)
        >1.0 = not possible (clamped to 1.0)

    The normalization makes the score independent of the embedding model
    and dataset characteristics.
    """
    raw = _raw_similarity(text_a, text_b)
    baseline = get_baseline()

    if baseline >= 1.0:
        return 0.0

    normalized = (raw - baseline) / (1.0 - baseline)
    return max(-0.5, min(1.0, normalized))
