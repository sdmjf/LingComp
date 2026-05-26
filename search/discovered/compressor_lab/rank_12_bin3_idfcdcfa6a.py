"""High-compression seed compressor for OpenEvolve.

Auto-generated from ``openevolve_based.seeds_high_comp``. The V11
target-ratio wrapper (imported from ``evolve_compressor_mb.seeds``)
truncates the output to ``src_n / target_ratio`` tokens, forcing this
compressor into its target compression bin regardless of the inner
pipeline's natural behavior.
"""
import re
import math
import sys
import os

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evolve_compressor_mb.compression_helpers import (
    parse,
    sentences,
    noun_chunks,
    entities,
    subtree,
    content_words,
    dedupe_similar_sentences,
    merge_short_adjacent_sentences,
    collapse_repeated_entities,
    compress_enumeration_blocks,
    preserve_causal_connectives,
    keep_temporal_chain,
    CAUSAL_CONNECTIVES,
)


# EVOLVE-BLOCK-START
# --- V11 target-ratio enforcement (injected by get_seed_codes) ---
_V11_TARGET_RATIO = 1.75

def compress(text: str) -> str:
    try:
        src_n = max(1, len(text.split()))
        target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))

        toks = parse(text)
        # First sentence boundary for position bonus
        sent_list = sentences(text)
        first_sent_end = sent_list[0][1] if sent_list else len(text)

        scored_tokens = []
        for i, t in enumerate(toks):
            score = 0
            low = t.text.lower()

            # Critical information — always keep
            if t.dep == "neg" or low in {"not", "never", "no", "none", "without"}:
                score += 100
            elif t.ent_type:
                score += 90
            elif len(t.text) > 1 and t.text.isupper():
                score += 85
            elif t.pos == "NUM" or low.isdigit():
                score += 80
            elif low in {"who", "what", "where", "when", "why", "how", "which"}:
                score += 75

            # Key content words
            if t.pos == "PROPN":
                score += 70
            elif t.pos == "NOUN":
                score += 60
            elif t.pos == "VERB":
                if low not in {"is","are","was","were","be","been","being","have","has","had","do","does","did","can","could","would","should"}:
                    score += 50
                else:
                    score -= 10
            elif t.pos == "ADJ":
                score += 40

            # Causal / logical connectives
            if low in CAUSAL_CONNECTIVES or low in {"because","however","therefore","although","unless","but","since","except"}:
                score += 35

            # Syntactic role tie-breaker
            if t.dep in {"nsubj", "nsubjpass", "dobj", "pobj", "ROOT", "attr"}:
                score += 5

            # First-sentence topic bonus (char offset check)
            if hasattr(t, "idx") and t.idx < first_sent_end:
                score += 8

            # Capitalized mid-sentence technical term
            if t.text.istitle() and t.pos != "PROPN" and i > 0 and toks[i-1].pos != "PUNCT":
                score += 15

            # Penalties for low-information tokens
            if t.pos in {"PUNCT", "SPACE", "SYM"}:
                score -= 100
            elif t.pos == "DET" or low in {"a", "an", "the"}:
                score -= 50
            elif t.pos == "PRON" and low in {"it","its","this","that","there","they","them","their"}:
                score -= 30
            elif t.pos == "CCONJ" and low in {"and", "or"}:
                score -= 20
            elif t.pos == "ADP":
                score -= 10

            scored_tokens.append((score, i, t.text))

        # Select globally highest-scoring target_n tokens, restore document order
        scored_tokens.sort(key=lambda x: x[0], reverse=True)
        best = scored_tokens[:target_n]
        best.sort(key=lambda x: x[1])
        out = " ".join(x[2] for x in best)
        return out if out.strip() else text
    except Exception:
        return text

_V11_BASE_COMPRESS = compress
def compress(text: str) -> str:
    import re as _re
    raw = _V11_BASE_COMPRESS(text)
    t = _re.sub(r"\s+", " ", text or "").strip()
    src_toks = t.split()
    src_n = max(1, len(src_toks))
    target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))
    out_toks = (raw or "").split()
    if not out_toks:
        return " ".join(src_toks[:target_n])
    if len(out_toks) > target_n:
        return " ".join(out_toks[:target_n])
    if len(out_toks) < target_n:
        _seen = set(out_toks)
        _extra = []
        _need = target_n - len(out_toks)
        for _w in src_toks:
            if _w not in _seen:
                _extra.append(_w)
                _seen.add(_w)
                if len(_extra) >= _need:
                    break
        return " ".join(out_toks + _extra)
    return raw
# EVOLVE-BLOCK-END
