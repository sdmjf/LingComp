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
_V11_TARGET_RATIO = 2.5

def compress(text: str) -> str:
    # Preserve answer-bearing tokens rather than just deleting function words.
    # Keep entities, numbers, predicates, modifiers, negation, and discourse cues.
    try:
        t = re.sub(r"\s+", " ", text or "").strip()
        toks = parse(t)
        if not toks:
            return t
        cue = {"not","no","never","without","because","therefore","however",
               "although","before","after","during","when","where","why",
               "first","second","third","then","finally","next"}
        keep = []
        for x in toks:
            lw = x.text.lower().strip(".,;:!?")
            if (x.ent_type or x.pos in {"PROPN","NOUN","VERB","ADJ","ADV","NUM"} or
                x.dep == "neg" or lw in cue):
                keep.append(x.text)
        return " ".join(keep) if keep else t
    except Exception:
        return text or " "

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
        # Avoid front-only truncation: keep answer-like tokens plus even coverage
        # across the whole compressed stream, preserving original order.
        keep = set()
        pri = []
        for i, w in enumerate(out_toks):
            lw = w.lower().strip(".,;:!?")
            if any(c.isdigit() for c in w) or w[:1].isupper() or lw in {
                "not","no","never","without","because","therefore","however",
                "although","before","after","during","first","second","then","finally"
            }:
                pri.append(i)
        for i in pri[:max(1, target_n * 2 // 3)]:
            keep.add(i)
        if target_n > 1:
            for k in range(target_n * 2):
                keep.add(round(k * (len(out_toks) - 1) / max(1, target_n * 2 - 1)))
                if len(keep) >= target_n:
                    break
        for i in range(len(out_toks)):
            if len(keep) >= target_n:
                break
            keep.add(i)
        return " ".join(out_toks[i] for i in sorted(keep)[:target_n])
    if len(out_toks) < target_n:
        _seen = set(out_toks)
        _extra = []
        _need = target_n - len(out_toks)
        # Fill from evenly spaced source positions, not only the beginning.
        for k in range(max(1, len(src_toks))):
            _w = src_toks[round(k * (len(src_toks) - 1) / max(1, len(src_toks) - 1))]
            if _w not in _seen:
                _extra.append(_w)
                _seen.add(_w)
                if len(_extra) >= _need:
                    break
        return " ".join(out_toks + _extra)
    return raw
# EVOLVE-BLOCK-END
