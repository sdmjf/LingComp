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
_V11_TARGET_RATIO = 2.0

def compress(text: str) -> str:
    try:
        import re
        text = re.sub(r"\s+", " ", text).strip()
        toks = parse(text)
        if not toks:
            return text

        keep_pos = {"PROPN", "NUM", "NOUN", "VERB", "ADJ", "ADV", "SYM"}
        connectives = {"because", "since", "although", "unless", "therefore", "however", "but", "or", "if", "when", "while", "before", "after", "during", "despite", "who", "what", "where", "why", "how"}
        
        kept = []
        for t in toks:
            # Maintain sentence and clause boundaries
            if t.text in {".", "!", "?", ",", ":", ";"}:
                kept.append(t.text)
            # Essential for exact answers
            elif t.ent_type:
                kept.append(t.text)
            # Negative semantics
            elif t.dep == "neg" or t.lemma.lower() in {"not", "no", "never", "without", "none"}:
                kept.append(t.text)
            # Logical flow and question words
            elif t.lemma.lower() in connectives:
                kept.append(t.text)
            # Coreference hints to prevent ambiguity
            elif t.pos == "PRON" and t.lemma.lower() in {"he", "she", "it", "they", "his", "her", "their", "its"}:
                kept.append(t.text)
            # Core descriptive content
            elif t.pos in keep_pos and not t.is_stop:
                kept.append(t.text)

        out = " ".join(kept)
        # Cleanup isolated punctuation spaces
        out = re.sub(r" ([.,?!:;])", r"\1", out)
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
