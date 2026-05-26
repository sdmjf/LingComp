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
_V11_TARGET_RATIO = 2.25

def compress(text: str) -> str:
    try:
        import re
        text = re.sub(r"\s+", " ", text).strip()
        toks = parse(text)
        if not toks:
            return text
            
        keep_pos = {"PROPN", "NUM", "NOUN", "VERB", "ADJ"}
        kept_tokens = []
        
        for t in toks:
            # Preserve sentence boundaries loosely for the reconstruction LLM
            if t.text in {".", "!", "?"}:
                kept_tokens.append(".")
            # Keep negative particles to prevent meaning reversal
            elif t.dep == "neg" or t.lemma.lower() in {"not", "no", "never", "without"}:
                kept_tokens.append(t.text)
            # Retain named entities explicitly
            elif t.ent_type:
                kept_tokens.append(t.text)
            # Retain highly descriptive parts of speech, skipping general stop words
            elif t.pos in keep_pos and not t.is_stop:
                kept_tokens.append(t.text)
            # Retain causal markers
            elif t.text.lower() in {"because", "since", "although", "unless", "therefore", "however"}:
                kept_tokens.append(t.text)
                
        out = " ".join(kept_tokens)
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
