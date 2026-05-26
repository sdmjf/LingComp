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
_V11_TARGET_RATIO = 6.0

def compress(text: str) -> str:
    try:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            toks = text.split()
            return " ".join(toks[: max(3, len(toks) // 6)]) or toks[0]
        cues = {"who", "what", "when", "where", "why", "how", "which"}
        kept = []
        for idx, (_, _, st) in enumerate(sents):
            low = st.lower()
            words = re.findall(r"\b\w+\b", low)
            if idx == 0 or any(w in cues for w in words) or "?" in st or ":" in st:
                kept.append(st)
        if not kept:
            kept = [sents[0][2]]
        parts = []
        for st in kept:
            toks = parse(st)
            if not toks:
                continue
            drop = set()
            for t in toks:
                if t.dep in {"advcl", "ccomp", "xcomp", "relcl", "acl", "appos"}:
                    drop.update(subtree(toks, t.idx))
            keep = []
            for i, t in enumerate(toks):
                if i in drop:
                    continue
                if t.dep in {"det", "aux", "cop", "mark", "case", "punct"}:
                    continue
                if t.pos == "ADP" and t.lemma.lower() not in {"of", "in", "on", "at", "for", "with", "from", "to", "by", "about", "as"}:
                    continue
                keep.append(t.text)
            if keep:
                parts.append(" ".join(keep))
        out = " ".join(parts) if parts else " ".join(kept)
        out = collapse_repeated_entities(out, 2)
        out = compress_enumeration_blocks(out)
        out = merge_short_adjacent_sentences(out)
        if len(out.split()) < 3:
            out = " ".join(text.split()[:3])
        return re.sub(r"\s+", " ", out).strip()
    except Exception:
        toks = (text or "").split()
        return " ".join(toks[: max(3, len(toks) // 6)]) or (toks[0] if toks else "x")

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
