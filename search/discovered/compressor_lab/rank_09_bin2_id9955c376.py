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
        sents = sentences(text)
        if not sents:
            return text
        src_n = max(1, len(text.split()))
        target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))
        # Score each sentence by information density (weighted signals / word count)
        scored = []
        for idx, (_, _, st) in enumerate(sents):
            toks = parse(st)
            sw = max(1, len(st.split()))
            s = 0.0
            s += 3.0 * sum(1 for t in toks if t.ent_type)
            s += 2.5 * sum(1 for t in toks if t.pos == "NUM")
            s += 4.0 * sum(1 for t in toks if t.dep == "neg")
            s += 1.5 * sum(1 for t in toks if t.pos == "PROPN")
            s += 2.0 * sum(1 for t in toks if t.text.lower() in CAUSAL_CONNECTIVES)
            s += 1.0 * sum(1 for t in toks if t.dep in {"nsubj", "ROOT", "dobj"})
            if idx == 0:
                s += 3.0  # topic sentence bonus
            scored.append((s / sw, idx, st, sw))
        # Greedy fill: pick highest-density sentences until target_n words
        by_density = sorted(scored, key=lambda x: -x[0])
        kept, total = set(), 0
        for density, idx, st, sw in by_density:
            if total >= target_n:
                break
            kept.add(idx)
            total += sw
        selected = [(idx, st) for _, idx, st, _ in sorted(scored, key=lambda x: x[1]) if idx in kept]

        # Budget-aware output: prune the last sentence at token level if it overshoots
        def _prune(st, budget):
            toks = parse(st)
            ts = []
            for i, t in enumerate(toks):
                sc = 0
                low = t.text.lower()
                if t.dep == "neg" or low in {"not","never","no","none"}: sc += 100
                elif t.ent_type: sc += 90
                elif t.pos == "NUM": sc += 80
                elif t.pos == "PROPN": sc += 70
                elif t.pos == "NOUN": sc += 60
                elif t.pos == "VERB" and low not in {"is","are","was","were","be","been","have","has","had"}: sc += 50
                elif t.pos == "ADJ": sc += 40
                if t.dep in {"nsubj","ROOT","dobj","attr"}: sc += 5
                if t.pos in {"PUNCT","SPACE","SYM"}: sc -= 100
                elif t.pos == "DET": sc -= 50
                ts.append((sc, i, t.text))
            ts.sort(key=lambda x: -x[0])
            return " ".join(x[2] for x in sorted(ts[:budget], key=lambda x: x[1]))

        budget = target_n
        out_parts = []
        for idx, st in selected:
            sw = len(st.split())
            if budget <= 0:
                break
            if sw <= budget:
                out_parts.append(st)
                budget -= sw
            else:
                out_parts.append(_prune(st, budget))
                budget = 0
        out = " ".join(out_parts)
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
