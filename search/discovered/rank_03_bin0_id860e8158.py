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
_V11_TARGET_RATIO = 1.5

import os as _os, pickle as _pk
_CP = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..",
                    "openevolve_based_gpu", "_precomputed_structures.pkl")
try:
    with open(_CP, "rb") as _fh:
        _C = _pk.load(_fh)
except Exception:
    _C = {}

def compress(text: str) -> str:
    try:
        import re
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
            
        entry = None
        for _e in _C.values():
            if getattr(_e, 'text', None) == text:
                entry = _e
                break

        zf = getattr(entry, 'zipf_freqs', {}) if entry else {}

        sents = sentences(text)
        if not sents:
            return text

        # 1. Score sentences by average rarity of words (Zipf surprisal proxy)
        # to find info-dense sentences, and reward named entities
        scores = []
        for _, _, st in sents:
            toks = parse(st)
            if not toks:
                scores.append(0)
                continue
            
            ent_bonus = sum(2.0 for t in toks if t.ent_type)
            num_bonus = sum(1.5 for t in toks if t.pos == "NUM")
            causal_bonus = 2.0 if any(c in st.lower() for c in CAUSAL_CONNECTIVES) else 0.0
            # Surprisal proxy: 6.0 - zipf_frequency (lower freq means rarer)
            rarity = sum(max(0.0, 6.0 - zf.get(t.text.lower(), 4.0)) for t in toks)
            scores.append((ent_bonus + num_bonus + rarity + causal_bonus) / len(toks))

        # 2. Keep top sentences until we reach target budget
        src_n = len(text.split())
        target_n = int(src_n / _V11_TARGET_RATIO)
        
        ranked_idxs = sorted(range(len(sents)), key=lambda i: scores[i], reverse=True)
        
        kept_idxs = []
        cur_toks = 0
        for i in ranked_idxs:
            slen = len(sents[i][2].split())
            if cur_toks + slen <= int(target_n * 1.4) + 15:  # Overshoot slightly anticipating dep-drop
                kept_idxs.append(i)
                cur_toks += slen

        # Always keep the first sentence if not kept (serves as topic/lead)
        if 0 not in kept_idxs and sents:
            kept_idxs.append(0)

        kept_idxs = sorted(list(set(kept_idxs)))
        
        # 3. Within kept sentences, selectively drop determiners, auxiliaries, coords
        # to tighten further without losing SVO structures, guaranteeing dense packing.
        drop_deps = {"det", "aux", "punct", "cc"}
        pieces = []
        for i in kept_idxs:
            toks = parse(sents[i][2])
            words = [t.text for t in toks if t.dep not in drop_deps]
            pieces.append(" ".join(words))

        res = " ".join(pieces)
        return res if res.strip() else text

    except Exception:
        # Conservative safe fallback
        return " ".join(text.split()[:max(1, len(text.split()) // 2)])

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
        _need = target_n - len(out_toks)
        # Prefer informative padding: proper nouns > numbers > long content words
        _candidates = [(i, w) for i, w in enumerate(src_toks) if w not in _seen]
        def _pscore(iw):
            w = iw[1].strip('.,;:!?"\'')
            if w and w[0].isupper() and len(w) > 1: return 2
            if _re.search(r'\d', w): return 1
            return 0
        _candidates.sort(key=_pscore, reverse=True)
        _extra = [w for _, w in _candidates[:_need]]
        return " ".join(out_toks + _extra)
    return raw
# EVOLVE-BLOCK-END
