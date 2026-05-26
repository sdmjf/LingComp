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
    import re as _re
    t = _re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return " "
    src_toks = t.split()
    src_n = max(1, len(src_toks))
    target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))

    try:
        tokens = parse(t)
        if not tokens:
            return " ".join(src_toks[:target_n]) or " "

        # Collect high-value indices with soft priorities instead of rigid tiers.
        keep = []
        seen = set()

        def add(i):
            if 0 <= i < len(tokens) and i not in seen:
                seen.add(i)
                keep.append(i)

        # 1) Always prefer sentence roots and their compact argument skeleton.
        roots = [i for i, tok in enumerate(tokens) if tok.dep == "ROOT"]
        for ridx in roots:
            for sub_i in subtree(tokens, ridx):
                tok = tokens[sub_i]
                if tok.dep in {"ROOT", "nsubj", "nsubjpass", "dobj", "iobj",
                               "attr", "ccomp", "xcomp", "acomp", "neg"} or tok.ent_type:
                    add(sub_i)

        # 2) Preserve global answer-bearing cues: entities, numbers, negation,
        # causal / temporal markers, and named chunks.
        cue_words = {
            "not","no","never","without","because","therefore","however","although",
            "before","after","during","when","where","why","first","second","third",
            "then","finally","next","since","while","if","unless","until","once"
        }
        for i, tok in enumerate(tokens):
            lw = tok.text.lower().strip(".,;:!?")
            if tok.ent_type or tok.pos == "NUM" or tok.dep == "neg" or lw in cue_words:
                add(i)

        for i in preserve_causal_connectives(t):
            add(i)
        for i in keep_temporal_chain(t):
            add(i)

        for s, e, chunk_txt in noun_chunks(t):
            # keep the last noun/proper noun in each chunk; if unavailable, keep a
            # representative token from the chunk.
            for tok in reversed(tokens):
                if tok.idx >= s and tok.idx < e and tok.pos in {"NOUN", "PROPN"}:
                    add(tok.idx)
                    break
            else:
                for tok in tokens:
                    if tok.idx >= s and tok.idx < e:
                        add(tok.idx)
                        break

        # Order-preserving output with a budget-aware fill.
        keep = sorted(keep)
        if len(keep) > target_n:
            # Mix priority and even coverage, rather than front-truncating.
            chosen = set()
            pri = []
            for i in keep:
                w = tokens[i].text
                lw = w.lower().strip(".,;:!?")
                if tok.ent_type or w[:1].isupper() or any(c.isdigit() for c in w) or lw in cue_words:
                    pri.append(i)
            for i in pri[:max(1, target_n // 2)]:
                chosen.add(i)
            if target_n > 1:
                for k in range(target_n):
                    chosen.add(round(k * (len(keep) - 1) / max(1, target_n - 1)))
                    if len(chosen) >= target_n:
                        break
            for i in keep:
                if len(chosen) >= target_n:
                    break
                chosen.add(i)
            keep = sorted(chosen)[:target_n]

        out_words = [tokens[i].text for i in keep]
        if len(out_words) < target_n:
            seen_words = set(out_words)
            for w in src_toks:
                if w not in seen_words:
                    out_words.append(w)
                    seen_words.add(w)
                    if len(out_words) >= target_n:
                        break
            if len(out_words) < target_n:
                out_words.extend(src_toks[: target_n - len(out_words)])

        return " ".join(out_words[:target_n]) or " "
    except Exception:
        # Conservative fallback: preserve a spread of the source, not only the prefix.
        if src_n <= target_n:
            return t or " "
        idxs = {round(i * (src_n - 1) / max(1, target_n - 1)) for i in range(target_n)}
        return " ".join(src_toks[i] for i in sorted(idxs)) or " "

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
