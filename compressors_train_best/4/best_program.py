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
_V11_TARGET_RATIO = 4.0

def compress(text: str) -> str:
    # Conservative semantic sentence extractor: keep answer-bearing sentences,
    # then compact to roughly 1/4 of the source token count.
    import re as _re
    t = _re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return "."
    try:
        src = t.split()
        target = max(3, int(round(len(src) / _V11_TARGET_RATIO)))
        sents = sentences(t)
        toks = parse(t)
        if not toks:
            return " ".join(src[:target]) or "."

        # Score sentences using entities, numbers, causal/temporal markers, and
        # predicate skeletons. This is much more robust than regex-only matching.
        sent_scores = []
        ent_spans = entities(t)
        for s_start, s_end, sent in sents:
            sc = 0.0
            s_toks = parse(sent)
            if not s_toks:
                continue
            if any(tok.ent_type for tok in s_toks):
                sc += 2.5
            if any(tok.pos == "NUM" or _re.search(r"\d", tok.text) for tok in s_toks):
                sc += 2.0
            if any(tok.lemma.lower() in {"not", "no", "never", "without"} or tok.dep == "neg" for tok in s_toks):
                sc += 1.5
            if any(i in preserve_causal_connectives(sent) for i in range(len(s_toks))):
                sc += 1.0
            if any(i in keep_temporal_chain(sent) for i in range(len(s_toks))):
                sc += 1.0
            if any(tok.dep == "ROOT" for tok in s_toks):
                sc += 1.0
            if any(any(s_start <= e[0] < s_end for e in ent_spans) for _ in [0]):
                sc += 1.0
            sent_scores.append((sc, s_start, s_end, sent))

        # Keep best sentences, but preserve original order.
        sent_scores.sort(key=lambda x: (-x[0], x[1]))
        keep_sents = []
        used = 0
        for sc, s_start, s_end, sent in sent_scores:
            words = sent.split()
            if not words:
                continue
            if used + len(words) > target and keep_sents:
                continue
            keep_sents.append((s_start, sent))
            used += len(words)
            if used >= target:
                break
        keep_sents.sort(key=lambda x: x[0])
        out = " ".join(s for _, s in keep_sents).strip()

        # If still too long, prune lightly using token priorities instead of hard truncation.
        if len(out.split()) > target:
            keep = set()
            root_idxs = [i for i, tok in enumerate(toks) if tok.dep == "ROOT"]
            for i, tok in enumerate(toks):
                if tok.ent_type or tok.pos in {"PROPN", "NUM"} or _re.search(r"\d", tok.text):
                    keep.add(i)
            keep |= set(preserve_causal_connectives(t)) | set(keep_temporal_chain(t))
            for r in root_idxs:
                for j in subtree(toks, r):
                    tok = toks[j]
                    if tok.dep in {"ROOT", "nsubj", "nsubjpass", "obj", "dobj", "iobj",
                                   "attr", "oprd", "neg", "advmod", "acomp", "ccomp", "xcomp"}:
                        keep.add(j)
            for s, e, _ in noun_chunks(t):
                cand = [i for i, tok in enumerate(toks) if s <= tok.idx < e and tok.pos in {"NOUN", "PROPN"}]
                if cand:
                    keep.add(cand[-1])

            out_toks = [toks[i].text for i in sorted(keep)]
            if len(out_toks) > target:
                # Spread selections across the sequence to preserve coverage.
                idxs = sorted(set(range(len(out_toks))))[:target]
                out_toks = [out_toks[int(i * (len(out_toks) - 1) / max(1, target - 1))] for i in range(target)]
            out = " ".join(out_toks)

        # Final safety guard.
        return out if out else "."
    except Exception:
        return " ".join(t.split()[:max(3, int(round(len(t.split()) / _V11_TARGET_RATIO)))]) or "."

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
