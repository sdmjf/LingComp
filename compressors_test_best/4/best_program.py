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
_V11_TARGET_RATIO = 4.0

def compress(text: str) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return "."
    src = t.split()
    target = max(1, int(round(len(src) / _V11_TARGET_RATIO)))
    try:
        toks = parse(t)
        causal = set(preserve_causal_connectives(t))
        temporal = set(keep_temporal_chain(t))
    except Exception:
        toks, causal, temporal = [], set(), set()
    if not toks:
        return " ".join(src[:target]) or "."

    neg = {"not","no","never","without","none","nor","n't"}
    modal = {"can","could","may","might","must","should","will","would"}
    deps = {"ROOT","nsubj","nsubjpass","dobj","iobj","attr","pobj","ccomp","xcomp"}
    time = {"before","after","when","while","during","first","then","next","finally"}

    cand = []
    for i, tok in enumerate(toks):
        w = tok.text.strip()
        if not w or re.fullmatch(r"[\W_]+", w):
            continue
        lo = w.lower().strip(".,;:!?()[]{}\"'")
        s = 0
        if tok.ent_type: s += 12
        if tok.pos in {"PROPN","NUM"}: s += 10
        elif tok.pos == "NOUN": s += 7
        elif tok.pos == "VERB": s += 6
        elif tok.pos == "ADJ": s += 3
        elif tok.pos in {"ADV","AUX"}: s += 2
        if tok.dep in deps: s += 4
        if tok.dep == "neg" or lo in neg or lo in modal: s += 9
        if i in causal: s += 8
        if i in temporal or lo in time: s += 5
        if any(ch.isdigit() for ch in w): s += 5
        cand.append((i, s, w))

    if not cand:
        return " ".join(src[:target]) or "."

    keep = set()
    # Spread anchors protect answers in later sentences from prefix truncation.
    anchors = min(len(cand), max(1, target // 3))
    for b in range(anchors):
        seg = cand[b * len(cand) // anchors:(b + 1) * len(cand) // anchors]
        if seg:
            keep.add(max(seg, key=lambda x: (x[1], -x[0]))[0])

    for i, _, _ in sorted(cand, key=lambda x: (-x[1], x[0])):
        if len(keep) >= target:
            break
        keep.add(i)

    out = [toks[i].text for i in sorted(keep)]
    if len(out) < target:
        seen = set(out)
        for w in src:
            if w not in seen:
                out.append(w); seen.add(w)
            if len(out) >= target:
                break
        j = 0
        while len(out) < target:
            out.append(src[j % len(src)])
            j += 1
    return " ".join(out[:target]) or "."
# EVOLVE-BLOCK-END
