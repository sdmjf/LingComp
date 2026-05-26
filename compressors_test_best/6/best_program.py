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
    import re as _re
    t = _re.sub(r"\s+", " ", text or "").strip()
    if not t: return ""
    src_toks = t.split()
    src_n = max(1, len(src_toks))
    target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))
    tokens = parse(t)
    if not tokens or len(tokens) < target_n:
        return " ".join(src_toks[:target_n])

    NEGATION = {"not","no","never","without","none","neither","nor","n't"}
    LIGHT_VERBS = {"is","are","was","were","be","been","being","am",
                   "have","has","had","having",
                   "do","does","did","doing","done",
                   "can","could","may","might","will","would","shall","should"}
    CAUSAL_TEMP = {"because","however","although","unless","therefore","since",
                   "thus","hence","but","if","when","while","despite",
                   "consequently","nevertheless","instead",
                   "who","what","when","where","why","how","which","that"}

    doc_len = max(1, len(tokens))
    scored = []
    for i, tok in enumerate(tokens):
        low = tok.text.lower()
        s = 0.0

        # Critical semantics
        if tok.dep == "neg" or low in NEGATION:
            s += 100.0
        elif tok.ent_type:
            s += 95.0
        elif tok.pos == "NUM" or (low.isdigit() and len(low) < 5):
            s += 85.0
        elif tok.pos == "PROPN":
            s += 80.0
        elif tok.pos == "NOUN":
            s += 70.0
        elif tok.pos == "VERB" and tok.dep == "ROOT":
            s += 65.0
        elif tok.pos == "VERB":
            if tok.lemma.lower() in LIGHT_VERBS:
                s += 10.0
            else:
                s += 50.0
        elif tok.pos == "ADJ":
            s += 45.0
        elif tok.pos == "ADV":
            s += 30.0
        elif tok.lemma.lower() in CAUSAL_TEMP or low in CAUSAL_TEMP:
            s += 60.0
        elif tok.pos in {"DET","CCONJ","SCONJ","AUX","PART","ADP"}:
            s -= 30.0
        elif tok.pos == "PUNCT" and tok.text in {".","!","?"}:
            s += 10.0
        else:
            s += 5.0

        # Syntactic role boosts
        if tok.dep == "ROOT":
            s += 15.0
        elif tok.dep in {"nsubj","nsubjpass","dobj","pobj","iobj","attr"}:
            s += 10.0

        # Positional boost – thesis statement region
        if i < 20:
            s += 10.0

        # Tiny tie-breaker (preserve original order for equal scores)
        s -= (i / doc_len) * 0.0001
        scored.append((s, i))

    scored.sort(reverse=True)
    keep_idx = sorted([i for _, i in scored[:target_n]])
    out_toks = [tokens[i].text for i in keep_idx]
    out = " ".join(out_toks)
    out = _re.sub(r"\s+", " ", out).strip()

    # Enforce exact target token count
    out_split = out.split()
    if len(out_split) > target_n:
        out_split = out_split[:target_n]
    elif len(out_split) < target_n:
        seen = set(out_split)
        for w in src_toks:
            if w not in seen:
                out_split.append(w)
                seen.add(w)
                if len(out_split) >= target_n:
                    break
    return " ".join(out_split)
# EVOLVE-BLOCK-END
