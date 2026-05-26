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

def compress(text: str) -> str:
    import re as _re
    from collections import defaultdict
    t = _re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return "."
    src_toks = t.split()
    src_n = max(1, len(src_toks))
    target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))

    try:
        # Stronger preservation: keep causal/temporal markers, entities, negation, and main clause heads.
        tokens = parse(t)
        if not tokens:
            return " ".join(src_toks[:target_n]) or "."

        must = set(preserve_causal_connectives(t)) | set(keep_temporal_chain(t))
        root_ids = {i for i, tok in enumerate(tokens) if tok.dep == "ROOT"}
        ent_locs = {i for i, tok in enumerate(tokens) if tok.ent_type}
        kw = {
            "not","no","never","without","none","neither","nor","n't",
            "because","therefore","however","although","unless","since","while",
            "after","before","if","but","so","then","thus","yet","instead"
        }

        # Sentence/paragraph salience: prefer the first sentence and any sentence with entities/numbers.
        sents = sentences(t)
        sent_score = [0.0] * len(tokens)
        if sents:
            for si, (a, b, st) in enumerate(sents):
                bonus = 0.0
                if si == 0:
                    bonus += 20.0
                if any(ch.isdigit() for ch in st):
                    bonus += 18.0
                if any(a <= e[0] < b for e in entities(t)):
                    bonus += 22.0
                for i, tok in enumerate(tokens):
                    if a <= tok.idx < b:
                        sent_score[i] += bonus

        # Entity chain strength: repeated entities matter, but don't overfavor them.
        ent_chain = defaultdict(set)
        for i, tok in enumerate(tokens):
            if tok.ent_type:
                ent_chain[tok.lemma.lower()].add(i)
        chain_strength = {}
        for lem, idxs in ent_chain.items():
            n = len(idxs)
            chain_strength[lem] = 40.0 + min(45.0, 10.0 * n)

        scored = []
        L = max(1, len(tokens))
        for i, tok in enumerate(tokens):
            w = tok.text.lower().strip()
            lem = tok.lemma.lower()
            s = 0.0

            if i in must or i in root_ids or tok.dep in {"nsubj","nsubjpass","dobj","pobj","attr","appos"}:
                s += 55.0
            if tok.dep == "neg" or w in kw:
                s += 95.0
            if tok.ent_type:
                s += chain_strength.get(lem, 70.0)
            if tok.pos == "NUM" or any(c.isdigit() for c in tok.text):
                s += 88.0
            elif tok.pos == "PROPN":
                s += 72.0
            elif tok.pos == "NOUN":
                s += 60.0
            elif tok.pos == "VERB":
                s += 48.0 if tok.dep == "ROOT" else 40.0
            elif tok.pos in {"ADJ","ADV"}:
                s += 28.0
            elif tok.pos in {"PRON","DET","AUX","ADP","CCONJ","SCONJ","PART"}:
                s -= 26.0

            if tok.pos == "PUNCT":
                s += 8.0 if tok.text in ".?!" else -40.0

            s += sent_score[i]
            s -= (i / L) * 0.01
            scored.append((s, i))

        scored.sort(reverse=True)
        keep = sorted(i for _, i in scored[:target_n])

        out_toks = [tokens[i].text for i in keep]
        out = _re.sub(r"\s+", " ", " ".join(out_toks)).strip()

        # Conservative fallback if pruning became too aggressive.
        if not out:
            out = " ".join(src_toks[:target_n]) or "."
        out_split = out.split()
        if len(out_split) > target_n:
            out = " ".join(out_split[:target_n])
        elif len(out_split) < max(3, target_n // 2):
            out = " ".join(src_toks[:target_n]) or "."
        return out or "."
    except Exception:
        return " ".join(src_toks[:target_n]) or "."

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
