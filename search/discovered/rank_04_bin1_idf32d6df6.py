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
_V11_TARGET_RATIO = 1.5

_WF = None
def _get_wf():
    global _WF
    if _WF is None:
        try:
            import wordfreq as _wf
            _WF = _wf
        except ImportError:
            _WF = False
    return _WF

def compress(text: str) -> str:
    import re as _re
    try:
        t = _re.sub(r"\s+", " ", text or "").strip()
        if not t:
            return ""

        src_toks = t.split()
        src_n = max(1, len(src_toks))
        target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))

        doc = parse(t)
        if not doc:
            return " ".join(src_toks[:target_n])

        wf = _get_wf()
        doc_len = max(1, len(doc))

        pos_scores = {"PROPN": 85, "NUM": 85, "NOUN": 80, "VERB": 70,
                      "ADJ": 60, "ADV": 50, "PRON": 40, "ADP": 30,
                      "SCONJ": 30, "CCONJ": 30, "PART": 25, "DET": 10,
                      "AUX": 10, "PUNCT": -10, "SPACE": -10, "SYM": -10}

        scored = []
        for i, tok in enumerate(doc):
            score = pos_scores.get(tok.pos, 20.0)

            # Negation flips meaning — always keep
            if tok.dep == "neg" or tok.lemma.lower() in {"not", "no", "never", "n't", "none", "without"}:
                score = 100.0
            elif tok.ent_type:
                score = 90.0

            # Syntactic role boosts
            if tok.dep == "ROOT":
                score += 15.0
            elif tok.dep in {"nsubj", "nsubjpass", "dobj", "pobj", "iobj", "attr"}:
                score += 12.0
            elif tok.dep in {"amod", "compound", "nummod"}:
                score += 5.0

            # Zipf surprisal: rare words carry more information (UID principle)
            if wf:
                try:
                    z = wf.zipf_frequency(tok.lemma.lower(), 'en')
                    # z in [0,8]; rare (z~2) → +16, common (z~7) → 0
                    score += max(0.0, (6.0 - z) * 4.0)
                except Exception:
                    pass

            # Positional bias: document-initial context tends to be definitional
            score -= (i / doc_len) * 0.5

            scored.append((score, i, tok.text))

        scored.sort(key=lambda x: x[0], reverse=True)

        keep_indices = set()
        words_kept = 0
        for score, idx, txt in scored:
            keep_indices.add(idx)
            words_kept += max(1, len(txt.split()))
            if words_kept >= target_n:
                break

        out_words = [tok.text for i, tok in enumerate(doc) if i in keep_indices]
        out_split = " ".join(out_words).split()

        if len(out_split) > target_n:
            return " ".join(out_split[:target_n])
        elif len(out_split) < target_n:
            seen = set(out_split)
            extra = [w for w in src_toks if not (w in seen or seen.add(w))]
            return " ".join(out_split + extra[:target_n - len(out_split)])

        return " ".join(out_split)

    except Exception:
        try:
            t = text.split()
            n = max(1, len(t))
            target = max(3, int(round(n / _V11_TARGET_RATIO)))
            if target >= n: return text
            indices = sorted([int(i * n / target) for i in range(target)])
            return " ".join(t[i] for i in indices)
        except Exception:
            return " ".join(text.split()[:max(10, len(text.split()) // 2)])
# EVOLVE-BLOCK-END
