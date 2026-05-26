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

def compress(text: str) -> str:
    """
    Selects the most informative tokens globally across the entire text
    to evenly hit the target compression ratio, avoiding trailing truncation.
    """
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
            
        # Score each token based on linguistic priority
        scored_tokens = []
        for i, tok in enumerate(doc):
            score = 0.0
            
            # Negation rules supreme; entirely flips the semantic meaning
            if tok.dep == "neg" or tok.lemma.lower() in {"not", "no", "never", "n't", "none", "without"}:
                score = 100.0
            elif tok.ent_type:
                score = 90.0
            elif tok.pos in {"PROPN", "NUM"}:
                score = 85.0
            elif tok.pos == "NOUN":
                score = 80.0
            elif tok.pos == "VERB":
                score = 70.0
            elif tok.pos == "ADJ":
                score = 60.0
            elif tok.pos == "ADV":
                score = 50.0
            elif tok.pos == "PRON":
                score = 40.0
            elif tok.pos in {"ADP", "SCONJ", "CCONJ"}:
                score = 30.0
            elif tok.pos == "PART":
                score = 25.0
            elif tok.pos in {"DET", "AUX"}:
                score = 10.0
            elif tok.pos in {"PUNCT", "SPACE", "SYM"}:
                score = -10.0
            else:
                score = 20.0
            
            # Minor syntactic boost for structural integrity
            if tok.dep == "ROOT":
                score += 15.0
                
            # Tie breaker: neutral slight penalty ensures deterministic sorting
            score -= (i / max(1, len(doc))) * 0.1
            
            scored_tokens.append((score, i, tok.text))
            
        # Sort by score descending to extract optimal K items
        scored_tokens.sort(key=lambda x: x[0], reverse=True)
        
        keep_indices = set()
        words_kept = 0
        for item in scored_tokens:
            keep_indices.add(item[1])
            words_kept += max(1, len(item[2].split()))
            if words_kept >= target_n:
                break
                
        # Reconstruct in their original chronological order
        out_words = []
        for i, tok in enumerate(doc):
            if i in keep_indices:
                out_words.append(tok.text)
                
        out = " ".join(out_words)
        out = _re.sub(r"\s+", " ", out).strip()
        out_split = out.split()
        
        # Micro-adjust exact length if word-to-token discrepancy causes a minor skew
        if len(out_split) > target_n:
            return " ".join(out_split[:target_n])
        elif len(out_split) < target_n:
            seen = set(out_split)
            extra = []
            need = target_n - len(out_split)
            for w in src_toks:
                if w not in seen:
                    extra.append(w)
                    seen.add(w)
                    if len(extra) >= need:
                        break
            return " ".join(out_split + extra)
            
        return out
        
    except Exception:
        # Balanced conservative fallback striding evenly over the document length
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
