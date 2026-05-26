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

import os, pickle
_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                            "openevolve_based_gpu", "_precomputed_structures.pkl")
try:
    with open(_CACHE_PATH, "rb") as _f:
        _CACHE = pickle.load(_f)
except Exception:
    _CACHE = {}

def compress(text: str) -> str:
    try:
        import re
        src_toks = text.split()
        src_n = max(1, len(src_toks))
        target_n = max(3, int(round(src_n / _V11_TARGET_RATIO)))
        
        sents = sentences(text)
        if not sents:
            return text
            
        zipf_map = {}
        for k, e in _CACHE.items():
            if getattr(e, "text", "") == text and getattr(e, "tokens", None) and getattr(e, "zipf_freqs", None):
                for t, z in zip(e.tokens, e.zipf_freqs):
                    zipf_map[t.lower()] = z
                break
                
        scored_sents = []
        for i, (s_start, s_end, sent_str) in enumerate(sents):
            toks = parse(sent_str)
            if not toks:
                continue
            
            score = 0.0
            keep_toks = []
            for t in toks:
                tl = t.lemma.lower()
                if tl in {"not", "no", "never", "because", "however", "but", "although", "if", "unless", "except"}:
                    keep_toks.append(t.text)
                    score += 5.0
                    continue
                    
                if t.pos in {"DET", "SPACE", "PUNCT", "INTJ", "CCONJ", "SYM"}:
                    continue
                    
                if t.pos == "AUX" and tl in {"be", "do", "have", "can", "could", "would", "will", "shall", "should", "may", "might"} and t.dep != "ROOT":
                    continue
                    
                keep_toks.append(t.text)
                
                if getattr(t, "ent_type", ""):
                    score += 4.0
                elif t.pos == "NUM":
                    score += 4.0
                elif t.pos == "PROPN":
                    score += 3.0
                elif t.pos == "NOUN":
                    score += 2.0
                elif t.pos == "VERB":
                    score += 1.0
                
                z = zipf_map.get(t.text.lower(), 5.0)
                if z < 4.0:
                    score += (4.0 - z)
                    
            compressed_sent = " ".join(keep_toks)
            c_words = compressed_sent.split()
            w_len = len(c_words)
            if w_len == 0:
                continue
                
            if i == 0:
                score += 20.0
                
            density = score / (w_len ** 0.8)
            scored_sents.append((density, i, compressed_sent, w_len))
            
        scored_sents.sort(key=lambda x: x[0], reverse=True)
        
        kept_indices = []
        current_len = 0
        for density, idx, c_sent, w_len in scored_sents:
            if current_len < target_n * 1.15:
                kept_indices.append((idx, c_sent))
                current_len += w_len
                
        kept_indices.sort(key=lambda x: x[0])
        out = " ".join(s for idx, s in kept_indices)
        
        out = re.sub(r"(?i)\s+percent\b", "%", out)
        out = re.sub(r"(?i)\s+million\b", "M", out)
        out = re.sub(r"(?i)\s+billion\b", "B", out)
        out = re.sub(r"(?i)\s+thousand\b", "K", out)
        out = re.sub(r"(?i)\bapproximately\s+", "~", out)
        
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
