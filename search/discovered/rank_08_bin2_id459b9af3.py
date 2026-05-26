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
        # Sentence ranking + light token filtering:
        # keep the most information-rich sentences, but avoid over-pruning
        # because fidelity is the current bottleneck.
        text = re.sub(r"\s+", " ", text or "").strip()
        if not text:
            return "x"

        sents = sentences(text)
        if not sents:
            toks = parse(text)
            keep = [t.text for t in toks if t.dep == "neg" or t.ent_type or t.pos not in {"DET", "AUX", "SPACE", "PUNCT"}]
            return " ".join(keep) if keep else text[:1]

        scored = []
        for i, (_, _, sent) in enumerate(sents):
            toks = parse(sent)
            if not toks:
                scored.append((0, i, sent, toks))
                continue
            ne = sum(1 for t in toks if t.ent_type)
            num = sum(1 for t in toks if t.pos == "NUM")
            causal = sum(1 for c in CAUSAL_CONNECTIVES if c in sent.lower())
            root = 1 if any(t.dep == "ROOT" for t in toks) else 0
            # Prefer lead sentence slightly, but don't blindly keep only the first.
            score = (2 * ne) + num + causal + root + (1 if i == 0 else 0)
            scored.append((score, i, sent, toks))

        keep_n = max(1, (len(scored) + 1) // 2)
        keep_idx = {i for _, i, _, _ in sorted(scored, key=lambda x: (-x[0], x[1]))[:keep_n]}

        drop_pos = {"DET", "AUX", "SPACE", "PUNCT", "SYM", "PART"}
        drop_lemmas = {"be", "have", "do"}
        keep_low = {"not", "n't", "no", "never", "but", "however", "because", "if", "when", "where", "than", "then"}

        out = []
        for i, (_, _, sent) in enumerate(sents):
            if i not in keep_idx:
                continue
            toks = parse(sent)
            kept = []
            for t in toks:
                low = t.text.lower()
                lem = t.lemma.lower() if t.lemma else low
                if t.dep == "neg" or low in keep_low:
                    kept.append(t.text)
                elif lem in drop_lemmas:
                    continue
                elif t.ent_type or t.pos not in drop_pos:
                    kept.append(t.text)
            if kept:
                out.append(" ".join(kept))

        if not out:
            out = [sents[0][2]]

        return " . ".join(out)
    except Exception:
        return text[:1] if text else "x"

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

    # If we're under target, enrich with a small number of high-salience
    # source tokens rather than arbitrary unseen tokens. This preserves
    # entities/numbers while avoiding noisy padding that hurts QA.
    if len(out_toks) < target_n:
        need = target_n - len(out_toks)
        src_keep = []
        for tok in src_toks:
            low = tok.lower().strip(".,;:!?()[]{}\"'")
            if not low:
                continue
            if low in {"the", "a", "an", "of", "to", "and", "in", "on", "at", "by", "for", "with"}:
                continue
            if low in out_toks:
                continue
            src_keep.append(tok)
            if len(src_keep) >= need:
                break
        if src_keep:
            return " ".join(out_toks + src_keep)

    return raw
# EVOLVE-BLOCK-END
