"""Seed compressor for OpenEvolve.

Only the body inside EVOLVE-BLOCK is rewritten by the evolution loop.
Imports and helper catalog stay fixed so the LLM cannot break the module.

Seed logic: V11 `_P_TEXTRANK_SVO` — TEXTRANK sentence scoring +
SVO-backbone reconstruction + symbolic replacements + 1.5x–5x length guard.
Natural compression ~2.0x, so seed sits in the balanced band.
"""
import re
import math
import sys
import os

import numpy as np

# Make evolve_compressor_mb importable when openevolve spawns evaluator subprocesses.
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
def compress(text: str) -> str:
    """Compress `text` into a shorter string while preserving QA-answerable facts.

    Target compression regime: balanced (~2.25x, src_len / out_len).
    Available helpers (imported above, do not re-import):
      parse, sentences, noun_chunks, entities, subtree, content_words,
      dedupe_similar_sentences, merge_short_adjacent_sentences,
      collapse_repeated_entities, compress_enumeration_blocks,
      preserve_causal_connectives, keep_temporal_chain, CAUSAL_CONNECTIVES
    """
    try:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
        # L1: TEXTRANK over sentences
        sents = sentences(text)
        if len(sents) < 3:
            kept_sents = [s[2] for s in sents] if sents else [text]
        else:
            sent_lemmas = []
            for _, _, st in sents:
                toks = parse(st)
                if toks:
                    lem = {toks[i].lemma.lower() for i in content_words(toks)}
                else:
                    lem = set()
                sent_lemmas.append(lem)
            n = len(sents)
            W = np.zeros((n, n), dtype=float)
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    inter = len(sent_lemmas[i] & sent_lemmas[j])
                    denom = math.log(len(sent_lemmas[i]) + 1) + math.log(len(sent_lemmas[j]) + 1)
                    if denom > 0 and inter > 0:
                        W[i, j] = inter / denom
            row_sum = W.sum(axis=1, keepdims=True)
            row_sum[row_sum == 0] = 1.0
            P = W / row_sum
            r = np.ones(n) / n
            for _ in range(20):
                r = 0.15 / n + 0.85 * P.T.dot(r)
            keep_k = max(2, (3 * n) // 5)
            top_idx = sorted(np.argsort(-r)[:keep_k].tolist())
            kept_sents = [sents[i][2] for i in top_idx]
        # L3: ROOT + core-arg subtrees so SVO backbone dominates.
        _arg_deps = {"nsubj", "nsubjpass", "dobj", "iobj", "attr", "pobj", "oprd",
                     "ccomp", "xcomp", "advmod", "neg", "prep", "agent"}
        rebuilt = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                rebuilt.append(st)
                continue
            root_tok = next((t for t in toks if t.dep == "ROOT"), None)
            if root_tok is None:
                rebuilt.append(st)
                continue
            keep_idxs = {root_tok.idx}
            for ci in root_tok.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                if toks[ci].dep in _arg_deps:
                    keep_idxs.update(subtree(toks, ci))
            if not keep_idxs:
                rebuilt.append(st)
                continue
            ordered = sorted(keep_idxs)
            piece = " ".join(toks[i].text for i in ordered)
            rebuilt.append(piece if piece.strip() else st)
        out = " . ".join(rebuilt) if rebuilt else " ".join(kept_sents)
        # L4: SYMBOLIC replacements
        replacements = [
            (r"\bbecause\b", "\u2235"), (r"\btherefore\b", "\u2234"),
            (r"\bresulted in\b", "\u2192"), (r"\bleads to\b", "\u2192"),
            (r"\bincreased?\b", "\u2191"), (r"\bdecreased?\b", "\u2193"),
            (r"\bwith\b", "w/"), (r"\bwithout\b", "w/o"),
            (r"\band\b", "&"), (r"\bhowever\b", "but"),
            (r"\bmillion\b", "M"), (r"\bbillion\b", "B"),
            (r"\bpercent\b", "%"), (r"\bapproximately\b", "\u2248"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\s+", " ", out).strip()
        # Length guard (cap 1.5x–5x)
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the", "a", "an", "of", "to", "and", "in", "is", "are", "was", "were",
                   "be", "been", "being", "have", "has", "had", "do", "does", "did",
                   "for", "on", "at", "by", "from", "as", "it", "its", "this", "that",
                   "which", "who", "they", "them", "their", "with", "but", "or", "if",
                   "so", "than", "then", "when", "where", "while", "also", "just",
                   "very", "not", "no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
# EVOLVE-BLOCK-END


if __name__ == "__main__":
    sample = (
        "The experiment showed that increasing the learning rate from 0.001 to 0.01 "
        "resulted in faster convergence. However, the model overfit after 20 epochs. "
        "Therefore, early stopping was applied at epoch 18. The final accuracy was 87.3 "
        "percent on the validation set."
    )
    out = compress(sample)
    src_n = len(sample.split())
    out_n = max(1, len(out.split()))
    print(f"src_words={src_n}  out_words={out_n}  ratio={src_n/out_n:.2f}x")
    print(f"compressed: {out!r}")
