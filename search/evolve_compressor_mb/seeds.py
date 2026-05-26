"""Seed compression strategies (evolution starting points).

Two layers:

1. **Legacy function-level seeds** — `seed_compress_extractive`, `_deletion`,
   `_symbolic`, `_hybrid`. Kept because other modules import `SEED_COMPRESSORS`
   directly. Also the source of the shared `STOP_WORDS` and `SYMBOL_REPLACEMENTS`
   constants consumed by the new pipeline seeds below.

2. **Pipeline code-string seeds** (`_P_*`) — 24 compressor strategies each built
   as a 4-stage pipeline:

        L1 inter-sentence  →  L2 intra-sentence syntax  →  L3 phrase/role  →  L4 word-level

   Each stage is optional (a seed can skip any subset). The 24 combinations
   cover the reasonable design space so the multi-bank archive can route the
   first 12 into banks {qa_safe, balanced, high_comp} and keep 12 more in the
   fallback pool. Returned by `get_seed_codes()`.
"""

from __future__ import annotations

import re

MIN_COMPRESSED_WORDS = 3
FALLBACK_WORDS = 50

# ---------------------------------------------------------------------------
# Strategy A: Extractive
# ---------------------------------------------------------------------------

def seed_compress_extractive(text: str) -> str:
    try:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
        sents = re.split(r"(?<=[.!?])\s+", text)
        sents = [s.strip() for s in sents if s.strip()]
        if len(sents) <= 2:
            return text
        selected = list(sents[:2])
        for sent in sents[2:]:
            if bool(re.search(r"\d", sent)) or bool(re.search(r"\b[A-Z][a-z]+\b", sent)) or "?" in sent:
                selected.append(sent)
        out = " ".join(dict.fromkeys(selected))
        if len(out.split()) < MIN_COMPRESSED_WORDS:
            out = " ".join(text.split()[:FALLBACK_WORDS])
        return out
    except Exception:
        return " ".join(text.split()[:FALLBACK_WORDS])


# ---------------------------------------------------------------------------
# Strategy B: Deletion
# ---------------------------------------------------------------------------

STOP_WORDS = {
    "the", "a", "an", "is", "was", "were", "are", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "each",
    "every", "both", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "so", "than", "too", "very", "just",
    "because", "but", "and", "or", "if", "while", "although", "though",
    "that", "which", "who", "whom", "this", "these", "those",
    "it", "its", "itself", "they", "them", "their", "themselves",
    "what", "we", "our", "ours", "ourselves", "he", "him", "his",
    "she", "her", "hers", "you", "your", "yours", "i", "me", "my",
}

FILLER_PHRASES = [
    r"\bit is worth noting that\b",
    r"\bit should be noted that\b",
    r"\bas a matter of fact\b",
    r"\bin other words\b",
    r"\bin order to\b",
    r"\bdue to the fact that\b",
    r"\bfor the purpose of\b",
    r"\bin terms of\b",
    r"\bwith respect to\b",
    r"\bas a result\b",
    r"\bon the other hand\b",
    r"\bin addition to\b",
    r"\bit is important to\b",
    r"\bthere is\b",
    r"\bthere are\b",
    r"\bthere was\b",
    r"\bthere were\b",
]


def seed_compress_deletion(text: str) -> str:
    try:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
        for pattern in FILLER_PHRASES:
            text = re.sub(pattern, "", text, flags=re.I)
        words = text.split()
        kept = []
        for w in words:
            w_clean = re.sub(r"[^\w]", "", w).lower()
            if (w_clean not in STOP_WORDS
                or bool(re.search(r"\d", w))
                or (w[0].isupper() and len(w) > 1)
                or w[-1] in ".!?,:;"):
                kept.append(w)
        out = re.sub(r"\s+", " ", " ".join(kept)).strip()
        if len(out.split()) < MIN_COMPRESSED_WORDS:
            out = " ".join(text.split()[:FALLBACK_WORDS])
        return out
    except Exception:
        return " ".join(text.split()[:FALLBACK_WORDS])


# ---------------------------------------------------------------------------
# Strategy C: Symbolic
# ---------------------------------------------------------------------------

SYMBOL_REPLACEMENTS = [
    (r"\bbecause\b", "∵"),
    (r"\btherefore\b", "∴"),
    (r"\bresulted in\b", "→"),
    (r"\bleads to\b", "→"),
    (r"\bcaused\b", "→"),
    (r"\bapproximately\b", "≈"),
    (r"\babout\b", "≈"),
    (r"\baround\b", "≈"),
    (r"\bincreased?\b", "↑"),
    (r"\bgrew\b", "↑"),
    (r"\brose\b", "↑"),
    (r"\bdecreased?\b", "↓"),
    (r"\bdeclined?\b", "↓"),
    (r"\bfell\b", "↓"),
    (r"\bdropped?\b", "↓"),
    (r"\bwith\b", "w/"),
    (r"\bwithout\b", "w/o"),
    (r"\bversus\b", "vs"),
    (r"\band\b", "&"),
    (r"\bcompared to\b", "vs"),
    (r"\bfor example\b", "e.g."),
    (r"\bsuch as\b", "e.g."),
    (r"\bthat is\b", "i.e."),
    (r"\bin other words\b", "i.e."),
    (r"\bhowever\b", "but"),
    (r"\bnevertheless\b", "but"),
    (r"\bnonetheless\b", "but"),
    (r"\badditionally\b", "+"),
    (r"\bfurthermore\b", "+"),
    (r"\bmoreover\b", "+"),
    (r"\bmillion\b", "M"),
    (r"\bbillion\b", "B"),
    (r"\bthousand\b", "K"),
    (r"\bpercent\b", "%"),
    (r"\bpercentage\b", "%"),
    (r"\b(?:the|a|an)\s+", ""),
    (r"\b(?:is|are|was|were)\s+", ""),
]


def seed_compress_symbolic(text: str) -> str:
    try:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
        result = text
        for pattern, replacement in SYMBOL_REPLACEMENTS:
            result = re.sub(pattern, replacement, result, flags=re.I)
        result = re.sub(r"\s+", " ", result).strip()
        result = re.sub(r"\s([.,;:!?])", r"\1", result)
        if len(result.split()) < MIN_COMPRESSED_WORDS:
            result = " ".join(text.split()[:FALLBACK_WORDS])
        return result
    except Exception:
        return " ".join(text.split()[:FALLBACK_WORDS])


# ---------------------------------------------------------------------------
# Strategy D: Hybrid (Deletion + Symbolic)
# ---------------------------------------------------------------------------

def seed_compress_hybrid(text: str) -> str:
    try:
        return seed_compress_symbolic(seed_compress_deletion(text))
    except Exception:
        return " ".join(text.split()[:FALLBACK_WORDS])


SEED_COMPRESSORS = {
    "extractive": seed_compress_extractive,
    "deletion": seed_compress_deletion,
    "symbolic": seed_compress_symbolic,
    "hybrid": seed_compress_hybrid,
}


# ---------------------------------------------------------------------------
# Pipeline seed code strings (24 seeds).
#
# Each _P_* is a self-contained code string that exec's under the sandbox
# namespace exposed by mutation._build_sandbox_namespace. Globals available:
#   re, np, math, random
#   parse, sentences, noun_chunks, entities, subtree, content_words, Token
#   dedupe_similar_sentences, merge_short_adjacent_sentences,
#   collapse_repeated_entities, compress_enumeration_blocks,
#   preserve_causal_connectives, keep_temporal_chain, CAUSAL_CONNECTIVES
#
# Invariants enforced by every seed:
#   - Single `def compress(text: str) -> str:` at top level, no imports.
#   - try/except around the whole body, fallback to first 50 whitespace tokens.
#   - `text = re.sub(r"\s+", " ", text).strip()` at entry.
#   - If final output has < 3 words, reuse the fallback.
#
# The L1/L2/L3/L4 stage primitives are inlined per-seed (no shared helper
# function, because each _P_* is exec'd as a standalone compressor).
# ---------------------------------------------------------------------------

# Pipeline 1: TEXTRANK (L1) + SVO_TRIPLES (L3) + SYMBOLIC (L4)
_P_TEXTRANK_SVO = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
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
        # L3: for each kept sentence, rebuild as ROOT + core-arg subtrees so
        # SVO backbone dominates but prepositional / adverbial context is
        # preserved — lands ~3-4x naturally instead of collapsing to pure triples.
        _arg_deps = {"nsubj", "nsubjpass", "dobj", "iobj", "attr", "pobj", "oprd",
                     "ccomp", "xcomp", "advmod", "neg", "prep", "agent"}
        rebuilt = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                rebuilt.append(st); continue
            root_tok = next((t for t in toks if t.dep == "ROOT"), None)
            if root_tok is None:
                rebuilt.append(st); continue
            keep_idxs = {root_tok.idx}
            for ci in root_tok.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                if toks[ci].dep in _arg_deps:
                    keep_idxs.update(subtree(toks, ci))
            if not keep_idxs:
                rebuilt.append(st); continue
            ordered = sorted(keep_idxs)
            piece = " ".join(toks[i].text for i in ordered)
            rebuilt.append(piece if piece.strip() else st)
        out = " . ".join(rebuilt) if rebuilt else " ".join(kept_sents)
        # L4: SYMBOLIC
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bresulted in\\b", "\\u2192"), (r"\\bleads to\\b", "\\u2192"),
            (r"\\bincreased?\\b", "\\u2191"), (r"\\bdecreased?\\b", "\\u2193"),
            (r"\\bwith\\b", "w/"), (r"\\bwithout\\b", "w/o"),
            (r"\\band\\b", "&"), (r"\\bhowever\\b", "but"),
            (r"\\bmillion\\b", "M"), (r"\\bbillion\\b", "B"),
            (r"\\bpercent\\b", "%"), (r"\\bapproximately\\b", "\\u2248"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 2: DISCOURSE (L1) + DEP_CORE (L2) + STOPWORD (L4)
_P_DISCOURSE_CORE = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L1: DISCOURSE score
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        kept_sents = []
        for idx, (_, _, st) in enumerate(sents):
            toks = parse(st)
            lower_tokens = [t.text.lower() for t in toks]
            causal_hits = sum(1 for w in lower_tokens if w in CAUSAL_CONNECTIVES)
            has_root = any(t.dep == "ROOT" and t.pos == "VERB" for t in toks)
            has_ne = any(t.ent_type for t in toks)
            score = causal_hits + (1 if has_root else 0) + (1 if has_ne else 0)
            if score >= 2 or idx == 0:
                kept_sents.append(st)
        if not kept_sents:
            kept_sents = [sents[0][2]]
        # L2: DEP_CORE — for each sentence, keep ROOT subtree filtered by core deps
        core_deps = {"ROOT", "nsubj", "nsubjpass", "dobj", "iobj", "attr", "pobj", "ccomp"}
        core_pieces = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                continue
            root_tok = next((t for t in toks if t.dep == "ROOT"), None)
            if root_tok is None:
                core_pieces.append(st)
                continue
            sub_idxs = set(subtree(toks, root_tok.idx))
            keep_idxs = [t.idx for t in toks if t.idx in sub_idxs and t.dep in core_deps]
            if not keep_idxs:
                core_pieces.append(st)
                continue
            keep_idxs.sort()
            core_pieces.append(" ".join(toks[i].text for i in keep_idxs))
        out = " ".join(core_pieces)
        # L4: STOPWORD
        stop = {"the","a","an","is","was","were","are","be","been","have","has",
                "had","do","does","did","will","would","could","should","may",
                "to","of","in","for","on","at","by","from","as","into","through",
                "it","its","they","them","their","this","that","which","who",
                "very","just","so","also","then","here","there","only","such"}
        words = out.split()
        kept = [w for w in words
                if (re.sub(r'[^\\w]', '', w).lower() not in stop
                    or bool(re.search(r'\\d', w))
                    or (len(w) > 1 and w[0].isupper())
                    or w[-1] in '.!?,:;')]
        out = re.sub(r"\\s+", " ", " ".join(kept)).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 3: QUESTION_CUE (L1) + MAIN_CLAUSE (L2) + NER_ONLY (L3) + SYMBOLIC (L4)
_P_QA_BIASED = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L1: QUESTION_CUE
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        cues = {"who", "what", "when", "where", "why", "how", "which"}
        kept_sents = []
        for idx, (_, _, st) in enumerate(sents):
            low = st.lower()
            words = re.findall(r"\\b\\w+\\b", low)
            has_cue = any(w in cues for w in words) or "?" in st or ":" in st
            if has_cue or idx == 0:
                kept_sents.append(st)
        if not kept_sents:
            kept_sents = [sents[0][2]]
        # L2: MAIN_CLAUSE — drop advcl / ccomp / xcomp / relcl / acl subtrees
        drop_deps = {"advcl", "ccomp", "xcomp", "relcl", "acl"}
        main_pieces = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                continue
            drop_idxs = set()
            for t in toks:
                if t.dep in drop_deps:
                    for i in subtree(toks, t.idx):
                        drop_idxs.add(i)
            keep_ordered = [t.text for t in toks if t.idx not in drop_idxs]
            main_pieces.append(" ".join(keep_ordered))
        mc_text = " ".join(main_pieces)
        # L3: NER_ONLY — but keep as annotation prefix to avoid over-compression
        ents = entities(mc_text)
        if len(ents) >= 2:
            ordered = sorted(ents, key=lambda e: e[0])
            ner_list = ", ".join(e[2] for e in ordered)
            out = ner_list + " :: " + mc_text
        else:
            out = mc_text
        # L4: SYMBOLIC
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bincreased?\\b", "\\u2191"), (r"\\bdecreased?\\b", "\\u2193"),
            (r"\\bwith\\b", "w/"), (r"\\bwithout\\b", "w/o"),
            (r"\\band\\b", "&"), (r"\\bhowever\\b", "but"),
            (r"\\bmillion\\b", "M"), (r"\\bbillion\\b", "B"),
            (r"\\bpercent\\b", "%"), (r"\\bapproximately\\b", "\\u2248"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 4: TOPIC_CLUSTER (L1) + NP_HEADS (L3) + ABBREV (L4)
_P_TOPIC_NP = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L1: TOPIC_CLUSTER — greedy single-link Jaccard clustering of sentences
        sents = sentences(text)
        if len(sents) < 2:
            selected = " ".join(s[2] for s in sents) if sents else text
        else:
            sent_lemmas = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sent_lemmas.append(lem)
            clusters = []
            for i in range(len(sents)):
                placed = False
                for cl in clusters:
                    for j in cl:
                        a, b = sent_lemmas[i], sent_lemmas[j]
                        if not a or not b:
                            continue
                        inter = len(a & b)
                        union = len(a | b)
                        if union and inter / union > 0.3:
                            cl.append(i)
                            placed = True
                            break
                    if placed:
                        break
                if not placed:
                    clusters.append([i])
            if len(clusters) <= 1:
                selected = text
            else:
                picks = []
                for cl in clusters:
                    best_i = max(cl, key=lambda i: len(sents[i][2].split()))
                    picks.append(best_i)
                picks.sort()
                selected = " ".join(sents[i][2] for i in picks)
        # L3: NP_HEADS
        chunks = noun_chunks(selected)
        heads = []
        for _, _, ch in chunks:
            toks = parse(ch)
            if not toks:
                continue
            noun_tok = next((t for t in reversed(toks) if t.pos in ("NOUN", "PROPN")), toks[-1])
            adjs = [t.text for t in toks if t.pos == "ADJ"]
            piece = " ".join(adjs + [noun_tok.text])
            heads.append(piece)
        out = " ".join(heads) if heads else selected
        # L4: ABBREV
        out = re.sub(r"\\bmillion\\b", "M", out, flags=re.I)
        out = re.sub(r"\\bbillion\\b", "B", out, flags=re.I)
        out = re.sub(r"\\bthousand\\b", "K", out, flags=re.I)
        out = re.sub(r"\\bapproximately\\b", "~", out, flags=re.I)
        out = re.sub(r"\\bpercent\\b", "%", out, flags=re.I)
        out = re.sub(r"\\bdollars\\b", "$", out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            # fallback to the TOPIC_CLUSTER selection without NP_HEADS compression
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 5: TEXTRANK + DEP_CORE + SVO_TRIPLES + SYMBOLIC (full cascade)
_P_FULL_CASCADE = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L1: TEXTRANK
        sents = sentences(text)
        if len(sents) < 3:
            kept_sents = [s[2] for s in sents] if sents else [text]
        else:
            sl = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sl.append(lem)
            n = len(sents)
            W = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    inter = len(sl[i] & sl[j])
                    denom = math.log(len(sl[i]) + 1) + math.log(len(sl[j]) + 1)
                    if denom > 0 and inter > 0:
                        W[i, j] = inter / denom
            rs = W.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1.0
            P = W / rs
            r = np.ones(n) / n
            for _ in range(20):
                r = 0.15 / n + 0.85 * P.T.dot(r)
            keep_k = max(1, (n + 1) // 2)
            top = sorted(np.argsort(-r)[:keep_k].tolist())
            kept_sents = [sents[i][2] for i in top]
        # L2: DEP_CORE
        core_deps = {"ROOT", "nsubj", "nsubjpass", "dobj", "iobj", "attr", "pobj", "ccomp"}
        core_pieces = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                continue
            root_tok = next((t for t in toks if t.dep == "ROOT"), None)
            if root_tok is None:
                core_pieces.append(st)
                continue
            sub_idxs = set(subtree(toks, root_tok.idx))
            keep_idxs = sorted(t.idx for t in toks if t.idx in sub_idxs and t.dep in core_deps)
            core_pieces.append(" ".join(toks[i].text for i in keep_idxs) if keep_idxs else st)
        # L3: SVO_TRIPLES on the DEP_CORE output sentences
        triples = []
        for piece in core_pieces:
            toks = parse(piece)
            if not toks:
                continue
            root = next((t for t in toks if t.dep == "ROOT"), None)
            if root is None:
                continue
            subj = obj = None
            neg = False
            for ci in root.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                c = toks[ci]
                if c.dep in ("nsubj", "nsubjpass") and subj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    subj = head_tok.text
                elif c.dep in ("dobj", "attr", "pobj", "oprd") and obj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    obj = head_tok.text
                elif c.dep == "neg":
                    neg = True
            if subj and obj:
                triples.append(f"{subj} {'not ' if neg else ''}{root.lemma} {obj}")
        # Keep core sentences as backbone; append triples as an annotation
        core_join = " ".join(core_pieces)
        if triples:
            out = core_join + " || " + " | ".join(triples)
        else:
            out = core_join
        # L4: SYMBOLIC
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bincreased?\\b", "\\u2191"), (r"\\bdecreased?\\b", "\\u2193"),
            (r"\\bwith\\b", "w/"), (r"\\band\\b", "&"),
            (r"\\bhowever\\b", "but"), (r"\\bmillion\\b", "M"),
            (r"\\bbillion\\b", "B"), (r"\\bpercent\\b", "%"),
            (r"\\bapproximately\\b", "\\u2248"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 6: TEXTRANK only
_P_L1_ONLY_TEXTRANK = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if len(sents) < 3:
            out = text
        else:
            sl = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sl.append(lem)
            n = len(sents)
            W = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    inter = len(sl[i] & sl[j])
                    denom = math.log(len(sl[i]) + 1) + math.log(len(sl[j]) + 1)
                    if denom > 0 and inter > 0:
                        W[i, j] = inter / denom
            rs = W.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1.0
            P = W / rs
            r = np.ones(n) / n
            for _ in range(20):
                r = 0.15 / n + 0.85 * P.T.dot(r)
            keep_k = max(1, (n + 1) // 2)
            top = sorted(np.argsort(-r)[:keep_k].tolist())
            out = " ".join(sents[i][2] for i in top)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 7: DISCOURSE only
_P_L1_ONLY_DISCOURSE = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        kept = []
        for idx, (_, _, st) in enumerate(sents):
            toks = parse(st)
            lower_tokens = [t.text.lower() for t in toks]
            causal_hits = sum(1 for w in lower_tokens if w in CAUSAL_CONNECTIVES)
            has_root = any(t.dep == "ROOT" and t.pos == "VERB" for t in toks)
            has_ne = any(t.ent_type for t in toks)
            score = causal_hits + (1 if has_root else 0) + (1 if has_ne else 0)
            if score >= 2 or idx == 0:
                kept.append(st)
        if not kept:
            kept = [sents[0][2]]
        out = re.sub(r"\\s+", " ", " ".join(kept)).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 8: DEP_CORE + NP_HEADS
_P_L2_DEEP = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L2: DEP_CORE per sentence. Extended dep set keeps informative
        # modifiers (amod, compound, nummod, poss, advmod, prep) so each
        # sentence retains ~40-60% of its tokens → ~2-3x compression.
        # Sentences without a ROOT verb are dropped entirely (treated as
        # non-content); rest of pipeline keeps intra-sentence syntactic core.
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        core_deps = {
            "ROOT", "nsubj", "nsubjpass", "dobj", "iobj", "attr", "pobj",
            "ccomp", "xcomp", "amod", "compound", "nummod", "poss", "advmod",
            "prep", "agent", "acomp", "neg",
        }
        pieces = []
        for _, _, st in sents:
            toks = parse(st)
            if not toks:
                continue
            root_tok = next((t for t in toks if t.dep == "ROOT" and t.pos == "VERB"), None)
            if root_tok is None:
                continue  # drop copular / fragment sentences
            sub_idxs = set(subtree(toks, root_tok.idx))
            keep_idxs = sorted(t.idx for t in toks if t.idx in sub_idxs and t.dep in core_deps)
            if not keep_idxs:
                continue
            pieces.append(" ".join(toks[i].text for i in keep_idxs))
        out = " . ".join(pieces) if pieces else " ".join(sents[i][2] for i in range(min(3, len(sents))))
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 9: SVO_TRIPLES + ABBREV
_P_L3_FACT = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        triples = []
        for _, _, st in sents:
            toks = parse(st)
            if not toks:
                continue
            root = next((t for t in toks if t.dep == "ROOT"), None)
            if root is None:
                continue
            subj = obj = None
            neg = False
            for ci in root.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                c = toks[ci]
                if c.dep in ("nsubj", "nsubjpass") and subj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    subj = head_tok.text
                elif c.dep in ("dobj", "attr", "pobj", "oprd") and obj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    obj = head_tok.text
                elif c.dep == "neg":
                    neg = True
            if subj and obj:
                triples.append(f"{subj} {'not ' if neg else ''}{root.lemma} {obj}")
        # Keep first half of sentences as factual backbone + triples annotation
        half = max(1, len(sents) // 2 + 1)
        backbone = " ".join(sents[i][2] for i in range(min(half, len(sents))))
        if triples:
            out = backbone + " || " + " | ".join(triples)
        else:
            out = backbone
        # L4: ABBREV
        out = re.sub(r"\\bmillion\\b", "M", out, flags=re.I)
        out = re.sub(r"\\bbillion\\b", "B", out, flags=re.I)
        out = re.sub(r"\\bthousand\\b", "K", out, flags=re.I)
        out = re.sub(r"\\bapproximately\\b", "~", out, flags=re.I)
        out = re.sub(r"\\bpercent\\b", "%", out, flags=re.I)
        out = re.sub(r"\\bdollars\\b", "$", out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 10: POS_CONTENT + STOPWORD + SYMBOLIC
_P_L4_HEAVY = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L2: POS_CONTENT
        toks = parse(text)
        if not toks:
            return " ".join(text.split()[:50])
        keep = set(t.idx for t in toks if t.pos in {"NOUN", "VERB", "PROPN", "ADJ", "ADV", "NUM"} and not t.is_stop)
        for t in toks:
            if t.ent_type:
                keep.add(t.idx)
        words = [toks[i].text for i in sorted(keep) if 0 <= i < len(toks)]
        out = " ".join(words)
        # L4: STOPWORD + SYMBOLIC residual pass
        fillers = [r"\\bin order to\\b", r"\\bthere (?:is|are)\\b", r"\\bit is worth noting\\b"]
        for f in fillers:
            out = re.sub(f, "", out, flags=re.I)
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bhowever\\b", "but"), (r"\\band\\b", "&"),
            (r"\\bwith\\b", "w/"), (r"\\bwithout\\b", "w/o"),
            (r"\\bincreased?\\b", "\\u2191"), (r"\\bdecreased?\\b", "\\u2193"),
            (r"\\bmillion\\b", "M"), (r"\\bbillion\\b", "B"),
            (r"\\bpercent\\b", "%"), (r"\\bapproximately\\b", "\\u2248"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 11: QUESTION_CUE + MAIN_CLAUSE + SVO_TRIPLES
_P_FIRSTN_SVO = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L1: QUESTION_CUE
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        cues = {"who", "what", "when", "where", "why", "how", "which"}
        kept_sents = []
        for idx, (_, _, st) in enumerate(sents):
            low = st.lower()
            words = re.findall(r"\\b\\w+\\b", low)
            has_cue = any(w in cues for w in words) or "?" in st or ":" in st
            if has_cue or idx == 0:
                kept_sents.append(st)
        if not kept_sents:
            kept_sents = [sents[0][2]]
        # L2: MAIN_CLAUSE
        drop_deps = {"advcl", "ccomp", "xcomp", "relcl", "acl"}
        main_pieces = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                continue
            drop_idxs = set()
            for t in toks:
                if t.dep in drop_deps:
                    for i in subtree(toks, t.idx):
                        drop_idxs.add(i)
            keep_ordered = [t.text for t in toks if t.idx not in drop_idxs]
            main_pieces.append(" ".join(keep_ordered))
        # L3: SVO_TRIPLES
        triples = []
        for piece in main_pieces:
            toks = parse(piece)
            if not toks:
                continue
            root = next((t for t in toks if t.dep == "ROOT"), None)
            if root is None:
                continue
            subj = obj = None
            neg = False
            for ci in root.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                c = toks[ci]
                if c.dep in ("nsubj", "nsubjpass") and subj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    subj = head_tok.text
                elif c.dep in ("dobj", "attr", "pobj", "oprd") and obj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    obj = head_tok.text
                elif c.dep == "neg":
                    neg = True
            if subj and obj:
                triples.append(f"{subj} {'not ' if neg else ''}{root.lemma} {obj}")
        mp_text = " ".join(main_pieces)
        if triples:
            out = mp_text + " || " + " | ".join(triples)
        else:
            out = mp_text
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 12: POS_CONTENT + NER_ONLY + ABBREV
_P_NER_HEAVY = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L2: POS_CONTENT
        toks = parse(text)
        if not toks:
            return " ".join(text.split()[:50])
        keep = set(t.idx for t in toks if t.pos in {"NOUN", "VERB", "PROPN", "ADJ", "ADV", "NUM"} and not t.is_stop)
        for t in toks:
            if t.ent_type:
                keep.add(t.idx)
        content_text = " ".join(toks[i].text for i in sorted(keep) if 0 <= i < len(toks))
        # L3: NER_ONLY on original text (entity span preservation)
        ents = entities(text)
        if len(ents) >= 2:
            ordered = sorted(ents, key=lambda e: e[0])
            ner_out = ", ".join(e[2] for e in ordered)
            out = content_text + " | " + ner_out
        else:
            out = content_text
        # L4: ABBREV
        out = re.sub(r"\\bmillion\\b", "M", out, flags=re.I)
        out = re.sub(r"\\bbillion\\b", "B", out, flags=re.I)
        out = re.sub(r"\\bthousand\\b", "K", out, flags=re.I)
        out = re.sub(r"\\bapproximately\\b", "~", out, flags=re.I)
        out = re.sub(r"\\bpercent\\b", "%", out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 13: DISCOURSE + QUANTIFIER + SYMBOLIC
_P_QUANT_FOCUS = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L1: DISCOURSE
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        kept_sents = []
        for idx, (_, _, st) in enumerate(sents):
            toks = parse(st)
            lower_tokens = [t.text.lower() for t in toks]
            causal_hits = sum(1 for w in lower_tokens if w in CAUSAL_CONNECTIVES)
            has_root = any(t.dep == "ROOT" and t.pos == "VERB" for t in toks)
            has_ne = any(t.ent_type for t in toks)
            score = causal_hits + (1 if has_root else 0) + (1 if has_ne else 0)
            if score >= 2 or idx == 0:
                kept_sents.append(st)
        if not kept_sents:
            kept_sents = [sents[0][2]]
        combined = " ".join(kept_sents)
        # L3: QUANTIFIER — pair ROOT verb lemma of each sentence with quant entities
        quant_labels = {"DATE", "TIME", "MONEY", "PERCENT", "CARDINAL", "ORDINAL", "QUANTITY"}
        ents = entities(combined)
        quant_ents = [e for e in ents if e[3] in quant_labels]
        pairs = []
        if quant_ents:
            for _, _, st in [(None, None, s) for s in kept_sents]:
                toks = parse(st)
                if not toks:
                    continue
                root = next((t for t in toks if t.dep == "ROOT"), None)
                verb = root.lemma if root else ""
                st_ents = entities(st)
                st_quant = [e for e in st_ents if e[3] in quant_labels]
                for e in st_quant:
                    pairs.append(f"{verb} {e[2]}" if verb else e[2])
            out = "; ".join(pairs) if pairs else combined
        else:
            # Fallback: "ROOT_verb NP_head" per sentence
            lines = []
            for st in kept_sents:
                toks = parse(st)
                if not toks:
                    continue
                root = next((t for t in toks if t.dep == "ROOT"), None)
                verb = root.lemma if root else ""
                chunks = noun_chunks(st)
                if chunks:
                    first_ch = chunks[0][2]
                    ch_toks = parse(first_ch)
                    noun_tok = next((t for t in reversed(ch_toks) if t.pos in ("NOUN", "PROPN")), None) if ch_toks else None
                    head = noun_tok.text if noun_tok else first_ch
                else:
                    head = ""
                if verb or head:
                    lines.append(f"{verb} {head}".strip())
            out = "; ".join(lines) if lines else combined
        # Retain the DISCOURSE-selected sentences as backbone + quant annotation
        if out and out != combined:
            out = combined + " || " + out
        # L4: SYMBOLIC
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bincreased?\\b", "\\u2191"), (r"\\bdecreased?\\b", "\\u2193"),
            (r"\\bwith\\b", "w/"), (r"\\band\\b", "&"),
            (r"\\bhowever\\b", "but"), (r"\\bmillion\\b", "M"),
            (r"\\bbillion\\b", "B"), (r"\\bpercent\\b", "%"),
            (r"\\bapproximately\\b", "\\u2248"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 14: TOPIC_CLUSTER + DEP_CORE + SYMBOLIC
_P_CLUSTER_DEP = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if len(sents) < 2:
            selected = " ".join(s[2] for s in sents) if sents else text
        else:
            sl = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sl.append(lem)
            clusters = []
            for i in range(len(sents)):
                placed = False
                for cl in clusters:
                    for j in cl:
                        a, b = sl[i], sl[j]
                        if not a or not b:
                            continue
                        inter = len(a & b)
                        union = len(a | b)
                        if union and inter / union > 0.3:
                            cl.append(i)
                            placed = True
                            break
                    if placed:
                        break
                if not placed:
                    clusters.append([i])
            if len(clusters) <= 1:
                selected = text
            else:
                picks = sorted(max(cl, key=lambda i: len(sents[i][2].split())) for cl in clusters)
                selected = " ".join(sents[i][2] for i in picks)
        # L2: DEP_CORE
        core_deps = {"ROOT", "nsubj", "nsubjpass", "dobj", "iobj", "attr", "pobj", "ccomp"}
        pieces = []
        sents2 = sentences(selected)
        for _, _, st in sents2:
            toks = parse(st)
            if not toks:
                continue
            root_tok = next((t for t in toks if t.dep == "ROOT"), None)
            if root_tok is None:
                pieces.append(st)
                continue
            sub_idxs = set(subtree(toks, root_tok.idx))
            keep_idxs = sorted(t.idx for t in toks if t.idx in sub_idxs and t.dep in core_deps)
            pieces.append(" ".join(toks[i].text for i in keep_idxs) if keep_idxs else st)
        out = " ".join(pieces)
        # L4: SYMBOLIC
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bhowever\\b", "but"), (r"\\band\\b", "&"),
            (r"\\bwith\\b", "w/"), (r"\\bmillion\\b", "M"),
            (r"\\bbillion\\b", "B"), (r"\\bpercent\\b", "%"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 15: TEXTRANK + NP_HEADS + PUNCT_STRIP
_P_TEXTRANK_NP = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if len(sents) < 3:
            kept_sents = [s[2] for s in sents] if sents else [text]
        else:
            sl = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sl.append(lem)
            n = len(sents)
            W = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    inter = len(sl[i] & sl[j])
                    denom = math.log(len(sl[i]) + 1) + math.log(len(sl[j]) + 1)
                    if denom > 0 and inter > 0:
                        W[i, j] = inter / denom
            rs = W.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1.0
            P = W / rs
            r = np.ones(n) / n
            for _ in range(20):
                r = 0.15 / n + 0.85 * P.T.dot(r)
            keep_k = max(1, (n + 1) // 2)
            top = sorted(np.argsort(-r)[:keep_k].tolist())
            kept_sents = [sents[i][2] for i in top]
        joined = " ".join(kept_sents)
        chunks = noun_chunks(joined)
        heads = []
        for _, _, ch in chunks:
            toks = parse(ch)
            if not toks:
                continue
            noun_tok = next((t for t in reversed(toks) if t.pos in ("NOUN", "PROPN")), toks[-1])
            adjs = [t.text for t in toks if t.pos == "ADJ"]
            heads.append(" ".join(adjs + [noun_tok.text]))
        out = " ".join(heads) if heads else joined
        # L4: PUNCT_STRIP
        out = re.sub(r"\\([^)]*\\)", "", out)
        out = re.sub(r"([.,;:!?])\\1+", r"\\1", out)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 16: QUESTION_CUE + NER_ONLY
_P_QUESTION_NER = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        cues = {"who", "what", "when", "where", "why", "how", "which"}
        kept_sents = []
        for idx, (_, _, st) in enumerate(sents):
            low = st.lower()
            words = re.findall(r"\\b\\w+\\b", low)
            has_cue = any(w in cues for w in words) or "?" in st or ":" in st
            if has_cue or idx == 0:
                kept_sents.append(st)
        if not kept_sents:
            kept_sents = [sents[0][2]]
        joined = " ".join(kept_sents)
        ents = entities(joined)
        if len(ents) >= 2:
            ordered = sorted(ents, key=lambda e: e[0])
            ner_list = ", ".join(e[2] for e in ordered)
            out = ner_list + " :: " + joined
        else:
            out = joined
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 17: DISCOURSE + MAIN_CLAUSE + SVO_TRIPLES + SYMBOLIC
_P_DISCOURSE_SVO = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        kept_sents = []
        for idx, (_, _, st) in enumerate(sents):
            toks = parse(st)
            lower_tokens = [t.text.lower() for t in toks]
            causal_hits = sum(1 for w in lower_tokens if w in CAUSAL_CONNECTIVES)
            has_root = any(t.dep == "ROOT" and t.pos == "VERB" for t in toks)
            has_ne = any(t.ent_type for t in toks)
            score = causal_hits + (1 if has_root else 0) + (1 if has_ne else 0)
            if score >= 2 or idx == 0:
                kept_sents.append(st)
        if not kept_sents:
            kept_sents = [sents[0][2]]
        # L2: MAIN_CLAUSE
        drop_deps = {"advcl", "ccomp", "xcomp", "relcl", "acl"}
        main_pieces = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                continue
            drop_idxs = set()
            for t in toks:
                if t.dep in drop_deps:
                    for i in subtree(toks, t.idx):
                        drop_idxs.add(i)
            main_pieces.append(" ".join(t.text for t in toks if t.idx not in drop_idxs))
        # L3: SVO_TRIPLES
        triples = []
        for piece in main_pieces:
            toks = parse(piece)
            if not toks:
                continue
            root = next((t for t in toks if t.dep == "ROOT"), None)
            if root is None:
                continue
            subj = obj = None
            neg = False
            for ci in root.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                c = toks[ci]
                if c.dep in ("nsubj", "nsubjpass") and subj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    subj = head_tok.text
                elif c.dep in ("dobj", "attr", "pobj", "oprd") and obj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    obj = head_tok.text
                elif c.dep == "neg":
                    neg = True
            if subj and obj:
                triples.append(f"{subj} {'not ' if neg else ''}{root.lemma} {obj}")
        mp_text = " ".join(main_pieces)
        if triples:
            out = mp_text + " || " + " | ".join(triples)
        else:
            out = mp_text
        # L4: SYMBOLIC
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bhowever\\b", "but"), (r"\\band\\b", "&"),
            (r"\\bwith\\b", "w/"), (r"\\bmillion\\b", "M"),
            (r"\\bbillion\\b", "B"), (r"\\bpercent\\b", "%"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 18: MAIN_CLAUSE + NP_HEADS + ABBREV
_P_MAIN_NP = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        drop_deps = {"advcl", "ccomp", "xcomp", "relcl", "acl"}
        main_pieces = []
        for _, _, st in sents:
            toks = parse(st)
            if not toks:
                continue
            drop_idxs = set()
            for t in toks:
                if t.dep in drop_deps:
                    for i in subtree(toks, t.idx):
                        drop_idxs.add(i)
            main_pieces.append(" ".join(t.text for t in toks if t.idx not in drop_idxs))
        main_text = " ".join(main_pieces)
        # L3: NP_HEADS
        chunks = noun_chunks(main_text)
        heads = []
        for _, _, ch in chunks:
            toks = parse(ch)
            if not toks:
                continue
            noun_tok = next((t for t in reversed(toks) if t.pos in ("NOUN", "PROPN")), toks[-1])
            adjs = [t.text for t in toks if t.pos == "ADJ"]
            heads.append(" ".join(adjs + [noun_tok.text]))
        out = " ".join(heads) if heads else main_text
        # L4: ABBREV
        out = re.sub(r"\\bmillion\\b", "M", out, flags=re.I)
        out = re.sub(r"\\bbillion\\b", "B", out, flags=re.I)
        out = re.sub(r"\\bthousand\\b", "K", out, flags=re.I)
        out = re.sub(r"\\bapproximately\\b", "~", out, flags=re.I)
        out = re.sub(r"\\bpercent\\b", "%", out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 19: POS_CONTENT + QUANTIFIER + STOPWORD + SYMBOLIC
_P_DENSITY = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L2: POS_CONTENT
        toks = parse(text)
        if not toks:
            return " ".join(text.split()[:50])
        keep = set(t.idx for t in toks if t.pos in {"NOUN", "VERB", "PROPN", "ADJ", "ADV", "NUM"} and not t.is_stop)
        for t in toks:
            if t.ent_type:
                keep.add(t.idx)
        content_text = " ".join(toks[i].text for i in sorted(keep) if 0 <= i < len(toks))
        # L3: QUANTIFIER — pair ROOT verb of each source sentence with quant entities
        quant_labels = {"DATE", "TIME", "MONEY", "PERCENT", "CARDINAL", "ORDINAL", "QUANTITY"}
        sents = sentences(text)
        pairs = []
        for _, _, st in sents:
            stoks = parse(st)
            if not stoks:
                continue
            root = next((t for t in stoks if t.dep == "ROOT"), None)
            verb = root.lemma if root else ""
            st_ents = entities(st)
            st_quant = [e for e in st_ents if e[3] in quant_labels]
            for e in st_quant:
                pairs.append(f"{verb} {e[2]}" if verb else e[2])
        quant_text = "; ".join(pairs) if pairs else ""
        combined = (content_text + " | " + quant_text) if quant_text else content_text
        # L4: STOPWORD + SYMBOLIC
        stop = {"the","a","an","is","was","were","are","be","been","have","has",
                "had","to","of","in","for","on","at","by","from","as","into",
                "it","its","they","them","their","this","that","which","who"}
        words = combined.split()
        kept = [w for w in words
                if (re.sub(r'[^\\w]', '', w).lower() not in stop
                    or bool(re.search(r'\\d', w))
                    or (len(w) > 1 and w[0].isupper())
                    or w[-1] in '.!?,:;')]
        out = " ".join(kept)
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bhowever\\b", "but"), (r"\\band\\b", "&"),
            (r"\\bwith\\b", "w/"), (r"\\bmillion\\b", "M"),
            (r"\\bbillion\\b", "B"), (r"\\bpercent\\b", "%"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 20: TEXTRANK + POS_CONTENT + STOPWORD + SYMBOLIC
_P_TEXTRANK_CLEAN = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if len(sents) < 3:
            kept_sents = [s[2] for s in sents] if sents else [text]
        else:
            sl = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sl.append(lem)
            n = len(sents)
            W = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    inter = len(sl[i] & sl[j])
                    denom = math.log(len(sl[i]) + 1) + math.log(len(sl[j]) + 1)
                    if denom > 0 and inter > 0:
                        W[i, j] = inter / denom
            rs = W.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1.0
            P = W / rs
            r = np.ones(n) / n
            for _ in range(20):
                r = 0.15 / n + 0.85 * P.T.dot(r)
            keep_k = max(1, (n + 1) // 2)
            top = sorted(np.argsort(-r)[:keep_k].tolist())
            kept_sents = [sents[i][2] for i in top]
        joined = " ".join(kept_sents)
        # L2: POS_CONTENT
        toks = parse(joined)
        if toks:
            keep = set(t.idx for t in toks if t.pos in {"NOUN", "VERB", "PROPN", "ADJ", "ADV", "NUM"} and not t.is_stop)
            for t in toks:
                if t.ent_type:
                    keep.add(t.idx)
            out = " ".join(toks[i].text for i in sorted(keep) if 0 <= i < len(toks))
        else:
            out = joined
        # L4: STOPWORD + SYMBOLIC
        stop = {"the","a","an","is","was","were","are","be","been","have","has",
                "had","to","of","in","for","on","at","by","from","as","into",
                "it","its","they","them","their","this","that","which","who"}
        words = out.split()
        kept = [w for w in words
                if (re.sub(r'[^\\w]', '', w).lower() not in stop
                    or bool(re.search(r'\\d', w))
                    or (len(w) > 1 and w[0].isupper())
                    or w[-1] in '.!?,:;')]
        out = " ".join(kept)
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bhowever\\b", "but"), (r"\\band\\b", "&"),
            (r"\\bwith\\b", "w/"), (r"\\bmillion\\b", "M"),
            (r"\\bbillion\\b", "B"), (r"\\bpercent\\b", "%"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 21: TOPIC_CLUSTER + SVO_TRIPLES
_P_TOPIC_SVO = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if len(sents) < 2:
            selected = " ".join(s[2] for s in sents) if sents else text
        else:
            sl = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sl.append(lem)
            clusters = []
            for i in range(len(sents)):
                placed = False
                for cl in clusters:
                    for j in cl:
                        a, b = sl[i], sl[j]
                        if not a or not b:
                            continue
                        inter = len(a & b)
                        union = len(a | b)
                        if union and inter / union > 0.3:
                            cl.append(i)
                            placed = True
                            break
                    if placed:
                        break
                if not placed:
                    clusters.append([i])
            if len(clusters) <= 1:
                selected = text
            else:
                picks = sorted(max(cl, key=lambda i: len(sents[i][2].split())) for cl in clusters)
                selected = " ".join(sents[i][2] for i in picks)
        # L3: SVO_TRIPLES
        triples = []
        for _, _, st in sentences(selected):
            toks = parse(st)
            if not toks:
                continue
            root = next((t for t in toks if t.dep == "ROOT"), None)
            if root is None:
                continue
            subj = obj = None
            neg = False
            for ci in root.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                c = toks[ci]
                if c.dep in ("nsubj", "nsubjpass") and subj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    subj = head_tok.text
                elif c.dep in ("dobj", "attr", "pobj", "oprd") and obj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    obj = head_tok.text
                elif c.dep == "neg":
                    neg = True
            if subj and obj:
                triples.append(f"{subj} {'not ' if neg else ''}{root.lemma} {obj}")
        if triples:
            out = selected + " || " + " | ".join(triples)
        else:
            out = selected
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 22: DISCOURSE + NER_ONLY + ABBREV
_P_DISCOURSE_NER = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        kept_sents = []
        for idx, (_, _, st) in enumerate(sents):
            toks = parse(st)
            lower_tokens = [t.text.lower() for t in toks]
            causal_hits = sum(1 for w in lower_tokens if w in CAUSAL_CONNECTIVES)
            has_root = any(t.dep == "ROOT" and t.pos == "VERB" for t in toks)
            has_ne = any(t.ent_type for t in toks)
            score = causal_hits + (1 if has_root else 0) + (1 if has_ne else 0)
            if score >= 2 or idx == 0:
                kept_sents.append(st)
        if not kept_sents:
            kept_sents = [sents[0][2]]
        joined = " ".join(kept_sents)
        ents = entities(joined)
        if len(ents) >= 2:
            ordered = sorted(ents, key=lambda e: e[0])
            ner_list = ", ".join(e[2] for e in ordered)
            out = ner_list + " :: " + joined
        else:
            out = joined
        # L4: ABBREV
        out = re.sub(r"\\bmillion\\b", "M", out, flags=re.I)
        out = re.sub(r"\\bbillion\\b", "B", out, flags=re.I)
        out = re.sub(r"\\bthousand\\b", "K", out, flags=re.I)
        out = re.sub(r"\\bapproximately\\b", "~", out, flags=re.I)
        out = re.sub(r"\\bpercent\\b", "%", out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 23: MAIN_CLAUSE + PUNCT_STRIP
_P_PROSE_LIGHT = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        sents = sentences(text)
        if not sents:
            return " ".join(text.split()[:50])
        drop_deps = {"advcl", "ccomp", "xcomp", "relcl", "acl"}
        main_pieces = []
        for _, _, st in sents:
            toks = parse(st)
            if not toks:
                continue
            drop_idxs = set()
            for t in toks:
                if t.dep in drop_deps:
                    for i in subtree(toks, t.idx):
                        drop_idxs.add(i)
            main_pieces.append(" ".join(t.text for t in toks if t.idx not in drop_idxs))
        out = " ".join(main_pieces)
        # L4: PUNCT_STRIP
        out = re.sub(r"\\([^)]*\\)", "", out)
        out = re.sub(r"([.,;:!?])\\1+", r"\\1", out)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


# Pipeline 24: TEXTRANK + DEP_CORE + SVO_TRIPLES + STOPWORD + SYMBOLIC + ABBREV
_P_EXTREME = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""
        # L1: TEXTRANK
        sents = sentences(text)
        if len(sents) < 3:
            kept_sents = [s[2] for s in sents] if sents else [text]
        else:
            sl = []
            for _, _, st in sents:
                toks = parse(st)
                lem = {toks[i].lemma.lower() for i in content_words(toks)} if toks else set()
                sl.append(lem)
            n = len(sents)
            W = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    inter = len(sl[i] & sl[j])
                    denom = math.log(len(sl[i]) + 1) + math.log(len(sl[j]) + 1)
                    if denom > 0 and inter > 0:
                        W[i, j] = inter / denom
            rs = W.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1.0
            P = W / rs
            r = np.ones(n) / n
            for _ in range(20):
                r = 0.15 / n + 0.85 * P.T.dot(r)
            keep_k = max(1, (n + 1) // 2)
            top = sorted(np.argsort(-r)[:keep_k].tolist())
            kept_sents = [sents[i][2] for i in top]
        # L2: DEP_CORE
        core_deps = {"ROOT", "nsubj", "nsubjpass", "dobj", "iobj", "attr", "pobj", "ccomp"}
        core_pieces = []
        for st in kept_sents:
            toks = parse(st)
            if not toks:
                continue
            root_tok = next((t for t in toks if t.dep == "ROOT"), None)
            if root_tok is None:
                core_pieces.append(st)
                continue
            sub_idxs = set(subtree(toks, root_tok.idx))
            keep_idxs = sorted(t.idx for t in toks if t.idx in sub_idxs and t.dep in core_deps)
            core_pieces.append(" ".join(toks[i].text for i in keep_idxs) if keep_idxs else st)
        # L3: SVO_TRIPLES
        triples = []
        for piece in core_pieces:
            toks = parse(piece)
            if not toks:
                continue
            root = next((t for t in toks if t.dep == "ROOT"), None)
            if root is None:
                continue
            subj = obj = None
            neg = False
            for ci in root.children_idx:
                if not (0 <= ci < len(toks)):
                    continue
                c = toks[ci]
                if c.dep in ("nsubj", "nsubjpass") and subj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    subj = head_tok.text
                elif c.dep in ("dobj", "attr", "pobj", "oprd") and obj is None:
                    head_tok = next((toks[i] for i in subtree(toks, ci) if toks[i].pos in ("NOUN", "PROPN")), c)
                    obj = head_tok.text
                elif c.dep == "neg":
                    neg = True
            if subj and obj:
                triples.append(f"{subj} {'not ' if neg else ''}{root.lemma} {obj}")
        core_join = " ".join(core_pieces)
        if triples:
            out = core_join + " || " + " | ".join(triples)
        else:
            out = core_join
        # L4: STOPWORD + SYMBOLIC + ABBREV
        stop = {"the","a","an","is","was","were","are","be","been","have","has",
                "had","to","of","in","for","on","at","by","from","as","into",
                "it","its","they","them","their","this","that","which","who"}
        words = out.split()
        kept = [w for w in words
                if (re.sub(r'[^\\w]', '', w).lower() not in stop
                    or bool(re.search(r'\\d', w))
                    or (len(w) > 1 and w[0].isupper())
                    or w[-1] in '.!?,:;|')]
        out = " ".join(kept)
        replacements = [
            (r"\\bbecause\\b", "\\u2235"), (r"\\btherefore\\b", "\\u2234"),
            (r"\\bhowever\\b", "but"), (r"\\band\\b", "&"),
            (r"\\bwith\\b", "w/"), (r"\\bincreased?\\b", "\\u2191"),
            (r"\\bdecreased?\\b", "\\u2193"),
        ]
        for pat, rep in replacements:
            out = re.sub(pat, rep, out, flags=re.I)
        out = re.sub(r"\\bmillion\\b", "M", out, flags=re.I)
        out = re.sub(r"\\bbillion\\b", "B", out, flags=re.I)
        out = re.sub(r"\\bthousand\\b", "K", out, flags=re.I)
        out = re.sub(r"\\bapproximately\\b", "~", out, flags=re.I)
        out = re.sub(r"\\bpercent\\b", "%", out, flags=re.I)
        out = re.sub(r"\\s+", " ", out).strip()
        # --- length guard (cap 1.5x-5x) ---
        src_n = max(1, len(text.split()))
        out_n = max(1, len(out.split()))
        if src_n / out_n > 5.0:
            out = " ".join(text.split()[: max(src_n // 4, 10)])
        elif src_n / out_n < 1.5:
            _sw = {"the","a","an","of","to","and","in","is","are","was","were","be","been","being","have","has","had","do","does","did","for","on","at","by","from","as","it","its","this","that","which","who","they","them","their","with","but","or","if","so","than","then","when","where","while","also","just","very","not","no"}
            _kept = [w for w in out.split() if w.lower().strip(".,;:!?") not in _sw]
            out = " ".join(_kept)
            out_n = max(1, len(out.split()))
            if src_n / out_n < 1.5:
                # still too mild — cap by truncation to src_n // 1.6 tokens
                out = " ".join(out.split()[: max(int(src_n / 1.6), 10)])
        return out or " ".join(text.split()[: max(src_n // 3, 10)])
    except Exception:
        return " ".join(text.split()[: max(len(text.split()) // 3, 10)])
'''


def _wrap_with_target_ratio(seed_code: str, target_ratio: float) -> str:
    """V11 2026-04-21: wrap a seed's compress() to snap its output to a
    per-bank target compression ratio (+/- a tight tolerance).

    Each base pipeline (_P_*) has its own natural compression ratio (1.5x-4.3x
    measured on 30 val paragraphs). The V11 3-zone fitness has a narrow reward
    window at target ± taper_width, so seeds that overshoot or undershoot by
    more than taper_width contribute nothing to evolution. The wrapper forces
    each seed to land at `target_ratio` via:
      • too-mild (len > target_n): truncate output to target_n tokens
      • too-aggressive (len < target_n): pad with unused tokens from source

    This sacrifices some strategy fidelity on the extremes (an over-compressed
    seed gets source padding that isn't part of its native output), but it
    guarantees target-band coverage at iter 0 so each bank sees non-empty
    bootstrap candidates. The underlying pipeline strategy still drives the
    *choice* of which tokens survive when truncation bites, so mutation can
    still navigate the strategy space.
    """
    wrapper = f'''
# --- V11 target-ratio enforcement (injected by get_seed_codes) ---
_V11_TARGET_RATIO = {target_ratio!r}

{seed_code.strip()}

_V11_BASE_COMPRESS = compress
def compress(text: str) -> str:
    import re as _re
    raw = _V11_BASE_COMPRESS(text)
    t = _re.sub(r"\\s+", " ", text or "").strip()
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
'''
    return wrapper


# compression ratio, measured on 30 pilot_val_v2 paragraphs). Assignment
# minimises the work the target-ratio wrapper has to do — tight seeds
# target 1.5x (qa_safe), mid seeds target 2.25x (balanced), aggressive
# seeds target 3.0x (high_comp). With the wrapper active, EVERY seed's
# s_len lands within ±0.1x of its target after composition.
_V11_SEED_ASSIGNMENT: list[tuple[str, float]] = [
    # Bootstrap pool — first 12 slots (n_islands=12). Metric-based routing
    # sends each to the correct bank based on its enforced s_len.
    # --- qa_safe @ 1.5x (4 slots) — naturally tight pipelines ---
    ("_P_TOPIC_SVO",            1.5),   # natural 1.59x
    ("_P_NER_HEAVY",            1.5),   # natural 1.73x
    ("_P_DISCOURSE_NER",        1.5),   # natural 1.75x
    ("_P_QUANT_FOCUS",          1.5),   # natural 1.77x
    # --- balanced @ 2.25x (4 slots) — mid pipelines ---
    ("_P_L1_ONLY_DISCOURSE",    2.25),  # natural 1.90x
    ("_P_L4_HEAVY",             2.25),  # natural 1.95x
    ("_P_TEXTRANK_SVO",         2.25),  # natural 2.01x
    ("_P_DISCOURSE_SVO",        2.25),  # natural 2.23x
    # --- high_comp @ 3.0x (4 slots) — aggressive pipelines ---
    ("_P_CLUSTER_DEP",          3.0),   # natural 2.94x
    ("_P_TOPIC_NP",             3.0),   # natural 3.00x
    ("_P_TEXTRANK_CLEAN",       3.0),   # natural 3.23x
    ("_P_FULL_CASCADE",         3.0),   # natural 3.77x
    # Fallback pool — slots 12-23 (available to mutation sampler as
    # inspiration/parent material; not used as bootstrap seeds).
    # --- qa_safe fallbacks @ 1.5x ---
    ("_P_L1_ONLY_TEXTRANK",     1.5),   # natural 1.78x
    ("_P_L2_DEEP",              1.5),   # natural 1.79x
    ("_P_DENSITY",              1.5),   # natural 1.80x
    ("_P_L3_FACT",              1.5),   # natural 1.85x
    # --- balanced fallbacks @ 2.25x ---
    ("_P_PROSE_LIGHT",          2.25),  # natural 1.85x
    ("_P_QUESTION_NER",         2.25),  # natural 2.70x
    # --- high_comp fallbacks @ 3.0x ---
    ("_P_FIRSTN_SVO",           3.0),   # natural 3.83x
    ("_P_QA_BIASED",            3.0),   # natural 3.87x
    ("_P_DISCOURSE_CORE",       3.0),   # natural 3.95x
    ("_P_EXTREME",              3.0),   # natural 3.98x
    ("_P_MAIN_NP",              3.0),   # natural 4.09x
    ("_P_TEXTRANK_NP",          3.0),   # natural 4.29x
]


def get_seed_codes() -> list[str]:
    """Return the 24 V11-wrapped pipeline seed code strings.

    V11 2026-04-21: each base pipeline is wrapped with a target-ratio
    enforcement tail so the measured s_len lands at the bank target
    (1.5 / 2.25 / 3.0 x). Metric-based routing in ProgramDatabase then
    sends each wrapped seed to the bank whose target_comp it matches.

    Order: first 12 = bootstrap pool (4 per band, interleaved for
    diverse bootstrap). Remaining 12 = fallback pool used by the
    mutation sampler for inspiration.
    """
    _module = globals()
    out: list[str] = []
    for name, target in _V11_SEED_ASSIGNMENT:
        base = _module.get(name)
        if base is None:
            raise ValueError(f"V11 seed assignment references missing pipeline {name!r}")
        out.append(_wrap_with_target_ratio(base, target))
    return out
