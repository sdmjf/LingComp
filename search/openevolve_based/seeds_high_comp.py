"""Diverse-compression seeds for the openevolve population.

2026-04-21: emits 5 V11-pipeline seeds (1.75-2.75x) + 27 linguistic seeds
(round 1 + round 2) for the wide [1.3, 3.0] band.

2026-05-12: added single-ratio mode. When ``get_high_comp_seed_modules`` is
called with ``target_ratio=R``, the per-seed hardcoded ratios are overridden
and EVERY seed is wrapped at ratio ``R`` — used by run.py's ``--target-ratio``
flag to launch one-ratio-at-a-time evolution runs across {1.5, 2.5, 4, 6, 9}x.

2026-05-12: added 10 EMNLP2026 seeds from ``EMNLP2026/seeds/*.py`` covering
lexical / syntactic / discourse / pragmatic levels. Each is ratio-agnostic;
target_ratio pinned by V11 wrapper at module-emission time.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evolve_compressor_mb import seeds as _seeds_mod

# Path to the EMNLP2026 /seeds/ tree (one level above search/).
_EMNLP_SEEDS_ROOT = Path(__file__).resolve().parent.parent.parent / "seeds"


# (pipeline_name_in_seeds, target_ratio, human_label) — cover bins 2-7 of
# the narrow-band [1.0, 3.0] grid. Different pipelines per target to avoid
# all seeds sharing one algorithm's weak spots.
HIGH_COMP_TARGETS: list[tuple[str, float, str]] = [
    ("_P_TEXTRANK_SVO",   1.75, "textrank_svo_1p75x"),   # bin 2
    ("_P_TEXTRANK_NP",    2.00, "textrank_np_2x"),       # bin 3-4
    ("_P_QA_BIASED",      2.25, "qa_biased_2p25x"),      # bin 5
    ("_P_FULL_CASCADE",   2.50, "full_cascade_2p5x"),    # bin 6
    ("_P_EXTREME",        2.75, "extreme_2p75x"),        # bin 7
]


_MODULE_HEADER = '''"""High-compression seed compressor for OpenEvolve.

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
'''

_MODULE_FOOTER = '''# EVOLVE-BLOCK-END
'''


def _wrap_as_openevolve_module(compress_body: str) -> str:
    """Turn a compress-function code string into a full openevolve module.

    ``compress_body`` is the output of ``seeds._wrap_with_target_ratio`` —
    it defines ``_V11_TARGET_RATIO``, the base ``compress``, ``_V11_BASE_COMPRESS``,
    and a wrapper ``compress``. We prepend the imports header and wrap the
    whole block in EVOLVE-BLOCK markers.

    2026-05-20: reverted "V11 outside block" attempt. v2 evidence shows
    LLM mutator obeys the EVOLVE-BLOCK contract and does NOT break V11
    even when it sits inside the block. The earlier "split" layout
    introduced an unrelated regression that caused validity=0 on every
    iter — back to the v2-canonical single-block layout.
    """
    return _MODULE_HEADER + compress_body.strip() + "\n" + _MODULE_FOOTER


# ---------------------------------------------------------------------------
# Each `_SEED_*` code string implements one specific language-structure
# strategy. The V11 ratio wrapper snaps output to the target ratio.
# Strategies span three levels:
#   word-level:       drop function words, symbol substitution
#   syntactic:        dependency-tree pruning, noun chunks, SVO extraction
#   discourse:        sentence ranking (TextRank), dedup, causal/temporal skeleton
# ---------------------------------------------------------------------------

_SEED_FN_WORD_DROP = '''
def compress(text: str) -> str:
    toks = parse(text)
    # Drop closed-class function words; keep only content words + causal/temporal.
    drop_pos = {"DET", "AUX", "CCONJ", "SCONJ", "PART"}
    keep_idx = []
    for i, tok in enumerate(toks):
        if tok.pos in drop_pos and tok.lemma.lower() not in {"because", "although", "however", "therefore", "since", "while"}:
            continue
        keep_idx.append(i)
    out = " ".join(toks[i].text for i in keep_idx)
    return out if out.strip() else text
'''

_SEED_DEP_CORE_PRUNE = '''
def compress(text: str) -> str:
    toks = parse(text)
    # Keep tokens whose dep is a core structural role. Drop adjuncts/modifiers.
    core_deps = {"nsubj", "nsubjpass", "ROOT", "dobj", "pobj", "attr", "nummod",
                 "compound", "appos", "nmod", "obj", "iobj", "ccomp", "xcomp"}
    keep_idx = [i for i, t in enumerate(toks) if t.dep in core_deps]
    if not keep_idx:
        return text
    return " ".join(toks[i].text for i in keep_idx)
'''

_SEED_NSUBJ_ROOT_DOBJ = '''
def compress(text: str) -> str:
    # Per-sentence: keep subject subtree + root + object subtree.
    from evolve_compressor_mb.compression_helpers import subtree
    out_parts = []
    for sent_start, sent_end, sent_text in sentences(text):
        sent_toks = parse(sent_text)
        roots = [i for i, t in enumerate(sent_toks) if t.dep == "ROOT"]
        if not roots:
            out_parts.append(sent_text)
            continue
        keep = set()
        for r in roots:
            keep.add(r)
            for i, t in enumerate(sent_toks):
                if t.dep in {"nsubj", "nsubjpass", "dobj", "pobj", "attr"}:
                    keep.update(subtree(sent_toks, i))
        keep_idx = sorted(keep)
        if keep_idx:
            out_parts.append(" ".join(sent_toks[i].text for i in keep_idx))
    return " ".join(out_parts) if out_parts else text
'''

_SEED_TEXTRANK_DEDUPE = '''
def compress(text: str) -> str:
    # Rank sentences by content-word overlap centrality (TextRank proxy);
    # keep top 50% then Jaccard-dedupe.
    sents = [s for _, _, s in sentences(text)]
    if len(sents) <= 1:
        return text
    def _content_set(s):
        toks = parse(s)
        return {t.lemma.lower() for t in toks if t.pos in {"NOUN", "VERB", "PROPN", "ADJ", "NUM"}}
    sets = [_content_set(s) for s in sents]
    scores = []
    for i, si in enumerate(sets):
        if not si:
            scores.append(0.0); continue
        centrality = 0.0
        for j, sj in enumerate(sets):
            if i == j or not sj: continue
            centrality += len(si & sj) / max(len(si | sj), 1)
        scores.append(centrality)
    keep_n = max(1, len(sents) // 2)
    ranked = sorted(range(len(sents)), key=lambda i: -scores[i])[:keep_n]
    ranked.sort()
    # Dedupe near-duplicates (jaccard > 0.7)
    out = []
    kept_sets = []
    for idx in ranked:
        if any(len(sets[idx] & ks) / max(len(sets[idx] | ks), 1) > 0.7 for ks in kept_sets):
            continue
        out.append(sents[idx])
        kept_sets.append(sets[idx])
    return " ".join(out) if out else text
'''

_SEED_NOUN_CHUNKS_VERBS = '''
def compress(text: str) -> str:
    # Noun chunks + root verbs per sentence. Drops connective prose.
    out_parts = []
    for sent_start, sent_end, sent_text in sentences(text):
        chunks = [c for _, _, c in noun_chunks(sent_text)]
        sent_toks = parse(sent_text)
        root_verbs = [t.lemma for t in sent_toks if t.dep == "ROOT" and t.pos == "VERB"]
        piece = " ".join(chunks + root_verbs)
        if piece.strip():
            out_parts.append(piece)
    return " ".join(out_parts) if out_parts else text
'''

_SEED_SVO_TRIPLES = '''
def compress(text: str) -> str:
    # Extract [SUBJ VERB OBJ] triples per sentence.
    out_parts = []
    for _, _, sent in sentences(text):
        toks = parse(sent)
        roots = [i for i, t in enumerate(toks) if t.dep == "ROOT" and t.pos == "VERB"]
        for r in roots:
            subj = [toks[i].text for i, t in enumerate(toks) if t.dep in {"nsubj", "nsubjpass"}]
            obj  = [toks[i].text for i, t in enumerate(toks) if t.dep in {"dobj", "pobj", "attr"}]
            triple = " ".join(subj[:1] + [toks[r].text] + obj[:2])
            if triple.strip():
                out_parts.append(triple)
    return " ".join(out_parts) if out_parts else text
'''

_SEED_ENTITY_ANCHORED = '''
def compress(text: str) -> str:
    # Keep sentences that contain at least one named entity or number.
    ents = entities(text)
    ent_sents = set()
    for start, end, _, _ in ents:
        for s_start, s_end, _ in sentences(text):
            if s_start <= start < s_end:
                ent_sents.add((s_start, s_end)); break
    kept = [s for ss, se, s in sentences(text) if (ss, se) in ent_sents]
    if not kept:
        # fallback: keep sentences with numbers
        kept = [s for _, _, s in sentences(text) if any(t.pos == "NUM" for t in parse(s))]
    return " ".join(kept) if kept else text
'''

_SEED_CAUSAL_TEMPORAL_SKELETON = '''
def compress(text: str) -> str:
    # Keep sentences anchoring causal/temporal structure + entity content.
    markers = {"because", "although", "however", "therefore", "since", "while",
               "before", "after", "when", "then", "first", "next", "finally",
               "meanwhile", "subsequently", "consequently", "as a result"}
    kept = []
    text_lower = text.lower()
    for s_start, s_end, sent in sentences(text):
        sent_lower = sent.lower()
        has_marker = any(m in sent_lower for m in markers)
        has_entity = any(s_start <= e[0] < s_end for e in entities(text))
        if has_marker or has_entity:
            kept.append(sent)
    return " ".join(kept) if kept else text
'''

_SEED_SYMBOL_SUBST = '''
def compress(text: str) -> str:
    # Replace multi-word discourse markers with symbols; keep rest.
    import re as _re
    rules = [
        (r"\\bbecause of\\b", "∵"), (r"\\bdue to\\b", "∵"),
        (r"\\bas a result\\b", "⇒"), (r"\\btherefore\\b", "⇒"),
        (r"\\bin order to\\b", "→"), (r"\\bso as to\\b", "→"),
        (r"\\bhowever\\b", "≠"), (r"\\bbut\\b", "≠"),
        (r"\\band also\\b", "&"), (r"\\bin addition\\b", "&"),
        (r"\\bfor example\\b", "e.g."), (r"\\bfor instance\\b", "e.g."),
        (r"\\bmore than\\b", ">"), (r"\\bless than\\b", "<"),
        (r"\\bequal to\\b", "="), (r"\\babout\\b", "~"),
        (r"\\bapproximately\\b", "~"), (r"\\bincreased\\b", "↑"),
        (r"\\bdecreased\\b", "↓"),
    ]
    out = text
    for pat, rep in rules:
        out = _re.sub(pat, rep, out, flags=_re.IGNORECASE)
    # also drop determiners/aux verbs to further compress
    toks = parse(out)
    drop_pos = {"DET", "AUX", "PART"}
    keep = [t.text for t in toks if t.pos not in drop_pos]
    return " ".join(keep) if keep else out
'''

_SEED_HEADLINE_STYLE = '''
def compress(text: str) -> str:
    # First sentence + highest-entity-density sentence + last sentence.
    sents = [s for _, _, s in sentences(text)]
    if len(sents) <= 2:
        return text
    # Entity density per sentence
    densities = []
    for s_start, s_end, sent in sentences(text):
        ent_count = sum(1 for e in entities(text) if s_start <= e[0] < s_end)
        densities.append((ent_count, sent))
    # Pick the middle one with max entity density
    middle = max(densities[1:-1], key=lambda x: x[0], default=(0, ""))[1]
    parts = [sents[0]]
    if middle and middle != sents[0] and middle != sents[-1]:
        parts.append(middle)
    parts.append(sents[-1])
    return " ".join(parts)
'''

_SEED_NUMERIC_ENTITY_LIST = '''
def compress(text: str) -> str:
    # Extract and list all entities + numbers as flat terms.
    toks = parse(text)
    ent_texts = [e[2] for e in entities(text)]
    numbers = [t.text for t in toks if t.pos == "NUM"]
    # Also grab main verbs (roots) as action anchors
    main_verbs = [t.lemma for t in toks if t.dep == "ROOT" and t.pos == "VERB"]
    parts = ent_texts + numbers + main_verbs
    # Dedupe preserving order
    seen = set(); out = []
    for p in parts:
        if p and p.lower() not in seen:
            seen.add(p.lower()); out.append(p)
    return " ".join(out) if out else text
'''

_SEED_SHORT_SYNONYM_REWRITE = '''
def compress(text: str) -> str:
    # Substitute common verbose words with shorter synonyms, then keep content.
    import re as _re
    short_map = {
        "utilize": "use", "commence": "start", "terminate": "end",
        "obtain": "get", "acquire": "get", "purchase": "buy",
        "demonstrate": "show", "indicate": "show", "illustrate": "show",
        "approximately": "~", "consequently": "so", "nevertheless": "but",
        "additionally": "also", "furthermore": "also", "subsequently": "next",
        "presently": "now", "currently": "now", "immediately": "now",
        "numerous": "many", "various": "many", "sufficient": "enough",
        "regarding": "on", "concerning": "on", "pertaining to": "on",
        "in order to": "to", "due to the fact that": "because",
        "at this point in time": "now", "in the event that": "if",
    }
    out = text
    for long_w, short_w in short_map.items():
        out = _re.sub(r"\\b" + _re.escape(long_w) + r"\\b", short_w, out, flags=_re.IGNORECASE)
    # Then drop function words
    toks = parse(out)
    drop_pos = {"DET", "AUX", "PART", "SCONJ"}
    keep = [t.text for t in toks if t.pos not in drop_pos]
    return " ".join(keep) if keep else out
'''

_SEED_DISCOURSE_MARKER_ONLY = '''
def compress(text: str) -> str:
    # Keep sentences that contain a discourse marker (first/next/because/...)
    # plus sentences with named entities — discard pure-prose connectives.
    markers = {"first", "second", "third", "next", "then", "finally", "lastly",
               "initially", "eventually", "because", "therefore", "however",
               "moreover", "furthermore", "whereas", "although", "despite"}
    kept = []
    for s_start, s_end, sent in sentences(text):
        sent_low = sent.lower()
        has_marker = any(m in sent_low for m in markers)
        has_ent = any(s_start <= e[0] < s_end for e in entities(text))
        if has_marker or has_ent:
            kept.append(sent)
    return " ".join(kept) if kept else text
'''


# ---------------------------------------------------------------------------
# quantifiers, negation, comparison, coreference. Some use NLTK WordNet /
# stopwords for CPU-based linguistic features with strong interpretability.
# ---------------------------------------------------------------------------

_SEED_STRIP_MODIFIERS = '''
def compress(text: str) -> str:
    # Drop ADJ/ADV modifiers; keep only NOUN/VERB/PROPN/NUM heads + core function words.
    toks = parse(text)
    drop = {"ADJ", "ADV", "INTJ"}
    keep = [t.text for t in toks if t.pos not in drop]
    return " ".join(keep) if keep else text
'''

_SEED_PARENTHETICAL_DROP = '''
def compress(text: str) -> str:
    # Remove parenthetical asides and em-dash interruptions.
    import re as _re
    cleaned = _re.sub(r"\\([^)]*\\)", "", text)
    cleaned = _re.sub(r"\\[[^\\]]*\\]", "", cleaned)
    cleaned = _re.sub(r" — [^—]+? — ", " ", cleaned)
    cleaned = _re.sub(r" -- [^-]+? -- ", " ", cleaned)
    cleaned = _re.sub(r"\\s+", " ", cleaned).strip()
    # also drop determiners for more compression
    toks = parse(cleaned)
    return " ".join(t.text for t in toks if t.pos != "DET") or cleaned
'''

_SEED_COORD_REDUCE = '''
def compress(text: str) -> str:
    # For coordinated phrases ("X, Y, and Z"), keep only the first conjunct.
    toks = parse(text)
    drop_after_coord = False
    keep = []
    for i, t in enumerate(toks):
        if t.dep == "conj":
            continue
        if t.dep == "cc":  # coordinating conjunction
            continue
        keep.append(t.text)
    return " ".join(keep) if keep else text
'''

_SEED_RELATIVE_CLAUSE_DROP = '''
def compress(text: str) -> str:
    # Drop relative clauses ("the book which I read" -> "the book").
    toks = parse(text)
    # Identify relative-clause roots (marked as 'relcl' dep)
    from evolve_compressor_mb.compression_helpers import subtree
    drop = set()
    for i, t in enumerate(toks):
        if t.dep == "relcl":
            drop.update(subtree(toks, i))
    keep = [toks[i].text for i in range(len(toks)) if i not in drop]
    return " ".join(keep) if keep else text
'''

_SEED_MODAL_PRESERVE = '''
def compress(text: str) -> str:
    # Extract modal claims: keep sentences with modal verbs (must/should/may/...)
    # + sentences with explicit factual entities.
    modals = {"must", "should", "could", "would", "will", "shall", "might",
              "may", "can", "ought", "need", "dare"}
    kept = []
    for s_start, s_end, sent in sentences(text):
        sent_toks = parse(sent)
        has_modal = any(t.lemma.lower() in modals for t in sent_toks)
        has_ent = any(s_start <= e[0] < s_end for e in entities(text))
        if has_modal or has_ent:
            kept.append(sent)
    return " ".join(kept) if kept else text
'''

_SEED_QUANTIFIER_PRESERVE = '''
def compress(text: str) -> str:
    # Keep quantifiers + the nouns they modify. Drop modifier-adjectives.
    quants = {"all", "every", "each", "some", "many", "most", "few", "several",
              "none", "no", "any", "both", "either", "neither"}
    toks = parse(text)
    keep_idx = set()
    for i, t in enumerate(toks):
        lem = t.lemma.lower()
        if lem in quants or t.pos in {"NOUN", "PROPN", "NUM", "VERB"}:
            keep_idx.add(i)
    out = " ".join(toks[i].text for i in sorted(keep_idx))
    return out if out.strip() else text
'''

_SEED_POLARITY_PRESERVE = '''
def compress(text: str) -> str:
    # Keep negation markers + their scope. Negation drastically changes meaning,
    # cannot be dropped during compression.
    import re as _re
    negators = {"not", "no", "never", "none", "nothing", "nowhere", "nobody",
                "without", "neither", "nor", "cannot", "won't", "don't", "doesn't",
                "didn't", "isn't", "wasn't", "haven't", "hasn't", "hadn't"}
    toks = parse(text)
    # Keep negator + 3 following tokens (scope approximation)
    keep_idx = set()
    for i, t in enumerate(toks):
        if t.lemma.lower() in negators or t.text.lower() in negators:
            for j in range(max(0, i-1), min(len(toks), i+4)):
                keep_idx.add(j)
        elif t.pos in {"NOUN", "VERB", "PROPN", "NUM"}:
            keep_idx.add(i)
    out = " ".join(toks[i].text for i in sorted(keep_idx))
    return out if out.strip() else text
'''

_SEED_ENTAILMENT_EXTRACT = '''
def compress(text: str) -> str:
    # Extract minimal entailed propositions: SUBJECT + ROOT + OBJECT per sentence.
    # Each proposition is a logically entailed fact from the original.
    out_parts = []
    for _, _, sent in sentences(text):
        toks = parse(sent)
        roots = [i for i, t in enumerate(toks) if t.dep == "ROOT"]
        for r in roots:
            subj = next((toks[i].text for i, t in enumerate(toks) if t.dep in {"nsubj", "nsubjpass"}), None)
            verb = toks[r].text
            obj = next((toks[i].text for i, t in enumerate(toks) if t.dep in {"dobj", "pobj", "attr", "acomp"}), None)
            if subj or obj:
                parts = [p for p in (subj, verb, obj) if p]
                out_parts.append(" ".join(parts))
    return ". ".join(out_parts) if out_parts else text
'''

_SEED_DEFINITION_EXTRACT = '''
def compress(text: str) -> str:
    # Extract "X is/means/refers to Y" definitional patterns + factual statements
    # with numbers or entities.
    import re as _re
    def_patterns = [
        r"[A-Z][^.!?]*\\b(is|are|was|were|means|refers to|consists of|defined as)\\b[^.!?]+",
    ]
    kept = []
    for pat in def_patterns:
        kept.extend(_re.findall(pat, text))
    # Also keep sentences with numbers
    for s_start, s_end, sent in sentences(text):
        if any(t.pos == "NUM" for t in parse(sent)):
            kept.append(sent)
    # Dedupe preserving order
    seen = set(); out = []
    for item in kept:
        key = item[:60]
        if key not in seen:
            seen.add(key); out.append(item if isinstance(item, str) else item[0])
    return " ".join(out) if out else text
'''

_SEED_COMPARATIVE_PRESERVE = '''
def compress(text: str) -> str:
    # Keep comparative / superlative structures ("more X than Y", "-er/-est").
    import re as _re
    toks = parse(text)
    keep_idx = set()
    # Keep tokens tagged as comparative/superlative degree
    for i, t in enumerate(toks):
        tag = getattr(t, "tag", "") if hasattr(t, "tag") else ""
        if t.lemma.lower() in {"more", "less", "most", "least", "than", "as", "equal"}:
            for j in range(max(0, i-2), min(len(toks), i+4)):
                keep_idx.add(j)
        # -er / -est morphology heuristic
        if t.pos == "ADJ" and (t.text.endswith("er") or t.text.endswith("est")):
            for j in range(max(0, i-1), min(len(toks), i+3)):
                keep_idx.add(j)
        # keep content words as base
        if t.pos in {"NOUN", "PROPN", "NUM", "VERB"}:
            keep_idx.add(i)
    out = " ".join(toks[i].text for i in sorted(keep_idx))
    return out if out.strip() else text
'''

_SEED_TOPIC_SENTENCE = '''
def compress(text: str) -> str:
    # Keep topic sentences (first sentence of each paragraph) + sentences with
    # named entities. Paragraphs separated by double newline or sentence count.
    paragraphs = text.split("\\n\\n") if "\\n\\n" in text else [text]
    kept = []
    for para in paragraphs:
        sents = [s for _, _, s in sentences(para)]
        if sents:
            kept.append(sents[0])  # topic sentence
            # any subsequent sentence with entities
            for s_start, s_end, sent in sentences(para):
                if sent != sents[0] and any(s_start <= e[0] < s_end for e in entities(para)):
                    kept.append(sent)
    return " ".join(kept) if kept else text
'''

_SEED_QUOTATION_KEEP = '''
def compress(text: str) -> str:
    # Keep quoted material (it's the "direct evidence" in articles) + one
    # sentence of surrounding narrator context.
    import re as _re
    # Match double-quoted spans
    quotes = _re.findall(r'"[^"]+"', text)
    # Also get sentences containing quotations + attributions (said, reported)
    kept = list(quotes)
    attribution = {"said", "reported", "claimed", "announced", "stated", "argued",
                   "explained", "noted", "added", "wrote", "declared", "insisted"}
    for _, _, sent in sentences(text):
        if any(v in sent.lower() for v in attribution):
            kept.append(sent)
    # Dedupe
    seen = set(); out = []
    for item in kept:
        if item not in seen:
            seen.add(item); out.append(item)
    return " ".join(out) if out else text
'''

_SEED_COREFERENCE_MERGE = '''
def compress(text: str) -> str:
    # Simple coreference: replace pronouns with the most recent preceding
    # named-entity text. Reduces repeated pronoun tokens to their referent.
    toks = parse(text)
    ent_list = entities(text)
    pronoun_map = {"he": None, "she": None, "it": None, "they": None,
                   "him": None, "her": None, "them": None,
                   "his": None, "hers": None, "its": None, "their": None}
    keep = []
    recent_ent_text = None
    for tok in toks:
        lem = tok.lemma.lower()
        if tok.pos == "PROPN" or (tok.ent_type and tok.ent_type != ""):
            recent_ent_text = tok.text
            keep.append(tok.text)
        elif lem in pronoun_map:
            if recent_ent_text:
                keep.append(recent_ent_text)  # substitute
            else:
                keep.append(tok.text)  # no antecedent, keep as-is
        else:
            keep.append(tok.text)
    # Now drop duplicates of the substituted entity to avoid redundancy
    seen = set(); out = []
    prev = None
    for w in keep:
        if w == prev:
            continue
        out.append(w); prev = w
    return " ".join(out) if out else text
'''

_SEED_HYPOTHETICAL_DROP = '''
def compress(text: str) -> str:
    # Keep factual (indicative) sentences; drop hypothetical / conditional ones
    # ("If X...", "Suppose that Y", subjunctive "would have been X").
    import re as _re
    kept = []
    for _, _, sent in sentences(text):
        lower = sent.lower().strip()
        # Conditional markers at start
        if _re.match(r"^(if |suppose |imagine |hypothetically |assume |provided )", lower):
            continue
        # Subjunctive "would have", "could have", "might have"
        if _re.search(r"\\b(would have|could have|might have|should have)\\b", lower):
            continue
        kept.append(sent)
    return " ".join(kept) if kept else text
'''

_SEED_NLTK_WORDNET_SIMPLIFY = '''
def compress(text: str) -> str:
    # Replace multi-character words with shorter WordNet synonyms where safe.
    # Uses NLTK WordNet (CPU-based, interpretable).
    try:
        import nltk
        from nltk.corpus import wordnet as wn
        try:
            wn.synsets("test")
        except LookupError:
            nltk.download("wordnet", quiet=True)
    except Exception:
        return text  # fallback: no substitution
    toks = parse(text)
    out_words = []
    for t in toks:
        word = t.text
        if t.pos in {"NOUN", "VERB", "ADJ", "ADV"} and len(word) > 6:
            best = word
            try:
                for syn in wn.synsets(t.lemma.lower()):
                    for lem in syn.lemmas():
                        cand = lem.name().replace("_", " ")
                        if 2 < len(cand) < len(best) and " " not in cand:
                            best = cand
                            break
                    if best != word:
                        break
            except Exception:
                pass
            out_words.append(best)
        else:
            out_words.append(word)
    return " ".join(out_words)
'''


# (label, body, target_ratio) — each body is a self-contained compress() that
# uses only the pre-imported helpers. target_ratio pinned by V11 wrapper.
_LING_SEEDS: list[tuple[str, str, float]] = [
    # 1.75x band — mild pruning
    ("ling_fn_word_drop_1p75x",       _SEED_FN_WORD_DROP,           1.75),
    ("ling_symbol_subst_1p75x",       _SEED_SYMBOL_SUBST,           1.75),
    ("ling_short_synonym_1p75x",      _SEED_SHORT_SYNONYM_REWRITE,  1.75),
    # 2.0x band — syntactic pruning
    ("ling_dep_core_2x",              _SEED_DEP_CORE_PRUNE,         2.0),
    ("ling_nsubj_root_dobj_2x",       _SEED_NSUBJ_ROOT_DOBJ,        2.0),
    ("ling_textrank_dedupe_2x",       _SEED_TEXTRANK_DEDUPE,        2.0),
    # 2.25x band — noun-phrase focus
    ("ling_noun_chunks_verbs_2p25x",  _SEED_NOUN_CHUNKS_VERBS,      2.25),
    ("ling_entity_anchored_2p25x",    _SEED_ENTITY_ANCHORED,        2.25),
    ("ling_discourse_marker_2p25x",   _SEED_DISCOURSE_MARKER_ONLY,  2.25),
    # 2.5x band — triple / skeleton
    ("ling_svo_triples_2p5x",         _SEED_SVO_TRIPLES,            2.5),
    ("ling_causal_temporal_2p5x",     _SEED_CAUSAL_TEMPORAL_SKELETON, 2.5),
    # 2.75x band — extraction
    ("ling_numeric_entity_2p75x",     _SEED_NUMERIC_ENTITY_LIST,    2.75),
    ("ling_headline_style_2p75x",     _SEED_HEADLINE_STYLE,         2.75),

    # --- Round 2 (entailment / modality / polarity / comparison / coref) ---
    # 1.75x band
    ("ling_strip_modifiers_1p75x",    _SEED_STRIP_MODIFIERS,        1.75),
    ("ling_parenthetical_drop_1p75x", _SEED_PARENTHETICAL_DROP,     1.75),
    ("ling_coord_reduce_1p75x",       _SEED_COORD_REDUCE,           1.75),
    ("ling_wordnet_simplify_1p75x",   _SEED_NLTK_WORDNET_SIMPLIFY,  1.75),
    # 2.0x band
    ("ling_relative_clause_2x",       _SEED_RELATIVE_CLAUSE_DROP,   2.0),
    ("ling_modal_preserve_2x",        _SEED_MODAL_PRESERVE,         2.0),
    ("ling_coreference_merge_2x",     _SEED_COREFERENCE_MERGE,      2.0),
    # 2.25x band
    ("ling_polarity_preserve_2p25x",  _SEED_POLARITY_PRESERVE,      2.25),
    ("ling_quantifier_preserve_2p25x", _SEED_QUANTIFIER_PRESERVE,   2.25),
    ("ling_comparative_preserve_2p25x", _SEED_COMPARATIVE_PRESERVE, 2.25),
    # 2.5x band
    ("ling_topic_sentence_2p5x",      _SEED_TOPIC_SENTENCE,         2.5),
    ("ling_quotation_keep_2p5x",      _SEED_QUOTATION_KEEP,         2.5),
    # 2.75x band
    ("ling_entailment_extract_2p75x", _SEED_ENTAILMENT_EXTRACT,     2.75),
    ("ling_definition_extract_2p75x", _SEED_DEFINITION_EXTRACT,     2.75),
    ("ling_hypothetical_drop_2p75x",  _SEED_HYPOTHETICAL_DROP,      2.75),
]


# ---------------------------------------------------------------------------
# Loaded from EMNLP2026/seeds/<level>/<name>.py — each file exports a
# `SEED_BODY` string that is ratio-agnostic and uses _V11_TARGET_RATIO at
# runtime (the V11 wrapper injects it).
# ---------------------------------------------------------------------------

# (relative path, label) — used by _load_emnlp_seed_bodies(). Order
# determines registration order; doesn't affect evolution.
#
# is *task-independent compression*; routing the question into compress()
# would conflate compression with task-conditional cheating. The seed file
# is kept in /seeds/pragmatic/ as a design record (the q_kept_rate signal
# is real, r=+0.20 on RACE/Qasper) but not loaded into evolution.
_EMNLP_SEED_FILES: list[tuple[str, str]] = [
    ("lexical/ner_first_then_content.py",         "emnlp_ner_first_then_content"),
    ("lexical/content_function_gap_maximizer.py", "emnlp_content_function_gap"),
    ("lexical/v4_canonical_scored.py",            "emnlp_v4_canonical_scored"),
    ("lexical/entropy_diversity_preserve.py",     "emnlp_entropy_diversity"),
    ("syntactic/verb_centric_skeleton.py",        "emnlp_verb_centric_skeleton"),
    ("syntactic/argument_triple_only.py",         "emnlp_argument_triple"),
    ("discourse/reasoning_chain_anchor.py",       "emnlp_reasoning_chain"),
    ("discourse/first_sentence_topic_anchor.py",  "emnlp_first_sent_topic"),
    ("discourse/cross_sentence_entity_chain.py",  "emnlp_cross_sent_entity"),
]


def _load_emnlp_seed_bodies() -> list[tuple[str, str]]:
    """Load (label, SEED_BODY) pairs from the EMNLP2026 /seeds/ tree.

    Each file is loaded as an isolated module; we only read its ``SEED_BODY``
    attribute. Falls back gracefully (with a warning) if a file is missing or
    lacks SEED_BODY — evolution should still launch even if one seed is broken.
    """
    out: list[tuple[str, str]] = []
    for rel_path, label in _EMNLP_SEED_FILES:
        p = _EMNLP_SEEDS_ROOT / rel_path
        if not p.exists():
            print(f"[seeds_high_comp] WARN: missing EMNLP seed file {p}")
            continue
        spec = importlib.util.spec_from_file_location(f"_emnlp_seed_{label}", p)
        if spec is None or spec.loader is None:
            print(f"[seeds_high_comp] WARN: cannot import {p}")
            continue
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            print(f"[seeds_high_comp] WARN: exec failed for {p}: {type(e).__name__}: {e}")
            continue
        body = getattr(mod, "SEED_BODY", None)
        if not isinstance(body, str) or "def compress" not in body:
            print(f"[seeds_high_comp] WARN: {p} has no SEED_BODY with compress()")
            continue
        out.append((label, body))
    return out


def get_high_comp_seed_modules(
    target_ratio: float | None = None,
) -> list[tuple[str, str]]:
    """Return ``(label, full_module_code)`` pairs.

    Includes:
      - The 5 V11-pipeline-based diverse seeds from HIGH_COMP_TARGETS
      - The 27 linguistics-driven seeds in _LING_SEEDS (2026-04-21)
      - The 10 EMNLP2026 seeds loaded from /seeds/ (2026-05-12)

    Parameters
    ----------
    target_ratio : float | None
        If None (default), each seed uses its hardcoded per-seed ratio
        (the original wide-band [1.75, 2.75] behavior).
        If set (e.g., 4.0), ALL seeds are wrapped at this single ratio —
        used by --target-ratio single-ratio runs. The HIGH_COMP_TARGETS'
        pipelines and ALL _LING_SEEDS / EMNLP2026 seeds emit at ``target_ratio``.
    """
    out: list[tuple[str, str]] = []
    # 1. V11-based diverse seeds
    for name, default_ratio, label in HIGH_COMP_TARGETS:
        ratio = target_ratio if target_ratio is not None else default_ratio
        base = getattr(_seeds_mod, name, None)
        if base is None:
            raise ValueError(f"HIGH_COMP_TARGETS references missing pipeline {name!r}")
        wrapped = _seeds_mod._wrap_with_target_ratio(base, ratio)
        # When pinning to a single ratio, rename the label so all seeds in
        # the run carry their actual ratio in their label (avoids confusion
        # like 'textrank_svo_1p75x' appearing in a 4.0x run).
        out_label = label if target_ratio is None else _retarget_label(label, ratio)
        out.append((out_label, _wrap_as_openevolve_module(wrapped)))
    # 2. Linguistics-driven seeds (round 1 + round 2)
    for label, body, default_ratio in _LING_SEEDS:
        ratio = target_ratio if target_ratio is not None else default_ratio
        wrapped = _seeds_mod._wrap_with_target_ratio(body, ratio)
        out_label = label if target_ratio is None else _retarget_label(label, ratio)
        out.append((out_label, _wrap_as_openevolve_module(wrapped)))
    # 3. EMNLP2026 seeds (10 mechanisms, ratio-agnostic)
    #    Default ratio when no override: 2.5 (mid of the wide band).
    emnlp_default = 2.5
    for label, body in _load_emnlp_seed_bodies():
        ratio = target_ratio if target_ratio is not None else emnlp_default
        wrapped = _seeds_mod._wrap_with_target_ratio(body, ratio)
        out_label = f"{label}_{_ratio_token(ratio)}"
        out.append((out_label, _wrap_as_openevolve_module(wrapped)))
    return out


def _ratio_token(ratio: float) -> str:
    """e.g. 1.75 -> '1p75x', 4.0 -> '4p0x', 9.0 -> '9p0x'."""
    return f"{ratio:.2f}".rstrip("0").rstrip(".").replace(".", "p") + "x"


def _retarget_label(label: str, ratio: float) -> str:
    """Strip any trailing _<ratio>x suffix from label, append the new one."""
    import re as _re
    base = _re.sub(r"_\d+p\d+x$", "", label)
    base = _re.sub(r"_\d+x$", "", base)
    return f"{base}_{_ratio_token(ratio)}"


def get_v11_seed_modules() -> list[tuple[str, str]]:
    """Return ``(label, full_module_code)`` pairs for the 24 V11 seeds."""
    codes = _seeds_mod.get_seed_codes()
    assignments = _seeds_mod._V11_SEED_ASSIGNMENT
    out: list[tuple[str, str]] = []
    for (seed_name, target_ratio), code in zip(assignments, codes):
        label = f"v11_{seed_name.lstrip('_')}_{target_ratio:.2f}x".replace(".", "p")
        out.append((label, _wrap_as_openevolve_module(code)))
    return out


if __name__ == "__main__":
    for label, code in get_high_comp_seed_modules():
        print(f"== {label} ==  {len(code)} chars")
    for label, code in get_v11_seed_modules():
        print(f"== {label} ==  {len(code)} chars")
