"""Multi-level information extraction and retention scoring using spaCy."""

from __future__ import annotations

import re
from typing import Optional

from evolve_compressor_mb.data_types import ExtractedStructure, RetentionWeights

DEFAULT_RETENTION_WEIGHTS = RetentionWeights()

# Lazy-loaded spaCy model
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is not None:
        return _nlp
    try:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("[spaCy] Model 'en_core_web_sm' not found. Downloading...")
            import subprocess, sys
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            _nlp = spacy.load("en_core_web_sm")
        return _nlp
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Symbol equivalences for fuzzy matching
# ---------------------------------------------------------------------------

SYMBOL_EQUIVALENCES = {
    "because": ["∵", "bc", "b/c"],
    "therefore": ["∴", "thus", "hence"],
    "leads to": ["→", "->"],
    "resulted in": ["→", "->"],
    "increase": ["↑", "grew", "rose", "grow"],
    "decrease": ["↓", "fell", "dropped", "declined", "drop", "fall", "decline"],
    "improve": ["↑", "improved"],
    "reduce": ["↓", "reduced"],
    "million": ["M", "m", "mil"],
    "billion": ["B", "b", "bil"],
    "thousand": ["K", "k"],
    "percent": ["%", "pct"],
    "with": ["w/"],
    "without": ["w/o"],
    "and": ["&"],
    "versus": ["vs", "vs."],
    "compared to": ["vs", "vs."],
    "approximately": ["≈", "~", "approx"],
    "about": ["≈", "~"],
}


def fuzzy_match(element: str, compressed: str) -> bool:
    compressed_lower = compressed.lower()
    element_lower = element.lower().strip()
    if not element_lower:
        return True
    if element_lower in compressed_lower:
        return True
    for canonical, equivalents in SYMBOL_EQUIVALENCES.items():
        if element_lower == canonical or element_lower in equivalents:
            if canonical in compressed_lower:
                return True
            for eq in equivalents:
                if eq.lower() in compressed_lower:
                    return True
    alpha_only = re.sub(r"[^a-z]", "", element_lower)
    if len(alpha_only) >= 3 and alpha_only in compressed_lower:
        return True
    digits = re.findall(r"[\d.]+", element_lower)
    if digits:
        for d in digits:
            if d in compressed_lower:
                return True
    return False


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_structure(text: str) -> ExtractedStructure:
    nlp = _get_nlp()
    if nlp is None:
        return _extract_structure_fallback(text)

    result = ExtractedStructure()
    doc = nlp(text)

    ENTITY_LABELS = {"PERSON", "ORG", "GPE", "NORP", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW"}
    NUMERIC_LABELS = {"MONEY", "PERCENT", "QUANTITY", "CARDINAL", "ORDINAL"}
    TEMPORAL_LABELS = {"DATE", "TIME"}

    for ent in doc.ents:
        if ent.label_ in ENTITY_LABELS:
            result.entities.append((ent.text, ent.label_))
        elif ent.label_ in NUMERIC_LABELS:
            result.numerics.append((ent.text, ent.label_))
        elif ent.label_ in TEMPORAL_LABELS:
            result.temporals.append((ent.text, ent.label_))

    for token in doc:
        if token.pos_ == "VERB" and token.dep_ != "aux":
            verb = token.lemma_
            subj, obj = "", ""
            for child in token.children:
                if child.dep_ in ("nsubj", "nsubjpass"):
                    subj = child.text
                elif child.dep_ in ("dobj", "attr", "oprd", "pobj"):
                    obj = child.text
                elif child.dep_ == "prep":
                    for grandchild in child.children:
                        if grandchild.dep_ == "pobj":
                            obj = f"{child.text} {grandchild.text}"
            if subj or obj:
                result.relations.append((verb, subj, obj))

    STOP_CHUNKS = {"it", "they", "he", "she", "we", "you", "i", "this", "that", "these", "those", "which", "who"}
    for chunk in doc.noun_chunks:
        if chunk.root.text.lower() not in STOP_CHUNKS:
            result.key_phrases.append(chunk.text)

    # Deduplicate
    for field_name in ["entities", "numerics", "temporals"]:
        items = getattr(result, field_name)
        seen, dedup = set(), []
        for item in items:
            key = item[0].lower()
            if key not in seen:
                seen.add(key)
                dedup.append(item)
        setattr(result, field_name, dedup)

    seen, dedup = set(), []
    for kp in result.key_phrases:
        if kp.lower() not in seen:
            seen.add(kp.lower())
            dedup.append(kp)
    result.key_phrases = dedup

    return result


def _extract_structure_fallback(text: str) -> ExtractedStructure:
    result = ExtractedStructure()
    NON_ENTITY = {
        "the", "a", "an", "they", "he", "she", "it", "we", "you", "this", "that",
        "there", "here", "but", "and", "or", "if", "so", "also", "yet", "not",
        "new", "old", "operating", "net", "total",
    }
    for m in re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text):
        if m.lower() not in NON_ENTITY:
            result.entities.append((m, "UNKNOWN"))
    for m in re.findall(r"\b([A-Z]{2,5})\b", text):
        if not re.match(r"^Q[1-4]$", m):
            result.entities.append((m, "ORG"))
    for m in re.findall(r"\$[\d,.]+\s*(?:million|billion|[MBK])?", text, re.I):
        result.numerics.append((m.strip(), "MONEY"))
    for m in re.findall(r"[\d,.]+\s*(?:%|percent)", text, re.I):
        result.numerics.append((m.strip(), "PERCENT"))
    for m in re.findall(r"\b\d+(?:\.\d+)?\b", text):
        result.numerics.append((m, "CARDINAL"))
    for m in re.findall(
        r"\b(discussed|preferred|reduced|grew|fell|improved|announced|"
        r"increased|decreased|reported|attributed|met|stated)\b", text, re.I
    ):
        result.relations.append((m.lower(), "", ""))
    for m in re.findall(
        r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
        r"Q[1-4]|20\d{2}|January|February|March|April|May|June|July|"
        r"August|September|October|November|December)\b", text, re.I
    ):
        result.temporals.append((m, "DATE"))
    for m in re.findall(
        r"\b(?:the|a)\s+((?:\w+\s+){0,2}(?:plan|budget|report|option|cost|"
        r"profit|revenue|risk|merger|market|growth|expansion))\b", text, re.I
    ):
        result.key_phrases.append(m.strip())

    for field_name in ["entities", "numerics", "temporals"]:
        items = getattr(result, field_name)
        seen, dedup = set(), []
        for item in items:
            if item[0].lower() not in seen:
                seen.add(item[0].lower())
                dedup.append(item)
        setattr(result, field_name, dedup)
    return result


# ---------------------------------------------------------------------------
# Multi-level retention scoring
# ---------------------------------------------------------------------------

def score_event_retention(
    original: str,
    compressed: str,
    key_events: Optional[list[str]] = None,
    structure: Optional[ExtractedStructure] = None,
    weights: RetentionWeights = DEFAULT_RETENTION_WEIGHTS,
) -> tuple[float, dict]:
    if key_events and not structure:
        events = [e for e in key_events if e.strip()]
        if not events:
            return 1.0, {"manual_events": {"total": 0, "retained": 0, "rate": 1.0}}
        retained = sum(1 for e in events if fuzzy_match(e, compressed))
        rate = retained / len(events)
        return rate, {"manual_events": {"total": len(events), "retained": retained, "rate": rate}}

    if structure is None:
        structure = extract_structure(original)
    if structure.total_elements() == 0:
        return 1.0, {"total_elements": 0}

    def layer_retention(items, extract_text_fn):
        if not items:
            return 0, 0, [], []
        texts = [extract_text_fn(item) for item in items]
        retained_items = [(t, item) for t, item in zip(texts, items) if fuzzy_match(t, compressed)]
        missed_items = [(t, item) for t, item in zip(texts, items) if not fuzzy_match(t, compressed)]
        return len(items), len(retained_items), retained_items, missed_items

    e_total, e_ret, e_kept, e_missed = layer_retention(structure.entities, lambda x: x[0])
    n_total, n_ret, n_kept, n_missed = layer_retention(structure.numerics, lambda x: x[0])
    r_total, r_ret, r_kept, r_missed = layer_retention(structure.relations, lambda x: x[0])
    t_total, t_ret, t_kept, t_missed = layer_retention(structure.temporals, lambda x: x[0])
    k_total, k_ret, k_kept, k_missed = layer_retention(structure.key_phrases, lambda x: x)

    entity_rate = e_ret / max(e_total, 1)
    numeric_rate = n_ret / max(n_total, 1)
    relation_rate = r_ret / max(r_total, 1)
    temporal_rate = t_ret / max(t_total, 1)
    keyphrase_rate = k_ret / max(k_total, 1)

    total_weight, weighted_sum = 0.0, 0.0
    for rate, count, w in [
        (entity_rate, e_total, weights.w_entity),
        (numeric_rate, n_total, weights.w_numeric),
        (relation_rate, r_total, weights.w_relation),
        (temporal_rate, t_total, weights.w_temporal),
        (keyphrase_rate, k_total, weights.w_keyphrase),
    ]:
        if count > 0:
            weighted_sum += w * rate
            total_weight += w

    composite_rate = weighted_sum / max(total_weight, 1e-8)

    detail = {
        "entity": {"total": e_total, "retained": e_ret, "rate": round(entity_rate, 3)},
        "numeric": {"total": n_total, "retained": n_ret, "rate": round(numeric_rate, 3)},
        "relation": {"total": r_total, "retained": r_ret, "rate": round(relation_rate, 3)},
        "temporal": {"total": t_total, "retained": t_ret, "rate": round(temporal_rate, 3)},
        "keyphrase": {"total": k_total, "retained": k_ret, "rate": round(keyphrase_rate, 3)},
        "composite_rate": round(composite_rate, 3),
    }
    return float(composite_rate), detail
