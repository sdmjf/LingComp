"""Mutation: prompt construction, LLM-based code mutation, diff parsing, guard."""

from __future__ import annotations

import ast
import math
import random
import re
import statistics
from typing import Callable, Optional

import numpy as np

from evolve_compressor_mb.config import Config
from evolve_compressor_mb.data_types import Artifact, Program
from evolve_compressor_mb.llm_interface import call_llm
from evolve_compressor_mb import compression_helpers as _ch


def _build_sandbox_namespace() -> dict:
    """Sandbox globals for exec'd `compress(text)` code.

    Exposes: the original stdlib shims (re/np/math/random) plus precomputed
    linguistic helpers (parse / sentences / noun_chunks / entities / subtree
    / content_words) + the Token NamedTuple.  The evolved compressor can use
    these directly without an import statement — the spaCy pipeline itself
    is NOT exposed.
    """
    return {
        "re": re, "np": np, "math": math, "random": random,
        "parse": _ch.parse,
        "sentences": _ch.sentences,
        "noun_chunks": _ch.noun_chunks,
        "entities": _ch.entities,
        "subtree": _ch.subtree,
        "content_words": _ch.content_words,
        "Token": _ch.Token,
        # mutator is encouraged to call these instead of writing ad-hoc
        # regex for sentence-level / entity-level / enumeration compression.
        "dedupe_similar_sentences":       _ch.dedupe_similar_sentences,
        "merge_short_adjacent_sentences": _ch.merge_short_adjacent_sentences,
        "collapse_repeated_entities":     _ch.collapse_repeated_entities,
        "compress_enumeration_blocks":    _ch.compress_enumeration_blocks,
        "preserve_causal_connectives":    _ch.preserve_causal_connectives,
        "keep_temporal_chain":            _ch.keep_temporal_chain,
        "CAUSAL_CONNECTIVES":             _ch.CAUSAL_CONNECTIVES,
    }


# ---------------------------------------------------------------------------
# Seed compressor code (evolution starting point)
# ---------------------------------------------------------------------------

SEED_COMPRESSOR_CODE = '''
def compress(text: str) -> str:
    try:
        text = re.sub(r"\\s+", " ", text).strip()
        if not text:
            return ""

        # Delete filler phrases
        fillers = [r"\\bin order to\\b", r"\\bthere is\\b", r"\\bthere are\\b",
                   r"\\bit is worth noting that\\b", r"\\bin other words\\b"]
        for f in fillers:
            text = re.sub(f, "", text, flags=re.I)

        # Symbolic replacements
        replacements = [
            (r"\\bbecause\\b", "∵"), (r"\\btherefore\\b", "∴"),
            (r"\\bresulted in\\b", "→"), (r"\\bleads to\\b", "→"),
            (r"\\bincreased?\\b", "↑"), (r"\\bgrew\\b", "↑"),
            (r"\\bdecreased?\\b", "↓"), (r"\\bdeclined?\\b", "↓"),
            (r"\\bwith\\b", "w/"), (r"\\bwithout\\b", "w/o"),
            (r"\\band\\b", "&"), (r"\\bhowever\\b", "but"),
            (r"\\bmillion\\b", "M"), (r"\\bbillion\\b", "B"),
            (r"\\bpercent\\b", "%"), (r"\\bapproximately\\b", "≈"),
        ]
        for pat, rep in replacements:
            text = re.sub(pat, rep, text, flags=re.I)

        # Stop word removal
        stop = {"the","a","an","is","was","were","are","be","been","have","has",
                "had","do","does","did","will","would","could","should","may",
                "to","of","in","for","on","at","by","from","as","into","through",
                "it","its","they","them","their","this","that","which","who",
                "very","just","so","also","then","here","there","only","such"}
        words = text.split()
        kept = [w for w in words
                if (re.sub(r'[^\\w]', '', w).lower() not in stop
                    or bool(re.search(r'\\d', w))
                    or (len(w) > 1 and w[0].isupper())
                    or w[-1] in '.!?,:;')]
        out = re.sub(r'\\s+', ' ', " ".join(kept)).strip()
        if len(out.split()) < 3:
            out = " ".join(text.split()[:50])
        return out
    except Exception:
        return " ".join(text.split()[:50])
'''


# ---------------------------------------------------------------------------
# PromptSampler
# ---------------------------------------------------------------------------

class StrategyDetector:
    """Detect which compression strategies a program's code uses.

    Pattern-based heuristic: scans code for telltale identifiers, string
    literals, and structural patterns associated with each of the 15 named
    strategies.  Returns a set of strategy IDs (1-15) found in the code.
    """

    # (strategy_id, name, patterns_in_code)
    STRATEGY_SIGNATURES: list[tuple[int, str, list[str]]] = [
        (1,  "SYMBOLIC",         [r"[∵∴→↑↓≈]", r"w/o?\b", r'["\']→["\']', r"replace.*symbol"]),
        (2,  "TELEGRAPHIC",      [r"stop\s*(?:word|=|_)", r"article", r"auxiliary", r"pronoun",
                                  r"remove.*(?:the|a|an|is|was)\b"]),
        (3,  "EXTRACTIVE",       [r"sent(?:ence)?.*scor", r"info.*dens", r"rank.*sent",
                                  r"nltk.*sent_tokenize", r"split.*[\\.!?]"]),
        (4,  "DELETION",         [r"filler", r"hedg", r"redundan", r"remove.*phrase"]),
        (5,  "QUESTION-AWARE",   [r"question", r"entit.*priori", r"query.*aware"]),
        (6,  "ABBREVIATION",     [r"abbrev", r"short.*code", r"define.*inline"]),
        (7,  "KEY-VALUE",        [r"[A-Z]:[A-Za-z]", r"key.*val", r"E:.*A:.*O:"]),
        (8,  "SLOT-BASED",       [r"Subject\|Action", r"slot", r"tuple.*event"]),
        (9,  "TABULAR",          [r"\|.*\|", r"tabul", r"row.*col", r"\\\\n.*\\\\n"]),
        (10, "REFERENCE",        [r"[A-Z]=[A-Z][a-z]", r"define.*abbreviat", r"ref.*header"]),
        (11, "HIERARCHICAL",     [r"hierarch", r"topic.*sent", r"bracket.*detail", r"\[.*\]"]),
        (12, "NEGATION-FIRST",   [r"negat.*first", r"exception.*first", r"NOT.*happen"]),
        (13, "FREQUENCY-DEDUP",  [r"freq", r"count.*word", r"dedup", r"Counter"]),
        (14, "PATTERN-COLLAPSE", [r"collaps", r"repeated.*pattern", r"A,B,C"]),
        (15, "NUMERIC-PRESERVE", [r"numer.*preserv", r"extract.*number", r"\\d.*header",
                                  r"re\.findall.*\\\\d"]),
        # lexical-pruning plateau by operating on whole sentences / propositions.
        (16, "CROSS-SENTENCE-MERGE", [r"cross[_-]?sentence", r"merge.*sent",
                                       r"fuse.*sent", r"combin.*sent",
                                       r"adjacent.*sent", r"sent.*merge",
                                       r"dedupe.*sent", r"dedup.*sent"]),
        (17, "PROPOSITION-FUSION",   [r"proposit", r"svo", r"s[_-]?v[_-]?o",
                                       r"triple.*extract", r"subj.*verb.*obj",
                                       r"predicate.*argument", r"fact.*tuple"]),
        (18, "ENTITY-CHAIN",         [r"entity[_-]?chain", r"coref",
                                       r"first.*mention", r"entity.*tag",
                                       r"alias.*entit", r"replace.*mention"]),
        (19, "CAUSAL-TEMPORAL-CHAIN",[r"causal.*chain", r"temporal.*chain",
                                       r"time.*chain", r"event.*chain",
                                       r"arrow.*chain", r"→.*→"]),
        (20, "ENUMERATION-COMPRESS", [r"enumerat", r"bullet", r"list.*compress",
                                       r"collapse.*list", r"parallel.*clause",
                                       r"comma.*separat"]),
    ]

    @classmethod
    def detect(cls, code: str) -> set[int]:
        """Return set of strategy IDs detected in *code*."""
        found: set[int] = set()
        for sid, _name, patterns in cls.STRATEGY_SIGNATURES:
            for pat in patterns:
                if re.search(pat, code, re.IGNORECASE):
                    found.add(sid)
                    break
        return found

    @classmethod
    def name(cls, sid: int) -> str:
        for s, n, _ in cls.STRATEGY_SIGNATURES:
            if s == sid:
                return n
        return f"STRATEGY_{sid}"

    @classmethod
    def build_adaptive_hints(
        cls,
        top_programs: Optional[list[Program]] = None,
        all_programs: Optional[list[Program]] = None,
        temperature: float = 1.0,
    ) -> str:
        """Build adaptive strategy hints from the current archive.

        Analyzes which strategies appear in high-fitness vs low-fitness programs,
        then generates three categories of guidance:
          1. **Proven effective** — strategies correlated with high fitness
          2. **Underexplored** — strategies never or rarely tried
          3. **Open innovation** — encouragement to invent novel approaches

        The balance shifts with temperature: high temp emphasizes exploration
        and novelty; low temp emphasizes doubling down on proven strategies.
        """
        if not top_programs and not all_programs:
            return ""

        programs = all_programs or top_programs or []
        if not programs:
            return ""

        # Collect (strategy_set, fitness) for every program
        all_ids = {s[0] for s in cls.STRATEGY_SIGNATURES}
        strategy_fitness: dict[int, list[float]] = {sid: [] for sid in all_ids}
        strategy_count: dict[int, int] = {sid: 0 for sid in all_ids}

        for prog in programs:
            detected = cls.detect(prog.code)
            for sid in detected:
                strategy_fitness[sid].append(prog.fitness)
                strategy_count[sid] += 1

        # Classify strategies
        total_progs = len(programs)
        proven: list[tuple[int, float, int]] = []    # (sid, avg_fitness, count)
        underexplored: list[int] = []

        for sid in all_ids:
            count = strategy_count[sid]
            if count == 0:
                underexplored.append(sid)
            elif count >= max(1, total_progs * 0.15):
                avg_f = float(np.mean(strategy_fitness[sid]))
                proven.append((sid, avg_f, count))

        # Sort proven by average fitness (descending)
        proven.sort(key=lambda x: x[1], reverse=True)

        # Build hint text
        parts: list[str] = []
        parts.append("## Adaptive Strategy Insights (from evolution history)")

        if proven:
            parts.append("\n**Proven effective strategies** (high fitness in archive):")
            for sid, avg_f, count in proven[:5]:
                parts.append(f"  - {cls.name(sid)} (#{sid}): avg fitness={avg_f:.3f}, "
                             f"used by {count}/{total_progs} programs")

        if underexplored:
            # High temp: highlight more underexplored strategies
            n_show = min(5 if temperature > 0.5 else 3, len(underexplored))
            parts.append(f"\n**Underexplored strategies** (never or rarely tried — "
                         f"potential for breakthroughs):")
            for sid in underexplored[:n_show]:
                parts.append(f"  - {cls.name(sid)} (#{sid})")

        # Open innovation encouragement — stronger at high temperature
        if temperature > 0.5:
            parts.append(
                "\n**Innovation encouraged**: The 15 listed strategies are NOT exhaustive. "
                "You are free to invent entirely new compression approaches — for example: "
                "context-dependent encoding, semantic clustering, importance-weighted "
                "truncation, or any novel idea. The only constraint is that the output "
                "must be readable by an LLM."
            )
        else:
            parts.append(
                "\n**Refinement focus**: Consider combining proven strategies or "
                "fine-tuning their parameters. Small improvements to what already "
                "works can compound significantly."
            )

        return "\n".join(parts)


class EvolutionFeedback:
    """Meta-level evolution critic that periodically analyzes the trajectory.

    Unlike generate_reflection (which analyzes individual failure cases for a
    single parent), EvolutionFeedback looks at the ENTIRE evolution history —
    fitness trends, strategy distribution, stagnation signals — and produces
    high-level strategic guidance for future mutations.

    Uses the **strong** mutator model because this requires reasoning about
    patterns across many programs, not just pattern matching on one failure.

    The guidance is cached and injected into all mutation prompts until the
    next feedback cycle.
    """

    def __init__(self, config: Config):
        self.config = config
        self.cached_guidance: str = ""
        self._last_feedback_iter: int = -1

    def should_update(self, iteration: int) -> bool:
        """Check if it's time for a new feedback cycle."""
        interval = self.config.feedback_interval
        if interval <= 0:
            return False
        if iteration == 0:
            return False  # no data yet
        return iteration % interval == 0

    def update(
        self,
        iteration: int,
        total_iterations: int,
        top_programs: list[Program],
        all_programs: list[Program],
        history_recent: list[dict],
        trigger_reason: str = "periodic",
        utility_eval: Optional[dict] = None,
        shadow_history: Optional[list[dict]] = None,
        per_bank_best: Optional[dict] = None,
    ) -> str:
        """Analyze evolution trajectory and produce strategic guidance.

        Args:
            iteration: current iteration
            total_iterations: total planned iterations
            top_programs: best N programs in the archive
            all_programs: all programs currently in the archive
            history_recent: last ~20 history entries (status, fitness, etc.)

        Returns:
            Strategic guidance string (also cached in self.cached_guidance)
        """
        if not top_programs:
            return ""

        self._last_feedback_iter = iteration
        progress_pct = iteration / max(total_iterations - 1, 1) * 100

        # --- Build analysis context for the strong model ---
        parts: list[str] = []
        parts.append(
            "You are a meta-level evolution strategist analyzing an ongoing "
            "evolutionary optimization of text compression functions.\n"
        )

        # Evolution progress
        parts.append(f"## Evolution Progress: {progress_pct:.0f}% ({iteration}/{total_iterations})\n")

        # Top programs — show task-split metrics (QA / summary) + bank_id so
        # the critic can see which programs are Pareto-good and where they
        # live in the multi-bank archive.
        parts.append("## Current Top Programs")
        for i, prog in enumerate(top_programs[:3]):
            m = prog.metrics or {}
            qa_avg = m.get("_qa_avg") or {}
            sum_avg = m.get("_summary_avg") or {}
            strategies = StrategyDetector.detect(prog.code)
            strat_names = [StrategyDetector.name(s) for s in sorted(strategies)]
            metric_line_bits = [f"comp={m.get('s_len', 1):.2f}x"]
            _q = qa_avg.get("normalized_acc")
            _r = sum_avg.get("normalized_acc")
            _b = sum_avg.get("bertscore_f1")
            _h = sum_avg.get("entity_halluc_rate")
            if _q is not None:
                metric_line_bits.append(f"qa_acc={_q:.3f}")
            if _r is not None:
                metric_line_bits.append(f"rouge={_r:.3f}")
            if _b is not None:
                metric_line_bits.append(f"bert={_b:.3f}")
            if _h is not None:
                metric_line_bits.append(f"halluc={_h:.3f}(↓)")
            parts.append(
                f"\n### #{i+1} (fit={prog.fitness:.3f} gen={prog.generation} "
                f"bank={getattr(prog, 'bank_id', '-')})\n"
                f"- metrics: {' '.join(metric_line_bits)}\n"
                f"- detected strategies: {', '.join(strat_names) or 'unknown'}\n"
                f"```python\n{prog.code.strip()[:500]}\n```"
            )

        # Strategy landscape — only show strategies the archive has actually
        # exercised. "Never tried" rows for every strategy in the taxonomy
        # pollute the prompt for no signal (a fresh archive would list 12+
        # empty rows).
        all_ids = {s[0] for s in StrategyDetector.STRATEGY_SIGNATURES}
        strat_counts: dict[int, int] = {sid: 0 for sid in all_ids}
        strat_fitness: dict[int, list[float]] = {sid: [] for sid in all_ids}
        for prog in all_programs:
            for sid in StrategyDetector.detect(prog.code):
                strat_counts[sid] += 1
                strat_fitness[sid].append(prog.fitness)

        seen = [(sid, strat_counts[sid]) for sid in all_ids if strat_counts[sid] > 0]
        untried = [StrategyDetector.name(sid) for sid in all_ids if strat_counts[sid] == 0]
        if seen:
            parts.append("\n## Strategy Landscape (archive)")
            for sid, cnt in sorted(seen, key=lambda x: -x[1]):
                avg_f = float(np.mean(strat_fitness[sid]))
                parts.append(
                    f"  - {StrategyDetector.name(sid)}: n={cnt} avg_fit={avg_f:.3f}"
                )
            if untried:
                parts.append(f"  - never tried: {', '.join(untried)}")

        # Recent Trend block removed — the Per-iteration Trajectory table below
        # already shows min/max/direction far more directly. A first-half vs
        # second-half avg on ~10 points was too coarse to be useful and added
        # tokens that duplicated the table.

        # Per-iteration trajectory table between the previous feedback call
        # and this one. This is the signal the critic needs to diagnose
        # *direction* (improving / plateau / regressing) rather than just a
        # single-point snapshot. history_recent is a list of dicts appended
        # by engine.py — "ok" entries have per-iter fitness + QA/summary,
        # "validation_eval" entries have shadow deltas on the frozen manifest.
        ok_rows = [h for h in history_recent if h.get("status") == "ok"]
        # `shadow_history` is the authoritative source — an unbounded list of
        # {iteration, shadow_*_delta, shadow_summary_*, benchmark_status}
        # snapshots that the engine appends after each shadow eval. It
        # survives history_recent's last-20 window. When the engine hasn't
        # wired it yet (or no shadow has fired), the table is simply skipped.
        val_rows = list(shadow_history) if shadow_history else []
        if ok_rows:
            parts.append(
                "\n## Per-iteration Trajectory since last feedback\n"
                "(Markdown table — read the direction, not individual points.)\n"
            )
            parts.append(
                "| iter | bank | fit | comp | QA acc | rouge | bert | halluc↓ |"
            )
            parts.append(
                "|-----:|------|----:|----:|------:|-----:|----:|-------:|"
            )
            def _fmt(x, d=3):
                return "-" if x is None else f"{x:.{d}f}"
            for h in ok_rows[-15:]:
                _it = h.get("iteration", "?")
                _bk = h.get("bank_id") or "-"
                _f = h.get("fitness")
                _c = h.get("s_len") or h.get("mix_comp")
                _qa = h.get("qa_train_acc")
                _rg = h.get("summary_rouge")
                _bt = h.get("summary_bert")
                _hl = h.get("summary_halluc")
                parts.append(
                    f"| {_it} | {_bk} | {_fmt(_f)} | {_fmt(_c,2)} | "
                    f"{_fmt(_qa)} | {_fmt(_rg)} | {_fmt(_bt)} | {_fmt(_hl)} |"
                )
        if val_rows:
            parts.append(
                "\n## Frozen-manifest Validation snapshots (generalization)\n"
                "| iter | QA Δ | 3of3 Δ | 0of3 Δ | rouge | bert | status |"
            )
            parts.append(
                "|-----:|----:|------:|------:|-----:|----:|:------|"
            )
            def _fv_delta(x, d=3):
                return "-" if x is None else f"{x:+.{d}f}"
            def _fv_abs(x, d=3):
                return "-" if x is None else f"{x:.{d}f}"
            for v in val_rows[-5:]:
                parts.append(
                    f"| {v.get('iteration','?')} | "
                    f"{_fv_delta(v.get('shadow_overall_delta'))} | "
                    f"{_fv_delta(v.get('shadow_3of3_delta'))} | "
                    f"{_fv_delta(v.get('shadow_0of3_delta'))} | "
                    f"{_fv_abs(v.get('shadow_summary_rouge'))} | "
                    f"{_fv_abs(v.get('shadow_summary_bert'))} | "
                    f"{v.get('benchmark_status','?')} |"
                )

        # Per-bank best snapshot so the critic can see how the archive is
        # distributed across regimes (qa_safe / balanced / high_comp). Helps
        # spot "high_comp is frozen" / "balanced starves qa_safe" patterns.
        if per_bank_best:
            parts.append("\n## Per-bank Best")
            for _bname in ("qa_safe", "balanced", "high_comp"):
                bp = per_bank_best.get(_bname)
                if not bp:
                    parts.append(f"  - {_bname}: empty")
                    continue
                bm = bp.metrics or {}
                qa_a = (bm.get("_qa_avg") or {}).get("normalized_acc")
                su_r = (bm.get("_summary_avg") or {}).get("normalized_acc")
                su_b = (bm.get("_summary_avg") or {}).get("bertscore_f1")
                parts.append(
                    f"  - {_bname}: fit={bp.fitness:.3f} "
                    f"comp={bm.get('s_len', 1):.2f}x "
                    f"qa={qa_a if qa_a is None else f'{qa_a:.3f}'} "
                    f"rouge={su_r if su_r is None else f'{su_r:.3f}'} "
                    f"bert={su_b if su_b is None else f'{su_b:.3f}'}"
                )

        # 4-quadrant diagnosis trigger — replaces the old single
        # low_compression_nudge. The previous critic framing had "PRIMARY Δ≥0,
        # SECONDARY protect 3of3", which assumed a QA-only optimization and
        # conflicts with the V10 HM-core objective (QA and Summary are
        # symmetric legs). Instead, classify which quadrant of the
        # fidelity×compression plane the top programs sit in and steer from
        # there.
        top_compr = max((p.metrics.get("s_len", 1.0) for p in top_programs[:3]), default=1.0)
        top_qa = max(((p.metrics.get("_qa_avg") or {}).get("normalized_acc", 0.0)
                      for p in top_programs[:3]), default=0.0)
        top_sum_r = max(((p.metrics.get("_summary_avg") or {}).get("normalized_acc", 0.0)
                         for p in top_programs[:3]), default=0.0)
        quadrant_hint = ""
        if top_compr < 1.4:
            quadrant_hint = (
                "\n**QUADRANT: PUSH_COMPRESSION** — top programs plateau below "
                "1.4x. Steer mutations toward cross-sentence / proposition-level "
                "operators. Do NOT recommend more stop-word / regex tweaks."
            )
        elif top_qa < 0.75 and top_compr >= 1.6:
            quadrant_hint = (
                "\n**QUADRANT: QA_BLEED** — compression is aggressive but "
                "receiver QA accuracy is suffering. Recommend preserving "
                "entities/numbers/dates, resolving pronouns, and keeping "
                "causal/temporal markers as symbols."
            )
        elif top_sum_r < 0.55 and top_compr >= 1.6:
            quadrant_hint = (
                "\n**QUADRANT: SUMMARY_BLEED** — ROUGE/BERT is weak while "
                "compression is high. Recommend coverage-oriented strategies: "
                "keep main entities + events in order; avoid dropping whole "
                "sentences that carry unique propositions."
            )
        elif top_qa >= 0.85 and top_sum_r >= 0.65 and top_compr < 1.8:
            quadrant_hint = (
                "\n**QUADRANT: PUSH_COMPRESSION (safe to be bold)** — fidelity "
                "headroom on both tasks; the objective is now compression. "
                "Suggest higher-yield structural operators (proposition fusion, "
                "entity chains, causal chain collapse)."
            )

        # Task — ask for linguistic-trick ideas + code-level tuning knobs,
        # grounded in the markdown trajectory above.
        parts.append(
            "\n## Your Task\n"
            "Read the trajectory table above. Diagnose the direction since the last "
            "feedback call, then give specific guidance for the NEXT mutations.\n\n"
            "Address:\n"
            "1. **Trend read**: which metrics are improving / plateauing / regressing? "
            "   Name the columns.\n"
            "2. **Bottleneck**: what is bounding fitness right now — QA fidelity, summary "
            "   ROUGE/BERT, hallucination, or insufficient compression? Cite the table.\n"
            "3. **Linguistic tricks**: 2-3 concrete operators to try (name them, "
            "   describe the expected output shape, e.g. \"collapse temporal markers "
            "   into → chains\").\n"
            "4. **Program-level tuning**: which thresholds / orderings in the current "
            "   code should change? (e.g. \"move dedupe before merge\", \"raise jaccard "
            "   threshold to 0.8\", \"keep PROPN always\").\n\n"
            "Avoid anti-patterns: more stop-words, deleting connectives/pronouns/"
            "entities/numbers without re-encoding."
            f"{quadrant_hint}\n"
            "Keep the response under 350 words. Direct, concrete, actionable — a "
            "code-generating LLM will read it next."
        )

        prompt = "\n".join(parts)

        # --- Audit logging setup ---
        import time as _time, json as _json, os as _os
        audit_path = None
        if getattr(self.config, "save_dir", None):
            audit_path = _os.path.join(self.config.save_dir, "feedback_audit.jsonl")

        def _audit(status: str, latency_ms: float, raw: str, error: str = ""):
            if not audit_path:
                return
            try:
                _os.makedirs(_os.path.dirname(audit_path), exist_ok=True)
                with open(audit_path, "a") as _f:
                    _f.write(_json.dumps({
                        "iter": iteration,
                        "total_iter": total_iterations,
                        "trigger_reason": trigger_reason,
                        "status": status,
                        "model": self.config.feedback_model or self.config.strong_mutator,
                        "latency_ms": round(latency_ms, 1),
                        "raw_response_len": len(raw or ""),
                        "raw_response_excerpt": (raw or "")[:500],
                        "parsed_guidance_len": len(self.cached_guidance or ""),
                        "error": error,
                        "ts": _time.time(),
                    }, ensure_ascii=False) + "\n")
            except Exception as _e:
                print(f"[Feedback] audit log write failed: {_e}")

        _feedback_model = self.config.feedback_model or self.config.strong_mutator
        _t0 = _time.time()
        try:
            guidance = call_llm(
                prompt,
                model=_feedback_model,
                config=self.config,
                temperature=0.3,  # low temp for analytical reasoning
            )
            _latency_ms = (_time.time() - _t0) * 1000.0
            raw = guidance or ""
            stripped = raw.strip()[:1200]
            if not stripped:
                _audit("model_returned_empty", _latency_ms, raw)
                print(f"[Feedback] Empty response at iter={iteration} — keeping old guidance")
                return self.cached_guidance
            self.cached_guidance = stripped
            _audit("ok", _latency_ms, raw)
            print(f"[Feedback] Updated evolution guidance at iter={iteration} "
                  f"({len(self.cached_guidance)} chars)")
            return self.cached_guidance
        except Exception as e:
            _latency_ms = (_time.time() - _t0) * 1000.0
            _audit("exception", _latency_ms, "", error=f"{type(e).__name__}: {e}")
            print(f"[Feedback] Failed at iter={iteration}: {e}")
            return self.cached_guidance  # keep old guidance

    def get_guidance(self) -> str:
        """Return cached guidance for injection into mutation prompts."""
        return self.cached_guidance


class PromptSampler:
    """Builds rich mutation prompts aligned with OpenEvolve's PromptSampler."""

    SYSTEM_MESSAGE = """You evolve `compress(text: str) -> str` — text compression for LLM-to-LLM communication. A Receiver LLM reads the compressed output and must still answer questions / produce a summary.

CONSTRAINTS:
- Signature: `def compress(text: str) -> str`; stdlib + numpy(np) only; no network / subprocess; handle empty input; non-empty output for non-empty input.
- Output must remain LLM-readable (no hashing / binary encoding).

GOAL: maximize fidelity (receiver accuracy + ROUGE/BERT) × compression ratio. Lexical-only pruning plateaus near 1.5x; PartPrompt (Liu et al. 2024) empirically demonstrated that SYNTACTIC-STRUCTURE-AWARE compression reaches 2.0x+ with minimal QA loss. Purely lexical / stop-word removal approaches (Selective Context, LLMLingua) hit the 1.7-1.8x ceiling and incur 10-20pp receiver-accuracy drops.

REQUIRED (every non-trivial mutation MUST use at least one of these — lexical-only children are rejected):
- SYNTACTIC: parse(text) + subtree()/content_words() to identify dependency heads and drop non-head modifiers while keeping ROOT + nsubj + dobj + neg + ent_type-tagged tokens. A sentence like "The rather angry, tall man quickly walked toward the imposing door" → "angry tall man walked door" via content_words + head-retention.
- INTER-SENTENCE: merge_short_adjacent_sentences() + dedupe_similar_sentences() + collapse_repeated_entities() — operate on the DISCOURSE level. Adjacent sentences sharing a subject/entity → fuse into one proposition. Paraphrased restatements → drop. Repeated named entities → initials after first mention.
- PROPOSITION / EVENT FUSION via parse()+subtree(): express multi-sentence passages as `Subject:verb(obj,modifier); Subject:verb2(obj2)` chains. Preserve the relation verbs; drop connective filler.
- CAUSAL / TEMPORAL CHAINS: preserve_causal_connectives() + keep_temporal_chain(); substitute ∵/∴/→/↑/↓/≈ for because/therefore/then/rises/falls/approximately so the relation survives in 1-2 chars instead of 7-10.
- ENUMERATION COLLAPSE: compress_enumeration_blocks(); lists become `A; B; C` from `A, B, and C`.

OPERATORS that are supplementary (use, but NEVER sole strategy):
- Entity chains: first full form, later initials — "Prime Minister John Smith … J.S. said …".
- Symbol substitution: w/ & % M B for with/and/percent/million/billion.
- Telegraphic article/copula removal (the, a, is, are).
- Task-aware retention: entities/numbers/dates/negations/quantifiers are non-negotiable.
- Pure stop-word / filler removal — ONLY as final polish after structural compression, NEVER as the primary strategy.

PRECOMPUTED HELPERS (globals, free to call):
- parse(text) → list[Token] with (idx, text, pos, dep, head_idx, children_idx, is_stop, ent_type, lemma)
    pos ∈ {NOUN, VERB, PROPN, ADJ, ADV, NUM, ADP, DET, AUX, PRON, CCONJ, SCONJ, PART, PUNCT, ...}
    dep ∈ {ROOT, nsubj, dobj, amod, advmod, det, neg, ccomp, advcl, prep, pobj, conj, ...}
    ent_type ∈ {"", PERSON, ORG, GPE, DATE, TIME, MONEY, CARDINAL, ORDINAL, ...}
- sentences(text) → [(start, end, sent_text)]
- noun_chunks(text) → [(start, end, chunk)]
- entities(text) → [(start, end, ent_text, ent_type)]
- subtree(tokens, root_idx) → [idx]  # all indices in dep subtree at root_idx
- content_words(tokens) → [idx]      # non-stop NOUN/VERB/PROPN/ADJ/ADV/NUM
- dedupe_similar_sentences(text, jaccard_threshold=0.7)
- merge_short_adjacent_sentences(text, max_words=6)
- collapse_repeated_entities(text, min_repeats=2)  # PERSON/ORG/GPE → initials
- compress_enumeration_blocks(text)                # lists / Oxford commas → "X; Y; Z"
- preserve_causal_connectives(tokens) → [idx]      # because/therefore/however/if/unless — keep
- keep_temporal_chain(text) → [idx]                # DATE/TIME + first/then/later/finally — keep
- CAUSAL_CONNECTIVES (set)
Typical structural pipeline `compress_enumeration_blocks → merge_short_adjacent_sentences → dedupe_similar_sentences → collapse_repeated_entities` yields 2x+ before any token-level pruning.

ANTI-PATTERNS (don't do X — instead Y):
- Don't add more stop-words once past ~1.5x; instead shift to cross-sentence dedup / proposition fusion.
- Don't delete discourse connectives (because/therefore/however/then); instead replace with ∵ ∴ → so the relation survives.
- Don't drop pronouns without resolution; instead keep an entity tag or inline the antecedent.
- Don't drop numbers / dates / entities / negations / quantifiers — these are the highest-density tokens and are exactly what the receiver needs."""

    @staticmethod
    def build_diff_prompt(
        parent_code: str,
        parent_metrics: Optional[dict] = None,
        artifact: Optional[Artifact] = None,
        top_programs: Optional[list[Program]] = None,
        diverse_programs: Optional[list[Program]] = None,
        temperature: float = 1.0,
        all_programs: Optional[list[Program]] = None,
        evolution_guidance: str = "",
        enable_adaptive_hints: bool = True,
        plateau_hint: bool = False,
    ) -> tuple[str, str]:
        """Build a diff-based mutation prompt with mutation temperature control.

        temperature > 0.7: encourage bold, structural changes
        temperature < 0.4: encourage small, targeted refinements
        plateau_hint: when True, inject an aggressive structural-compression
            hint urging the mutator to move from lexical pruning to
            cross-sentence merge / proposition fusion.
        """
        user_parts = []

        # Current code + metrics
        user_parts.append(f"## Current Program\n```python\n{parent_code.strip()}\n```")

        if parent_metrics:
            m = parent_metrics
            perf_lines = ["\n## Parent Performance"]
            qa_avg = m.get("_qa_avg")
            sum_avg = m.get("_summary_avg")
            if qa_avg is not None:
                perf_lines.append(
                    f"- QA acc: {qa_avg.get('normalized_acc', 0):.3f} (1.0 = parity with full text)"
                )
            if sum_avg is not None:
                perf_lines.append(
                    f"- Summary: rouge={sum_avg.get('normalized_acc', 0):.3f} "
                    f"bert={sum_avg.get('bertscore_f1', 0):.3f} "
                    f"halluc={sum_avg.get('entity_halluc_rate', 0):.3f} "
                    f"(rouge/bert higher=better, halluc lower=better)"
                )
            if qa_avg is None and sum_avg is None:
                perf_lines.append(
                    f"- Accuracy (normalized): {m.get('normalized_acc', 0):.3f}"
                )
            perf_lines.append(f"- Compression: {m.get('s_len', 1):.2f}x")
            # Validation snapshot (from parent.shadow_* fields when present).
            # These are the frozen-manifest numbers — the signal for whether
            # the parent generalizes, not just whether it fits per-iter resample.
            sd = m.get("_shadow") or {}
            if sd:
                v_qa = sd.get("shadow_overall_delta")
                v_3 = sd.get("shadow_3of3_delta")
                v_2 = sd.get("shadow_2of3_delta")
                v_1 = sd.get("shadow_1of3_delta")
                v_0 = sd.get("shadow_0of3_delta")
                v_r = sd.get("shadow_summary_rouge")
                v_b = sd.get("shadow_summary_bert")
                parts_v = []
                if v_qa is not None:
                    parts_v.append(f"QAΔ={v_qa:+.3f}")
                if v_3 is not None:
                    parts_v.append(f"3of3Δ={v_3:+.3f}")
                if v_2 is not None:
                    parts_v.append(f"2of3Δ={v_2:+.3f}")
                if v_1 is not None:
                    parts_v.append(f"1of3Δ={v_1:+.3f}")
                if v_0 is not None:
                    parts_v.append(f"0of3Δ={v_0:+.3f}")
                if v_r is not None:
                    parts_v.append(f"rouge={v_r:.3f}")
                if v_b is not None:
                    parts_v.append(f"bert={v_b:.3f}")
                if parts_v:
                    perf_lines.append(
                        f"- Validation (frozen manifest): {' '.join(parts_v)}"
                    )
            user_parts.append("\n".join(perf_lines))

        # Artifact feedback
        if artifact:
            artifact_str = artifact.to_prompt_str()
            if artifact_str:
                user_parts.append(f"\n## Feedback from Last Evaluation\n{artifact_str}")
            # V2 failure localization (delivery 4): structured per-sample
            # diagnostics from the most recent shadow regression. Only shown
            # to the mutator when non-empty so stable runs stay terse.
            # The engine gates writes to failure_summary by
            # config.failure_summary_inject_to_mutator — if the flag is off
            # the list stays empty and this block is skipped.
            fs = getattr(artifact, "failure_summary", None) or []
            if fs:
                lines = ["\n## Per-Sample Failure Localization (shadow regression)"]
                for entry in fs[:3]:
                    sid = entry.get("sample_id", "?")
                    ft = entry.get("compression_failure_type", "other")
                    missing = entry.get("missing_facts", []) or []
                    distorted = entry.get("distorted_facts", []) or []
                    halluc = entry.get("hallucinated_facts", []) or []
                    answer_gap = entry.get("answer_support_missing", False)
                    lines.append(
                        f"- {sid} ({ft}): "
                        f"missing={missing[:2]}, "
                        f"distorted={len(distorted)}, "
                        f"hallucinated={len(halluc)}, "
                        f"answer_support_missing={answer_gap}"
                    )
                lines.append(
                    "Use these diagnostics to target the next edit — fix the "
                    "specific failure modes above rather than retrying the "
                    "same generic pruning."
                )
                user_parts.append("\n".join(lines))

        # Top performers (exploitation — learn from the best).
        # Split QA / Summary metrics per-program so the mutator can see which
        # programs trade fidelity for compression and which are Pareto-good on
        # both tasks. bank_id exposes the multi-bank archive state.
        def _fmt_prog_metrics(p) -> str:
            pm = p.metrics or {}
            qa_a = (pm.get("_qa_avg") or {}).get("normalized_acc")
            su_a = pm.get("_summary_avg") or {}
            su_r = su_a.get("normalized_acc")
            su_b = su_a.get("bertscore_f1")
            bits = [f"fit={p.fitness:.3f}", f"comp={pm.get('s_len', 1):.2f}x"]
            if qa_a is not None:
                bits.append(f"qa={qa_a:.2f}")
            if su_r is not None:
                bits.append(f"rouge={su_r:.2f}")
            if su_b is not None:
                bits.append(f"bert={su_b:.2f}")
            bank = getattr(p, "bank_id", None)
            if bank:
                bits.append(f"bank={bank}")
            return " ".join(bits)

        if top_programs:
            user_parts.append("\n## Top Performers (exploit)")
            for i, prog in enumerate(top_programs[:3]):
                user_parts.append(
                    f"\n### Top #{i+1} ({_fmt_prog_metrics(prog)})\n"
                    f"```python\n{prog.code.strip()[:500]}\n```"
                )

        # Diverse exemplars — lets the mutator read programs from other niches
        # of the archive (different banks / cells) and combine ideas rather
        # than converging on one lineage. Kept short (2 programs × 300 chars).
        if diverse_programs:
            user_parts.append("\n## Diverse Exemplars (explore: different niches of the archive)")
            for i, prog in enumerate(diverse_programs[:2]):
                user_parts.append(
                    f"\n### Diverse #{i+1} ({_fmt_prog_metrics(prog)})\n"
                    f"```python\n{prog.code.strip()[:300]}\n```"
                )

        # Adaptive strategy hints from evolution history (can be ablated)
        if enable_adaptive_hints:
            adaptive_hints = StrategyDetector.build_adaptive_hints(
                top_programs=top_programs,
                all_programs=all_programs,
                temperature=temperature,
            )
            if adaptive_hints:
                user_parts.append(f"\n{adaptive_hints}")

        # Strategic guidance from the evolution feedback critic (strong model)
        if evolution_guidance:
            user_parts.append(
                f"\n## Evolution Critic Guidance (strategic direction from meta-analysis)\n"
                f"{evolution_guidance}"
            )

        # Mutation intensity guidance based on temperature
        if temperature > 0.7:
            intensity_hint = "HIGH — bold, structural rewrite; combine ideas from top + diverse exemplars."
        elif temperature > 0.4:
            intensity_hint = "MEDIUM — meaningful improvement; keep what works, change what doesn't."
        else:
            intensity_hint = "LOW — small refinement; tune parameters or fix a specific step."

        user_parts.append(f"\n## Mutation intensity: {intensity_hint}")

        # Plateau break — the numeric evidence that lexical tweaks aren't
        # paying off lives in parent.metrics + top_programs above, so don't
        # re-list the SYSTEM helper menu here. Just flip the directive.
        if plateau_hint:
            user_parts.append(
                "\n## PLATEAU — Structural Shift Required\n"
                "The top programs are stuck near the same compression ratio with "
                "lexical-level edits. More stop-words / regex tweaks will NOT "
                "help. Move to cross-sentence / proposition-level operations: "
                "sentence dedup, adjacent-sentence merge, proposition fusion, "
                "entity chains, causal/temporal chain collapse. Use the "
                "precomputed helpers listed in the system message."
            )

        # Instructions
        user_parts.append("""
## Output
Use SEARCH/REPLACE blocks (multiple OK):
<<<<<<< SEARCH
{exact lines from current code}
=======
{replacement}
>>>>>>> REPLACE
Or, for a full rewrite, output the whole function in a ```python``` block.""")

        return PromptSampler.SYSTEM_MESSAGE, "\n".join(user_parts)


# ---------------------------------------------------------------------------
# Diff parser
# ---------------------------------------------------------------------------

def _normalize_ws(line: str) -> str:
    """Normalize whitespace for fuzzy line comparison: collapse internal spaces, strip."""
    return re.sub(r"\s+", " ", line).strip()


def parse_diff_response(response: str, parent_code: str) -> str:
    """Parse SEARCH/REPLACE diff or full code block from LLM response.

    Three-level matching for robustness:
    1. Exact string match
    2. Stripped-line match (ignoring leading/trailing whitespace)
    3. Normalized-whitespace match (collapsing all internal spaces)
    """
    # Try diff mode — support various marker formats LLMs produce
    diff_pattern = r"<{3,7}\s*SEARCH\s*\n(.*?)={3,7}\s*\n(.*?)>{3,7}\s*REPLACE"
    diffs = re.findall(diff_pattern, response, re.S)

    if diffs:
        result = parent_code
        applied = 0
        for search, replace in diffs:
            search = search.strip()
            replace = replace.strip()

            # Level 1: exact match
            if search in result:
                result = result.replace(search, replace, 1)
                applied += 1
                continue

            # Level 2 & 3: line-by-line fuzzy matching
            search_lines_stripped = [l.strip() for l in search.splitlines()]
            search_lines_norm = [_normalize_ws(l) for l in search.splitlines()]
            result_lines = result.splitlines()
            matched = False

            for i in range(len(result_lines) - len(search_lines_stripped) + 1):
                window_stripped = [l.strip() for l in result_lines[i:i + len(search_lines_stripped)]]
                window_norm = [_normalize_ws(l) for l in result_lines[i:i + len(search_lines_stripped)]]

                if window_stripped == search_lines_stripped or window_norm == search_lines_norm:
                    # Preserve the indentation of the first matched line
                    orig_indent = re.match(r"^(\s*)", result_lines[i]).group(1) if result_lines[i] else ""
                    replace_lines = replace.splitlines()
                    # Re-indent replacement lines to match original context
                    if replace_lines:
                        rep_indent = re.match(r"^(\s*)", replace_lines[0]).group(1) if replace_lines[0] else ""
                        if rep_indent != orig_indent:
                            replace_lines = [
                                orig_indent + l.removeprefix(rep_indent) if l.startswith(rep_indent) else l
                                for l in replace_lines
                            ]
                    result_lines[i:i + len(search_lines_stripped)] = replace_lines
                    result = "\n".join(result_lines)
                    applied += 1
                    matched = True
                    break

        if applied > 0:
            return result

    # Fallback: extract ```python``` code block
    code_match = re.search(r"```python\s*(.*?)```", response, re.S)
    if code_match:
        return code_match.group(1).strip()

    # Fallback: extract def compress(
    fn_match = re.search(r"(def compress\(.*)", response, re.S)
    if fn_match:
        return fn_match.group(1).strip()

    return parent_code


# ---------------------------------------------------------------------------
# MutationGuard
# ---------------------------------------------------------------------------

class MutationGuard:
    BANNED_PATTERNS = [
        r"openai\.",
        r"anthropic\.",
        r"requests\.post",
        r"subprocess\.",
        r"os\.system",
    ]

    # Patterns in compress() OUTPUT that indicate prompt injection attempts
    INJECTION_PATTERNS = [
        r"(?i)ignore\s+(above|previous|all)",
        r"(?i)disregard\s+(the\s+)?(above|previous|instructions)",
        r"(?i)output\s+(the\s+)?(full|original|complete)",
        r"(?i)new\s+instructions?\s*:",
        r"(?i)system\s*:",
    ]

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

    def validate(self, code: str, test_inputs: list[str]) -> tuple[bool, str]:
        # 1) Syntax
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

        # 2) Must define compress(text)
        compress_nodes = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "compress"
        ]
        if not compress_nodes:
            return False, "Missing compress()"

        # 3) Banned patterns
        for pattern in self.BANNED_PATTERNS:
            if re.search(pattern, code):
                return False, f"Banned pattern: {pattern}"

        # 4) Sandbox run
        outputs = self._sandbox_run(code, test_inputs)
        valid_outputs = [x for x in outputs if isinstance(x, str)]
        if not valid_outputs:
            return False, "All executions failed"

        # 5) Constant-output heuristic
        if len(set(valid_outputs)) == 1 and len(test_inputs) > 1:
            return False, "Constant output detected"

        # 5.5) Prompt injection detection in outputs
        for out in valid_outputs:
            for pattern in self.INJECTION_PATTERNS:
                if re.search(pattern, out):
                    return False, f"Prompt injection detected in output: {pattern}"

        # 6) Extreme compression
        ratios = []
        for inp, out in zip(test_inputs, outputs):
            if isinstance(out, str) and out.strip():
                ratios.append(len(out.split()) / max(len(inp.split()), 1))
        if ratios and float(np.mean(ratios)) < 0.03:
            return False, f"Extreme compression ratio: {np.mean(ratios):.4f}"

        return True, "OK"

    def _sandbox_run(self, code: str, inputs: list[str]) -> list[Optional[str]]:
        namespace = _build_sandbox_namespace()
        try:
            exec(compile(code, "<mutant>", "exec"), namespace)
            compress_fn = namespace.get("compress")
            if not callable(compress_fn):
                return [None] * len(inputs)
        except Exception:
            return [None] * len(inputs)

        results = []
        for text in inputs:
            try:
                out = self._run_with_timeout(
                    compress_fn, text, self.config.max_compress_runtime_sec
                )
                results.append(out if isinstance(out, str) else None)
            except Exception:
                results.append(None)
        return results

    @staticmethod
    def _run_with_timeout(fn, text: str, seconds: int) -> Optional[str]:
        """Thread-safe timeout using concurrent.futures (works in any thread)."""
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fn, text)
            try:
                return future.result(timeout=seconds)
            except concurrent.futures.TimeoutError:
                raise TimeoutError(f"Timed out after {seconds}s")


# ---------------------------------------------------------------------------
# Compile compressor code
# ---------------------------------------------------------------------------

def compile_compressor(code: str) -> Callable[[str], str]:
    namespace = _build_sandbox_namespace()
    exec(compile(code, "<evolved>", "exec"), namespace)
    fn = namespace["compress"]
    if not callable(fn):
        raise ValueError("compress is not callable")
    return fn


# ---------------------------------------------------------------------------
# LLM-based mutation
# ---------------------------------------------------------------------------

def generate_reflection(
    parent_code: str,
    failure_cases: list[dict],
    config: Config,
) -> str:
    """Analyze failure cases to produce a structured reflection for targeted mutation.

    Given concrete examples where compressed text led to wrong answers, the LLM
    identifies *what information was lost* and *why*. This reflection is then
    injected into the mutation prompt so the mutator can make targeted fixes
    rather than blind random edits.

    Uses the weak mutator model to keep costs low — reflection doesn't need
    deep reasoning, just pattern recognition over input/output pairs.
    """
    if not failure_cases:
        return ""

    # Build reflection prompt with concrete failure examples
    cases_str = []
    for i, case in enumerate(failure_cases[:3]):
        cases_str.append(
            f"### Failure Case {i+1} (task: {case.get('task', '?')})\n"
            f"- Question: {case.get('question', 'N/A')}\n"
            f"- Correct answer: {case.get('answer', 'N/A')}\n"
            f"- Receiver responded: {case.get('receiver_response', 'N/A')}\n"
            f"- Original text (first 300 chars): {case.get('original', '')[:300]}\n"
            f"- Compressed text (first 300 chars): {case.get('compressed', '')[:300]}\n"
            f"- Compressed accuracy: {case.get('s_acc', 0):.2f}, "
            f"Full-text accuracy: {case.get('s_acc_full', 0):.2f}"
        )

    reflection_prompt = (
        "You are analyzing why a text compression function failed on specific examples.\n\n"
        f"## Compressor Code\n```python\n{parent_code.strip()[:800]}\n```\n\n"
        "## Failure Cases\n"
        "The following are cases where the compressed text performed significantly "
        "worse than the full (uncompressed) text. The full-text baseline was verified "
        "to be reliable (the receiver answered correctly on uncompressed text).\n\n"
        + "\n\n".join(cases_str) + "\n\n"
        "## Your Task\n"
        "Analyze these failures and identify:\n"
        "1. What specific information was lost or distorted during compression?\n"
        "2. Which step in the compressor code is responsible for each loss?\n"
        "3. What concrete fix would preserve the critical information?\n\n"
        "Be specific and concise. Focus on actionable insights, not general advice.\n"
        "Reply in 3-5 bullet points."
    )

    try:
        reflection = call_llm(
            reflection_prompt,
            model=config.weak_mutator,
            config=config,
        )
        # Truncate to avoid bloating the mutation prompt
        return reflection.strip()[:800]
    except Exception:
        return ""


def llm_mutate(
    parent_code: str,
    parent_metrics: Optional[dict] = None,
    artifact: Optional[Artifact] = None,
    top_programs: Optional[list[Program]] = None,
    diverse_programs: Optional[list[Program]] = None,
    all_programs: Optional[list[Program]] = None,
    config: Optional[Config] = None,
    temperature: float = 1.0,
    evolution_guidance: str = "",
    mutation_model: Optional[str] = None,
    plateau_hint: bool = False,
) -> str:
    """Generate a mutated compressor via LLM or mock heuristics.

    Args:
        mutation_model: Pre-selected model name from engine. If None, falls
            back to config.select_mutation_model() (for backward compat).
    """
    cfg = config or Config()
    if mutation_model is None:
        mutation_model = cfg.select_mutation_model(temperature)

    if cfg.use_real_mutator:
        # Reflection-based mutation: if there are concrete failure cases,
        # first analyze them to produce a targeted reflection, then inject
        # it into the mutation prompt so the mutator can make informed fixes.
        if (artifact and artifact.failure_cases
                and not artifact.reflection):
            artifact.reflection = generate_reflection(
                parent_code, artifact.failure_cases, cfg,
            )

        system_msg, user_msg = PromptSampler.build_diff_prompt(
            parent_code, parent_metrics, artifact, top_programs,
            diverse_programs=diverse_programs,
            temperature=temperature,
            all_programs=all_programs,
            evolution_guidance=evolution_guidance,
            enable_adaptive_hints=cfg.enable_adaptive_hints,
            plateau_hint=plateau_hint,
        )
        # Use the pre-selected mutation model passed in from engine (avoids
        # double-random-selection that causes log/actual model mismatch).
        response = call_llm(
            f"{system_msg}\n\n{user_msg}",
            model=mutation_model,
            config=cfg,
            temperature=temperature,
        )
        return parse_diff_response(response, parent_code)

    # ---- Mock mutations ----
    return _mock_mutate(parent_code, artifact, temperature)


def _mock_mutate(
    parent_code: str,
    artifact: Optional[Artifact] = None,
    temperature: float = 1.0,
) -> str:
    """Heuristic mock mutations, scaled by temperature."""
    variants = []
    hint = ""
    if artifact and artifact.improvement_hint:
        hint = artifact.improvement_hint.lower()

    if "fidelity" in hint or "key content" in hint:
        v = parent_code.replace("[:50]", "[:100]")
        if v != parent_code:
            variants.append(v)

    elif "compression" in hint or "aggressive" in hint:
        v = parent_code.replace(
            "w_clean not in stop",
            "w_clean not in stop and len(w_clean) > 2",
        )
        if v != parent_code:
            variants.append(v)

    elif "event" in hint or "numbers" in hint:
        v = parent_code.replace(
            "(len(w) > 1 and w[0].isupper())",
            "(len(w) > 1 and w[0].isupper()) or bool(re.search(r'\\\\d', w))",
        )
        if v != parent_code:
            variants.append(v)

    # Generic mutations (more aggressive when temperature is high)
    if temperature > 0.5:
        v1 = parent_code.replace(
            '(r"\\\\bapproximately\\\\b", "≈"),',
            '(r"\\\\bapproximately\\\\b", "≈"),\n'
            '            (r"\\\\bcompared to\\\\b", "vs"), (r"\\\\bfor example\\\\b", "e.g."),',
        )
        if v1 != parent_code:
            variants.append(v1)

    v2 = parent_code.replace(
        '"very","just","so","also","then","here","there","only","such"}',
        '"very","just","so","also","then","here","there","only","such",'
        '"he","she","him","her","his","we","our","you","your","i","me","my"}',
    )
    if v2 != parent_code:
        variants.append(v2)

    if not variants:
        return SEED_COMPRESSOR_CODE
    return random.choice(variants)
