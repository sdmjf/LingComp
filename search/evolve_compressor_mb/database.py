"""Multi-bank MAP-Elites program database.

V2 delivery 6: replaces homogeneous islands with 3 metric-routed banks:
  - qa_safe:   qa_train_acc >= QA_SAFE_ACC_THRESHOLD AND s_len <= QA_SAFE_LEN_CAP
  - high_comp: s_len >= HIGH_COMP_LEN_FLOOR (shadow-gated when available)
  - balanced:  default (everything else)

Each bank is backed by a single Island (MAP-Elites grid) and is keyed
by name. Parent sampling is strictly within-bank so aggressive
high-compression lineage can survive the fitness-weighted softmax that
would otherwise marginalize it. HoF is shared across banks.
"""

from __future__ import annotations

import json
import os
import random
from typing import Optional

import numpy as np
import pandas as pd

from evolve_compressor_mb.data_types import Program
from evolve_compressor_mb.config import Config


BANK_NAMES: tuple[str, ...] = ("qa_safe", "balanced", "high_comp")
BANK_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(BANK_NAMES)}

# Legacy absolute values (QA_SAFE_ACC_THRESHOLD=0.95, QA_SAFE_LEN_CAP=1.30,
# HIGH_COMP_LEN_FLOOR=1.80) were measured against pilots where baseline acc
# was ~0.80 and comp ~1.5x — impossible targets in practice, so qa_safe and
# high_comp stayed empty all pilot and search ran single-bank. Now thresholds
# scale from the seed anchor set after bootstrap.
QA_SAFE_ACC_MARGIN = 0.03           # qa_safe requires acc >= seed_acc + this
QA_SAFE_COMP_TOLERANCE = 0.30       # AND s_len <= seed_comp + this (x)
HIGH_COMP_LEN_MARGIN = 0.40         # high_comp requires s_len >= seed_comp + this (x)
# Legacy absolute fallback — used ONLY before seed anchors are set (i.e.,
# during seed bootstrap routing, where no seed reference exists yet).
QA_SAFE_ACC_THRESHOLD_ABS = 0.95
QA_SAFE_LEN_CAP_ABS = 1.30
HIGH_COMP_LEN_FLOOR_ABS = 1.80
HIGH_COMP_SHADOW_GATE = -0.10  # reject high_comp routing if shadow regresses below this


# ---------------------------------------------------------------------------
# AST-based novelty fingerprint
# ---------------------------------------------------------------------------

def _ast_fingerprint(code: str) -> Optional[str]:
    """Extract a structural fingerprint from code by normalizing the AST.

    Strips all names/values so that cosmetic changes (variable renames,
    string literal tweaks) don't fool the novelty check. Returns None if
    the code doesn't parse.
    """
    import ast
    import hashlib

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    # Walk AST and collect node types + tree shape (ignore names/values)
    parts: list[str] = []

    def _visit(node, depth: int = 0):
        parts.append(f"{depth}:{type(node).__name__}")
        for child in ast.iter_child_nodes(node):
            _visit(child, depth + 1)

    _visit(tree)
    return hashlib.md5("|".join(parts).encode()).hexdigest()


class Island:
    """A single MAP-Elites archive (one island)."""

    def __init__(self, island_id: int):
        self.island_id = island_id
        self.grid: dict[tuple[int, int, int], Program] = {}
        self.best_program: Optional[Program] = None
        # IDs of programs that must NOT be evicted by cell competition.
        # Populated by hall-of-fame restoration on resume.
        self.protected_ids: set[str] = set()
        # Stall counters: incremented every iteration, reset when an admission
        # happens (admission for the first; new global best for the second).
        self.iters_since_last_admission: int = 0
        self.iters_since_last_best_improvement: int = 0

    def add(self, program: Program,
            admission_floor: Optional[float] = None,
            relative_quantile: float = 0.0,
            *,
            protected: bool = False,
            bypass_novelty: bool = False,
            ) -> tuple[bool, Optional[str], Optional[str]]:
        """Add a program to this island's MAP-Elites grid.

        Returns (accepted, evicted_id, reject_reason):
          - accepted: True if the program was added to the grid.
          - evicted_id: the id of the program that was replaced (if any),
            so the caller can clean up external bookkeeping like all_programs.
          - reject_reason: short label identifying which gate dropped the
            program (``None`` when accepted). Values: ``"floor"``,
            ``"cell_inferior"``, ``"quantile"``, ``"novelty"``. Used by
            ProgramDatabase.add() for debug logging of arch=0 regressions.

        Quality gates (in order):
          1. Absolute admission_floor: programs below this are dropped.
          2. Cell competition: if the cell is occupied, only higher fitness
             replaces the incumbent — UNLESS the incumbent is protected
             (e.g. a hall-of-fame elite injected on resume).
          3. Empty-cell relative floor: must beat the island's
             relative_quantile of current fitnesses, to keep the archive
             populated only with strong survivors.
          4. Novelty gate: empty cells reject near-duplicates.
        """
        program.island_id = self.island_id
        key = program.behavior

        # Gate 1: absolute fitness floor (skipped for protected restoration)
        if (not protected
                and admission_floor is not None
                and admission_floor > 0
                and program.fitness < admission_floor):
            return False, None, "floor"

        # Case 1: cell is occupied → fitness competition
        if key in self.grid:
            incumbent = self.grid[key]
            # codex bug #2: "protected" must NOT mean "frozen". A protected
            # incumbent (HoF restore) refuses *inferior* candidates, but a
            # strictly better candidate is always allowed to take the cell —
            # otherwise resume freezes the historical-peak cells permanently
            # and the islands cannot improve in those behaviors. The HoF list
            # itself is the persistent record of the historical peak; cell
            # eviction here does not erase that.
            if program.fitness > incumbent.fitness:
                self.grid[key] = program
                if incumbent.id in self.protected_ids:
                    self.protected_ids.discard(incumbent.id)
                if protected:
                    self.protected_ids.add(program.id)
                if self.best_program is None or program.fitness > self.best_program.fitness:
                    self.best_program = program
                self._record_admission()
                return True, incumbent.id, None
            return False, None, "cell_inferior"

        # Case 2: cell is empty
        # Gate 3: relative-quantile floor (only when claiming an empty cell)
        # Skipped while the island is still bootstrapping (< 4 programs):
        # with just 1-3 programs the "quantile" is meaningless and would
        # force monotonic-only growth, killing early exploration.
        if (not protected
                and relative_quantile > 0
                and len(self.grid) >= 4):
            fits = sorted(p.fitness for p in self.grid.values())
            idx = max(0, min(len(fits) - 1, int(len(fits) * relative_quantile)))
            quantile_floor = fits[idx]
            if program.fitness < quantile_floor:
                return False, None, "quantile"

        # Gate 4: novelty (skipped for cross-bank migrants — same AST in a
        # different bank context is valid diversity because per-bank fitness
        # scores it differently).
        if not bypass_novelty and not self._is_novel(program.code):
            return False, None, "novelty"

        self.grid[key] = program
        if protected:
            self.protected_ids.add(program.id)
        if self.best_program is None or program.fitness > self.best_program.fitness:
            self.best_program = program
        self._record_admission()
        return True, None, None

    def _record_admission(self):
        """Reset admission counter; reset improvement counter only on best change."""
        self.iters_since_last_admission = 0
        # The improvement counter is reset by ProgramDatabase.add() when it
        # detects a global-best change, so we only handle the local one here.

    def is_stalled(self, window: int) -> bool:
        return (
            self.iters_since_last_admission >= window
            and self.iters_since_last_best_improvement >= window
        )

    def _is_novel(self, code: str, threshold: float = 0.95) -> bool:
        """Multi-level novelty check aligned with OpenEvolve's NoveltyJudge.

        Level 1: Token-level Jaccard similarity (fast, catches near-duplicates)
        Level 2: Structural fingerprint (AST shape — catches semantically identical
                 code with cosmetic differences like variable renames)
        """
        if not self.grid:
            return True

        new_tokens = set(code.split())
        new_fingerprint = _ast_fingerprint(code)

        for prog in self.grid.values():
            # Level 1: token Jaccard
            existing_tokens = set(prog.code.split())
            union = new_tokens | existing_tokens
            if not union:
                return False
            jaccard = len(new_tokens & existing_tokens) / len(union)
            if jaccard > threshold:
                return False

            # Level 2: AST structural match (if both parseable)
            if new_fingerprint and new_fingerprint == _ast_fingerprint(prog.code):
                return False

        return True

    def sample_parent_weighted(self) -> Optional[Program]:
        """Fitness-proportional parent selection (tournament-like).

        Uses softmax over fitness values to give better programs higher
        probability while still allowing exploration.
        """
        if not self.grid:
            return None
        programs = list(self.grid.values())
        if len(programs) == 1:
            return programs[0]

        fitnesses = np.array([p.fitness for p in programs])
        # Shift to avoid overflow, then softmax with temperature
        shifted = fitnesses - fitnesses.max()
        probs = np.exp(shifted)
        probs = probs / probs.sum()

        idx = np.random.choice(len(programs), p=probs)
        return programs[idx]

    def top_programs(self, n: int = 5) -> list[Program]:
        return sorted(self.grid.values(), key=lambda p: p.fitness, reverse=True)[:n]

    def coverage(self) -> float:
        return len(self.grid) / (ProgramDatabase.N_BINS ** 3)


class ProgramDatabase:
    """Multi-bank MAP-Elites archive.

    Banks are metric-routed, each backed by a single Island:
      - qa_safe:   hi-acc low-compression refuge (protect receiver utility)
      - balanced:  default pool (current frontier)
      - high_comp: aggressive compression lineage (shadow-gated admission)

    Parent sampling is strictly within-bank — avoids the fitness-weighted
    softmax collapsing onto the balanced pool and starving high_comp. HoF
    is shared across banks so downstream tooling still sees a single
    historical peak list.

    Inter-bank migration is OFF by design (per 2026-04-18 plan). Stall
    rescue inside sample() still pulls cross-bank "inspirations" when a
    bank is starved, but the parent itself stays local.

    Back-compat: engine.py uses `island_id: int` (0..n_islands-1). We
    reuse that parameter name and interpret it as a bank index via
    BANK_NAMES ordering. `self.islands` is kept as a property returning
    the three bank islands in BANK_NAMES order so `db.islands[i]` still
    works for seed bootstrap and aggregation loops.
    """

    def __init__(self, config: Config):
        self.config = config
        # are fixed-3 (qa_safe/balanced/high_comp) but config.n_islands drives
        # how many seeds bootstrap evaluates and how many mutation candidates
        # spawn per iter. Bank routing (`island_id % len(BANK_NAMES)`) lets
        # multiple islands share a bank — enabling seed-diversity expansion
        # (e.g. n_islands=12 → 4 seeds per bank in round-robin).
        self.n_islands = config.n_islands
        self.banks: dict[str, Island] = {
            name: Island(BANK_INDEX[name]) for name in BANK_NAMES
        }
        self.all_programs: dict[str, Program] = {}
        self._migration_counter = 0
        # a cooldown (prevents thrashing when a bank stays stuck after
        self._last_migration_iter: int = -10**6
        self.hall_of_fame: list[Program] = []
        self._global_best_fitness: float = float("-inf")

    @property
    def islands(self) -> list[Island]:
        """Back-compat view: ordered list of bank islands (qa_safe, balanced, high_comp)."""
        return [self.banks[name] for name in BANK_NAMES]

    def _island_for_bank_index(self, island_id: int) -> Island:
        """Resolve an integer island_id (engine-facing) to its bank Island."""
        idx = int(island_id) % len(BANK_NAMES)
        return self.banks[BANK_NAMES[idx]]

    def route_to_bank(self, program: Program) -> str:
        """Metric-based bank router (seed-relative thresholds).

        Priority order: qa_safe (wins on strict criteria) → high_comp
        (wins on aggressive length) → balanced (default).

        V10.2 pilot_2 (2026-04-19): thresholds are relative to the seed
        anchor (set after seed bootstrap). Before anchors are set (during
        bootstrap routing), falls back to the legacy absolute thresholds.

        Shadow gating for high_comp: if the program has been shadow-eval'd
        and regressed badly (shadow_overall_delta < HIGH_COMP_SHADOW_GATE),
        demote to balanced so we don't promote a QA-eroding mutation into
        the aggressive pool where it will breed.
        """
        m = program.metrics or {}
        s_len = float(m.get("s_len", 1.0) or 1.0)
        qa_acc = m.get("qa_train_acc")
        if qa_acc is None:
            qa_acc = m.get("normalized_acc", 0.0)
        qa_acc = float(qa_acc or 0.0)

        # per-bank fitness is on. This is the ONLY way candidates at target
        # 2.25x land in the balanced bank — legacy seed-relative thresholds
        # put 2.25x candidates into high_comp (seed=1.5 + 0.4 floor = 1.9)
        # and they'd be scored by high_comp's target=3.0x fitness (u_comp≈0),
        # starving the balanced bank entirely.
        overrides = getattr(self.config, "bank_fitness_overrides", None)
        per_bank_on = bool(getattr(self.config, "per_bank_fitness_enabled", False))
        if per_bank_on and overrides is not None:
            targets = {
                "qa_safe":   getattr(overrides.qa_safe,   "target_comp", None),
                "balanced":  getattr(overrides.balanced,  "target_comp", None),
                "high_comp": getattr(overrides.high_comp, "target_comp", None),
            }
            valid = {k: t for k, t in targets.items() if t is not None}
            if len(valid) >= 2:
                # Route to the bank whose target_comp is closest to s_len.
                bank = min(valid.keys(), key=lambda k: abs(s_len - valid[k]))
                # Preserve the shadow-regression guard for high_comp: if a
                # candidate would land in high_comp but its shadow delta is
                # worse than HIGH_COMP_SHADOW_GATE, demote to balanced.
                if bank == "high_comp":
                    shadow_delta = program.shadow_overall_delta
                    if shadow_delta is not None and shadow_delta < HIGH_COMP_SHADOW_GATE:
                        return "balanced"
                return bank

        # Legacy V10 seed-relative routing — used when per-bank fitness is off.
        fit_cfg = getattr(self.config, "fitness_cfg", None)
        seed_acc = getattr(fit_cfg, "seed_acc_anchor", None) if fit_cfg else None
        seed_comp = getattr(fit_cfg, "seed_comp_anchor", None) if fit_cfg else None
        if seed_acc is not None and seed_comp is not None:
            qa_safe_acc_floor = seed_acc + QA_SAFE_ACC_MARGIN
            qa_safe_len_ceiling = seed_comp + QA_SAFE_COMP_TOLERANCE
            high_comp_len_floor = seed_comp + HIGH_COMP_LEN_MARGIN
        else:
            qa_safe_acc_floor = QA_SAFE_ACC_THRESHOLD_ABS
            qa_safe_len_ceiling = QA_SAFE_LEN_CAP_ABS
            high_comp_len_floor = HIGH_COMP_LEN_FLOOR_ABS

        if qa_acc >= qa_safe_acc_floor and s_len <= qa_safe_len_ceiling:
            return "qa_safe"
        if s_len >= high_comp_len_floor:
            shadow_delta = program.shadow_overall_delta
            if shadow_delta is not None and shadow_delta < HIGH_COMP_SHADOW_GATE:
                return "balanced"
            return "high_comp"
        return "balanced"

    @property
    def best_program(self) -> Optional[Program]:
        best = None
        for island in self.islands:
            if island.best_program is not None:
                if best is None or island.best_program.fitness > best.fitness:
                    best = island.best_program
        return best

    @property
    def grid(self) -> dict[tuple[int, int, int], Program]:
        """Unified view: best program per behavior cell across all banks."""
        merged: dict[tuple[int, int, int], Program] = {}
        for island in self.islands:
            for key, prog in island.grid.items():
                if key not in merged or prog.fitness > merged[key].fitness:
                    merged[key] = prog
        return merged

    def add(self, program: Program, island_id: Optional[int] = None) -> bool:
        """Route program to a bank and admit (or reject).

        The engine-facing `island_id` parameter is IGNORED for routing —
        multi-bank uses the metric-based router. We still stamp the
        program's `island_id` with the bank index so back-compat logging
        and serialization stay coherent.
        """
        bank_name = self.route_to_bank(program)
        island = self.banks[bank_name]
        program.bank_id = bank_name
        program.island_id = BANK_INDEX[bank_name]

        # bank's own FitnessConfig. Stash the engine's balanced-style score as
        # raw_fitness for logs; overwrite program.fitness so downstream
        # admission / parent-sampling / HoF use the bank-local value. When
        # disabled, behavior matches V2.0 (one global FitnessConfig).
        if getattr(self.config, "per_bank_fitness_enabled", False):
            overrides = getattr(self.config, "bank_fitness_overrides", None)
            if overrides is not None and program.metrics:
                from evolve_compressor_mb.data_types import compute_fitness
                bank_cfg = overrides.get(bank_name)
                if program.raw_fitness is None:
                    program.raw_fitness = program.fitness
                try:
                    program.fitness = compute_fitness(program.metrics, bank_cfg)
                except Exception:
                    # Defensive: if the bank's config chokes on the metrics
                    # dict, fall back silently to the engine's raw score.
                    pass

        _effective_floor = self.current_admission_floor()
        accepted, evicted_id, reject_reason = island.add(
            program,
            admission_floor=_effective_floor,
            relative_quantile=self.config.admission_relative_quantile,
        )
        if not accepted:
            _m = program.metrics or {}
            _task = _m.get("_task_type") or _m.get("task") or "?"
            _acc = _m.get("normalized_acc", _m.get("accuracy", float("nan")))
            print(
                f"  [REJECT] bank={bank_name} id={program.id[:8]} "
                f"task={_task} fit={program.fitness:.3f} "
                f"floor={_effective_floor:.3f} acc={_acc:.3f} "
                f"reason={reject_reason}",
                flush=True,
            )
            return False

        self.all_programs[program.id] = program
        if evicted_id is not None:
            self.all_programs.pop(evicted_id, None)

        self._update_hall_of_fame(program)

        if program.fitness > self._global_best_fitness + 1e-9:
            self._global_best_fitness = program.fitness
            for isl in self.islands:
                isl.iters_since_last_best_improvement = 0

        return True

    @staticmethod
    def _code_hash(code: str) -> str:
        import hashlib
        return hashlib.md5(code.encode("utf-8")).hexdigest()

    def _update_hall_of_fame(self, program: Program):
        """Maintain a top-K (by fitness) hall of fame.

        codex bug #3: dedupe by *code hash*, not just id. Migration creates
        cloned Program records with synthesized ids (`pX_migN_toJ`), which
        used to slip past the id check and let a single strategy fill the
        HoF with copies of itself, evicting genuinely distinct historical
        peaks. Hashing the code gives one slot per unique strategy and we
        keep the highest-fitness instance of that strategy.
        """
        new_hash = self._code_hash(program.code)
        for i, existing in enumerate(self.hall_of_fame):
            if existing.id == program.id:
                return
            if self._code_hash(existing.code) == new_hash:
                # Same strategy already in HoF; keep whichever is stronger.
                if program.fitness > existing.fitness:
                    self.hall_of_fame[i] = program
                    self.hall_of_fame.sort(key=lambda p: p.fitness, reverse=True)
                return
        self.hall_of_fame.append(program)
        self.hall_of_fame.sort(key=lambda p: p.fitness, reverse=True)
        if len(self.hall_of_fame) > self.config.hall_of_fame_size:
            self.hall_of_fame = self.hall_of_fame[: self.config.hall_of_fame_size]

    def bump_stall_counters(self):
        """Increment per-island stall counters at the start of each iteration.

        Counters are reset by Island._record_admission() (admission counter)
        and by add() (improvement counter, on global-best change).
        """
        for isl in self.islands:
            isl.iters_since_last_admission += 1
            isl.iters_since_last_best_improvement += 1

    def sample(self, island_id: Optional[int] = None,
               num_inspirations: int = 2,
               num_diverse: int = 2,
               ) -> tuple[Optional[Program], list[Program], list[Program]]:
        """Sample parent + top inspirations + diverse inspirations — BANK-SCOPED.

        The parent is ALWAYS drawn from the requested bank. This is the
        core multi-bank property: without it, fitness-weighted softmax on
        a merged pool collapses onto the balanced bank's higher-fitness
        entries and starves high_comp lineage.

        Stall rescue (when a bank has gone `island_stall_window` iters
        without admission+improvement) still pulls top inspirations from
        OTHER banks' top fraction — this is exploration, not parent
        replacement, so it doesn't violate bank isolation.
        """
        if island_id is None:
            island_id = random.randint(0, self.n_islands - 1)

        island = self._island_for_bank_index(island_id)
        parent = island.sample_parent_weighted()

        local_progs = list(island.grid.values())
        stalled = (
            self.config.island_local_sampling
            and island.is_stalled(self.config.island_stall_window)
        )

        # --- top_inspirations ---
        if not self.config.island_local_sampling:
            # Legacy: global top-K
            all_top = self.top_programs(num_inspirations + 1)
            top_inspirations = [p for p in all_top if parent is None or p.id != parent.id]
            top_inspirations = top_inspirations[:num_inspirations]
        elif stalled:
            # Rescue: top fraction of other islands' archives
            other_progs: list[Program] = []
            for other in self.islands:
                if other.island_id == island_id:
                    continue
                other_local = sorted(other.grid.values(), key=lambda p: p.fitness, reverse=True)
                k = max(1, int(len(other_local) * self.config.cross_island_top_fraction))
                other_progs.extend(other_local[:k])
            other_progs.sort(key=lambda p: p.fitness, reverse=True)
            seen_ids = {parent.id} if parent else set()
            top_inspirations = []
            for p in other_progs:
                if p.id in seen_ids:
                    continue
                top_inspirations.append(p)
                seen_ids.add(p.id)
                if len(top_inspirations) >= num_inspirations:
                    break
        else:
            # Default: island-local top
            local_sorted = sorted(local_progs, key=lambda p: p.fitness, reverse=True)
            top_inspirations = [p for p in local_sorted if parent is None or p.id != parent.id]
            top_inspirations = top_inspirations[:num_inspirations]

        # --- diverse_inspirations: always island-local ---
        top_ids = {p.id for p in top_inspirations}
        if parent:
            top_ids.add(parent.id)
        diverse_pool = [p for p in local_progs if p.id not in top_ids]
        diverse_inspirations = random.sample(diverse_pool, min(num_diverse, len(diverse_pool)))

        return parent, top_inspirations, diverse_inspirations

    def maybe_migrate(self, iteration: int):
        """Cross-bank code migration (V2.5, 2026-04-18).

        Every ``config.migration_interval`` iters, each bank receives a
        copy of the top-1 program from every OTHER bank. The copy is
        re-scored under the receiving bank's FitnessConfig (when
        ``per_bank_fitness_enabled`` is on), so a high-compression
        candidate that scored low under balanced's config can score high
        under high_comp — giving the aggressive-compression lineage fresh
        parent material. The ``min_s_len`` hard gate in high_comp then
        naturally rejects low-compression clones without any extra logic.

        Injection bypasses the metric router (which would just re-route a
        clone back to its source bank since metrics don't change). The
        clone still passes through ``Island.add()`` so admission_floor,
        cell competition, and novelty apply. Migrated programs are
        flagged with a distinctive id suffix (``_mig{iter}_to_{bank}``)
        so lineage tracking stays legible in logs and HoF.

        Why this fixes V2.0: in V2.0 banks were isolated and each bank's
        mutator only saw its own archive. For high_comp, that meant the
        mutator's context was just the seed program forever — no
        diversity, no gradient. Cross-bank migration injects fresh
        strategies from the other banks without breaking isolation for
        parent *sampling* (that's still within-bank).
        """
        interval = int(getattr(self.config, "migration_interval", 10))
        if interval <= 0 or iteration <= 0:
            return

        #   (a) the fixed interval elapsed (ceiling), OR
        # This unblocks high_comp's cold-start problem: the bank can be empty
        # for ~10 iters while balanced keeps admitting, and the fixed-interval
        # cadence means high_comp waits until iter 10 for its first injection.
        stall_trigger = int(getattr(self.config, "migration_stall_trigger", 0))
        cooldown = int(getattr(self.config, "migration_cooldown", 0))
        iters_since_last = iteration - getattr(self, "_last_migration_iter", -10**6)
        stalled = (
            stall_trigger > 0
            and iters_since_last >= cooldown
            and any(
                isl.iters_since_last_best_improvement >= stall_trigger
                for isl in self.islands
            )
        )
        on_interval = (iteration % interval == 0)
        if not (on_interval or stalled):
            return
        self._last_migration_iter = iteration
        _trigger = "interval" if on_interval else "stall"
        _stall_snapshot = [
            (name, self.banks[name].iters_since_last_best_improvement)
            for name in BANK_NAMES
        ]
        print(
            f"[Migrate] iter={iteration} trigger={_trigger} "
            f"stall={_stall_snapshot}",
            flush=True,
        )

        # Snapshot top-1 per bank BEFORE any injection, so the second
        # by the first. Only consider programs with fitness > 0 so we
        # don't clone gated-zero entries.
        top_by_bank: dict[str, Optional[Program]] = {}
        for name in BANK_NAMES:
            grid = self.banks[name].grid
            candidates = [p for p in grid.values() if p.fitness > 0]
            top_by_bank[name] = (
                max(candidates, key=lambda p: p.fitness) if candidates else None
            )

        any_top = any(v is not None for v in top_by_bank.values())
        if not any_top:
            return

        from evolve_compressor_mb.data_types import (
            Artifact,
            compute_fitness,
        )

        overrides = getattr(self.config, "bank_fitness_overrides", None)
        per_bank_on = bool(getattr(self.config, "per_bank_fitness_enabled", False))

        accepted_total = 0
        rejected_total = 0
        for target_name in BANK_NAMES:
            target_island = self.banks[target_name]
            for source_name in BANK_NAMES:
                if source_name == target_name:
                    continue
                src = top_by_bank.get(source_name)
                if src is None:
                    continue

                # Clone the source program. Keep metrics/behavior/artifact so
                # the receiving bank sees the same evaluation evidence, but
                # mint a new id and re-stamp bank/island for bookkeeping.
                clone_id = f"{src.id[:8]}_mig{iteration}_to_{target_name}"
                cloned_artifact: Optional[Artifact] = None
                if src.artifact is not None:
                    cloned_artifact = Artifact(
                        stderr=src.artifact.stderr,
                        traceback=src.artifact.traceback,
                        compressed_samples=list(src.artifact.compressed_samples),
                        metrics_summary=dict(src.artifact.metrics_summary),
                        improvement_hint=src.artifact.improvement_hint,
                        failure_cases=list(src.artifact.failure_cases),
                        reflection=src.artifact.reflection,
                        failure_summary=list(
                            getattr(src.artifact, "failure_summary", [])
                        ),
                    )

                clone = Program(
                    id=clone_id,
                    code=src.code,
                    metrics=dict(src.metrics or {}),
                    fitness=src.fitness,
                    behavior=tuple(src.behavior),
                    parent_id=src.id,
                    generation=src.generation,
                    artifact=cloned_artifact,
                    timestamp=src.timestamp,
                    island_id=BANK_INDEX[target_name],
                    bank_id=target_name,
                    raw_fitness=(
                        src.raw_fitness if src.raw_fitness is not None else src.fitness
                    ),
                    fitness_history=list(src.fitness_history),
                    smoothed_fitness=src.smoothed_fitness,
                )

                # Re-score under the target bank's FitnessConfig.
                if per_bank_on and overrides is not None and clone.metrics:
                    bank_cfg = overrides.get(target_name)
                    try:
                        clone.fitness = compute_fitness(clone.metrics, bank_cfg)
                    except Exception:
                        # If the bank's config chokes on the metrics, keep
                        # the source fitness; Island.add() will gate as usual.
                        pass

                # Skip zero-fitness clones (hit a hard gate such as min_s_len)
                # before hitting the admission floor — they will never admit,
                # and logging every gated attempt is noise.
                if clone.fitness <= 0.0:
                    rejected_total += 1
                    continue

                # Migrations bypass the admission floor and novelty check:
                # the whole point is to inject cross-bank diversity, even
                # structurally similar code from another lineage. Cell
                # competition + the per-bank fitness gate still apply.
                accepted, evicted_id, reason = target_island.add(
                    clone,
                    admission_floor=0.0,
                    relative_quantile=0.0,
                    bypass_novelty=True,
                )
                if accepted:
                    self.all_programs[clone.id] = clone
                    if evicted_id is not None:
                        self.all_programs.pop(evicted_id, None)
                    self._update_hall_of_fame(clone)
                    if clone.fitness > self._global_best_fitness + 1e-9:
                        self._global_best_fitness = clone.fitness
                        for isl in self.islands:
                            isl.iters_since_last_best_improvement = 0
                    accepted_total += 1
                    print(
                        f"  [MIGRATE] {source_name}->{target_name} "
                        f"src={src.id[:8]} fit_src={src.fitness:.3f} "
                        f"fit_tgt={clone.fitness:.3f}",
                        flush=True,
                    )
                else:
                    rejected_total += 1

        self._migration_counter += 1
        if accepted_total or rejected_total:
            print(
                f"[Migrate] iter={iteration} accepted={accepted_total} "
                f"rejected={rejected_total}",
                flush=True,
            )

    # --- Behavior computation ---

    @staticmethod
    def lexical_retention(original: str, compressed: str) -> float:
        o = set(w.lower() for w in original.split())
        c = set(w.lower() for w in compressed.split())
        return len(o & c) / max(len(o), 1)

    # Number of bins per behavior dimension (10×10×10 = 1000 cells)
    N_BINS = 10

    @staticmethod
    def get_behavior(avg_result: dict[str, float],
                     sample_text: str, compressed_text: str) -> tuple[int, int, int]:
        n = ProgramDatabase.N_BINS

        acc = avg_result["normalized_acc"]
        acc_bin = min(int(acc * n), n - 1)

        # Compression ratio: log-scale binning for better resolution
        # bin 0: [1, 1.5), bin 1: [1.5, 2), ..., bin 9: [10+)
        s_len = avg_result["s_len"]
        import math as _math
        if s_len <= 1.0:
            len_bin = 0
        else:
            # Map log2(s_len) to bins: log2(1)=0 → bin 0, log2(10)≈3.3 → bin 9
            len_bin = min(int(_math.log2(s_len) * (n / 3.5)), n - 1)

        lex_ret = ProgramDatabase.lexical_retention(sample_text, compressed_text)
        lex_bin = min(int(lex_ret * n), n - 1)

        return (acc_bin, len_bin, lex_bin)

    # --- Aggregation ---

    def top_programs(self, n: int = 5) -> list[Program]:
        all_progs = []
        for island in self.islands:
            all_progs.extend(island.grid.values())
        return sorted(all_progs, key=lambda p: p.fitness, reverse=True)[:n]

    def coverage(self) -> float:
        return len(self.grid) / (ProgramDatabase.N_BINS ** 3)

    def current_admission_floor(self) -> float:
        """Effective admission floor (population-aware).

        Returns ``max(static_floor, p_quantile(archive_fitnesses))`` once the
        union archive contains at least ``admission_floor_min_population``
        programs; otherwise returns ``static_floor``. The static floor acts
        as both the minimum (so the gate cannot drop below it) and the
        bootstrap value (so weak-tier exploration can seed the archive
        before the quantile is statistically meaningful).

        Disabled (returns the static floor unchanged) when
        ``admission_floor_dynamic`` is False or the static floor is None/0.
        """
        static = self.config.admission_fitness_floor
        if static is None:
            static = 0.0
        static = float(static)
        if not self.config.admission_floor_dynamic:
            return static
        all_progs: list[Program] = []
        for island in self.islands:
            all_progs.extend(island.grid.values())
        if len(all_progs) < self.config.admission_floor_min_population:
            return static
        fits = sorted(p.fitness for p in all_progs)
        idx = max(0, min(len(fits) - 1,
                         int(len(fits) * self.config.admission_floor_quantile)))
        p_q = float(fits[idx])
        return max(static, p_q)

    def precious_parent_threshold(self) -> float:
        """Fitness threshold above which a parent is treated as 'precious'.

        codex bug #5: the original logic was `admission_floor + 0.5`, a static
        anchor that doubled-up admission policy and parent-aware mutation
        intensity. For mixed QA/summary tasks where the per-task fitness scale
        differs, that single number is either trivially crossed or never
        reached, so the parent-aware path was rarely the right thing.

        New behaviour: take the (1 - precious_parent_quantile) percentile of
        the live archive's fitnesses. With the default quantile=0.5, a parent
        is "precious" iff it sits in the top 50% of the current archive. The
        threshold therefore moves with the population, so it remains
        meaningful across early/late phases AND across task types.

        Bootstrap fallback: when the archive has fewer than 4 entries, return
        +inf so the precious branch is *disabled*. The previous behaviour fell
        back to ``admission_fitness_floor`` (or 0), which made every newly
        admitted parent look "precious" in the first few iterations — that
        forced strong+medium mutators (skipping weak entirely) and starved the
        weak-tier exploration we rely on to seed the archive. Disabling the
        branch until the archive has real population mass keeps bootstrap
        cheap and only engages the conservative refinement path once a real
        quantile is meaningful.
        """
        all_progs: list[Program] = []
        for island in self.islands:
            all_progs.extend(island.grid.values())
        if len(all_progs) < 4:
            return float("inf")
        fits = sorted(p.fitness for p in all_progs)
        # quantile=0.5 means we want the 50th-percentile fitness;
        # parents at or above that are "top 50%".
        idx = max(0, min(len(fits) - 1,
                         int(len(fits) * self.config.precious_parent_quantile)))
        return float(fits[idx])

    def population_best_acc(self) -> float:
        """Robust population accuracy used to drive adaptive cascade thresholds.

        codex #17: Returning a single peak (best_program.normalized_acc) makes
        the cascade threshold chase outliers — one lucky candidate at acc=0.9
        immediately locks the gate at the highest tighten setting and starves
        the subsequent generations. Instead we return the *median* of the top
        10 programs in the archive. With a small archive (<3 entries) we fall
        back to the global best so the early phase is not penalized.
        """
        all_progs: list[Program] = []
        for island in self.islands:
            all_progs.extend(island.grid.values())
        if not all_progs:
            return 0.0
        if len(all_progs) < 3:
            best = max(all_progs, key=lambda p: p.fitness)
            return float(best.metrics.get("normalized_acc", 0.0))
        top_k = sorted(all_progs, key=lambda p: p.fitness, reverse=True)[:10]
        accs = [float(p.metrics.get("normalized_acc", 0.0)) for p in top_k]
        accs.sort()
        mid = len(accs) // 2
        if len(accs) % 2 == 1:
            return accs[mid]
        return 0.5 * (accs[mid - 1] + accs[mid])

    def summary_df(self) -> pd.DataFrame:
        rows = []
        for key, prog in self.grid.items():
            _scalar = {k: v for k, v in prog.metrics.items()
                       if isinstance(v, (int, float, str, bool))}
            rows.append({
                "behavior": key, "fitness": prog.fitness, "id": prog.id[:8],
                "island": prog.island_id, "generation": prog.generation,
                **_scalar,
            })
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("fitness", ascending=False).reset_index(drop=True)

    # --- Persistence ---

    def save(self, path: Optional[str] = None):
        save_path = path or self.config.save_dir
        if not save_path:
            return
        os.makedirs(save_path, exist_ok=True)

        data = {
            "schema": "multibank_v1",
            "bank_names": list(BANK_NAMES),
            "n_islands": self.n_islands,
            "migration_counter": self._migration_counter,
            "last_migration_iter": self._last_migration_iter,
            "global_best_fitness": self._global_best_fitness,
            "banks": {},
        }
        for name in BANK_NAMES:
            island = self.banks[name]
            data["banks"][name] = {
                "island_id": island.island_id,
                "best_program_id": island.best_program.id if island.best_program else None,
                "grid": {str(k): v.to_dict() for k, v in island.grid.items()},
                "protected_ids": list(island.protected_ids),
                "iters_since_last_admission": island.iters_since_last_admission,
                "iters_since_last_best_improvement": island.iters_since_last_best_improvement,
            }

        best = self.best_program
        data["global_best_id"] = best.id if best else None

        with open(os.path.join(save_path, "database.json"), "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        # Hall of fame: independent persistence so historical peaks survive
        # MAP-Elites cell replacement and crash recovery.
        hof_data = {
            "size": self.config.hall_of_fame_size,
            "entries": [p.to_dict() for p in self.hall_of_fame],
        }
        with open(os.path.join(save_path, "hall_of_fame.json"), "w") as f:
            json.dump(hof_data, f, indent=2, ensure_ascii=False)

        # Best-of-archive convenience export (legacy filename, kept for tooling).
        # This is the *current* archive's best — what evolution is converging on
        # right now. It may be lower than the historical peak below.
        #
        # benchmark-aware pick so downstream eval tools load the same file.
        # Rule: if any program in the archive has ever run shadow eval, prefer
        # benchmark_status=pass > warn > unknown over raw fitness; fall back to
        # raw fitness when no shadow has fired.
        archive_programs = [p for p in self.all_programs.values() if p.fitness > 0]
        export_best = best
        if archive_programs:
            def _bench_rank(p: Program) -> tuple[int, float]:
                status = getattr(p, "benchmark_status", None)
                tier = {"pass": 3, "warn": 2, "unknown": 1, None: 1, "fail": 0}.get(status, 0)
                return (tier, p.fitness)
            any_benchmarked = any(
                getattr(p, "benchmark_status", None) for p in archive_programs
            )
            if any_benchmarked:
                export_best = max(archive_programs, key=_bench_rank)
        if export_best:
            with open(os.path.join(save_path, "best_compressor.py"), "w") as f:
                f.write(export_best.code)

        # codex bug #4: also export the historical best (HoF top-1). Without
        # this, downstream tooling that just reads best_compressor.py never
        # sees the genuine peak when MAP-Elites cell competition has evicted
        # it from the live archive.
        if self.hall_of_fame:
            historical_best = self.hall_of_fame[0]  # already sorted desc by fitness
            with open(os.path.join(save_path, "historical_best_compressor.py"), "w") as f:
                f.write(historical_best.code)

        bank_sizes = {name: len(self.banks[name].grid) for name in BANK_NAMES}
        print(
            f"[DB] Saved {len(self.grid)} programs "
            f"(banks={bank_sizes}), HoF={len(self.hall_of_fame)} → {save_path}/"
        )

    def load(self, path: Optional[str] = None):
        load_path = path or self.config.save_dir
        if not load_path:
            return
        db_file = os.path.join(load_path, "database.json")
        if not os.path.exists(db_file):
            print(f"[DB] No database found at {db_file}")
            return

        with open(db_file, "r") as f:
            data = json.load(f)

        self._migration_counter = data.get("migration_counter", 0)
        self._last_migration_iter = data.get("last_migration_iter", -10**6)
        self._global_best_fitness = data.get("global_best_fitness", float("-inf"))

        if data.get("schema") == "multibank_v1" and "banks" in data:
            # Native multi-bank load path.
            for name in BANK_NAMES:
                bank_data = data["banks"].get(name)
                if not bank_data:
                    continue
                island = self.banks[name]
                island.protected_ids = set(bank_data.get("protected_ids", []))
                island.iters_since_last_admission = bank_data.get(
                    "iters_since_last_admission", 0
                )
                island.iters_since_last_best_improvement = bank_data.get(
                    "iters_since_last_best_improvement", 0
                )
                for _, v_dict in bank_data["grid"].items():
                    prog = Program.from_dict(v_dict)
                    prog.bank_id = name
                    prog.island_id = BANK_INDEX[name]
                    key = tuple(prog.behavior)
                    island.grid[key] = prog
                    self.all_programs[prog.id] = prog
                    if (island.best_program is None
                            or prog.fitness > island.best_program.fitness):
                        island.best_program = prog
        else:
            # Legacy V1 checkpoint — route all programs through the router
            # so they land in whichever bank their metrics warrant.
            print(
                "[DB] Legacy single-island checkpoint detected; "
                "re-routing all programs through multi-bank router.",
                flush=True,
            )
            for island_data in data.get("islands", []):
                for _, v_dict in island_data["grid"].items():
                    prog = Program.from_dict(v_dict)
                    bank_name = self.route_to_bank(prog)
                    prog.bank_id = bank_name
                    prog.island_id = BANK_INDEX[bank_name]
                    island = self.banks[bank_name]
                    key = tuple(prog.behavior)
                    # Cell competition: keep the strongest per cell on route-in.
                    existing = island.grid.get(key)
                    if existing is None or prog.fitness > existing.fitness:
                        if existing is not None:
                            self.all_programs.pop(existing.id, None)
                        island.grid[key] = prog
                        self.all_programs[prog.id] = prog
                        if (island.best_program is None
                                or prog.fitness > island.best_program.fitness):
                            island.best_program = prog

        hof_file = os.path.join(load_path, "hall_of_fame.json")
        if os.path.exists(hof_file):
            with open(hof_file, "r") as f:
                hof_data = json.load(f)
            self.hall_of_fame = [Program.from_dict(d) for d in hof_data.get("entries", [])]
            self._inject_hall_of_fame_as_protected()
            print(f"[DB] Hall of fame restored: {len(self.hall_of_fame)} entries")

        bp = self.best_program
        if bp:
            self._global_best_fitness = max(self._global_best_fitness, bp.fitness)
        if self.hall_of_fame:
            self._global_best_fitness = max(
                self._global_best_fitness, self.hall_of_fame[0].fitness
            )

        bank_sizes = {name: len(self.banks[name].grid) for name in BANK_NAMES}
        print(f"[DB] Loaded {len(self.grid)} programs (banks={bank_sizes})")

    def _inject_hall_of_fame_as_protected(self):
        """Re-insert hall-of-fame programs into the appropriate BANK as
        protected (non-evictable-by-inferior) entries. Only used during load().

        Multi-bank change: HoF entries are routed by CURRENT metric, not
        by their legacy `island_id`. A historical peak's old island index
        is meaningless under the new bank semantics.

        codex bug #1: dedupe per (bank, behavior) cell at injection time,
        keeping the strongest entry. Without this, two HoF entries that
        share a cell silently overwrite each other in arbitrary order.
        """
        ordered = sorted(self.hall_of_fame, key=lambda p: p.fitness, reverse=True)
        for prog in ordered:
            bank_name = self.route_to_bank(prog)
            prog.bank_id = bank_name
            prog.island_id = BANK_INDEX[bank_name]
            island = self.banks[bank_name]
            key = tuple(prog.behavior)
            existing = island.grid.get(key)
            if existing is not None and existing.fitness >= prog.fitness:
                # Stronger (or equal) HoF entry already won this cell —
                # leave it alone. The weaker entry stays in self.hall_of_fame
                # for posterity but is not re-injected into the live archive.
                continue
            # Direct insert (bypass admission gates) — these are validated
            # historical peaks. If we displace an existing weaker incumbent,
            # drop its protection AND its all_programs entry so bookkeeping
            # stays consistent (codex bug #6: ghost entries linger).
            if existing is not None:
                if existing.id in island.protected_ids:
                    island.protected_ids.discard(existing.id)
                self.all_programs.pop(existing.id, None)
            island.grid[key] = prog
            island.protected_ids.add(prog.id)
            self.all_programs[prog.id] = prog
            if island.best_program is None or prog.fitness > island.best_program.fitness:
                island.best_program = prog
