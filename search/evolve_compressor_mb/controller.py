"""V2 controller: discrete mode switch that hot-reloads fitness config.

Three initial modes (minimal scope, expanded in V2.5):
  - SAFE_QA:   protect QA fidelity — high T_qa, low compression reward.
  - BALANCED:  current pilot behavior — moderate everything. Default.
  - BOLD_COMP: plateau breaker — low T_qa, high compression reward, D phase.

Decisions fire every `controller_decision_interval` iters and are driven by
shadow benchmark trends (not by search fitness), so noise in the per-iter
resample cannot thrash the mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from evolve_compressor_mb.config import Config
from evolve_compressor_mb.data_types import FitnessConfig


class ControllerMode(str, Enum):
    SAFE_QA = "SAFE_QA"
    BALANCED = "BALANCED"
    BOLD_COMP = "BOLD_COMP"

    @classmethod
    def from_str(cls, s: Optional[str]) -> "ControllerMode":
        if not s:
            return cls.BALANCED
        up = s.strip().upper()
        return cls[up] if up in cls.__members__ else cls.BALANCED


@dataclass
class ModePreset:
    """Fitness overrides applied when a mode is active."""

    T_qa: float
    compression_slope: float
    min_task_pass: float


MODE_PRESETS: dict[ControllerMode, ModePreset] = {
    ControllerMode.SAFE_QA:   ModePreset(T_qa=0.80, compression_slope=0.25,
                                         min_task_pass=0.10),
    ControllerMode.BALANCED:  ModePreset(T_qa=0.75, compression_slope=0.35,
                                         min_task_pass=0.05),
    ControllerMode.BOLD_COMP: ModePreset(T_qa=0.60, compression_slope=0.50,
                                         min_task_pass=0.02),
}


class Controller:
    """Shadow-driven discrete mode selector.

    Switch rules (evaluated every `controller_decision_interval` iters):
      1. If last 2 shadow snapshots show `shadow_3of3_delta < -0.15` → SAFE_QA.
         Rationale: the hardest anchored bucket is the canary — losing it
         twice means the compressor has broken something load-bearing.
      2. Else if `search_score` has been flat for >= 6 iters AND latest
         `benchmark_status == 'pass'` → BOLD_COMP.
         Rationale: safe plateau — push compression harder.
      3. Else: BALANCED.
    """

    PLATEAU_ITERS = 6              # iters of flat search_score to trigger BOLD
    PLATEAU_EPSILON = 1e-4         # "flat" fitness tolerance
    HARD_REGRESSION_LIMIT = -0.15  # 3of3 delta threshold for SAFE
    HARD_REGRESSION_STREAK = 2     # must hit the limit N consecutive snapshots

    def __init__(self, config: Config):
        self._interval = max(1, int(config.controller_decision_interval))
        self._current = ControllerMode.from_str(config.initial_controller_mode)
        self._last_decision_iter = -10**6
        self._history: list[dict] = [
            {"iteration": 0, "mode": self._current.value, "reason": "initial"}
        ]

    @property
    def current(self) -> ControllerMode:
        return self._current

    @property
    def preset(self) -> ModePreset:
        return MODE_PRESETS[self._current]

    def history(self) -> list[dict]:
        return list(self._history)

    def decide(
        self,
        iteration: int,
        shadow_history: list[dict],
        search_history: list[dict],
    ) -> Optional[tuple[ControllerMode, ControllerMode, str]]:
        """Return (old, new, reason) if a switch is demanded, else None.

        Args:
            shadow_history: list of shadow_eval snapshots (newest last).
            search_history: list of {"iteration": i, "best_fitness": f}.
        """
        if iteration - self._last_decision_iter < self._interval:
            return None
        self._last_decision_iter = iteration
        target, reason = self._pick_mode(shadow_history, search_history)
        if target is self._current:
            return None
        old = self._current
        self._current = target
        self._history.append({
            "iteration": iteration,
            "from": old.value,
            "to": target.value,
            "reason": reason,
        })
        return old, target, reason

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _pick_mode(
        self,
        shadow_history: list[dict],
        search_history: list[dict],
    ) -> tuple[ControllerMode, str]:
        # Rule 1: hard regression on hardest bucket → SAFE_QA.
        recent_3of3 = [
            s.get("shadow_3of3_delta") for s in shadow_history[-self.HARD_REGRESSION_STREAK:]
            if s.get("shadow_3of3_delta") is not None
        ]
        if (
            len(recent_3of3) >= self.HARD_REGRESSION_STREAK
            and all(d < self.HARD_REGRESSION_LIMIT for d in recent_3of3)
        ):
            return ControllerMode.SAFE_QA, (
                f"3of3_delta<{self.HARD_REGRESSION_LIMIT:+.2f} for "
                f"{self.HARD_REGRESSION_STREAK} consecutive snapshots "
                f"({recent_3of3})"
            )

        # Rule 2: safe plateau → BOLD_COMP.
        last_benchmark = shadow_history[-1].get("benchmark_status") if shadow_history else None
        if last_benchmark == "pass" and self._is_plateau(search_history):
            return ControllerMode.BOLD_COMP, (
                f"search_score flat for >={self.PLATEAU_ITERS} iters while "
                f"benchmark_status=pass"
            )

        # Rule 3: default.
        return ControllerMode.BALANCED, "default_balanced"

    def _is_plateau(self, search_history: list[dict]) -> bool:
        fits = [h.get("best_fitness") for h in search_history[-self.PLATEAU_ITERS:]]
        fits = [f for f in fits if f is not None]
        if len(fits) < self.PLATEAU_ITERS:
            return False
        return (max(fits) - min(fits)) < self.PLATEAU_EPSILON


def apply_mode(
    mode: ControllerMode,
    fitness_cfg: FitnessConfig,
) -> ModePreset:
    """Hot-reload fitness knobs from the mode preset.

    Does NOT rebuild FitnessConfig (dataclass __post_init__ would re-validate
    and block the load). Just assigns the three fields the preset touches.
    """
    preset = MODE_PRESETS[mode]
    fitness_cfg.T_qa = preset.T_qa
    fitness_cfg.compression_slope = preset.compression_slope
    fitness_cfg.min_task_pass = preset.min_task_pass
    return preset
