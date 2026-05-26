"""Checkpoint / resume system for crash recovery during long evolution runs."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Optional

import numpy as np

from evolve_compressor_mb.config import Config
from evolve_compressor_mb.database import ProgramDatabase


class Checkpoint:
    """Saves and restores the full evolution state for resume-after-crash."""

    def __init__(self, config: Config):
        self.config = config
        self.save_dir = config.save_dir or "evolution_output"

    def save(
        self,
        iteration: int,
        db: ProgramDatabase,
        history: list[dict],
        extra: Optional[dict] = None,
        evolution_guidance: str = "",
    ):
        """Save a full checkpoint."""
        os.makedirs(self.save_dir, exist_ok=True)

        # Save database
        db.save(self.save_dir)

        # Save full random state for reproducibility on resume
        import pickle
        random_state_file = os.path.join(self.save_dir, "random_state.pkl")
        with open(random_state_file, "wb") as f:
            pickle.dump({
                "python": random.getstate(),
                "numpy": np.random.get_state(),
            }, f)

        # Save checkpoint metadata
        ckpt = {
            "iteration": iteration,
            "timestamp": time.time(),
            "n_iterations": self.config.n_iterations,
            "history_len": len(history),
            "evolution_guidance": evolution_guidance,
            "config": {
                "n_islands": self.config.n_islands,
                "eval_repeats": self.config.eval_repeats,
                "mutation_temp_start": self.config.mutation_temp_start,
                "mutation_temp_end": self.config.mutation_temp_end,
                "mutation_temp_schedule": self.config.mutation_temp_schedule,
            },
        }
        if extra:
            ckpt["extra"] = extra

        with open(os.path.join(self.save_dir, "checkpoint.json"), "w") as f:
            json.dump(ckpt, f, indent=2)

        # Save history (compact JSON to reduce file size for long runs)
        with open(os.path.join(self.save_dir, "history.json"), "w") as f:
            json.dump(history, f, ensure_ascii=False, default=str)

        print(f"[Checkpoint] Saved at iteration {iteration}")

    def load(self, db: ProgramDatabase) -> tuple[int, list[dict], str]:
        """Load checkpoint. Returns (start_iteration, history, evolution_guidance).

        If no checkpoint exists, returns (0, [], "").
        """
        ckpt_file = os.path.join(self.save_dir, "checkpoint.json")
        if not os.path.exists(ckpt_file):
            return 0, [], ""

        with open(ckpt_file, "r") as f:
            ckpt = json.load(f)

        # Restore database
        db.load(self.save_dir)

        # Restore random state for reproducibility
        import pickle
        random_state_file = os.path.join(self.save_dir, "random_state.pkl")
        if os.path.exists(random_state_file):
            try:
                with open(random_state_file, "rb") as f:
                    states = pickle.load(f)
                random.setstate(states["python"])
                np.random.set_state(states["numpy"])
                print("[Checkpoint] Random state restored.")
            except Exception as e:
                print(f"[Checkpoint] Warning: could not restore random state: {e}")

        # Restore history
        history = []
        history_file = os.path.join(self.save_dir, "history.json")
        if os.path.exists(history_file):
            with open(history_file, "r") as f:
                history = json.load(f)

        # Restore evolution guidance
        evolution_guidance = ckpt.get("evolution_guidance", "")

        start_iteration = ckpt["iteration"] + 1
        print(f"[Checkpoint] Resuming from iteration {start_iteration} "
              f"(history: {len(history)} entries"
              f"{', guidance restored' if evolution_guidance else ''})")
        return start_iteration, history, evolution_guidance

    def exists(self) -> bool:
        return os.path.exists(os.path.join(self.save_dir, "checkpoint.json"))
