"""Step 7: simple baselines every ML model must beat."""
import numpy as np


def runrate_projection(runs_so_far, current_run_rate, balls_remaining):
    """Final score if the team keeps scoring at its current run rate for the rest of the 20 overs."""
    return runs_so_far + current_run_rate * balls_remaining / 6


def mean_baseline(train_y, n: int) -> np.ndarray:
    return np.full(n, float(np.mean(train_y)))


def majority_class(train_y, n: int) -> np.ndarray:
    return np.full(n, int(np.mean(train_y) >= 0.5))


def always_chasing_wins(n: int) -> np.ndarray:
    return np.ones(n, dtype=int)
