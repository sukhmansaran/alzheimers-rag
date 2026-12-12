"""
Uncertainty for retrieval metrics computed over a small labelled set.

All metrics here are means of per-query values (hit = 0/1, reciprocal rank, nDCG), so the
question is resampled, not the corpus. Seeded so reports are reproducible.

- bootstrap_ci: percentile CI for one system's mean.
- paired_bootstrap: CI and two-sided p-value for the difference between two systems on the
  same questions. Pairing matters: most questions are easy for every system, and an unpaired
  comparison would bury the few questions where systems actually differ.
"""
from dataclasses import dataclass

import numpy as np

N_RESAMPLES = 10_000
SEED = 0


@dataclass(frozen=True)
class Estimate:
    mean: float
    lo: float
    hi: float

    def fmt(self, digits: int = 3) -> str:
        return f"{self.mean:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


@dataclass(frozen=True)
class PairedDiff:
    diff: float   # mean(a) - mean(b)
    lo: float
    hi: float
    p: float      # two-sided bootstrap p-value for "no difference"
    n_differ: int  # questions where the two systems' per-query values differ

    def fmt(self, digits: int = 3) -> str:
        return f"{self.diff:+.{digits}f} [{self.lo:+.{digits}f}, {self.hi:+.{digits}f}] p={self.p:.3f}"


def _resample_means(values: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    return values[idx].mean(axis=1)


def bootstrap_ci(values, alpha: float = 0.05, n: int = N_RESAMPLES, seed: int = SEED) -> Estimate:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        raise ValueError("no values")
    means = _resample_means(v, n, seed)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(v.mean()), float(lo), float(hi))


def paired_bootstrap(a, b, alpha: float = 0.05, n: int = N_RESAMPLES, seed: int = SEED) -> PairedDiff:
    """Difference a - b over the same questions, resampling questions with replacement.

    p is the two-sided share of resampled differences on the far side of zero (doubled),
    floored at 1/n so it is never reported as exactly 0.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be non-empty and the same length (one value per question)")
    d = a - b
    n_differ = int(np.count_nonzero(d))
    if n_differ == 0:
        return PairedDiff(0.0, 0.0, 0.0, 1.0, 0)
    means = _resample_means(d, n, seed)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = 2 * min(np.mean(means <= 0), np.mean(means >= 0))
    return PairedDiff(float(d.mean()), float(lo), float(hi), float(max(min(p, 1.0), 1 / n)), n_differ)
