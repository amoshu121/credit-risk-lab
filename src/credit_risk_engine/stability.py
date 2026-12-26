from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .constants import DEFAULT_PSI_BUCKETS


def compute_psi(base: np.ndarray, target: np.ndarray, buckets: int = DEFAULT_PSI_BUCKETS) -> float:
    """
    Population Stability Index between two numeric distributions.
    """

    if buckets < 2:
        raise ValueError("At least two bins are required")
    base, target = (np.asarray(arr, dtype=float) for arr in (base, target))
    if not base.size or not target.size or not all(np.isfinite(arr).all() for arr in (base, target)):
        raise ValueError("Two non-empty, finite samples are required")
    # Extend exterior bins to include values outside the reference range.
    cuts = np.unique(np.quantile(base, np.linspace(0, 1, buckets + 1)[1:-1]))
    if np.ptp(base) == 0:
        cuts = [base.min(), np.nextafter(base.min(), np.inf)]
    edges = np.r_[-np.inf, cuts, np.inf]

    def distribution(values):
        counts = np.histogram(values, bins=edges)[0] + 1e-6
        return counts / counts.sum()

    a, b = distribution(base), distribution(target)
    return float(np.sum((a - b) * np.log(a / b)))


def frame_psi(
    base_df: pd.DataFrame,
    target_df: pd.DataFrame,
    cols: Iterable[str],
    buckets: int = DEFAULT_PSI_BUCKETS,
) -> Dict[str, float]:
    """PSI per selected feature."""
    scores = {}
    for col in cols:
        scores[col] = compute_psi(base_df[col].dropna().values, target_df[col].dropna().values, buckets=buckets)
    return scores


def time_slice(df: pd.DataFrame, time_col: str = "Month_idx", split: int = 6) -> Dict[str, pd.DataFrame]:
    """Split a panel into ``early`` and ``late`` windows for drift checks.

    Returns ``{"early": rows with time_col <= split, "late": rows with
    time_col > split}``. The default ``split=6`` assumes the input covers
    twelve months indexed 1..12 (the public Credit_Score dataset
    convention), giving the natural mid-point cutoff. Pass an explicit
    ``split`` when working with shorter or longer panels.
    """
    early = df[df[time_col] <= split]
    late = df[df[time_col] > split]
    return {"early": early, "late": late}
