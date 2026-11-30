"""EXERCISE 03 (BROKEN) — PSI drift monitor.
Two subtle bugs planted. The function must return the Population Stability
Index of `current` relative to `baseline`, using shared quantile bins cut on
the BASELINE, with 0/100 mass-protection on both sides.

Expected on stable data: psi < 0.10.
"""

import numpy as np


def psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    # shared quantile bins from baseline
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.quantile(baseline, qs / 100.0))
    if len(edges) < 3:
        return 0.0

    b, _ = np.histogram(baseline, bins=edges)
    c, _ = np.histogram(current, bins=edges)

    # BUG A?
    bp = b / b.sum()
    cp = c / c.sum()

    # BUG B?
    return float(np.sum((bp - cp) * np.log(bp / cp)))
