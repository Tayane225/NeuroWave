import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def within(sim, theory, n_events, k=4.0, floor=0.0):
    """Monte Carlo estimate ``sim`` agrees with ``theory`` within k standard errors.

    ``n_events`` is the number of independent symbols. Bit errors inside one symbol
    are correlated, but the per-symbol error fraction e/k lies in [0, 1], so its
    variance is at most its mean p and the standard error at most sqrt(p / N).
    """
    se = np.sqrt(theory / n_events)
    return abs(sim - theory) <= k * se + floor
