"""Shared pytest fixtures: seeded RNG. (Helpers live in _helpers.py, not here,
so that `pytest tests tests_api` runs do not collide on the conftest module name.)"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def rng():
    """Seeded RNG fixture (deterministic across the test suite)."""
    return np.random.default_rng(1234)
