"""Shared test fixtures.

The project's central claim is that the detection pipeline is deterministic,
so its own test suite should not depend on an unseeded generator. Several
tests build their fixtures with the legacy `np.random` functions, which draw
from a global generator that nothing here seeds; a test that passes on one
run and fails on the next would be indistinguishable from a real regression.
"""
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _seed_global_rng():
    """Seed the legacy global generator before every test.

    Autouse, so it applies to tests that never ask for it. Tests that build
    their own `np.random.default_rng(seed)` are unaffected, which is the
    preferred style for anything written from here on.
    """
    np.random.seed(0)
