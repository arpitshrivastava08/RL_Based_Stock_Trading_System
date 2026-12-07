import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def make_ohlcv(n: int = 600, seed: int = 0, drift: float = 0.0, start: float = 22_000.0) -> pd.DataFrame:
    """Random-walk 5-minute OHLCV bars (test fixture only)."""
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(drift, 0.001, n)))
    open_ = np.concatenate([[start], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.0005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.0005, n))
    idx = pd.date_range("2026-01-05 09:15", periods=n, freq="5min", tz="Asia/Kolkata")
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Volume": rng.integers(1_000, 10_000, n).astype(float)}, index=idx)


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def feat_df(raw_df) -> pd.DataFrame:
    from features import FeatureEngineer
    return FeatureEngineer().compute_all(raw_df)


class ConstantAgent:
    """Agent that always returns the same action (SB3-style predict)."""

    def __init__(self, action: int):
        self.action = action

    def predict(self, obs, deterministic=True):
        return self.action, None


class ScriptedAgent:
    """Returns actions from a list, then HOLD."""

    def __init__(self, actions):
        self.actions = list(actions)

    def predict(self, obs, deterministic=True):
        return (self.actions.pop(0) if self.actions else 0), None
