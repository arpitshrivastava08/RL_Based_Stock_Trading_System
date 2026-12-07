import numpy as np
import pytest

from config import config
from conftest import make_ohlcv
from env import BUY, HOLD, SELL, NormStats, StockTradingEnv, compute_sharpe_from_returns
from features import FEATURE_COLUMNS, INDICATOR_COLUMNS, STATE_DIM, FeatureEngineer


def test_features_are_complete_and_finite(feat_df):
    for col in INDICATOR_COLUMNS + FEATURE_COLUMNS:
        assert col in feat_df.columns
    assert np.isfinite(feat_df[FEATURE_COLUMNS].to_numpy()).all()


def test_state_features_are_scale_free():
    """Same returns at a 10x price level must give identical state features."""
    a = FeatureEngineer().compute_all(make_ohlcv(seed=3, start=1_000))
    b = FeatureEngineer().compute_all(make_ohlcv(seed=3, start=10_000))
    np.testing.assert_allclose(a[FEATURE_COLUMNS].to_numpy(), b[FEATURE_COLUMNS].to_numpy(),
                               rtol=1e-6, atol=1e-9)


def test_rsi_is_100_in_a_pure_uptrend():
    df = make_ohlcv(n=120)
    df["Close"] = np.linspace(100, 200, len(df))
    df["Open"] = df["Close"] - 0.1
    df["High"] = df["Close"] + 0.1
    df["Low"] = df["Open"] - 0.1
    out = FeatureEngineer().compute_all(df)
    assert (out["rsi"] > 99.9).all()


def test_observation_shape_and_position_flag(feat_df):
    env = StockTradingEnv(feat_df)
    obs, _ = env.reset()
    assert obs.shape == (STATE_DIM,)
    assert obs[-3] == 0.0                      # flat
    obs, *_ = env.step(BUY)
    assert obs[-3] == 1.0                      # holding
    obs, *_ = env.step(SELL)
    assert obs[-3] == 0.0


def test_sentiment_is_not_erased_by_normalization(feat_df):
    """Old bug: a constant sentiment column was z-scored to exactly 0."""
    env = StockTradingEnv(feat_df, [0.7] * len(feat_df))
    obs, _ = env.reset()
    assert obs[-1] == pytest.approx(0.7)


def test_invalid_actions_are_noops(feat_df):
    env = StockTradingEnv(feat_df)
    env.reset()
    _, _, _, _, info = env.step(SELL)          # SELL while flat
    assert info["trade_count"] == 0 and not info["trade_made"]
    env.step(BUY)
    _, _, _, _, info = env.step(BUY)           # BUY while holding
    assert info["trade_count"] == 1 and not info["trade_made"]


def test_round_trip_pays_costs_both_ways(feat_df):
    env = StockTradingEnv(feat_df)
    env.reset()
    env.step(BUY)
    p_buy = env.trade_log[0]["price"]
    _, _, _, _, info = env.step(SELL)
    p_sell = env.trade_log[1]["price"]
    c = config.env.transaction_cost
    expected = env.initial_balance * (p_sell / p_buy) * (1 - c) / (1 + c)
    assert info["balance"] == pytest.approx(expected, rel=1e-9)


def _rewards(df, actions):
    env = StockTradingEnv(df)
    env.reset()
    return [env.step(a)[1] for a in actions]


def test_overtrading_penalty_only_hits_extra_trades(feat_df, monkeypatch):
    actions = [BUY, SELL, HOLD, HOLD]
    base = _rewards(feat_df, actions)
    monkeypatch.setattr(config.env, "max_trades_per_episode", 1)
    capped = _rewards(feat_df, actions)
    pen = config.env.overtrading_penalty
    assert capped[0] == pytest.approx(base[0])            # 1st trade: within limit
    assert capped[1] == pytest.approx(base[1] - pen)      # 2nd trade: penalized
    assert capped[2:] == pytest.approx(base[2:])          # HOLDs afterwards: untouched


def test_random_start_episodes(feat_df):
    env = StockTradingEnv(feat_df, random_start=True, episode_length=50)
    starts = set()
    for seed in range(5):
        env.reset(seed=seed)
        starts.add(env.start_step)
        steps, done = 0, False
        while not done:
            *_, terminated, truncated, _ = env.step(HOLD)
            done = terminated or truncated
            steps += 1
        assert steps == 50
    assert len(starts) > 1


def test_test_env_uses_given_norm_stats(feat_df):
    train, test = feat_df.iloc[:300], feat_df.iloc[300:]
    norm = NormStats.from_df(train)
    env = StockTradingEnv(test, norm_stats=norm)
    np.testing.assert_array_equal(env.norm.mean, norm.mean)


def test_norm_stats_roundtrip(tmp_path, feat_df):
    norm = NormStats.from_df(feat_df)
    path = norm.save(str(tmp_path / "norm.json"))
    loaded = NormStats.load(path)
    np.testing.assert_allclose(loaded.mean, norm.mean)
    np.testing.assert_allclose(loaded.std, norm.std)


def test_sharpe_is_zero_for_flat_equity():
    """Old bug: a never-trading agent scored Sharpe ≈ -3.6 million."""
    assert compute_sharpe_from_returns(np.zeros(500)) == 0.0
    assert compute_sharpe_from_returns(np.full(500, 1e-12)) == 0.0


def test_sharpe_sign():
    rng = np.random.default_rng(0)
    assert compute_sharpe_from_returns(rng.normal(0.002, 0.01, 1000)) > 0
    assert compute_sharpe_from_returns(rng.normal(-0.002, 0.01, 1000)) < 0
