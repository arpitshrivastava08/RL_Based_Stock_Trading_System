import json
import math

import numpy as np
import pytest

from backtest import Backtester
from config import config
from conftest import ConstantAgent, ScriptedAgent
from ensemble import AGENT_NAMES, EnsembleEngine, weights_from_sharpe
from env import BUY, HOLD, SELL, StockTradingEnv


def test_never_trading_agent_scores_zero(feat_df):
    r = Backtester(StockTradingEnv(feat_df)).run(ConstantAgent(HOLD))
    assert r["total_return"] == 0.0
    assert r["sharpe_ratio"] == 0.0
    assert r["trade_count"] == 0


def test_trade_count_ignores_noop_actions(feat_df):
    """Old bug: every BUY/SELL *action* was counted, executed or not."""
    agent = ScriptedAgent([BUY, BUY, BUY, SELL, SELL, SELL])
    r = Backtester(StockTradingEnv(feat_df)).run(agent)
    assert r["trade_count"] == 2


def test_buy_and_hold_includes_costs(feat_df):
    r = Backtester(StockTradingEnv(feat_df)).run_buy_and_hold()
    p = feat_df["Close"].to_numpy()
    c = config.env.transaction_cost
    assert r["total_return"] == pytest.approx(p[-1] / p[0] * (1 - c) / (1 + c) - 1)


def test_always_long_agent_matches_buy_and_hold(feat_df):
    bt = Backtester(StockTradingEnv(feat_df))
    agent = bt.run(ConstantAgent(BUY))
    bh = bt.run_buy_and_hold()
    # Agent never sells, so it pays one cost instead of two.
    assert agent["total_return"] == pytest.approx(bh["total_return"], abs=2e-3)


def test_export_is_strict_json(tmp_path, feat_df):
    bt = Backtester(StockTradingEnv(feat_df))
    path = tmp_path / "bt.json"
    bt.compare_and_export({"hold": ConstantAgent(HOLD)}, save_path=str(path))
    data = json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    for metrics in data["strategies"].values():
        assert all(math.isfinite(v) for v in metrics.values())


def test_weights_keep_every_agent():
    """Old bug: an agent missing from one retrain vanished from the weights file."""
    w = weights_from_sharpe({"ppo": 1.0, "dqn": 0.5}, previous=dict(config.ensemble.weights))
    assert set(w) == set(AGENT_NAMES)
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["ppo"] > w["dqn"]
    assert min(w.values()) >= config.ensemble.min_weight * 0.99


def test_ensemble_weighted_vote_and_tie_break():
    obs = np.zeros(15, dtype=np.float32)
    eng = EnsembleEngine({"ppo": ConstantAgent(BUY), "dqn": ConstantAgent(SELL),
                          "a2c": ConstantAgent(BUY)},
                         weights={"ppo": 0.4, "dqn": 0.4, "a2c": 0.2})
    action, conf, _ = eng.predict(obs)
    assert action == BUY and conf == pytest.approx(0.6)

    tie = EnsembleEngine({"ppo": ConstantAgent(BUY), "dqn": ConstantAgent(SELL)},
                         weights={"ppo": 0.5, "dqn": 0.5})
    assert tie.predict(obs)[0] == HOLD


def test_ensemble_runs_in_backtester(feat_df):
    eng = EnsembleEngine({"ppo": ConstantAgent(HOLD)}, weights={"ppo": 1.0})
    r = Backtester(StockTradingEnv(feat_df)).run(eng)
    assert r["trade_count"] == 0
