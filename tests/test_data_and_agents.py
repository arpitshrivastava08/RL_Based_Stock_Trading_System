import numpy as np
import pytest

from conftest import make_ohlcv
from data_loader import DataUnavailableError, StockDataLoader
from env import StockTradingEnv
from features import STATE_DIM


@pytest.fixture
def loader(tmp_path, monkeypatch):
    ld = StockDataLoader(data_dir=str(tmp_path))
    return ld


def test_intraday_period_is_capped(loader):
    assert loader._normalize_period("2y", "5m") == "60d"
    assert loader._normalize_period("1mo", "5m") == "30d"
    assert loader._normalize_period("2y", "1d") == "2y"


def test_downloads_accumulate_in_archive(loader, monkeypatch):
    full = make_ohlcv(n=300)
    batches = iter([full.iloc[:200], full.iloc[100:300]])
    monkeypatch.setattr(loader, "_download_from_api", lambda *a: next(batches))
    loader.load("^TEST", "60d", "5m", force_download=True)
    loader.load("^TEST", "60d", "5m", force_download=True)
    hist = loader.load_history("^TEST", "5m", refresh=False)
    assert len(hist) == 300
    assert hist.index.is_monotonic_increasing and hist.index.is_unique


def test_no_synthetic_fallback(loader, monkeypatch):
    monkeypatch.setattr(loader, "_download_from_api", lambda *a: None)
    with pytest.raises(DataUnavailableError):
        loader.load("^NOPE", "60d", "5m", force_download=True)


def test_ddqn_nstep_flush_keeps_tail_transitions():
    from train_dqn import NStepBuffer
    buf = NStepBuffer(n_steps=3, gamma=0.9)
    s = np.zeros(2)
    emitted = [buf.push(s, 0, 1.0, s, False), buf.push(s, 0, 1.0, s, False),
               buf.push(s, 0, 1.0, s, True)]
    assert emitted[2] is not None and emitted[2].reward == pytest.approx(1 + 0.9 + 0.81)
    tail = buf.flush()
    assert len(tail) == 2
    assert tail[0].reward == pytest.approx(1.9) and tail[-1].done


def test_ddqn_trains_and_reloads(tmp_path, feat_df):
    from train_dqn import DoubleDQNAgent, run_ddqn_loop, save_ddqn
    env = StockTradingEnv(feat_df, random_start=True, episode_length=100)
    agent = DoubleDQNAgent(state_dim=STATE_DIM, total_timesteps=300)
    episodes = run_ddqn_loop(agent, env, 300, seed=0)
    assert episodes >= 2 and agent.training_steps > 0
    path = str(tmp_path / "ddqn.pt")
    save_ddqn(agent, path, episodes)
    clone = DoubleDQNAgent.load(path, total_timesteps=100)
    obs, _ = env.reset(seed=1)
    assert clone.predict(obs)[0] == agent.predict(obs)[0]
