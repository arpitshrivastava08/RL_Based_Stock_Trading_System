"""
train_all.py — Master training script.

Initial training (default):
  1. Load the full intraday history for the ticker (local archive, refreshed
     from Yahoo Finance when online).
  2. Compute features; split chronologically into
     train (70%) / validation (10%) / test (20%).
  3. Fit observation-normalization stats on the TRAIN split only and save
     them to models/obs_norm.json.
  4. Train DQN, DDQN, PPO and A2C from scratch on random-start episodes.
  5. Set ensemble weights from each agent's Sharpe on the VALIDATION split.
  6. Backtest every agent and the ensemble on the untouched TEST split
     against Buy & Hold; save models/backtest_results.json.

Retrain (--retrain): delegates to retrain.SlidingWindowRetrainer.

Usage:
  python src/train_all.py                               # ^NSEI, 100k steps
  python src/train_all.py --ticker RELIANCE.NS --timesteps 200000
  python src/train_all.py --quick                       # 10k steps smoke test
  python src/train_all.py --skip ddqn                   # skip an agent
  python src/train_all.py --retrain [--force]           # end-of-day retrain
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import Backtester  # noqa: E402
from config import config  # noqa: E402
from data_loader import StockDataLoader  # noqa: E402
from ensemble import EnsembleEngine, save_weights, weights_from_sharpe  # noqa: E402
from env import NormStats, StockTradingEnv  # noqa: E402
from features import FeatureEngineer  # noqa: E402
from logger import get_logger  # noqa: E402

logger = get_logger(__name__)

AGENTS = ["dqn", "ddqn", "ppo", "a2c"]


# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────

def training_sentiment(n: int, seed: int = None) -> List[float]:
    """
    Per-bar sentiment used while training.

    There is no historical news archive aligned with the 5-minute bars, so the
    sentiment channel is filled with random values in [-1, 1] (when
    config.train.sentiment_augmentation is on) or zeros. Either way the agent
    cannot learn a spurious link between *today's* headline score and two
    years of past prices — the old code copied today's score onto every
    historical bar. Live sentiment affects decisions through the risk
    manager's sentiment gate.
    """
    if not config.train.sentiment_augmentation:
        return [0.0] * n
    rng = np.random.default_rng(config.train.seed if seed is None else seed)
    return rng.uniform(-1.0, 1.0, n).astype(np.float32).tolist()


def prepare_data(ticker: str, interval: str = None, refresh: bool = True) -> pd.DataFrame:
    """Full feature-engineered history for `ticker`."""
    logger.info(f"=== DATA PREPARATION: {ticker} ===")
    raw = StockDataLoader().load_history(ticker, interval=interval, refresh=refresh)
    df = FeatureEngineer().compute_all(raw)
    logger.info(f"Feature rows: {len(df)} ({df.index.min()} -> {df.index.max()})")
    return df


def chronological_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train / validation / test, in time order (no shuffling, no overlap)."""
    n = len(df)
    i_val = int(n * config.backtest.train_split)
    i_test = int(n * (config.backtest.train_split + config.backtest.val_split))
    parts = df.iloc[:i_val], df.iloc[i_val:i_test], df.iloc[i_test:]
    for label, part in zip(("Train", "Validation", "Test"), parts):
        logger.info(f"{label}: {len(part)} bars ({part.index.min()} -> {part.index.max()})")
    return parts


def make_train_env(train_df: pd.DataFrame, norm: NormStats) -> StockTradingEnv:
    episode = min(config.env.train_episode_length, len(train_df) - 1)
    return StockTradingEnv(
        train_df, training_sentiment(len(train_df)), norm_stats=norm,
        random_start=True, episode_length=episode,
    )


def make_test_env(test_df: pd.DataFrame, norm: NormStats) -> StockTradingEnv:
    # Neutral sentiment for evaluation: no historical sentiment exists.
    return StockTradingEnv(test_df, None, norm_stats=norm)


# ─────────────────────────────────────────────────────────────────────────────
# BACKTEST + WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_and_save(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    norm: NormStats,
    models: Dict[str, object],
    meta: Optional[dict] = None,
    update_weights: bool = True,
) -> Dict[str, Dict]:
    """
    Weight the ensemble by validation Sharpe, then backtest every agent and
    the ensemble on the test split. Saves results and weights.
    """
    logger.info("=== VALIDATION (ensemble weighting) ===")
    val_results = Backtester(make_test_env(val_df, norm)).run_all(models, include_buy_hold=False)
    sharpe = {k: val_results[k]["sharpe_ratio"] for k in models}
    weights = weights_from_sharpe(sharpe)
    if update_weights:
        save_weights(weights)
        logger.info("Ensemble weights saved: " + ", ".join(f"{k}={v:.2f}" for k, v in weights.items()))

    logger.info("=== BACKTEST (held-out test data) ===")
    backtester = Backtester(make_test_env(test_df, norm))
    results = backtester.run_all(models, include_buy_hold=True)

    if len(models) > 1:
        ensemble = EnsembleEngine(models, weights=weights)
        results["ensemble"] = backtester.run(ensemble, label="ensemble")

    logger.info("\n" + Backtester.comparison_table(results).to_string(index=False))

    meta = dict(meta or {})
    meta.update({
        "test_bars": len(test_df),
        "test_start": str(test_df.index.min()),
        "test_end": str(test_df.index.max()),
        "validation_sharpe": {k: round(v, 3) for k, v in sharpe.items()},
        "ensemble_weights": {k: round(v, 4) for k, v in weights.items()},
    })
    Backtester.export(results, meta=meta)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_agent(name: str, env: StockTradingEnv, timesteps: int, finetune: bool = False):
    from train_dqn import train_ddqn, train_dqn
    from train_ppo import train_a2c, train_ppo

    if name == "dqn":
        return train_dqn(env, timesteps, finetune=finetune)
    if name == "ppo":
        return train_ppo(env, timesteps, finetune=finetune)
    if name == "a2c":
        return train_a2c(env, timesteps, finetune=finetune)
    if name == "ddqn":
        return train_ddqn(env, timesteps)
    raise ValueError(f"Unknown agent: {name}")


def run_initial_training(args) -> Dict[str, Dict]:
    logger.info("=" * 60)
    logger.info("INITIAL TRAINING")
    logger.info(f"Ticker: {args.ticker} | Interval: {args.interval} | Timesteps: {args.timesteps}")
    logger.info("=" * 60)
    start = time.time()

    df = prepare_data(args.ticker, args.interval, refresh=not args.offline)
    train_df, val_df, test_df = chronological_split(df)

    norm = NormStats.from_df(train_df)
    norm.save()
    logger.info(f"Normalization stats saved to {config.train.norm_stats_file}")

    train_env = make_train_env(train_df, norm)
    os.makedirs(config.train.models_dir, exist_ok=True)

    trained = {}
    for name in AGENTS:
        if name in args.skip:
            logger.info(f"Skipping {name.upper()}")
            continue
        logger.info("-" * 40)
        t0 = time.time()
        try:
            trained[name] = train_agent(name, train_env, args.timesteps)
            logger.info(f"[OK] {name.upper()} trained in {(time.time() - t0) / 60:.1f} min")
        except Exception as e:
            logger.error(f"[FAIL] {name.upper()} training failed: {e}", exc_info=True)

    if not trained:
        logger.error("No agent trained successfully.")
        return {}

    results = evaluate_and_save(val_df, test_df, norm, trained, meta={
        "ticker": args.ticker,
        "mode": "initial",
        "timesteps": args.timesteps,
        "train_bars": len(train_df),
    })

    from retrain import RetrainState
    RetrainState().update(args.ticker, str(df.index.max()),
                          {k: {"sharpe_ratio": v["sharpe_ratio"],
                               "total_return": v["total_return"]} for k, v in results.items()})

    logger.info("=" * 60)
    logger.info(f"TRAINING COMPLETE in {(time.time() - start) / 60:.1f} min | "
                f"models: {list(trained)} | saved in {config.train.models_dir}")
    logger.info("Next: streamlit run app.py")
    logger.info("=" * 60)
    return results


def run_retrain(args) -> dict:
    from retrain import SlidingWindowRetrainer

    agents = [a for a in config.retrain.retrain_agents if a not in args.skip]
    result = SlidingWindowRetrainer().run(
        ticker=args.ticker, force=args.force, timesteps=args.timesteps,
        agents=agents, refresh=not args.offline,
    )
    if result.get("success"):
        logger.info(f"RETRAIN COMPLETE | agents={result['agents_trained']} | "
                    f"window={result['window_used']} bars | {result['elapsed_sec']:.0f}s")
    else:
        logger.error(f"Retrain did not run: {result.get('error')}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Train all RL trading agents")
    parser.add_argument("--ticker", default=config.data.default_ticker)
    parser.add_argument("--interval", default=config.data.default_interval)
    parser.add_argument("--timesteps", type=int, default=None,
                        help=f"Training steps per agent (default {config.train.timesteps:,}; "
                             f"retrain default {config.retrain.retrain_timesteps:,})")
    parser.add_argument("--quick", action="store_true", help="10k-step smoke test")
    parser.add_argument("--skip", nargs="+", default=[], choices=AGENTS,
                        help="Agents to skip")
    parser.add_argument("--retrain", action="store_true",
                        help="Sliding-window fine-tuning instead of full training")
    parser.add_argument("--force", action="store_true",
                        help="Retrain even without enough new bars")
    parser.add_argument("--offline", action="store_true",
                        help="Use the local data archive only (no download)")
    args = parser.parse_args()

    if args.quick:
        args.timesteps = 10_000
    if args.retrain:
        args.timesteps = args.timesteps or config.retrain.retrain_timesteps
        run_retrain(args)
    else:
        args.timesteps = args.timesteps or config.train.timesteps
        run_initial_training(args)


if __name__ == "__main__":
    main()
