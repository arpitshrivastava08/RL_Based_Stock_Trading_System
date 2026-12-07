"""
retrain.py — Sliding-window end-of-day retraining.

Instead of retraining from scratch, each agent is *fine-tuned* from its saved
checkpoint on the most recent `config.retrain.window_size` bars:

  1. Refresh the local intraday archive and load it.
  2. Skip unless at least `min_new_bars` bars arrived since the last run
     (override with force=True).
  3. Take the last `window_size` feature rows; split train/validation/test.
  4. Fine-tune each agent for `retrain_timesteps` steps, keeping the
     normalization stats the models were originally trained with.
  5. Re-weight the ensemble from validation Sharpe ratios and backtest on the
     test slice; persist weights, results and retrain state.

CLI:  python src/retrain.py [--ticker ^NSEI] [--force] [--timesteps 20000]
                            [--agents ppo dqn] [--window 3000]
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config  # noqa: E402
from env import NormStats, StockTradingEnv  # noqa: E402
from logger import get_logger  # noqa: E402

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# RETRAIN STATE — last trained bar per ticker
# ─────────────────────────────────────────────────────────────────────────────

class RetrainState:
    """Persists the timestamp of the last bar used for training, per ticker."""

    def __init__(self, state_file: str = None):
        self.state_file = state_file or config.retrain.state_file
        os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        self._state: Dict = self._load()

    def get_last_bar_time(self, ticker: str) -> Optional[str]:
        return self._state.get(ticker, {}).get("last_bar_time")

    def get_last_trained_time(self, ticker: str) -> Optional[str]:
        return self._state.get(ticker, {}).get("last_trained_at")

    def new_bar_count(self, ticker: str, index: pd.DatetimeIndex) -> int:
        last = self.get_last_bar_time(ticker)
        if not last:
            return len(index)
        return int((index > pd.Timestamp(last)).sum())

    def update(self, ticker: str, last_bar_time: str, metrics: Dict = None):
        self._state[ticker] = {
            "last_bar_time": last_bar_time,
            "last_trained_at": datetime.now().isoformat(timespec="seconds"),
            "metrics": metrics or {},
        }
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save retrain state: {e}")

    def _load(self) -> Dict:
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# SLIDING WINDOW RETRAINER
# ─────────────────────────────────────────────────────────────────────────────

class SlidingWindowRetrainer:

    def __init__(self):
        self.cfg = config.retrain
        self.state = RetrainState()

    def run(
        self,
        ticker: str = None,
        force: bool = False,
        timesteps: int = None,
        agents: List[str] = None,
        refresh: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        from train_all import chronological_split, evaluate_and_save, make_train_env, prepare_data

        ticker = ticker or config.data.default_ticker
        timesteps = timesteps or self.cfg.retrain_timesteps
        agents = agents or list(self.cfg.retrain_agents)
        start = time.time()

        def progress(step: int, msg: str):
            logger.info(f"[Retrain {step}/5] {msg}")
            if progress_callback:
                progress_callback(step, 5, msg)

        logger.info("=" * 60)
        logger.info(f"SLIDING WINDOW RETRAIN: {ticker} | steps={timesteps} | agents={agents}")
        logger.info("=" * 60)

        # ── 1. Data ────────────────────────────────────────────────────
        progress(1, "Loading market data")
        try:
            df = prepare_data(ticker, refresh=refresh)
        except Exception as e:
            return {"success": False, "error": f"Data load failed: {e}"}

        new_bars = self.state.new_bar_count(ticker, df.index)
        if not force and new_bars < self.cfg.min_new_bars:
            return {
                "success": False,
                "error": f"Only {new_bars} new bars since last training "
                         f"(need {self.cfg.min_new_bars}; use force to override)",
                "new_bars": new_bars,
            }

        # ── 2. Sliding window ──────────────────────────────────────────
        progress(2, "Applying sliding window")
        window = self.cfg.window_size
        if window > 0 and len(df) > window:
            df = df.iloc[-window:]
        train_df, val_df, test_df = chronological_split(df)

        norm = NormStats.load()
        if norm is None:
            norm = NormStats.from_df(train_df)
            norm.save()
            logger.info("No saved normalization stats; fitted on this window.")
        train_env = make_train_env(train_df, norm)

        # ── 3. Fine-tune agents ────────────────────────────────────────
        progress(3, f"Fine-tuning {len(agents)} agents")
        trained, training_results = {}, {}
        for name in agents:
            t0 = time.time()
            try:
                trained[name] = self._retrain_agent(name, train_env, timesteps)
                training_results[name] = {"status": "success",
                                          "elapsed_sec": round(time.time() - t0, 1)}
                logger.info(f"  [OK] {name} fine-tuned in {time.time() - t0:.0f}s")
            except Exception as e:
                logger.error(f"  [FAIL] {name}: {e}", exc_info=True)
                training_results[name] = {"status": "failed", "error": str(e)}

        if not trained:
            return {"success": False, "error": "All agents failed to retrain",
                    "training_results": training_results}

        # ── 4. Validate, weight, backtest ──────────────────────────────
        progress(4, "Re-weighting ensemble and backtesting")
        all_models = self._with_untouched_models(trained, train_env)
        results = evaluate_and_save(
            val_df, test_df, norm, all_models,
            update_weights=self.cfg.update_weights_after_retrain,
            meta={"ticker": ticker, "mode": "retrain", "timesteps": timesteps,
                  "train_bars": len(train_df)},
        )
        metrics = {k: {"total_return": v["total_return"], "sharpe_ratio": v["sharpe_ratio"],
                       "max_drawdown": v["max_drawdown"], "trade_count": v["trade_count"]}
                   for k, v in results.items()}

        # ── 5. Persist ─────────────────────────────────────────────────
        progress(5, "Saving retrain summary")
        summary = {
            "success": True,
            "ticker": ticker,
            "retrained_at": datetime.now().isoformat(timespec="seconds"),
            "agents_trained": list(trained),
            "training_results": training_results,
            "backtest_metrics": metrics,
            "elapsed_sec": round(time.time() - start, 1),
            "new_bars": new_bars,
            "window_used": len(df),
        }
        with open(self.cfg.summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        self.state.update(ticker, str(df.index.max()), metrics)
        logger.info(f"RETRAIN COMPLETE in {summary['elapsed_sec']:.0f}s | agents={list(trained)}")
        return summary

    # ------------------------------------------------------------------

    def _retrain_agent(self, name: str, env: StockTradingEnv, timesteps: int):
        """Fine-tune from the checkpoint; train from scratch if it's missing/incompatible."""
        from train_all import train_agent

        if name == "ddqn":
            return self._retrain_ddqn(env, timesteps)
        try:
            return train_agent(name, env, timesteps, finetune=True)
        except ValueError as e:
            # e.g. "Observation spaces do not match" for models from an older feature set
            logger.warning(f"  {name}: checkpoint incompatible ({e}); training from scratch")
            return train_agent(name, env, timesteps, finetune=False)

    @staticmethod
    def _retrain_ddqn(env: StockTradingEnv, timesteps: int):
        from train_dqn import DoubleDQNAgent, run_ddqn_loop, save_ddqn, train_ddqn

        path = os.path.join(config.train.models_dir, "ddqn_stock.pt")
        if os.path.exists(path):
            agent = DoubleDQNAgent.load(path, total_timesteps=timesteps)
            if agent.state_dim == env.observation_space.shape[0]:
                logger.info("  Fine-tuning DDQN from checkpoint")
                episodes = run_ddqn_loop(agent, env, timesteps, label="DDQN fine-tune")
                save_ddqn(agent, path, episodes)
                return agent
            logger.warning("  DDQN checkpoint has a different state size; training from scratch")
        return train_ddqn(env, timesteps, path)

    @staticmethod
    def _with_untouched_models(trained: Dict[str, Any], env: StockTradingEnv) -> Dict[str, Any]:
        """Add agents that were not retrained this run, so weights cover all of them."""
        from ensemble import load_all_models

        models = {k: v for k, v in load_all_models(env).items() if k not in trained}
        models.update(trained)
        return models


# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND JOB (used by the dashboard)
# ─────────────────────────────────────────────────────────────────────────────

class RetrainJob:
    """Runs one retrain at a time in a background thread; safe to poll from the UI."""

    def __init__(self):
        self._lock = threading.Lock()
        self.running = False
        self.progress = ""
        self.result: Optional[Dict[str, Any]] = None
        self.on_success: Optional[Callable[[], None]] = None

    def start(self, **kwargs) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running, self.result, self.progress = True, None, "Starting..."
        threading.Thread(target=self._run, kwargs=kwargs, daemon=True, name="retrain").start()
        return True

    def _run(self, **kwargs):
        def cb(step, total, msg):
            self.progress = f"{step}/{total} {msg}"

        try:
            result = SlidingWindowRetrainer().run(progress_callback=cb, **kwargs)
            if result.get("success") and self.on_success:
                self.on_success()
        except Exception as e:
            logger.error(f"Retrain job crashed: {e}", exc_info=True)
            result = {"success": False, "error": str(e)}
        with self._lock:
            self.result, self.running, self.progress = result, False, ""


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sliding-window end-of-day retraining")
    parser.add_argument("--ticker", default=config.data.default_ticker)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--agents", nargs="+", default=None, choices=["ppo", "dqn", "ddqn", "a2c"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--window", type=int, default=None, help="Override window_size")
    parser.add_argument("--offline", action="store_true", help="Use the local archive only")
    args = parser.parse_args()

    if args.window:
        config.retrain.window_size = args.window

    result = SlidingWindowRetrainer().run(
        ticker=args.ticker, force=args.force, timesteps=args.timesteps,
        agents=args.agents, refresh=not args.offline,
    )
    print("=" * 60)
    if result.get("success"):
        print(f"RETRAIN COMPLETE | agents={result['agents_trained']} | "
              f"window={result['window_used']} bars | {result['elapsed_sec']:.0f}s")
        for name, m in result["backtest_metrics"].items():
            print(f"  {name:9s} return={m['total_return']:+.2%}  sharpe={m['sharpe_ratio']:.2f}")
    else:
        print(f"RETRAIN SKIPPED/FAILED: {result.get('error')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
