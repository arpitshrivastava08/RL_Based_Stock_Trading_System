"""
backtest.py — Evaluate agents on held-out data against a Buy & Hold baseline.

Metrics are computed on the equity curve resampled to one point per trading
day (config.data.bars_per_day bars), so Sharpe / Sortino / volatility are
annualized with the usual sqrt(252).
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import config
from env import HOLD, SELL, StockTradingEnv, compute_sharpe_from_returns
from logger import get_logger

logger = get_logger(__name__)

# Keys persisted to backtest_results.json for every strategy.
SUMMARY_KEYS = [
    "total_return", "sharpe_ratio", "sortino_ratio", "max_drawdown",
    "calmar_ratio", "win_rate", "profit_factor", "trade_count",
    "exposure", "final_portfolio",
]


class Backtester:

    def __init__(self, env: StockTradingEnv):
        self.env = env

    # ------------------------------------------------------------------
    # RUNNERS
    # ------------------------------------------------------------------

    def run(self, agent, label: str = "Agent", deterministic: bool = True) -> Dict[str, Any]:
        """Run one full pass over the env's data with `agent` choosing actions."""
        obs, _ = self.env.reset()
        done = False
        portfolio_values = [self.env.initial_balance]
        in_market = []

        while not done:
            # SB3 models return (action, state); the ensemble returns
            # (action, confidence, breakdown) — the action is always first.
            action = agent.predict(obs, deterministic=deterministic)[0]
            action = int(np.clip(int(np.asarray(action).flatten()[0]), HOLD, SELL))
            obs, _, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            portfolio_values.append(info["portfolio_value"])
            in_market.append(info["shares_held"] > 0)

        metrics = self._compute_metrics(portfolio_values)
        trips = self.env.round_trips()
        metrics["trade_count"] = int(self.env.trade_count)
        metrics["win_rate"] = (
            float(sum(t["return"] > 0 for t in trips) / len(trips)) if trips else 0.0
        )
        metrics["exposure"] = float(np.mean(in_market)) if in_market else 0.0
        metrics["label"] = label
        metrics["portfolio_history"] = portfolio_values

        logger.info(
            f"Backtest [{label}] | Return: {metrics['total_return']:+.2%} | "
            f"Sharpe: {metrics['sharpe_ratio']:.2f} | MaxDD: {metrics['max_drawdown']:.2%} | "
            f"Trades: {metrics['trade_count']} | Exposure: {metrics['exposure']:.0%}"
        )
        return metrics

    def run_buy_and_hold(self) -> Dict[str, Any]:
        """Buy everything on the first bar (paying costs) and hold to the end."""
        prices = self.env.df["Close"].to_numpy(dtype=float)
        initial = self.env.initial_balance
        cost = config.env.transaction_cost
        shares = initial / (prices[0] * (1 + cost))
        portfolio_values = (shares * prices).tolist()
        portfolio_values[-1] *= (1 - cost)          # exit cost on the last bar
        portfolio_values = [initial] + portfolio_values[1:]

        metrics = self._compute_metrics(portfolio_values)
        final_return = prices[-1] / prices[0] * (1 - cost) / (1 + cost) - 1
        metrics.update({
            "trade_count": 2,
            "win_rate": 1.0 if final_return > 0 else 0.0,
            "exposure": 1.0,
            "label": "Buy & Hold",
            "portfolio_history": portfolio_values,
        })
        logger.info(
            f"Backtest [Buy&Hold] | Return: {metrics['total_return']:+.2%} | "
            f"Sharpe: {metrics['sharpe_ratio']:.2f} | MaxDD: {metrics['max_drawdown']:.2%}"
        )
        return metrics

    # ------------------------------------------------------------------
    # COMPARISON / EXPORT
    # ------------------------------------------------------------------

    def run_all(self, agents: Dict[str, Any], include_buy_hold: bool = True) -> Dict[str, Dict]:
        """Run every agent once (plus the baseline). Returns name -> metrics."""
        results = {}
        if include_buy_hold:
            results["buy_hold"] = self.run_buy_and_hold()
        for name, agent in agents.items():
            results[name] = self.run(agent, label=name)
        return results

    @staticmethod
    def comparison_table(results: Dict[str, Dict]) -> pd.DataFrame:
        rows = []
        for name, r in results.items():
            rows.append({
                "Strategy": "Buy & Hold" if name == "buy_hold" else name.upper(),
                "Total Return": f"{r['total_return']:+.2%}",
                "Sharpe": f"{r['sharpe_ratio']:.2f}",
                "Max Drawdown": f"{r['max_drawdown']:.2%}",
                "Win Rate": f"{r['win_rate']:.0%}",
                "Trades": r["trade_count"],
                "Exposure": f"{r.get('exposure', 0):.0%}",
                "_sharpe": r["sharpe_ratio"],
            })
        df = pd.DataFrame(rows).sort_values("_sharpe", ascending=False)
        return df.drop(columns=["_sharpe"])

    def compare(self, agents: Dict[str, Any], include_buy_hold: bool = True) -> pd.DataFrame:
        return self.comparison_table(self.run_all(agents, include_buy_hold))

    @staticmethod
    def export(
        results: Dict[str, Dict],
        save_path: str = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict]:
        """Persist the summary metrics (no equity curves) as JSON."""
        save_path = save_path or config.backtest.results_file
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        summary = {
            name: {k: _json_safe(r.get(k, 0.0)) for k in SUMMARY_KEYS}
            for name, r in results.items()
        }
        payload = {"updated_at": datetime.now().isoformat(timespec="seconds")}
        payload.update(meta or {})
        payload["strategies"] = summary
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Backtest results exported to {save_path}")
        return summary

    def compare_and_export(
        self,
        agents: Dict[str, Any],
        save_path: str = None,
        include_buy_hold: bool = True,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict]:
        return self.export(self.run_all(agents, include_buy_hold), save_path, meta)

    # ------------------------------------------------------------------
    # METRICS
    # ------------------------------------------------------------------

    @staticmethod
    def _daily_portfolio_values(portfolio_values: List[float]) -> np.ndarray:
        """Sample the intraday equity curve once per trading day (+ final value)."""
        pv = np.asarray(portfolio_values, dtype=float)
        step = config.data.bars_per_day
        daily = pv[::step]
        if (len(pv) - 1) % step != 0:
            daily = np.append(daily, pv[-1])
        return daily

    @staticmethod
    def _compute_metrics(portfolio_values: List[float]) -> Dict[str, Any]:
        pv = np.asarray(portfolio_values, dtype=float)
        if len(pv) < 2:
            return {k: 0.0 for k in SUMMARY_KEYS}

        daily_pv = Backtester._daily_portfolio_values(pv)
        daily_returns = np.diff(daily_pv) / daily_pv[:-1]
        ppy = config.data.trading_days_per_year

        total_return = float(pv[-1] / pv[0] - 1)
        sharpe = compute_sharpe_from_returns(daily_returns, ppy)

        rf_daily = (1 + config.backtest.risk_free_rate) ** (1 / ppy) - 1
        excess = daily_returns - rf_daily
        downside = np.minimum(excess, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside ** 2))) if len(downside) else 0.0
        sortino = (
            float(excess.mean() / downside_dev * np.sqrt(ppy))
            if downside_dev > 1e-12 and daily_returns.std() > 1e-12 else 0.0
        )

        peak = np.maximum.accumulate(pv)
        max_drawdown = float(((pv - peak) / peak).min())
        calmar = float(total_return / abs(max_drawdown)) if max_drawdown < -1e-9 else 0.0

        gains = daily_returns[daily_returns > 0].sum()
        losses = -daily_returns[daily_returns < 0].sum()
        profit_factor = float(gains / losses) if losses > 1e-12 else 0.0

        return {
            "total_return": total_return,
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "max_drawdown": max_drawdown,
            "profit_factor": profit_factor,
            "final_portfolio": float(pv[-1]),
            "volatility": float(daily_returns.std() * np.sqrt(ppy)) if len(daily_returns) > 1 else 0.0,
            "n_days": int(len(daily_returns)),
        }


def _json_safe(v):
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return v if np.isfinite(v) else 0.0
    if isinstance(v, (np.integer,)):
        return int(v)
    return v
