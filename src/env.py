"""
env.py — Custom Gymnasium environment for single-asset intraday trading.

State vector (STATE_DIM = 15):
    [12 scale-free market features (z-scored with *training* statistics),
     position_flag (1 if holding, else 0),
     unrealized P&L of the open position (×10, clipped to [-1, 1]),
     sentiment score in [-1, 1]]

The same `build_observation` function is used during training, backtesting
and live prediction, and the normalization statistics are saved next to the
models (models/obs_norm.json), so the agents always see identically scaled
inputs.
"""

import json
import os
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from config import config
from features import FEATURE_COLUMNS, STATE_DIM
from logger import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# ACTION CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
HOLD = 0
BUY = 1
SELL = 2
ACTION_NAMES = {HOLD: "HOLD", BUY: "BUY", SELL: "SELL"}

_EPS = 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# METRIC HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def compute_sharpe_from_returns(
    returns: np.ndarray,
    periods_per_year: int = 252,
) -> float:
    """
    Annualized Sharpe ratio of a series of per-period returns.

    Returns 0.0 when the strategy has (almost) no variance — e.g. it never
    traded. The previous implementation subtracted the risk-free rate first,
    so a flat equity curve produced a near-zero std of a constant series and
    Sharpe ratios of about -3.6 million.
    """
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2 or float(returns.std()) < 1e-12:
        return 0.0
    rf = (1 + config.backtest.risk_free_rate) ** (1 / periods_per_year) - 1
    excess = returns - rf
    return float(excess.mean() / returns.std() * np.sqrt(periods_per_year))


# ─────────────────────────────────────────────────────────────────────────────
# OBSERVATION NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

class NormStats:
    """Mean/std of the market features, computed on training data only."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, columns: List[str] = None):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
        self.columns = list(columns or FEATURE_COLUMNS)

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> "NormStats":
        values = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        return cls(values.mean(axis=0), values.std(axis=0), FEATURE_COLUMNS)

    def save(self, path: str = None) -> str:
        path = path or config.train.norm_stats_file
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "columns": self.columns,
                "mean": self.mean.tolist(),
                "std": self.std.tolist(),
            }, f, indent=2)
        return path

    @classmethod
    def load(cls, path: str = None) -> Optional["NormStats"]:
        path = path or config.train.norm_stats_file
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if raw.get("columns") != FEATURE_COLUMNS:
                logger.warning(
                    f"Normalization stats at {path} were built for different "
                    "features; ignoring them (retrain the models)."
                )
                return None
            return cls(raw["mean"], raw["std"], raw["columns"])
        except Exception as e:
            logger.warning(f"Could not read normalization stats {path}: {e}")
            return None


def build_observation(
    market_features: np.ndarray,
    norm: NormStats,
    position_flag: float,
    unrealized_pnl: float,
    sentiment: float,
) -> np.ndarray:
    """Assemble the STATE_DIM observation vector (shared by train and live)."""
    market = (np.asarray(market_features, dtype=np.float32) - norm.mean) / norm.std
    market = np.clip(market, -10.0, 10.0)
    extra = np.array([
        float(position_flag),
        float(np.clip(unrealized_pnl * 10.0, -1.0, 1.0)),
        float(np.clip(sentiment, -1.0, 1.0)),
    ], dtype=np.float32)
    return np.concatenate([market, extra]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────

class StockTradingEnv(gym.Env):
    """
    Long-only, single-asset trading environment with fractional shares.

    Actions: 0 = HOLD, 1 = BUY (open a position if flat), 2 = SELL (close the
    position if holding). Invalid actions (BUY while holding, SELL while flat)
    behave like HOLD.

    Args:
        df: Feature-engineered DataFrame (output of FeatureEngineer.compute_all)
        sentiment_scores: Per-bar sentiment in [-1, 1] (defaults to 0.0)
        initial_balance: Starting cash
        norm_stats: Normalization statistics. Pass the *training* stats when
            building a test/live env to avoid look-ahead bias. If omitted they
            are computed from `df` (use this only for the training env).
        random_start: Start each episode at a random bar (training only)
        episode_length: Max steps per episode (None = until the data ends)
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        df: pd.DataFrame,
        sentiment_scores: Optional[List[float]] = None,
        initial_balance: float = None,
        norm_stats: Optional[NormStats] = None,
        random_start: bool = False,
        episode_length: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.cfg = config.env
        self.render_mode = render_mode

        # ── Data ──────────────────────────────────────────────────────
        self.df = df.reset_index(drop=True)
        self.n_steps = len(self.df)
        if self.n_steps < 2:
            raise ValueError("StockTradingEnv needs at least 2 rows of data")

        if sentiment_scores is None:
            self.sentiment_scores = np.zeros(self.n_steps, dtype=np.float32)
        else:
            if len(sentiment_scores) != self.n_steps:
                raise ValueError(
                    f"sentiment_scores length {len(sentiment_scores)} "
                    f"must match df length {self.n_steps}"
                )
            self.sentiment_scores = np.asarray(sentiment_scores, dtype=np.float32)

        self._prices = self.df["Close"].to_numpy(dtype=np.float64)
        self._features = self.df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        self.norm = norm_stats or NormStats.from_df(self.df)

        # ── Spaces ────────────────────────────────────────────────────
        self.state_dim = STATE_DIM
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32,
        )

        # ── Episode settings ──────────────────────────────────────────
        self.random_start = random_start
        self.episode_length = episode_length

        # ── Portfolio state ───────────────────────────────────────────
        self.initial_balance = float(initial_balance or self.cfg.initial_balance)
        self.balance: float = self.initial_balance
        self.shares_held: float = 0.0
        self.entry_price: float = 0.0
        self.start_step: int = 0
        self.end_step: int = self.n_steps - 1
        self.current_step: int = 0
        self.trade_count: int = 0
        self.portfolio_history: List[float] = []
        self.trade_log: List[dict] = []
        self._recent_returns: deque = deque(maxlen=self.cfg.reward_downside_window)

        logger.debug(
            f"StockTradingEnv | steps={self.n_steps} | "
            f"balance={self.initial_balance:.0f} | state_dim={self.state_dim} | "
            f"random_start={random_start} | episode_length={episode_length}"
        )

    # ------------------------------------------------------------------
    # GYMNASIUM API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        last = self.n_steps - 1
        length = self.episode_length or last
        length = max(1, min(length, last))
        if self.random_start and last > length:
            self.start_step = int(self.np_random.integers(0, last - length + 1))
        else:
            self.start_step = 0
        self.end_step = self.start_step + length

        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.entry_price = 0.0
        self.current_step = self.start_step
        self.trade_count = 0
        self.portfolio_history = [self.initial_balance]
        self.trade_log = []
        self._recent_returns.clear()

        return self._get_obs(), self._get_info()

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        action = int(np.asarray(action).flatten()[0]) if np.ndim(action) else int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        price = float(self._prices[self.current_step])
        prev_portfolio = self._portfolio_value(price)
        trade_made = False

        if action == BUY and self.shares_held <= _EPS:
            cost_per_share = price * (1 + self.cfg.transaction_cost)
            invest = self.balance * self.cfg.position_size_pct
            if invest > 0:
                shares = invest / cost_per_share
                self.shares_held = shares
                self.balance -= shares * cost_per_share
                self.entry_price = price
                trade_made = True
                self.trade_log.append({
                    "step": self.current_step, "action": "BUY",
                    "price": price, "shares": shares,
                })

        elif action == SELL and self.shares_held > _EPS:
            sold = self.shares_held
            self.balance += sold * price * (1 - self.cfg.transaction_cost)
            self.trade_log.append({
                "step": self.current_step, "action": "SELL",
                "price": price, "shares": sold,
                "entry_price": self.entry_price,
            })
            self.shares_held = 0.0
            self.entry_price = 0.0
            trade_made = True

        if trade_made:
            self.trade_count += 1

        # ── Advance ───────────────────────────────────────────────────
        self.current_step += 1
        terminated = self.current_step >= self.end_step
        truncated = False

        next_price = float(self._prices[self.current_step])
        new_portfolio = self._portfolio_value(next_price)

        reward = self._risk_aware_reward(prev_portfolio, new_portfolio, price, next_price)
        # Penalize only the *extra* trades, so the penalty is tied to the
        # action that caused it rather than becoming a constant bias.
        if trade_made and self.trade_count > self.cfg.max_trades_per_episode:
            reward -= self.cfg.overtrading_penalty

        self.portfolio_history.append(new_portfolio)

        info = self._get_info()
        info["trade_made"] = trade_made
        info["action_name"] = ACTION_NAMES[action]
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self) -> Optional[str]:
        price = float(self._prices[self.current_step])
        pv = self._portfolio_value(price)
        pnl_pct = (pv / self.initial_balance - 1) * 100
        msg = (
            f"Step {self.current_step:5d}/{self.end_step} | Price: {price:9.2f} | "
            f"Cash: {self.balance:10.2f} | Shares: {self.shares_held:.4f} | "
            f"Portfolio: {pv:10.2f} | P&L: {pnl_pct:+.2f}%"
        )
        if self.render_mode == "human":
            print(msg)
        return msg

    def close(self):
        pass

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        step = min(self.current_step, self.n_steps - 1)
        price = float(self._prices[step])
        holding = self.shares_held > _EPS
        upnl = (price / self.entry_price - 1.0) if holding and self.entry_price > 0 else 0.0
        return build_observation(
            self._features[step], self.norm,
            position_flag=1.0 if holding else 0.0,
            unrealized_pnl=upnl,
            sentiment=float(self.sentiment_scores[step]),
        )

    def _portfolio_value(self, price: float) -> float:
        return self.balance + self.shares_held * price

    def _risk_aware_reward(
        self,
        prev_portfolio: float,
        new_portfolio: float,
        price: float,
        next_price: float,
    ) -> float:
        """
        Composite step reward inspired by Srivastava et al. (arXiv:2506.04358):
        balances return, downside risk, alpha vs. buy-and-hold, and a
        Treynor-style return-per-exposure term.
        """
        step_return = (new_portfolio - prev_portfolio) / (prev_portfolio + _EPS)
        bench_return = (next_price - price) / (price + _EPS)
        self._recent_returns.append(step_return)

        window = np.fromiter(self._recent_returns, dtype=float)
        semivariance = float(np.mean(np.square(np.minimum(0.0, window))))
        if self.cfg.reward_downside_mode == "deviation":
            downside = float(np.sqrt(semivariance))
        else:
            # Semivariance is second-order in returns, like the variance term
            # of a mean-variance utility. Downside *deviation* (first order)
            # is ~50x the 5-minute drift and makes "never invest" optimal.
            downside = semivariance

        alpha = step_return - bench_return
        exposure = max(self.shares_held * price / (prev_portfolio + _EPS), 0.05)
        treynor = step_return / exposure

        composite = (
            self.cfg.reward_w_return * step_return
            - self.cfg.reward_w_downside * downside
            + self.cfg.reward_w_alpha * alpha
            + self.cfg.reward_w_treynor * treynor * 0.01
        )
        return composite * self.cfg.reward_scaling

    def _get_info(self) -> dict:
        price = float(self._prices[min(self.current_step, self.n_steps - 1)])
        return {
            "step": self.current_step,
            "price": price,
            "balance": self.balance,
            "shares_held": self.shares_held,
            "portfolio_value": self._portfolio_value(price),
            "trade_count": self.trade_count,
        }

    # ------------------------------------------------------------------
    # PORTFOLIO METRICS
    # ------------------------------------------------------------------

    def round_trips(self) -> List[Dict[str, Any]]:
        """Closed trades as (entry, exit, net return incl. costs)."""
        cost = self.cfg.transaction_cost
        trips = []
        for t in self.trade_log:
            if t["action"] == "SELL" and t.get("entry_price"):
                gross = t["price"] / t["entry_price"]
                net = gross * (1 - cost) / (1 + cost) - 1
                trips.append({"entry": t["entry_price"], "exit": t["price"], "return": net})
        return trips

    def compute_metrics(self) -> dict:
        """Episode metrics: total return, Sharpe, max drawdown, win rate, trades."""
        if len(self.portfolio_history) < 2:
            return {}

        pv = np.asarray(self.portfolio_history, dtype=float)
        returns = np.diff(pv) / pv[:-1]
        peak = np.maximum.accumulate(pv)
        trips = self.round_trips()
        wins = sum(1 for t in trips if t["return"] > 0)

        return {
            "total_return": float(pv[-1] / pv[0] - 1),
            "sharpe_ratio": compute_sharpe_from_returns(returns, config.data.bars_per_year),
            "max_drawdown": float(((pv - peak) / peak).min()),
            "win_rate": float(wins / len(trips)) if trips else 0.0,
            "trade_count": self.trade_count,
            "final_portfolio": float(pv[-1]),
        }
