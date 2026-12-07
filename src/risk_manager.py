"""
risk_manager.py — Rule-based guardrails applied to every ensemble decision.

Checks, in order:
  1. Max drawdown     — once the portfolio falls max_drawdown_pct below its
                        peak, trading halts; an open position is liquidated.
  2. Stop-loss        — an open position down stop_loss_pct from entry is sold.
  3. Sentiment gate   — new BUYs are blocked when news sentiment is very negative.
  4. Position cap     — a BUY may not take the position above max_position_pct.
  5. Overtrading      — at most max_trades_per_day executed trades per day.

Only *actionable* signals are counted as trades: BUY while already holding
and SELL while flat change nothing, so they pass through untouched.
"""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from typing import List, Tuple

from config import config
from env import ACTION_NAMES, BUY, HOLD, SELL
from logger import get_logger

logger = get_logger(__name__)

_EPS = 1e-9


class RiskSignal(Enum):
    OK = "OK"
    STOP_LOSS = "STOP_LOSS"
    MAX_DRAWDOWN = "MAX_DRAWDOWN"
    POSITION_CAP = "POSITION_CAP"
    OVERTRADING = "OVERTRADING"
    SENTIMENT = "SENTIMENT"


@dataclass
class PortfolioState:
    cash_balance: float
    shares_held: float
    current_price: float
    entry_price: float = 0.0
    peak_portfolio: float = 0.0
    sentiment: float = 0.0

    @property
    def portfolio_value(self) -> float:
        return self.cash_balance + self.shares_held * self.current_price

    @property
    def position_value(self) -> float:
        return self.shares_held * self.current_price

    @property
    def position_pct(self) -> float:
        pv = self.portfolio_value
        return self.position_value / pv if pv > 0 else 0.0

    @property
    def is_holding(self) -> bool:
        return self.shares_held > _EPS


class RiskManager:

    def __init__(self):
        self.cfg = config.risk
        self.peak_portfolio: float = 0.0
        self.trades_today: int = 0
        self.trading_halted: bool = False
        self.session_date: str = date.today().isoformat()
        self.intervention_log: List[dict] = []

        logger.info(
            f"RiskManager | stop_loss={self.cfg.stop_loss_pct:.0%} | "
            f"max_drawdown={self.cfg.max_drawdown_pct:.0%} | "
            f"max_position={self.cfg.max_position_pct:.0%} | "
            f"max_trades/day={self.cfg.max_trades_per_day} | "
            f"sentiment_veto<={self.cfg.sentiment_veto_threshold:+.2f}"
        )

    def reset(self, initial_portfolio_value: float = None):
        self.peak_portfolio = float(initial_portfolio_value or config.env.initial_balance)
        self.trades_today = 0
        self.trading_halted = False
        self.intervention_log = []
        self.session_date = date.today().isoformat()

    # ------------------------------------------------------------------

    def apply(self, recommended_action: int, state: PortfolioState) -> Tuple[int, RiskSignal, str]:
        """
        Return (approved_action, signal, reason) for an ensemble recommendation.

        The caller is responsible for executing the approved action; an
        approved BUY/SELL that is actionable is counted towards today's trades.
        """
        today = date.today().isoformat()
        if self.session_date != today:
            self.session_date = today
            self.trades_today = 0

        self.peak_portfolio = max(self.peak_portfolio, state.peak_portfolio, state.portfolio_value)

        # ── 1. Drawdown halt ───────────────────────────────────────────
        drawdown = (
            (self.peak_portfolio - state.portfolio_value) / self.peak_portfolio
            if self.peak_portfolio > 0 else 0.0
        )
        if drawdown >= self.cfg.max_drawdown_pct and not self.trading_halted:
            self.trading_halted = True
            logger.warning(f"Trading halted: drawdown {drawdown:.1%}")
        if self.trading_halted:
            # Liquidate instead of freezing inside a losing position.
            override = SELL if state.is_holding else HOLD
            return self._veto(recommended_action, override, RiskSignal.MAX_DRAWDOWN,
                              f"Trading halted: drawdown {drawdown:.1%} "
                              f"(limit {self.cfg.max_drawdown_pct:.0%})")

        # ── 2. Stop-loss ───────────────────────────────────────────────
        if state.is_holding and state.entry_price > 0:
            loss_pct = (state.entry_price - state.current_price) / state.entry_price
            if loss_pct >= self.cfg.stop_loss_pct and recommended_action != SELL:
                self.trades_today += 1
                return self._veto(recommended_action, SELL, RiskSignal.STOP_LOSS,
                                  f"Stop-loss: position down {loss_pct:.1%}")

        actionable = (
            (recommended_action == BUY and not state.is_holding)
            or (recommended_action == SELL and state.is_holding)
        )
        if not actionable:
            return recommended_action, RiskSignal.OK, "OK"

        if recommended_action == BUY:
            # ── 3. Sentiment gate ──────────────────────────────────────
            if state.sentiment <= self.cfg.sentiment_veto_threshold:
                return self._veto(BUY, HOLD, RiskSignal.SENTIMENT,
                                  f"News sentiment {state.sentiment:+.2f} below "
                                  f"{self.cfg.sentiment_veto_threshold:+.2f}")
            # ── 4. Position cap (current position is already at the cap) ─
            if state.position_pct >= self.cfg.max_position_pct - 1e-6:
                return self._veto(BUY, HOLD, RiskSignal.POSITION_CAP,
                                  f"Position {state.position_pct:.1%} already at cap "
                                  f"{self.cfg.max_position_pct:.0%}")

        # ── 5. Overtrading ─────────────────────────────────────────────
        if self.trades_today >= self.cfg.max_trades_per_day:
            return self._veto(recommended_action, HOLD, RiskSignal.OVERTRADING,
                              f"Daily trade limit reached ({self.cfg.max_trades_per_day})")

        self.trades_today += 1
        return recommended_action, RiskSignal.OK, "OK"

    def position_size(self, state: PortfolioState) -> float:
        """Cash to deploy on an approved BUY: up to max_position_pct of the portfolio."""
        target = state.portfolio_value * self.cfg.max_position_pct - state.position_value
        return max(0.0, min(state.cash_balance, target))

    # ------------------------------------------------------------------

    def get_summary(self) -> dict:
        return {
            "trading_halted": self.trading_halted,
            "trades_today": self.trades_today,
            "peak_portfolio": round(self.peak_portfolio, 2),
            "interventions_count": len(self.intervention_log),
            "intervention_types": sorted({i["signal"] for i in self.intervention_log}),
        }

    def _veto(self, original: int, override: int, signal: RiskSignal, reason: str):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "original": ACTION_NAMES.get(original, str(original)),
            "override": ACTION_NAMES.get(override, str(override)),
            "signal": signal.value,
            "reason": reason,
        }
        self.intervention_log.append(entry)
        self.intervention_log = self.intervention_log[-500:]
        logger.warning(f"RISK OVERRIDE: {entry['original']} -> {entry['override']} | {reason}")
        return override, signal, reason
