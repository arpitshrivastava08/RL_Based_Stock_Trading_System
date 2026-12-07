"""
predictor.py — Live 5-minute prediction engine with a paper-trading portfolio.

One LivePredictor exists per ticker. Each cycle it:
  1. computes features on the latest bars,
  2. builds the observation exactly like the training env (same normalization
     stats, current position flag / unrealized P&L, sentiment),
  3. asks the ensemble for a vote,
  4. passes the vote through the risk manager,
  5. executes the approved action on a paper portfolio,
  6. appends a PredictionResult to data/predictions_<TICKER>.json.

The paper portfolio is restored from the last log record on restart.
"""

import json
import os
import threading
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import config
from env import ACTION_NAMES, BUY, HOLD, SELL, NormStats, StockTradingEnv, build_observation
from features import FEATURE_COLUMNS, FeatureEngineer
from logger import get_logger
from risk_manager import PortfolioState, RiskManager
from sentiment import SentimentAnalyzer

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    """Output of one prediction cycle (persisted and shown in the dashboard)."""
    timestamp: str
    ticker: str
    current_price: float
    final_action: int
    action_name: str
    confidence: float
    sentiment_score: float
    risk_signal: str
    risk_reason: str
    agent_votes: Dict
    vote_scores: Dict
    obs: List[float]
    n_bars: int
    bar_time: str = ""
    ensemble_action: str = ""
    executed: bool = False
    cash_balance: float = 0.0
    shares_held: float = 0.0
    entry_price: float = 0.0
    portfolio_value: float = 0.0
    peak_portfolio: float = 0.0


_RESULT_FIELDS = {f.name for f in fields(PredictionResult)}


def prediction_log_path(ticker: str) -> str:
    safe = ticker.replace("^", "IDX_").replace(".", "_").replace("&", "_")
    return os.path.join(config.live.prediction_log_dir, f"predictions_{safe}.json")


class LivePredictor:

    def __init__(self, ticker: str = None, initial_balance: float = None):
        self.ticker = ticker or config.data.default_ticker
        self.initial_balance = float(initial_balance or config.env.initial_balance)
        self.fe = FeatureEngineer()
        self.sentiment = SentimentAnalyzer()
        self.risk_mgr = RiskManager()
        self.risk_mgr.reset(self.initial_balance)

        self._lock = threading.RLock()
        self._ensemble = None
        self._models: Dict[str, Any] = {}
        self._models_loaded = False
        self._norm: Optional[NormStats] = None

        self._cash_balance = self.initial_balance
        self._shares_held = 0.0
        self._entry_price = 0.0
        self._peak_portfolio = self.initial_balance

        self._history: List[PredictionResult] = []
        self._log_file = prediction_log_path(self.ticker)
        os.makedirs(os.path.dirname(self._log_file), exist_ok=True)
        self._load_history()

        logger.info(f"LivePredictor[{self.ticker}] ready | log={self._log_file}")

    # ------------------------------------------------------------------
    # MODELS
    # ------------------------------------------------------------------

    @property
    def models_loaded(self) -> bool:
        return self._models_loaded

    @property
    def model_names(self) -> List[str]:
        return list(self._models)

    def load_models(self) -> bool:
        from ensemble import EnsembleEngine, load_all_models

        with self._lock:
            try:
                self._norm = NormStats.load()
                if self._norm is None:
                    logger.warning(
                        "No normalization stats found (models/obs_norm.json); "
                        "live inputs will be normalized on the live window."
                    )
                dummy_env = StockTradingEnv(self._make_dummy_df(), norm_stats=self._norm)
                self._models = load_all_models(dummy_env)
                self._ensemble = EnsembleEngine(self._models) if self._models else None
                self._models_loaded = self._ensemble is not None
                if not self._models_loaded:
                    logger.warning("No models loaded; predictions will default to HOLD")
                return self._models_loaded
            except Exception as e:
                logger.error(f"Failed to load models: {e}", exc_info=True)
                self._models_loaded = False
                return False

    def reload_models(self) -> bool:
        logger.info("Reloading models...")
        with self._lock:
            self._models_loaded = False
            self._models = {}
            self._ensemble = None
        return self.load_models()

    # ------------------------------------------------------------------
    # PREDICTION
    # ------------------------------------------------------------------

    def on_new_data(self, ticker: str, raw_df: pd.DataFrame) -> Optional[PredictionResult]:
        return self.predict(raw_df)

    def predict(self, raw_df: pd.DataFrame) -> Optional[PredictionResult]:
        with self._lock:
            try:
                return self._predict(raw_df)
            except Exception as e:
                logger.error(f"[{self.ticker}] Prediction failed: {e}", exc_info=True)
                return None

    def _predict(self, raw_df: pd.DataFrame) -> Optional[PredictionResult]:
        df = self.fe.compute_all(raw_df)
        if len(df) < 2:
            logger.warning(f"[{self.ticker}] Not enough data for prediction ({len(df)} bars)")
            return None

        bar_time = str(df.index[-1])
        if self._history and self._history[-1].bar_time == bar_time:
            logger.info(f"[{self.ticker}] Bar {bar_time} already processed; skipping")
            return self._history[-1]

        sentiment_score = float(self.sentiment.get_score(self.ticker))
        current_price = float(df["Close"].iloc[-1])
        obs = self._build_obs(df, current_price, sentiment_score)

        if self._ensemble is not None:
            ens_action, confidence, breakdown = self._ensemble.predict(obs)
            agent_votes = breakdown["agent_votes"]
            vote_scores = breakdown["vote_scores"]
        else:
            ens_action, confidence = HOLD, 0.0
            agent_votes, vote_scores = {}, {"HOLD": 0.0, "BUY": 0.0, "SELL": 0.0}

        self._peak_portfolio = max(self._peak_portfolio, self._portfolio_value(current_price))
        state = PortfolioState(
            cash_balance=self._cash_balance,
            shares_held=self._shares_held,
            current_price=current_price,
            entry_price=self._entry_price,
            peak_portfolio=self._peak_portfolio,
            sentiment=sentiment_score,
        )
        action, risk_signal, risk_reason = self.risk_mgr.apply(ens_action, state)
        executed = self._execute(action, current_price, state)
        pv = self._portfolio_value(current_price)

        result = PredictionResult(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            ticker=self.ticker,
            current_price=current_price,
            final_action=action,
            action_name=ACTION_NAMES[action],
            confidence=float(confidence),
            sentiment_score=sentiment_score,
            risk_signal=risk_signal.value,
            risk_reason=risk_reason,
            agent_votes={
                k: {"action_name": v.get("action_name", "HOLD"), "weight": v.get("weight", 0.0)}
                for k, v in agent_votes.items()
            },
            vote_scores=vote_scores,
            obs=[round(float(x), 5) for x in obs],
            n_bars=len(df),
            bar_time=bar_time,
            ensemble_action=ACTION_NAMES[ens_action],
            executed=executed,
            cash_balance=round(self._cash_balance, 2),
            shares_held=self._shares_held,
            entry_price=self._entry_price,
            portfolio_value=round(pv, 2),
            peak_portfolio=round(self._peak_portfolio, 2),
        )
        self._history.append(result)
        self._history = self._history[-config.live.max_history:]
        self._save_history()

        logger.info(
            f"[{self.ticker}] {bar_time} | ensemble={result.ensemble_action} "
            f"-> {result.action_name}{' (executed)' if executed else ''} | "
            f"price={current_price:.2f} | conf={confidence:.0%} | "
            f"sentiment={sentiment_score:+.2f} | risk={result.risk_signal} | "
            f"portfolio={pv:,.0f}"
        )
        return result

    def _build_obs(self, df: pd.DataFrame, price: float, sentiment: float) -> np.ndarray:
        norm = self._norm or NormStats.from_df(df)
        holding = self._shares_held > 1e-9
        upnl = price / self._entry_price - 1.0 if holding and self._entry_price > 0 else 0.0
        return build_observation(
            df[FEATURE_COLUMNS].iloc[-1].to_numpy(dtype=np.float32),
            norm,
            position_flag=1.0 if holding else 0.0,
            unrealized_pnl=upnl,
            sentiment=sentiment,
        )

    def _execute(self, action: int, price: float, state: PortfolioState) -> bool:
        cost = config.env.transaction_cost
        if action == BUY and self._shares_held <= 1e-9:
            invest = self.risk_mgr.position_size(state)
            if invest <= 0:
                return False
            shares = invest / (price * (1 + cost))
            self._shares_held = shares
            self._cash_balance -= shares * price * (1 + cost)
            self._entry_price = price
            return True
        if action == SELL and self._shares_held > 1e-9:
            self._cash_balance += self._shares_held * price * (1 - cost)
            self._shares_held = 0.0
            self._entry_price = 0.0
            return True
        return False

    def _portfolio_value(self, price: float) -> float:
        return self._cash_balance + self._shares_held * price

    # ------------------------------------------------------------------
    # PAPER PORTFOLIO
    # ------------------------------------------------------------------

    def portfolio_snapshot(self, price: Optional[float] = None) -> Dict[str, float]:
        with self._lock:
            if price is None:
                price = self._history[-1].current_price if self._history else 0.0
            pv = self._portfolio_value(price)
            peak = max(self._peak_portfolio, pv)
            return {
                "cash": self._cash_balance,
                "shares": self._shares_held,
                "entry_price": self._entry_price,
                "position_value": self._shares_held * price,
                "portfolio_value": pv,
                "pnl": pv - self.initial_balance,
                "pnl_pct": pv / self.initial_balance - 1,
                "drawdown": (pv - peak) / peak if peak > 0 else 0.0,
                "trades": sum(1 for r in self._history if r.executed),
                "trading_halted": self.risk_mgr.trading_halted,
            }

    def reset_portfolio(self, clear_history: bool = False) -> None:
        with self._lock:
            self._cash_balance = self.initial_balance
            self._shares_held = 0.0
            self._entry_price = 0.0
            self._peak_portfolio = self.initial_balance
            self.risk_mgr.reset(self.initial_balance)
            if clear_history:
                self._history = []
                self._save_history()
        logger.info(f"[{self.ticker}] Paper portfolio reset")

    # ------------------------------------------------------------------
    # HISTORY
    # ------------------------------------------------------------------

    def _load_history(self) -> None:
        if not os.path.exists(self._log_file):
            return
        try:
            with open(self._log_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read prediction log {self._log_file}: {e}")
            return
        if not isinstance(raw, list):
            return

        loaded = []
        for item in raw:
            if isinstance(item, dict):
                try:
                    loaded.append(PredictionResult(**{k: v for k, v in item.items()
                                                      if k in _RESULT_FIELDS}))
                except TypeError:
                    continue
        self._history = loaded

        last = next((r for r in reversed(loaded) if r.portfolio_value > 0), None)
        if last is not None:
            self._cash_balance = last.cash_balance
            self._shares_held = last.shares_held
            self._entry_price = last.entry_price
            self._peak_portfolio = max(last.peak_portfolio, self.initial_balance)
            self.risk_mgr.peak_portfolio = self._peak_portfolio
        logger.info(f"Loaded {len(loaded)} historical predictions for {self.ticker}")

    def _save_history(self) -> None:
        tmp = self._log_file + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump([asdict(r) for r in self._history], f, indent=1)
            os.replace(tmp, self._log_file)
        except Exception as e:
            logger.warning(f"Failed to save prediction history: {e}")

    def get_latest(self) -> Optional[PredictionResult]:
        return self._history[-1] if self._history else None

    def get_history(self) -> List[PredictionResult]:
        return list(self._history)

    def get_history_df(self) -> pd.DataFrame:
        if not self._history:
            return pd.DataFrame()
        df = pd.DataFrame([asdict(r) for r in self._history])
        cols = ["bar_time", "current_price", "ensemble_action", "action_name", "executed",
                "confidence", "sentiment_score", "risk_signal", "risk_reason", "portfolio_value"]
        return df[[c for c in cols if c in df.columns]]

    # ------------------------------------------------------------------

    def _make_dummy_df(self, n_rows: int = 120) -> pd.DataFrame:
        """Small synthetic frame used only to give SB3 an env with the right spaces."""
        prices = 100 + np.sin(np.linspace(0, 6, n_rows)) * 2
        idx = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=n_rows, freq="5min")
        raw = pd.DataFrame({
            "Open": prices, "High": prices * 1.002, "Low": prices * 0.998,
            "Close": prices, "Volume": np.full(n_rows, 1e5),
        }, index=idx)
        return self.fe.compute_all(raw)


_predictors: Dict[str, LivePredictor] = {}
_predictors_lock = threading.Lock()


def get_predictor(ticker: str = None, load_models: bool = True) -> LivePredictor:
    """Process-wide LivePredictor per ticker."""
    ticker = ticker or config.data.default_ticker
    with _predictors_lock:
        predictor = _predictors.get(ticker)
        if predictor is None:
            predictor = _predictors[ticker] = LivePredictor(ticker)
    if load_models and not predictor.models_loaded:
        predictor.load_models()
    return predictor
