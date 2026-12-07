"""
config.py — Centralized configuration for the Intelligent Stock Trading System.

All tunable parameters live here. Every file path is resolved against the
project root, so the system behaves the same no matter which directory a
script is launched from (`streamlit run app.py`, `python src/train_all.py`, ...).
"""

import os
from dataclasses import dataclass, field
from typing import List

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Load NEWSAPI_KEY etc. from a local .env file when python-dotenv is present.
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
except ImportError:  # pragma: no cover - optional dependency
    pass


# ─────────────────────────────────────────────
# DATA CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class DataConfig:
    default_ticker: str = "^NSEI"
    default_symbols: List[str] = field(default_factory=lambda: [
        "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "WIPRO.NS"
    ])
    default_interval: str = "5m"
    # Yahoo Finance only serves ~60 days of 5-minute history.
    max_intraday_days: int = 60
    # NSE cash session 09:15-15:30 = 75 five-minute bars per day.
    bars_per_day: int = 75
    trading_days_per_year: int = 252
    csv_dir: str = DATA_DIR
    # Cached downloads younger than this are reused instead of calling Yahoo.
    cache_ttl_minutes: float = 5.0

    @property
    def bars_per_year(self) -> int:
        return self.bars_per_day * self.trading_days_per_year


# ─────────────────────────────────────────────
# FEATURE ENGINEERING CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class FeatureConfig:
    rsi_window: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    ema_short: int = 12
    ema_long: int = 26
    bb_window: int = 20
    bb_std: int = 2
    atr_window: int = 14


# ─────────────────────────────────────────────
# SENTIMENT ANALYSIS CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class SentimentConfig:
    model_name: str = "ProsusAI/finbert"
    newsapi_key: str = os.getenv("NEWSAPI_KEY", "")
    max_articles: int = 20
    refresh_minutes: int = 60
    cache_file: str = os.path.join(DATA_DIR, "sentiment_cache.json")


# ─────────────────────────────────────────────
# RL ENVIRONMENT CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class EnvConfig:
    initial_balance: float = 100_000.0
    transaction_cost: float = 0.001          # 0.1% per side
    # Fraction of cash deployed on a BUY inside the training environment.
    # The agent learns *when* to be in the market; live position sizing is
    # handled separately by the risk manager (risk.max_position_pct).
    position_size_pct: float = 1.0
    # Penalty applied on each trade beyond max_trades_per_episode.
    overtrading_penalty: float = 0.05
    max_trades_per_episode: int = 200
    # Rewards are step returns multiplied by this (100 → percent units),
    # keeping them in a range where neural-network updates are well scaled.
    reward_scaling: float = 100.0
    # Risk-aware composite reward weights (Srivastava et al., arXiv:2506.04358)
    reward_w_return: float = 0.40
    reward_w_downside: float = 20.0      # weight on downside semivariance
    # "semivariance" (mean of squared negative returns) or "deviation" (its sqrt)
    reward_downside_mode: str = "semivariance"
    reward_w_alpha: float = 0.20
    reward_w_treynor: float = 0.15
    reward_downside_window: int = 20
    # Training episodes start at a random bar and last this many steps
    # (≈20 trading days), which gives far more diverse experience than
    # replaying the whole history from bar 0 every episode.
    train_episode_length: int = 1_500


# ─────────────────────────────────────────────
# TRAINING CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class TrainConfig:
    timesteps: int = 100_000
    learning_rate: float = 3e-4
    batch_size: int = 64
    gamma: float = 0.995
    seed: int = 42
    models_dir: str = MODELS_DIR
    norm_stats_file: str = os.path.join(MODELS_DIR, "obs_norm.json")
    # Training uses random sentiment in [-1, 1] because no aligned historical
    # news archive exists; this keeps the policy robust to any live score.
    sentiment_augmentation: bool = True

    # DQN specific
    dqn_buffer_size: int = 50_000
    dqn_exploration_fraction: float = 0.2
    dqn_target_update_interval: int = 1_000

    # Double DQN specific
    ddqn_buffer_size: int = 50_000
    ddqn_tau: float = 0.005

    # PPO specific
    ppo_n_steps: int = 2_048
    ppo_n_epochs: int = 10
    ppo_clip_range: float = 0.2

    # A2C specific
    a2c_n_steps: int = 5


# ─────────────────────────────────────────────
# ENSEMBLE CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class EnsembleConfig:
    weights: dict = field(default_factory=lambda: {
        "ppo":  0.30,
        "dqn":  0.20,
        "ddqn": 0.20,
        "a2c":  0.30,
    })
    weights_file: str = os.path.join(MODELS_DIR, "ensemble_weights.json")
    # Floor so a temporarily weak agent is never fully silenced.
    min_weight: float = 0.05


# ─────────────────────────────────────────────
# RISK MANAGEMENT CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class RiskConfig:
    stop_loss_pct: float = 0.05
    max_drawdown_pct: float = 0.15
    max_position_pct: float = 0.10
    max_trades_per_day: int = 5
    # Block new BUYs when news sentiment is at or below this value.
    sentiment_veto_threshold: float = -0.5


# ─────────────────────────────────────────────
# BACKTESTING CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class BacktestConfig:
    # Chronological split: train | validation (ensemble weights) | test
    train_split: float = 0.70
    val_split: float = 0.10
    min_sharpe: float = 0.5
    target_sharpe: float = 1.0
    risk_free_rate: float = 0.06
    results_file: str = os.path.join(MODELS_DIR, "backtest_results.json")


# ─────────────────────────────────────────────
# LIVE PREDICTION CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class LiveConfig:
    prediction_interval_sec: int = 300
    prediction_log_dir: str = DATA_DIR
    # Keep at most this many records in each prediction log file.
    max_history: int = 2_000
    live_period: str = "60d"


# ─────────────────────────────────────────────
# SLIDING WINDOW RETRAINING CONFIGURATION
# ─────────────────────────────────────────────
@dataclass
class RetrainConfig:
    min_new_bars: int = 20
    window_size: int = 3_000
    retrain_timesteps: int = 20_000
    retrain_agents: List[str] = field(default_factory=lambda: [
        "ppo", "dqn", "ddqn", "a2c"
    ])
    state_file: str = os.path.join(DATA_DIR, "retrain_state.json")
    summary_file: str = os.path.join(MODELS_DIR, "retrain_summary.json")
    update_weights_after_retrain: bool = True


# ─────────────────────────────────────────────
# MASTER CONFIG — import this everywhere
# ─────────────────────────────────────────────
class Config:
    data = DataConfig()
    features = FeatureConfig()
    sentiment = SentimentConfig()
    env = EnvConfig()
    train = TrainConfig()
    ensemble = EnsembleConfig()
    risk = RiskConfig()
    backtest = BacktestConfig()
    live = LiveConfig()
    retrain = RetrainConfig()

    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.path.join(LOGS_DIR, "trading_system.log")


# Singleton
config = Config()
