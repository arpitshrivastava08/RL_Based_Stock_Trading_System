# Architecture & Design

This document explains how the system works internally: the data flow, the
reinforcement-learning formulation, how the agents are combined, and the
design decisions behind each part. For setup and usage see the
[README](../README.md).

---

## 1. End-to-end data flow

```
                    ┌──────────────────────────── offline ────────────────────────────┐
Yahoo Finance ──▶ StockDataLoader ──▶ 5m archive CSV ──▶ FeatureEngineer ──▶ train / val / test
  (60 days max)     (cache + merge)    (grows each run)     (indicators +        (70 / 10 / 20,
                                                             state features)      chronological)
                                                                  │
                                       NormStats (train only) ◀───┤
                                                                  ▼
                                      StockTradingEnv ──▶ DQN · DDQN · PPO · A2C
                                                                  │
                                validation Sharpe ──▶ ensemble weights
                                test split ──▶ Backtester ──▶ backtest_results.json
                    └─────────────────────────────────────────────────────────────────┘

                    ┌──────────────────────────── live (every 5 min) ──────────────────┐
DataRefreshScheduler ──▶ FeatureEngineer ──▶ build_observation ──▶ EnsembleEngine (vote)
                                               (same NormStats,            │
                                                paper position,            ▼
                         SentimentAnalyzer ──▶  news sentiment)     RiskManager (veto / size)
                                                                           │
                                                   paper portfolio ◀───────┤
                                                   predictions_<TICKER>.json ──▶ Streamlit
                    └─────────────────────────────────────────────────────────────────┘
```

Every arrow in the live path uses the same code as training
(`env.build_observation`, `FeatureEngineer`, saved `NormStats`), so the agents
see identically constructed and scaled inputs in both settings.

---

## 2. Data

| Item | Detail |
|---|---|
| Source | Yahoo Finance via `yfinance` |
| Bar size | 5 minutes (NSE session 09:15–15:30 → 75 bars/day) |
| History limit | Yahoo serves only the last ~60 days of 5-minute bars |
| Archive | Each download is merged (de-duplicated by timestamp) into `data/<TICKER>_5m_archive.csv`, so history grows every time the system runs |
| Cache | Downloads newer than 5 minutes are reused; if Yahoo is unreachable the last cached CSV / archive is used |
| Synthetic data | **None.** If no real data is available the loader raises `DataUnavailableError` |

The shipped archive for `^NSEI` contains about 11,700 real bars from 18 Mar 2026 to 7 Dec 2026. There
is a gap between 10 Aug and the start of Yahoo's 60-day window, because no download ran
during that period. Running the system online appends new bars every time.

---

## 3. Features

`FeatureEngineer.compute_all` adds two groups of columns.

**Raw indicators** (price units, used by the dashboard charts): RSI(14),
MACD(12, 26, 9) line / signal / histogram, EMA(12), EMA(26), Bollinger Bands (20, 2σ) and
band width, ATR(14).

**State features** (scale-free, used by the agents):

| Feature | Definition |
|---|---|
| `ret_1`, `ret_6`, `ret_12` | Close-to-close return over 1, 6 and 12 bars (5 min, 30 min, 1 h) |
| `rsi_norm` | RSI / 100 − 0.5 |
| `macd_norm`, `macd_signal_norm`, `macd_hist_norm` | MACD terms ÷ Close |
| `ema_spread` | EMA12 / EMA26 − 1 |
| `close_ema_short` | Close / EMA12 − 1 |
| `bb_pos` | Position of Close inside the Bollinger band, centred on 0 |
| `bb_width` | (Upper − Lower) / Middle |
| `atr_norm` | ATR ÷ Close |

These features don't depend on the price level, so a model trained when NIFTY was at 22,000 receives the same
inputs at 25,000. A unit test checks that multiplying all prices by 10 leaves
the features unchanged.

---

## 4. The RL environment (`src/env.py`)

### Observation (15 dims)

```
[ 12 state features, z-scored with TRAINING-set mean/std (clipped to ±10),
  position_flag      1 if holding, else 0,
  unrealized_pnl     (price / entry − 1) × 10, clipped to [−1, 1],
  sentiment          news score in [−1, 1] ]
```

The normalization statistics are computed **only on the training split** and
saved to `models/obs_norm.json`. Backtests and live prediction load that file,
which prevents look-ahead bias and keeps train/live scaling identical.

### Actions

`Discrete(3)`: 0 = HOLD, 1 = BUY (open a long position if flat),
2 = SELL (close the position if holding). BUY while holding and SELL while flat
are treated as HOLD.

### Execution model

* Long-only, fractional shares (index prices exceed small balances).
* A BUY deploys `env.position_size_pct` (100%) of cash; the agent learns *when*
  to be in the market, while the live risk manager decides *how much*.
* 0.1% transaction cost on each side.

### Reward

A risk-aware composite reward, adapted from Srivastava et al.
(arXiv:2506.04358), multiplied by `reward_scaling = 100`:

```
r = 0.40 · step_return
  − 20.0 · downside_semivariance(last 20 step returns)   # mean of squared losses
  + 0.20 · (step_return − benchmark_return)              # alpha vs. buy & hold
  + 0.15 · 0.01 · step_return / max(exposure, 0.05)      # Treynor-style
  − overtrading_penalty   (only on trades beyond 200 per episode)
```

Being in the market during an up-move earns about 0.4·b, while being flat costs
0.2·b in missed alpha, and the reverse holds in a down-move. So the reward
pays for timing, and transaction costs discourage churning.

**Why semivariance rather than downside deviation.** The paper's downside
*deviation* is first order in returns. On 5-minute bars it is about 0.05% per bar,
roughly 50 times NIFTY's average drift per bar (about 0.001%). Used as a per-step
penalty, it makes holding any position strictly worse than staying flat, and
in v2.0 every agent learned to never trade. Semivariance is second order, like the
variance term in mean-variance utility, so it penalizes risk in proportion to
the expected return instead of overwhelming it. The original form is still
available as `config.env.reward_downside_mode = "deviation"`.

**How the setting was chosen.** Four variants (deviation vs. semivariance,
weights 2 and 20, γ 0.99 and 0.995) were trained for PPO, A2C and DQN at 50k
steps each. The default was picked by *validation* return; the test split was
not used for the choice.

| Variant | Validation return (PPO / A2C / DQN) | Agents that traded |
|---|---|---|
| deviation, w = 0.25, γ = 0.99 (v2.0) | 0.00% / 0.00% / 0.00% | 0 of 3 |
| semivariance, w = 2, γ = 0.99 | 0.00% / −0.25% / −1.33% | 2 of 3 |
| semivariance, w = 2, γ = 0.995 | −2.03% / −0.26% / +0.50% | 3 of 3 |
| **semivariance, w = 20, γ = 0.995 (default)** | **0.00% / −0.25% / −0.09%** | 2 of 3 |

Buy & Hold returned −0.87% over the same validation window.

### Episodes

Training episodes start at a random bar and last 1,500 steps (≈20 trading
days). Evaluation runs one deterministic pass over the whole split.

---

## 5. Agents

| Agent | Implementation | Key settings |
|---|---|---|
| **DQN** | stable-baselines3 | buffer 50k, ε-greedy (20% → 0.05), hard target update every 1k steps |
| **DDQN** | Custom PyTorch (`train_dqn.py`) | Double-DQN targets, dueling heads, NoisyNet exploration, prioritized replay (α = 0.6, β 0.4 → 1), 3-step returns, soft target updates τ = 0.005, cosine LR decay, grad-clip 10 |
| **PPO** | stable-baselines3 | n_steps 2048, 10 epochs, clip 0.2, GAE λ 0.95, entropy 0.01 |
| **A2C** | stable-baselines3 | n_steps 5, entropy 0.01 |

All use γ = 0.995 (a horizon of about 200 bars, roughly 2.7 trading days), lr = 3e-4 and seed 42.

---

## 6. Ensemble (`src/ensemble.py`)

* Each agent votes HOLD / BUY / SELL; votes are summed with the agent's weight.
* The highest total wins and that total is reported as the *confidence*.
* Ties, including BUY against SELL, resolve to HOLD.
* **Weights** come from each agent's Sharpe ratio on the *validation* split
  (never the test split), through a softmax with temperature 2. Sharpe is clipped to ±3 so that one
  lucky short window can't dominate, and every agent keeps at least 5%.
* Weights are saved to `models/ensemble_weights.json` and merged with the
  defaults, so an agent that failed to retrain keeps its previous weight
  instead of disappearing.

---

## 7. Risk manager (`src/risk_manager.py`)

Applied to every live ensemble decision, in this order:

| # | Rule | Default | Effect |
|---|---|---|---|
| 1 | Max drawdown | 15% from peak | Halt trading; liquidate any open position |
| 2 | Stop-loss | 5% below entry | Force SELL |
| 3 | Sentiment gate | score ≤ −0.5 | Block new BUYs |
| 4 | Position cap | 10% of portfolio | Block BUYs above the cap; also sets the BUY size |
| 5 | Overtrading | 5 trades/day | Block further trades today |

Only signals that would actually change the position are counted as trades.

### Why sentiment is a rule, not a learned input

No historical news archive is aligned with the 5-minute price history, so the
agents can't learn a sentiment→return relationship. The previous version copied
*today's* headline score onto two years of past bars, which taught the agents
nothing useful. Now:

* During training the sentiment channel is filled with uniform noise in
  [−1, 1], so the policy learns to be robust to whatever live value arrives.
* Live sentiment influences decisions **transparently** through the risk
  manager's gate.
* If an aligned historical sentiment series becomes available, pass it as
  `sentiment_scores` to `StockTradingEnv` and set
  `config.train.sentiment_augmentation = False`.

---

## 8. Backtesting (`src/backtest.py`)

* The data is split chronologically into train, validation and test (70/10/20), with no shuffling or
  overlap.
* The equity curve is sampled once per trading day (every 75 bars) and
  annualized with √252.
* Metrics: total return, Sharpe (risk-free rate 6%), Sortino, Calmar, max drawdown, win rate per round
  trip (including costs), profit factor, executed-trade count, and time in market.
* **Buy & Hold** baseline: all-in on the first bar and out on the last,
  paying costs on both sides.
* A strategy with zero variance (it never traded) gets a Sharpe of 0.

Backtests use full allocation so agent and benchmark returns are directly
comparable. The live paper portfolio is capped at 10% per position, so its
P&L is correspondingly smaller.

---

## 9. Sliding-window retraining (`src/retrain.py`)

1. Refresh the archive, then skip unless ≥ 20 new bars have arrived since the last run.
2. Take the last 3,000 feature rows (≈ 40 trading days) and split them 70/10/20.
3. **Fine-tune** each agent from its checkpoint for 20k steps. The LR
   schedule and PER β restart over the fine-tuning run. Checkpoints that don't
   match the current state size fall back to training from scratch.
4. Re-weight the ensemble from validation Sharpe, backtest, and save the results,
   weights, `retrain_summary.json` and `retrain_state.json`.

The dashboard runs retraining in a background thread (`RetrainJob`) and
reloads the models when it finishes.

---

## 10. Live loop & dashboard

* `live_runner.DataRefreshScheduler`: a single daemon thread per process
  refreshes each subscribed ticker every 5 minutes and calls that ticker's
  `LivePredictor`. Calling it again from new browser sessions is a no-op.
* `LivePredictor`: one per ticker, with its own paper portfolio, restored on restart
  from `data/predictions_<TICKER>.json`. It skips bars it has already processed,
  so a refresh never trades twice on the same candle.
* `app.py`: shows the market overview, the prediction with its vote breakdown and risk
  signal, the paper portfolio, a candlestick chart with paper-trade markers,
  indicators, held-out test performance, and retrain controls.
