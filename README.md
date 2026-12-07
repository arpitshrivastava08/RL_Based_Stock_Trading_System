# Intelligent Stock Trading System

> Reinforcement-learning ensemble (DQN · Double DQN · PPO · A2C) that trades NIFTY 50 on
> 5-minute bars, with FinBERT news sentiment, a rule-based risk manager, sliding-window
> retraining and a live Streamlit dashboard.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-33%20passing-brightgreen)
![Stack](https://img.shields.io/badge/stack-PyTorch%20%C2%B7%20Stable--Baselines3%20%C2%B7%20Gymnasium%20%C2%B7%20Streamlit-informational)

**What it does.** Every 5 minutes the system downloads the latest bars and computes 12
scale-free technical features. Four RL agents vote BUY, HOLD or SELL, and the votes are
weighted by each agent's Sharpe ratio on validation data. A risk manager
(stop-loss, drawdown halt, position cap, trade limit, news-sentiment gate) approves,
resizes or vetoes the decision, which is then executed on a **paper** portfolio
shown in the dashboard.

---

## 👥 Team

- Arpit Kumar Shrivastava (20243054)
- Arihant Jain (20243050)
- Anurag Yadav (20243044)
- Anupam (20243042)
- Arpit Goyal (20243053)

---

## 📸 Screenshots

### Live Dashboard — Market Overview & Prediction Engine
![Dashboard](screenshot_dashboard.png)

### Price Chart with EMA / Bollinger overlays and trade markers
![Price Chart](screenshot_price_chart.png)

*Screenshots are from v2.0. v2.1 adds a paper-portfolio panel and a held-out
performance table.*

---

## 📊 Results (held-out test period)

NIFTY 50 (`^NSEI`), 5-minute bars of real market data only. The models were trained on 18 Mar – 28 Sep 2026,
ensemble weights were set on 28 Sep – 21 Oct, and the models were tested on **21 Oct – 7 Dec 2026**
(2,336 bars, never seen during training or tuning). 100k training steps per agent, 0.1%
cost per side, full allocation.

| Strategy | Total return | Sharpe | Max drawdown | Trades | Time in market |
|---|---:|---:|---:|---:|---:|
| A2C | **+14.47%** | **7.87** | −2.14% | 1 | 94% |
| DQN | +14.07% | 7.56 | −2.14% | 1 | 99% |
| Ensemble | +13.85% | 7.50 | −2.14% | 1 | 92% |
| Buy & Hold | +13.74% | 7.35 | −2.14% | 2 | 100% |
| PPO | +7.61% | 6.49 | −1.68% | 2 | 32% |
| Double DQN | −5.58% | −6.62 | −5.66% | 73 | 26% |

**How to read this honestly**

* The test window was a strong rally (+13.7% in seven weeks), so all Sharpe ratios are
  inflated by the short window and should not be read as long-run figures.
* The best agents beat Buy & Hold by 0.1–0.7 percentage points, mostly by **entering
  slightly later** and then staying long. That is a modest timing edge in a trending
  market, not evidence of a robust alpha strategy.
* PPO was the most cautious agent: half the return, but the smallest drawdown.
* The custom Double DQN overtraded (73 trades) and lost money after costs. The ensemble
  weighting gave it the minimum share, so it didn't hurt the ensemble.
* With one trade that is still open at the end, there is no closed round trip, so win rate
  is not meaningful for A2C, DQN or the ensemble.

Reproduce the numbers with `python src/train_all.py --offline`. The full metrics,
including Sortino, Calmar and profit factor, are written to `models/backtest_results.json`.

---

## 🏗️ System Flow

```
Yahoo Finance (5-min bars) ──▶ Data Loader ──▶ growing local archive (real data only)
                                    │
                                    ▼
                           Feature Engineer ── RSI · MACD · EMA · Bollinger · ATR
                                    │          → 12 scale-free state features
                                    ▼
   NewsAPI ──▶ FinBERT ──▶ sentiment ∈ [-1, 1]
                                    │
                                    ▼
             State (15) = features (train-set z-score) + position + unrealized P&L + sentiment
                                    │
              ┌──────────┬──────────┼──────────┬──────────┐
              ▼          ▼          ▼          ▼          │
             DQN       DDQN        PPO        A2C         │  weights = softmax of
              └──────────┴────┬─────┴──────────┘          │  validation Sharpe
                              ▼                            │
                    Weighted-vote Ensemble ◀───────────────┘
                              │  BUY / HOLD / SELL + confidence
                              ▼
                        Risk Manager ── drawdown halt · stop-loss · sentiment gate
                              │          · 10% position cap · 5 trades/day
                              ▼
                Paper portfolio + prediction log ──▶ Streamlit dashboard
                              ▲
        Sliding-window retrainer (end of day): fine-tune on the last 3,000 bars,
        re-weight the ensemble, re-run the backtest
```

The design of each component is covered in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## 🧠 How it works (summary)

| Component | File | Highlights |
|---|---|---|
| Data | `src/data_loader.py` | Yahoo Finance with a 5-min cache. Yahoo only serves 60 days of 5-minute bars, so each download is merged into `data/<TICKER>_5m_archive.csv`, which grows over time. No synthetic data. |
| Features | `src/features.py` | Raw indicators for the charts, plus scale-free versions (returns, ratios, normalized oscillators) for the agents, so models still work when the index level changes |
| Environment | `src/env.py` | Gymnasium env, long-only, fractional shares, 0.1% cost per side. The state includes the position, and normalization stats are fitted on train data only (`models/obs_norm.json`) |
| Reward | `src/env.py` | Risk-aware composite: return − downside semivariance + alpha vs. Buy & Hold + Treynor term ([why semivariance](docs/ARCHITECTURE.md#reward)) |
| Agents | `src/train_dqn.py`, `src/train_ppo.py` | DQN, PPO, A2C (stable-baselines3) and a custom **Double DQN with dueling heads, NoisyNets, prioritized replay and n-step returns** (PyTorch) |
| Ensemble | `src/ensemble.py` | Weighted vote; ties go to HOLD; weights from validation Sharpe (softmax, 5% floor) |
| Risk | `src/risk_manager.py` | 15% drawdown halt (liquidates), 5% stop-loss, sentiment ≤ −0.5 blocks BUYs, 10% position cap, 5 trades/day |
| Sentiment | `src/sentiment.py` | NewsAPI headlines → FinBERT (`ProsusAI/finbert`), cached for 60 min; lexicon fallback |
| Backtest | `src/backtest.py` | Chronological 70/10/20 split, daily-sampled Sharpe/Sortino/Calmar, Buy & Hold baseline with costs |
| Retraining | `src/retrain.py` | Fine-tunes each checkpoint on the latest window, then re-weights and re-tests; runs from the CLI or as a background job in the dashboard |
| Live loop | `src/live_runner.py`, `src/predictor.py` | One refresh thread per process and one paper portfolio per ticker (persisted). Each bar is processed only once |
| Dashboard | `src/app.py` | Prediction and vote breakdown, risk signal, paper P&L, candlestick chart with trade markers, held-out results, retrain controls |

---

## 🚀 Quick start

```bash
# 1. Install (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate            # Windows   |   source .venv/bin/activate  (macOS/Linux)
pip install -r requirements.txt

# 2. (Optional) news sentiment
cp .env.example .env              # then set NEWSAPI_KEY=...  (works without it: sentiment = 0)

# 3. Launch the dashboard (trained models are included in models/)
streamlit run app.py
```

### Training

```bash
python src/train_all.py                      # all 4 agents, 100k steps each (~15 min on CPU)
python src/train_all.py --quick              # 10k-step smoke test (~2 min)
python src/train_all.py --offline            # use only the local data archive
python src/train_all.py --skip ddqn          # skip an agent
python src/train_all.py --ticker RELIANCE.NS --timesteps 200000
```

### End-of-day retraining

```bash
python src/train_all.py --retrain            # fine-tune if >= 20 new bars arrived
python src/retrain.py --force --timesteps 20000 --agents ppo a2c
```

The same retrain can be started from the dashboard sidebar. Models reload automatically when it finishes.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q                                    # 33 tests
```

The tests cover feature scale-invariance, environment accounting and costs, observation
layout, the overtrading penalty, Sharpe edge cases, every risk rule, backtest accounting,
ensemble voting and weights, the data archive and the no-synthetic-data rule, and DDQN
train/save/load.

---

## ☁️ Deploy (Streamlit Community Cloud)

1. Push the repository to GitHub.
2. Create an app with **main file `app.py`** (repository root). `runtime.txt` pins Python 3.11.
3. Optional: add `NEWSAPI_KEY` under *Settings → Secrets*.

The included models, normalization stats and data archive let the app run immediately.

---

## ⚙️ Configuration

All parameters live in [`src/config.py`](src/config.py), and all paths are resolved from the project root.

```python
config.data.default_ticker            # "^NSEI"
config.env.initial_balance            # 100_000
config.env.transaction_cost           # 0.001  (0.1% per side)
config.env.reward_w_downside          # 20.0   (weight on downside semivariance)
config.train.timesteps                # 100_000
config.train.gamma                    # 0.995
config.backtest.train_split           # 0.70  (+ val_split 0.10, test 0.20)
config.risk.stop_loss_pct             # 0.05
config.risk.max_drawdown_pct          # 0.15
config.risk.max_position_pct          # 0.10
config.risk.max_trades_per_day        # 5
config.risk.sentiment_veto_threshold  # -0.5
config.retrain.window_size            # 3_000 bars
config.retrain.retrain_timesteps      # 20_000
```

---

## 📁 Project structure

```
├── app.py                    # Streamlit entry point (imports src/app.py)
├── src/
│   ├── config.py             # All parameters + project-root paths
│   ├── data_loader.py        # Yahoo download, cache, growing 5-min archive
│   ├── features.py           # Indicators + scale-free state features
│   ├── sentiment.py          # NewsAPI + FinBERT sentiment
│   ├── env.py                # Gymnasium env, reward, observation builder, NormStats
│   ├── train_dqn.py          # SB3 DQN + custom Double DQN (dueling, NoisyNet, PER, n-step)
│   ├── train_ppo.py          # SB3 PPO + A2C
│   ├── train_all.py          # Train → validate → weight → backtest pipeline
│   ├── ensemble.py           # Weighted vote + Sharpe-based weights
│   ├── risk_manager.py       # Guardrails + position sizing
│   ├── backtest.py           # Metrics + Buy & Hold baseline
│   ├── predictor.py          # Live predictor + paper portfolio
│   ├── live_runner.py        # 5-min refresh scheduler (+ optional Socket.IO)
│   ├── retrain.py            # Sliding-window fine-tuning + background job
│   ├── app.py                # Dashboard
│   ├── logger.py, universe.py
├── models/                   # Trained agents, obs_norm.json, weights, backtest results
├── data/                     # IDX_NSEI_5m_archive.csv (+ runtime caches, git-ignored)
├── tests/                    # pytest suite
├── docs/ARCHITECTURE.md      # Design deep-dive
└── CHANGELOG.md              # v2.1 bug-fix log
```

---

## ⚠️ Limitations

* **Short history.** Yahoo provides only 60 days of 5-minute data, so the archive currently
  covers about 8 months, and the test window is about 7 weeks of a single market regime.
* **Sentiment is not learned.** There is no historical news archive aligned to 5-minute
  bars, so agents train with randomized sentiment and live sentiment acts through
  the risk manager's gate instead ([details](docs/ARCHITECTURE.md#why-sentiment-is-a-rule-not-a-learned-input)).
* **Simplified execution.** The simulation assumes fills at the bar close with fixed
  costs, no slippage model, long-only positions and fractional shares.
* **Paper trading only.** No broker integration. This project is for education, not
  financial advice.

---

## 🔑 Key design decisions

**Why four agents?** Value-based (DQN, DDQN) and policy-gradient (PPO, A2C) methods fail
in different ways. The results above show this: DDQN overtraded while PPO was too
cautious. A validation-weighted vote limits the damage any single agent can do.

**Why scale-free features?** Raw price levels drift. A model trained with NIFTY at 22,000 would
see unfamiliar inputs at 26,000, while returns, ratios and normalized oscillators keep
the same distribution.

**Why semivariance in the reward?** On 5-minute bars, a first-order downside penalty
(about 0.5σ per bar) is roughly 50 times the drift, so the best policy is to never invest.
That is exactly what v2.0's agents learned. A second-order penalty keeps the reward
risk-aware without overwhelming the return term.

**Why sliding-window fine-tuning?** It adapts the agents to recent market behaviour in
minutes, without the cost of full retraining, and re-weights the ensemble on fresh
validation data.

**Why FinBERT?** It is trained on financial text and is light enough to run on a CPU, which suits
three-class headline sentiment.

See [CHANGELOG.md](CHANGELOG.md) for the full list of v2.1 fixes, including the bugs that
had stopped v2.0's agents from trading.
