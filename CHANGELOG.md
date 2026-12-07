# Changelog

## v2.1 — Correctness overhaul

An audit of v2.0 found that the trained agents never traded: every agent's
backtest showed a 0% return and a Sharpe ratio of −3,671,020. Tracing that
result led to a series of bugs in the environment, evaluation, live loop and
dashboard. This release fixes them, retrains all agents, and adds a test
suite (33 tests).

### Learning & environment
| Problem | Fix |
|---|---|
| The agent's state had no position information, so it couldn't tell whether BUY or SELL would do anything | State now includes a position flag and the unrealized P&L |
| Each BUY used only 5% of cash, so the agent's choices barely changed its reward and "never trade" was optimal | The environment trades with full allocation (the agent learns timing); live sizing is done by the risk manager |
| Rewards were about 1e-5 per step, far too small for useful network updates | Rewards scaled ×100 (percent units) |
| The downside-*deviation* penalty (≈ 0.5σ per bar, about 50× the 5-minute drift) made holding any position a loss in reward terms | Downside *semivariance* penalty (second order, as in mean-variance utility); weight and γ chosen on validation data, see `docs/ARCHITECTURE.md` |
| The overtrading penalty fired on *every* step after the 50th trade, a constant bias unrelated to the action taken | Penalty applies only to the extra trades themselves |
| The state used raw price levels (Close, EMAs, bands) z-scored over the whole dataset, which drift with the market | Scale-free state features (returns, ratios, normalized oscillators) |
| Each episode replayed the whole history from bar 0 | Random-start 1,500-step training episodes |
| A constant sentiment column was z-scored to exactly 0, so sentiment had no effect | Sentiment enters the state un-normalized |
| Today's sentiment score was copied onto two years of historical bars | Training uses sentiment noise; live sentiment acts through a transparent risk gate |

### Evaluation
| Problem | Fix |
|---|---|
| Sharpe of a flat equity curve came out at −3.6 million (std of a constant series ≈ 1e-19) | Zero-variance strategies get a Sharpe of 0 |
| Per-bar Sharpe was annualized with √252, as if bars were days | Equity curve sampled daily (75 bars), annualized with √252 |
| Test-set normalization used test-set statistics (look-ahead) | Normalization fitted on the training split only and saved as `obs_norm.json` |
| Ensemble weights were set from the same test set used to report results | 70/10/20 split; weights come from the validation split |
| Trade count included no-op actions | Only executed trades are counted; win rate is computed per round trip, including costs |
| Buy & Hold paid no transaction costs | Costs on entry and exit |
| `backtest_results.json` was written in two incompatible formats, and could contain `Infinity` | One format, strict JSON |

### Live system
| Problem | Fix |
|---|---|
| Live state was normalized on the live 60-day window, not the training statistics | Live loading of `obs_norm.json`; the observation is built by the same function as in training |
| SELL-while-flat and BUY-while-holding were counted as trades, so the system hit OVERTRADING without trading | Only actionable signals count |
| The position-cap check compared two equal numbers, so floating-point rounding decided the outcome | The cap check is explicit and also sets the BUY size |
| A drawdown halt froze the system *inside* a losing position | A halt liquidates any open position |
| Every browser session started another refresh thread and callback, causing duplicate predictions and trades | Idempotent scheduler with one callback per ticker; bars are de-duplicated |
| One shared paper portfolio served every ticker | One predictor and portfolio per ticker, restored after restarts |
| The retrain thread wrote to `st.session_state`, which doesn't work from a background thread, so the UI could stay stuck on "retraining" | Thread-safe `RetrainJob` |
| A failed agent was dropped from `ensemble_weights.json` and then ignored permanently | Weights are merged with the defaults; a 5% floor is guaranteed |
| A BUY/SELL tie went to BUY | Ties resolve to HOLD |

### Data & infrastructure
| Problem | Fix |
|---|---|
| 1y/2y "5-minute" data was invented from daily candles (a sine-wave path between open and close), and a random-walk fallback produced fake prices | Removed. Real 5-minute bars accumulate in a growing archive, and missing data raises an error |
| Paths were relative to the working directory, so `data/`, `models/` and `logs/` were duplicated under `src/` | All paths anchored to the project root |
| "Initial training" silently fine-tuned any existing model | Training always starts from scratch unless `finetune=True` |
| DDQN LR schedule and PER β were sized to 600k steps regardless of the actual run | Sized to the actual run; restarted for fine-tuning |
| The DDQN n-step buffer dropped the last n−1 transitions of every episode | Tail transitions are flushed into replay |
| `.env` was never loaded; `streamlit-autorefresh` was missing from requirements | `python-dotenv` loading, `.env.example`, updated requirements |
| Logging crashed on Windows consoles (`→`, `✓`, `₹`) | UTF-8 log files and a tolerant console stream |
| The dashboard showed a "52W High/Low" over a shorter period, had unused controls, and no portfolio view | Corrected labels; paper-portfolio panel; held-out performance table |

### Repository
* Removed tracked `__pycache__`, logs, runtime JSON, duplicate `src/data|models|logs`
  and `installed.txt` from version control.
* Added `tests/` (pytest), `requirements-dev.txt`, `docs/ARCHITECTURE.md`.
