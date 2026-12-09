"""
app.py — Streamlit dashboard.

Run from the project root:  streamlit run app.py
"""

import html
import json
import os
import sys
from datetime import datetime, time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config  # noqa: E402
from data_loader import DataUnavailableError, StockDataLoader  # noqa: E402
from env import BUY, SELL  # noqa: E402
from features import FeatureEngineer  # noqa: E402
from live_runner import get_scheduler, start_live_feed  # noqa: E402
from logger import get_logger  # noqa: E402
from predictor import LivePredictor, get_predictor  # noqa: E402
from retrain import RetrainJob, RetrainState  # noqa: E402
from sentiment import SentimentAnalyzer  # noqa: E402

try:
    from streamlit_autorefresh import st_autorefresh
    AUTOREFRESH_AVAILABLE = True
except ImportError:
    AUTOREFRESH_AVAILABLE = False

logger = get_logger(__name__, log_file="dashboard.log")

PERIOD_OPTIONS = ["5d", "15d", "30d", "60d"]
ACTION_COLORS = {"HOLD": "#f59e0b", "BUY": "#06d6a0", "SELL": "#ef4444"}
STRATEGY_NAMES = {"buy_hold": "Buy & Hold", "ensemble": "Ensemble", "ppo": "PPO",
                  "a2c": "A2C", "dqn": "DQN", "ddqn": "Double DQN"}
PLOT_FONT = "Inter, Segoe UI, system-ui, sans-serif"
INDIAN_INDICES = ("^NSEI", "^BSESN", "^NSEBANK")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE SETUP
#
# Must run on every script execution. The root app.py imports this module, and
# Python caches imports, so module-level st.* calls would only run on the very
# first page load: later loads lost the wide layout and all custom CSS.
# ─────────────────────────────────────────────────────────────────────────────

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');
:root {
  --card:#111827; --card2:#0d1322; --line:#1f2937; --line2:#2a3650;
  --text:#e2e8f0; --muted:#94a3b8; --dim:#64748b;
  --buy:#06d6a0; --sell:#ef4444; --hold:#f59e0b; --accent:#3b82f6;
  --sans:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
  --mono:'JetBrains Mono',ui-monospace,'Cascadia Mono',Consolas,monospace;
}
/* hide zero-content elements (the CSS block itself, the auto-refresh timer) */
div[data-testid="stElementContainer"]:has(style),
div[data-testid="stElementContainer"]:has(iframe[title*="autorefresh"]) { display:none; }
.block-container, [data-testid="stMainBlockContainer"] {
  padding-top:1.6rem !important; padding-bottom:2rem !important; max-width:1440px;
}
.ui { font-family:var(--sans); color:var(--text); }
.ui * { box-sizing:border-box; }
.mono { font-family:var(--mono); font-variant-numeric:tabular-nums; }
.pos { color:var(--buy) !important; } .neg { color:var(--sell) !important; }
.warn { color:var(--hold) !important; } .dim { color:var(--dim) !important; }

/* header */
.hdr { display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;
  padding:1.1rem 1.4rem; border:1px solid var(--line); border-radius:14px;
  background:linear-gradient(120deg,#13203a 0%,#0d1322 55%,#0d1322 100%); }
.hdr-title { font-size:1.5rem; font-weight:700; letter-spacing:-0.015em; line-height:1.25; }
.hdr-title .grad { background:linear-gradient(90deg,#60a5fa,#06d6a0);
  -webkit-background-clip:text; background-clip:text; color:transparent; }
.hdr-sub { color:var(--dim); font-size:0.85rem; margin-top:0.3rem; }
.badges { display:flex; gap:0.5rem; flex-wrap:wrap; }
.badge { font-family:var(--mono); font-size:0.72rem; padding:0.28rem 0.7rem; border-radius:999px;
  border:1px solid var(--line2); color:var(--muted); background:#0b1120; white-space:nowrap; }
.badge.live { color:var(--buy); border-color:rgba(6,214,160,0.45); background:rgba(6,214,160,0.08); }
.badge.retrain { color:#a78bfa; border-color:rgba(139,92,246,0.5); background:rgba(139,92,246,0.08); }
.dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:currentColor;
  margin-right:0.45rem; vertical-align:1px; }
.badge.live .dot { animation:pulse 2s infinite; }
@keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.3; } }

/* section headers */
.sec { display:flex; align-items:baseline; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  margin:1.7rem 0 0.75rem; padding-bottom:0.5rem; border-bottom:1px solid var(--line); }
.sec-title { font-size:1rem; font-weight:600; color:var(--text); }
.sec-note { font-size:0.78rem; color:var(--dim); }

/* stat tiles */
.tiles { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:0.75rem; }
@media (max-width:1100px) { .tiles { grid-template-columns:repeat(2,minmax(0,1fr)); } }
.tile, .card { background:var(--card); border:1px solid var(--line); border-radius:12px; }
.tile { padding:0.9rem 1.05rem; min-height:100px; }
.lbl { font-size:0.7rem; font-weight:600; color:var(--dim); text-transform:uppercase; letter-spacing:0.08em; }
.tile-value { font-family:var(--mono); font-variant-numeric:tabular-nums; font-size:1.35rem; font-weight:600;
  margin-top:0.4rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.tile-value.sm { font-size:1.05rem; padding:0.2rem 0 0.12rem; }
.tile-sub { font-size:0.78rem; color:var(--dim); margin-top:0.3rem; }

/* prediction panel */
.pred { display:grid; grid-template-columns:1fr 1fr 1.5fr; gap:0.75rem; margin-bottom:0.75rem; }
@media (max-width:1100px) { .pred { grid-template-columns:1fr; } }
.card { padding:1rem 1.15rem; }
.signal { position:relative; overflow:hidden; }
.signal::before { content:''; position:absolute; top:0; bottom:0; left:0; width:4px; background:var(--c); }
.signal-word { font-family:var(--mono); font-size:2.6rem; font-weight:700; color:var(--c); line-height:1.1;
  margin:0.45rem 0 0.35rem; letter-spacing:0.02em; }
.signal-conf { font-size:0.88rem; color:var(--muted); }
.meter { height:6px; background:#0b1120; border-radius:999px; overflow:hidden; margin:0.7rem 0; }
.meter > div { height:100%; background:var(--c); border-radius:999px; }
.signal-meta { font-size:0.76rem; color:var(--dim); line-height:1.5; }
.kv { display:flex; justify-content:space-between; align-items:center; gap:0.75rem;
  padding:0.55rem 0; border-bottom:1px solid var(--line); font-size:0.86rem; }
.kv:last-of-type { border-bottom:none; }
.kv .k { color:var(--muted); }
.kv .v { font-family:var(--mono); font-weight:600; font-variant-numeric:tabular-nums; }
.pill { font-family:var(--mono); font-size:0.72rem; font-weight:600; padding:0.15rem 0.6rem;
  border-radius:999px; border:1px solid currentColor; }
.note { font-size:0.76rem; color:var(--dim); margin-top:0.55rem; line-height:1.45; }
.vote { display:grid; grid-template-columns:44px 1fr 40px; align-items:center; gap:0.65rem; margin:0.5rem 0; }
.vote .name { font-family:var(--mono); font-size:0.78rem; font-weight:600; }
.vote .bar { height:10px; background:#0b1120; border-radius:999px; overflow:hidden; }
.vote .bar > div { height:100%; border-radius:999px; }
.vote .val { font-family:var(--mono); font-size:0.78rem; color:var(--muted); text-align:right; }
.agents { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:0.5rem; margin-top:0.5rem; }
.agent { background:var(--card2); border:1px solid var(--line); border-top:2px solid var(--c);
  border-radius:8px; padding:0.5rem 0.4rem; text-align:center; }
.agent .an { font-size:0.66rem; color:var(--dim); font-weight:600; letter-spacing:0.05em; text-transform:uppercase; }
.agent .av { font-family:var(--mono); font-size:0.88rem; font-weight:700; color:var(--c); margin:0.15rem 0; }
.agent .aw { font-family:var(--mono); font-size:0.66rem; color:var(--dim); }
.sub-lbl { margin-top:0.9rem; }

/* tables */
.ui table.t { width:100%; border-collapse:collapse; font-size:0.86rem; margin:0; display:table; }
.ui table.t th, .ui table.t td { border:none !important; background:transparent; }
.ui table.t th { text-align:right; font-size:0.68rem; color:var(--dim); text-transform:uppercase;
  letter-spacing:0.07em; font-weight:600; padding:0.6rem 0.8rem; border-bottom:1px solid var(--line2) !important; }
.ui table.t td { text-align:right; padding:0.55rem 0.8rem; border-bottom:1px solid var(--line) !important;
  font-family:var(--mono); font-variant-numeric:tabular-nums; }
.ui table.t th:first-child, .ui table.t td:first-child { text-align:left; }
.ui table.t td:first-child { font-family:var(--sans); font-weight:500; }
.ui table.t tr:last-child td { border-bottom:none !important; }
.ui table.t tr.hl td { background:rgba(59,130,246,0.09); }
.card.flush { padding:0.2rem 0.3rem; }

.footer { display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; color:var(--dim);
  font-size:0.76rem; margin-top:2rem; padding-top:1rem; border-top:1px solid var(--line); }

/* sidebar */
section[data-testid="stSidebar"] .side-h { font-size:0.72rem; font-weight:600; color:var(--dim);
  text-transform:uppercase; letter-spacing:0.08em; margin:0.4rem 0 0.2rem; }
.feed { display:flex; align-items:center; font-size:0.82rem; color:var(--muted); }
.feed.on { color:var(--buy); }
</style>
"""


def setup_page():
    st.set_page_config(
        page_title="Intelligent Stock Trading System",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)


def ui(markup: str, target=None):
    """Render an HTML fragment. Lines are flattened so Markdown never treats
    indented HTML as a code block."""
    flat = " ".join(line.strip() for line in markup.strip().splitlines())
    (target or st).markdown(f'<div class="ui">{flat}</div>', unsafe_allow_html=True)


def esc(value) -> str:
    return html.escape(str(value))


# ─────────────────────────────────────────────────────────────────────────────
# SHARED RESOURCES (one per server process, not per browser session)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_live_predictor(ticker: str) -> LivePredictor:
    return get_predictor(ticker, load_models=True)


@st.cache_resource
def ensure_live_feed(ticker: str) -> bool:
    """Subscribe the ticker's predictor to the 5-minute refresh loop (once)."""
    predictor = get_live_predictor(ticker)
    start_live_feed([ticker], callback=predictor.on_new_data)
    return True


@st.cache_resource
def get_retrain_job() -> RetrainJob:
    job = RetrainJob()

    def reload_all():
        from predictor import _predictors
        for p in list(_predictors.values()):
            p.reload_models()

    job.on_success = reload_all
    return job


@st.cache_resource
def get_sentiment_analyzer() -> SentimentAnalyzer:
    return SentimentAnalyzer()


@st.cache_data(ttl=300, show_spinner=False)
def load_data(ticker: str, period: str) -> pd.DataFrame:
    raw = StockDataLoader().load(ticker, period)
    return FeatureEngineer().compute_all(raw)


@st.cache_data(ttl=3600, show_spinner=False)
def get_sentiment(ticker: str) -> float:
    return float(get_sentiment_analyzer().get_score(ticker))


def load_backtest_results() -> dict:
    path = config.backtest.results_file
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if "strategies" in data else {}
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def is_indian(ticker: str) -> bool:
    return ticker.endswith((".NS", ".BO")) or ticker in INDIAN_INDICES


def currency(ticker: str) -> str:
    return "₹" if is_indian(ticker) else ""


def market_open_now(ticker: str):
    """True/False for NSE/BSE tickers (weekday 09:15–15:30 IST, holidays ignored);
    None when the exchange is unknown."""
    if not is_indian(ticker):
        return None
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    return now.weekday() < 5 and time(9, 15) <= now.time() <= time(15, 30)


def fmt_bar(ts) -> str:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata")
    return ts.strftime("%d %b, %H:%M")


def tone(value: float, threshold: float = 0.0) -> str:
    return "pos" if value > threshold else "neg" if value < -threshold else "warn"


def section(title: str, note: str = ""):
    note_html = f'<span class="sec-note">{note}</span>' if note else ""
    ui(f'<div class="sec"><span class="sec-title">{title}</span>{note_html}</div>')


def tile(label: str, value: str, sub: str = "", value_class: str = "") -> str:
    sub_html = f'<div class="tile-sub">{sub}</div>' if sub else ""
    return (f'<div class="tile"><div class="lbl">{label}</div>'
            f'<div class="tile-value {value_class}">{value}</div>{sub_html}</div>')


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("### Settings")
        ticker = st.text_input(
            "Stock symbol", value=config.data.default_ticker,
            help="Yahoo Finance symbol, e.g. ^NSEI, RELIANCE.NS, TCS.NS",
        ).strip().upper() or config.data.default_ticker
        period = st.selectbox(
            "Chart period (5-minute bars)", options=PERIOD_OPTIONS, index=2,
            help="Yahoo Finance provides at most 60 days of 5-minute history.",
        )
        show_agent_votes = st.checkbox("Show per-agent votes", value=True)

        # Start the feed before reporting its status, so the first load
        # doesn't claim it is still starting.
        ensure_live_feed(ticker)

        st.divider()
        st.markdown("### Live feed")
        scheduler = get_scheduler()
        last = scheduler.last_refresh(ticker)
        if scheduler.is_running():
            ui('<div class="feed on"><span class="dot"></span>Refreshing every 5 minutes</div>')
            st.caption(f"Last fetch: {last.strftime('%H:%M:%S') if last else 'pending…'}")
        else:
            ui('<div class="feed"><span class="dot"></span>Feed starting…</div>')
        if st.button("Refresh now", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.markdown("### Paper portfolio")
        st.caption(f"Starting capital {currency(ticker)}{config.env.initial_balance:,.0f} · "
                   f"position size ≤ {config.risk.max_position_pct:.0%}")
        if st.button("Reset portfolio", width="stretch"):
            get_live_predictor(ticker).reset_portfolio(clear_history=True)
            st.rerun()

        st.divider()
        st.markdown("### End-of-day retrain")
        render_retrain_controls(ticker)

        st.divider()
        with st.expander("Risk parameters"):
            st.markdown(
                f"- Stop-loss: **{config.risk.stop_loss_pct:.0%}**\n"
                f"- Max drawdown: **{config.risk.max_drawdown_pct:.0%}**\n"
                f"- Position limit: **{config.risk.max_position_pct:.0%}**\n"
                f"- Max trades/day: **{config.risk.max_trades_per_day}**\n"
                f"- Sentiment veto: **≤ {config.risk.sentiment_veto_threshold:+.1f}**"
            )
        st.caption("Intelligent Stock Trading System v2.1")

    return ticker, period, show_agent_votes


def render_retrain_controls(ticker: str):
    job = get_retrain_job()
    state = RetrainState()
    last_time = state.get_last_trained_time(ticker)
    if last_time:
        st.caption(f"Last trained {last_time[:16].replace('T', ' ')} · "
                   f"data to {(state.get_last_bar_time(ticker) or '')[:16]}")
    else:
        st.caption("No training recorded for this ticker yet.")

    agents = st.multiselect("Agents to retrain", ["ppo", "dqn", "ddqn", "a2c"],
                            default=["ppo", "dqn", "ddqn", "a2c"], key="retrain_agents")
    steps = st.number_input("Timesteps", min_value=1_000, max_value=200_000,
                            value=config.retrain.retrain_timesteps, step=1_000)
    force = st.checkbox("Force (ignore new-bar threshold)")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Retrain", width="stretch", type="primary",
                     disabled=job.running or not agents):
            job.start(ticker=ticker, force=force, timesteps=int(steps), agents=agents)
            st.rerun()
    with c2:
        if st.button("Reload", width="stretch", help="Reload models from disk"):
            get_live_predictor(ticker).reload_models()
            st.success("Models reloaded")

    if job.running:
        st.info(f"Retraining… {job.progress}")
    elif job.result:
        if job.result.get("success"):
            st.success(f"Retrained {', '.join(job.result['agents_trained'])} "
                       f"in {job.result['elapsed_sec']:.0f}s")
        else:
            st.warning(job.result.get("error", "Unknown error"))


# ─────────────────────────────────────────────────────────────────────────────
# PANELS
# ─────────────────────────────────────────────────────────────────────────────

def render_header(ticker: str, df: pd.DataFrame):
    job = get_retrain_job()
    is_open = market_open_now(ticker)
    badges = []
    if is_open is True:
        badges.append('<span class="badge live"><span class="dot"></span>Market open</span>')
    elif is_open is False:
        badges.append('<span class="badge"><span class="dot"></span>Market closed</span>')
    badges.append(f'<span class="badge">{esc(ticker)} · 5-min</span>')
    badges.append(f'<span class="badge">Last bar {fmt_bar(df.index[-1])}</span>')
    if job.running:
        badges.append('<span class="badge retrain">⟳ Retraining</span>')
    ui(f"""
    <div class="hdr">
      <div>
        <div class="hdr-title"><span class="grad">Intelligent Stock Trading System</span></div>
        <div class="hdr-sub">RL ensemble (PPO · A2C · DQN · Double DQN) · news sentiment ·
          rule-based risk manager · paper trading</div>
      </div>
      <div class="badges">{''.join(badges)}</div>
    </div>""")


def render_market_overview(df: pd.DataFrame, sentiment_score: float, ticker: str):
    cur = currency(ticker)
    price = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2])
    bar_chg = (price / prev - 1) * 100

    # Change vs the previous session's close
    dates = pd.Index(df.index.date)
    prior = df[dates < dates[-1]]
    ref = float(prior["Close"].iloc[-1]) if len(prior) else float(df["Open"].iloc[0])
    day_chg = (price / ref - 1) * 100
    rsi = float(df["rsi"].iloc[-1])
    atr = float(df["atr"].iloc[-1])
    lo, hi = float(df["Low"].min()), float(df["High"].max())

    def arrow(v):
        return f'<span class="{"pos" if v >= 0 else "neg"}">{"▲" if v >= 0 else "▼"} {abs(v):.2f}%</span>'

    sent_label = ("Bullish" if sentiment_score > 0.1 else
                  "Bearish" if sentiment_score < -0.1 else "Neutral")
    if not config.sentiment.newsapi_key:
        sent_label += " · no news API key"
    rsi_label = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral zone"
    rsi_class = "neg" if rsi > 70 else "pos" if rsi < 30 else ""

    section("Market overview", f"{esc(ticker)} · {len(df):,} bars loaded")
    ui('<div class="tiles">' + "".join([
        tile("Last price", f"{cur}{price:,.2f}", f"{arrow(day_chg)} today · {arrow(bar_chg)} last bar"),
        tile("Period range", f"{cur}{lo:,.0f} – {cur}{hi:,.0f}",
             f"{hi / lo - 1:.1%} from low to high", "sm"),
        tile("RSI (14)", f"{rsi:.1f}", rsi_label, rsi_class),
        tile("Volatility (ATR 14)", f"{cur}{atr:,.2f}", f"{atr / price:.2%} of price"),
        tile("News sentiment", f"{sentiment_score:+.3f}", sent_label, tone(sentiment_score, 0.1)),
    ]) + "</div>")


def render_prediction_panel(predictor: LivePredictor, ticker: str, show_agent_votes: bool,
                            df: pd.DataFrame):
    section("Live prediction", "Ensemble of 4 agents, weighted by validation Sharpe · "
                               "re-scored on every new 5-minute bar")

    if not predictor.models_loaded:
        st.warning(
            "No trained models found in `models/`. Train them with "
            "`python src/train_all.py` — until then every prediction is HOLD."
        )

    latest = predictor.get_latest()
    if latest is None:
        with st.spinner("Running first prediction..."):
            try:
                raw = StockDataLoader().load(ticker, config.live.live_period)
                latest = predictor.predict(raw)
            except DataUnavailableError as e:
                st.error(str(e))
                return
    if latest is None:
        st.info("No prediction yet — the engine runs automatically every 5 minutes.")
        return

    cur = currency(ticker)
    name = latest.action_name
    color = ACTION_COLORS[name]
    ensemble_name = latest.ensemble_action or name
    executed = "Executed on paper" if latest.executed else "No trade executed"
    overridden = (f'<br>Risk manager changed {esc(ensemble_name)} → {esc(name)}'
                  if ensemble_name != name else "")
    stale = ""
    if latest.bar_time and pd.Timestamp(latest.bar_time) < pd.Timestamp(df.index[-1]):
        stale = (f'<div class="note warn">Newer data is available ({fmt_bar(df.index[-1])}). '
                 f'The feed will score it within 5 minutes.</div>')

    signal = f"""
    <div class="card signal" style="--c:{color}">
      <div class="lbl">Signal</div>
      <div class="signal-word">{esc(name)}</div>
      <div class="signal-conf">{latest.confidence:.0%} of the weighted vote for {esc(ensemble_name)}</div>
      <div class="meter"><div style="width:{latest.confidence * 100:.0f}%"></div></div>
      <div class="signal-meta">Bar {fmt_bar(latest.bar_time)} · {executed}{overridden}</div>
      {stale}
    </div>"""

    risk_ok = latest.risk_signal == "OK"
    risk_cls = "pos" if risk_ok else "neg" if latest.risk_signal in ("STOP_LOSS", "MAX_DRAWDOWN") else "warn"
    s = latest.sentiment_score
    reason = ""
    if latest.risk_reason and latest.risk_reason.strip().upper() != latest.risk_signal.upper():
        reason = f'<div class="note">{esc(latest.risk_reason[:140])}</div>'
    agreement = ""
    if latest.agent_votes:
        agree = sum(v.get("action_name") == ensemble_name for v in latest.agent_votes.values())
        agreement = (f'<div class="kv"><span class="k">Agents agreeing</span>'
                     f'<span class="v">{agree} of {len(latest.agent_votes)}</span></div>')
    details = f"""
    <div class="card">
      <div class="lbl">Context</div>
      {agreement}
      <div class="kv"><span class="k">Price at prediction</span>
        <span class="v">{cur}{latest.current_price:,.2f}</span></div>
      <div class="kv"><span class="k">Sentiment input</span>
        <span class="v {tone(s, 0.1)}">{s:+.3f}</span></div>
      <div class="kv"><span class="k">Risk check</span>
        <span class="pill {risk_cls}">{esc(latest.risk_signal.replace('_', ' '))}</span></div>
      {reason}
    </div>"""

    votes = latest.vote_scores or {}
    rows = []
    for label in ("BUY", "HOLD", "SELL"):
        score = float(votes.get(label, 0.0))
        c = ACTION_COLORS[label]
        winner = label == ensemble_name
        rows.append(f"""
        <div class="vote">
          <span class="name" style="color:{c};opacity:{1 if winner else 0.7}">{label}</span>
          <div class="bar"><div style="width:{score * 100:.0f}%;background:{c};
            opacity:{0.95 if winner else 0.45}"></div></div>
          <span class="val">{score:.2f}</span>
        </div>""")
    agents_html = ""
    if show_agent_votes and latest.agent_votes:
        chips = []
        for agent, vote in latest.agent_votes.items():
            an = vote.get("action_name", "HOLD")
            chips.append(f"""
            <div class="agent" style="--c:{ACTION_COLORS.get(an, '#94a3b8')}">
              <div class="an">{esc(STRATEGY_NAMES.get(agent, agent.upper()))}</div>
              <div class="av">{esc(an)}</div>
              <div class="aw">weight {vote.get('weight', 0.0):.2f}</div>
            </div>""")
        agents_html = f'<div class="lbl sub-lbl">Agent votes</div><div class="agents">{"".join(chips)}</div>'
    vote_card = f'<div class="card"><div class="lbl">Weighted vote</div>{"".join(rows)}{agents_html}</div>'

    ui(f'<div class="pred">{signal}{details}{vote_card}</div>')

    with st.expander("Prediction history", expanded=False):
        hist = predictor.get_history_df()
        if hist.empty:
            st.caption("No predictions recorded yet.")
        else:
            st.dataframe(hist.iloc[::-1], width="stretch", hide_index=True)


def render_portfolio(predictor: LivePredictor, price: float, ticker: str):
    cur = currency(ticker)
    snap = predictor.portfolio_snapshot(price)
    pnl_cls = "pos" if snap["pnl"] > 0 else "neg" if snap["pnl"] < 0 else ""
    if snap["shares"] > 0:
        position, pos_sub = f"{snap['shares']:.4f} units", f"entry {cur}{snap['entry_price']:,.2f}"
    else:
        position, pos_sub = "Flat", "no open position"
    status, status_cls = (("Halted", "neg") if snap["trading_halted"] else ("Active", "pos"))

    section("Paper portfolio", "Risk-managed · paper money only")
    ui('<div class="tiles">' + "".join([
        tile("Portfolio value", f"{cur}{snap['portfolio_value']:,.0f}", f"cash {cur}{snap['cash']:,.0f}"),
        tile("P&amp;L", f"{snap['pnl_pct']:+.2%}", f"{cur}{snap['pnl']:+,.0f}", pnl_cls),
        tile("Drawdown", f"{snap['drawdown']:.2%}", f"halts at −{config.risk.max_drawdown_pct:.0%}",
             "neg" if snap["drawdown"] < -0.05 else ""),
        tile("Position", position, f"{pos_sub} · {cur}{snap['position_value']:,.0f}"),
        tile("Trading", status, f"{snap['trades']} executed trades", status_cls),
    ]) + "</div>")


def render_latest_values(df: pd.DataFrame):
    last = df.iloc[-1]
    rows = "".join(
        f"<tr><td>{label}</td><td>{float(last[col]):,.2f}</td></tr>"
        for col, label in [
            ("rsi", "RSI (14)"), ("macd", "MACD"), ("macd_signal", "MACD signal"),
            ("ema_12", "EMA 12"), ("ema_26", "EMA 26"), ("bb_high", "Bollinger upper"),
            ("bb_low", "Bollinger lower"), ("atr", "ATR (14)"),
        ])
    ui(f'<div class="card flush"><table class="t"><thead><tr><th>Indicator</th><th>Latest</th>'
       f'</tr></thead><tbody>{rows}</tbody></table></div>')


def render_model_performance():
    data = load_backtest_results()
    if not data:
        return
    section("Model performance",
            f"Held-out test {data.get('test_start', '')[:10]} → {data.get('test_end', '')[:10]} · "
            f"{data.get('test_bars', '?')} bars · 0.1% cost per side")
    items = sorted(data["strategies"].items(), key=lambda kv: kv[1]["total_return"], reverse=True)
    rows = []
    for key, m in items:
        ret = m["total_return"]
        trades = int(m["trade_count"])
        # Win rate needs a closed round trip; with ≤1 trade the position is still open.
        win = f"{m['win_rate']:.0%}" if trades >= 2 else '<span class="dim">—</span>'
        hl = ' class="hl"' if key == "ensemble" else ""
        rows.append(
            f"<tr{hl}><td>{esc(STRATEGY_NAMES.get(key, key.upper()))}</td>"
            f'<td class="{"pos" if ret > 0 else "neg"}">{ret:+.2%}</td>'
            f"<td>{m['sharpe_ratio']:.2f}</td>"
            f"<td>{m['max_drawdown']:.2%}</td>"
            f"<td>{win}</td><td>{trades}</td>"
            f"<td>{m.get('exposure', 0):.0%}</td></tr>")
    ui(f"""
    <div class="card flush"><table class="t">
      <thead><tr><th>Strategy</th><th>Total return</th><th>Sharpe</th><th>Max drawdown</th>
        <th>Win rate</th><th>Trades</th><th>Time in market</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table></div>""")
    st.caption("Short, strongly trending test window: Sharpe ratios are inflated and not long-run "
               "estimates. Win rate shows “—” when no round trip was closed. "
               f"Updated {data.get('updated_at', '')[:16].replace('T', ' ')}.")


# ─────────────────────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────────────────────

def _bar_labels(idx: pd.DatetimeIndex) -> list:
    """One unique label per bar. Plotting on a category axis spaces the bars
    evenly, so nights, weekends and holidays leave no gaps (Plotly's
    rangebreaks drew stray connecting lines across those gaps)."""
    return list(idx.strftime("%d %b %H:%M"))


def _day_ticks(idx: pd.DatetimeIndex, max_ticks: int = 8):
    labels = _bar_labels(idx)
    days = idx.normalize()
    first = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    step = max(1, int(np.ceil(len(first) / max_ticks)))
    pos = first[::step]
    return [labels[i] for i in pos], [idx[i].strftime("%d %b") for i in pos]


def _layout(fig: go.Figure, height: int, idx: pd.DatetimeIndex) -> go.Figure:
    tickvals, ticktext = _day_ticks(idx)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOT_FONT, size=11, color="#94a3b8"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#111827", bordercolor="#2a3650", font=dict(family=PLOT_FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left",
                    bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        height=height, margin=dict(l=8, r=8, t=34, b=8),
    )
    fig.update_xaxes(type="category", tickvals=tickvals, ticktext=ticktext, tickangle=0,
                     gridcolor="#1a2234", zeroline=False, showline=False,
                     rangeslider_visible=False,
                     showspikes=True, spikecolor="#475569", spikethickness=1, spikedash="dot")
    fig.update_yaxes(gridcolor="#1a2234", zeroline=False, side="right", tickformat=",")
    return fig


def _wall_clock(ts) -> pd.Timestamp:
    """Exchange-local (IST) wall-clock time without tz info."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
    return ts


def build_candlestick_chart(df: pd.DataFrame, predictor: LivePredictor) -> go.Figure:
    x = _bar_labels(df.index)
    # Indices such as ^NSEI report zero volume, so only draw the panel when it has data.
    has_volume = "Volume" in df and float(df["Volume"].fillna(0).sum()) > 0
    if has_volume:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2],
                            vertical_spacing=0.03)
    else:
        fig = make_subplots(rows=1, cols=1)

    fig.add_trace(go.Scatter(x=x, y=df["bb_high"], name="Bollinger band",
                             line=dict(color="rgba(245,158,11,0.45)", width=1, dash="dot"),
                             legendgroup="bb", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=df["bb_low"], name="Bollinger band",
                             line=dict(color="rgba(245,158,11,0.45)", width=1, dash="dot"),
                             fill="tonexty", fillcolor="rgba(245,158,11,0.05)",
                             legendgroup="bb", showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Candlestick(
        x=x, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", increasing=dict(line=dict(color="#06d6a0", width=1), fillcolor="#06d6a0"),
        decreasing=dict(line=dict(color="#ef4444", width=1), fillcolor="#ef4444"),
    ), row=1, col=1)
    for col, name, color in (("ema_12", "EMA 12", "#60a5fa"), ("ema_26", "EMA 26", "#a78bfa")):
        fig.add_trace(go.Scatter(x=x, y=df[col], name=name,
                                 line=dict(color=color, width=1.4)), row=1, col=1)

    # Executed paper trades, plotted at the bar they were made on
    known = set(x)
    trades = [r for r in predictor.get_history() if r.executed and r.bar_time]
    for action, symbol, color, label in ((BUY, "triangle-up", "#06d6a0", "Paper buy"),
                                         (SELL, "triangle-down", "#ef4444", "Paper sell")):
        pts = [(_wall_clock(r.bar_time).strftime("%d %b %H:%M"), r.current_price)
               for r in trades if r.final_action == action]
        pts = [(t, p) for t, p in pts if t in known]
        if pts:
            fig.add_trace(go.Scatter(
                x=[t for t, _ in pts], y=[p for _, p in pts], mode="markers", name=label,
                marker=dict(symbol=symbol, size=13, color=color, line=dict(width=1, color="#fff")),
            ), row=1, col=1)

    if has_volume:
        vol_colors = np.where(df["Close"] >= df["Open"], "rgba(6,214,160,0.5)", "rgba(239,68,68,0.5)")
        fig.add_trace(go.Bar(x=x, y=df["Volume"], name="Volume",
                             marker_color=vol_colors, showlegend=False), row=2, col=1)
    return _layout(fig, 520, df.index)


def build_indicator_chart(df: pd.DataFrame) -> go.Figure:
    x = _bar_labels(df.index)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5],
                        vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=x, y=df["rsi"], name="RSI 14",
                             line=dict(color="#f59e0b", width=1.3)), row=1, col=1)
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(148,163,184,0.05)", line_width=0, row=1, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="rgba(239,68,68,0.6)", line_width=1, row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="rgba(6,214,160,0.6)", line_width=1, row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=df["macd_hist"], name="MACD histogram",
                         marker_color=np.where(df["macd_hist"] >= 0, "rgba(6,214,160,0.55)",
                                               "rgba(239,68,68,0.55)")), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=df["macd"], name="MACD",
                             line=dict(color="#60a5fa", width=1.3)), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=df["macd_signal"], name="Signal",
                             line=dict(color="#a78bfa", width=1.2, dash="dash")), row=2, col=1)
    _layout(fig, 400, df.index)
    fig.update_yaxes(range=[0, 100], tickvals=[30, 50, 70], title_text="RSI", row=1, col=1)
    fig.update_yaxes(title_text="MACD", row=2, col=1)
    fig.update_layout(bargap=0)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    setup_page()
    if AUTOREFRESH_AVAILABLE:
        st_autorefresh(interval=60_000, limit=None, key="data_refresh")

    ticker, period, show_agent_votes = render_sidebar()
    predictor = get_live_predictor(ticker)

    try:
        with st.spinner("Loading market data..."):
            df = load_data(ticker, period)
    except DataUnavailableError as e:
        st.error(f"Could not load data for {ticker}: {e}")
        return
    except ValueError as e:
        st.error(f"Not enough data for {ticker}: {e}")
        return

    sentiment_score = get_sentiment(ticker)
    chart_df = df.copy()
    chart_df.index = pd.DatetimeIndex([_wall_clock(t) for t in chart_df.index])

    render_header(ticker, df)
    render_market_overview(df, sentiment_score, ticker)
    render_prediction_panel(predictor, ticker, show_agent_votes, df)
    render_portfolio(predictor, float(df["Close"].iloc[-1]), ticker)

    section("Price chart", f"{period} of 5-minute candles · EMA 12/26 · Bollinger (20, 2) · paper trades")
    with st.container(border=True):
        st.plotly_chart(build_candlestick_chart(chart_df, predictor), width="stretch",
                        config={"displaylogo": False})

    section("Technical indicators")
    c1, c2 = st.columns([2.2, 1], gap="medium")
    with c1:
        with st.container(border=True):
            st.plotly_chart(build_indicator_chart(chart_df), width="stretch",
                            config={"displaylogo": False})
    with c2:
        render_latest_values(df)

    render_model_performance()

    ui(f"""
    <div class="footer">
      <span>{esc(ticker)} · {len(df):,} bars · {period} @ 5m · rendered {datetime.now().strftime('%H:%M:%S')}</span>
      <span>Paper trading only. Not financial advice. For educational purposes.</span>
    </div>""")


if __name__ == "__main__":
    main()
