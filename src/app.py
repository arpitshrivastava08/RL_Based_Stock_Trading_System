"""
app.py — Streamlit dashboard.

Run from the project root:  streamlit run app.py
"""

import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config  # noqa: E402
from data_loader import DataUnavailableError, StockDataLoader  # noqa: E402
from env import BUY, HOLD, SELL  # noqa: E402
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

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Intelligent Stock Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@300;400;600;700&display=swap');
    .main { background-color: #0a0e1a; }
    .metric-card {
        background: linear-gradient(135deg, #1a1f35 0%, #0d1220 100%);
        border: 1px solid #2a3050;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, #3b82f6, #06d6a0);
    }
    .metric-label { font-family: 'Space Grotesk', sans-serif; font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem; }
    .metric-value { font-family: 'JetBrains Mono', monospace; font-size: 1.6rem; font-weight: 700; color: #e2e8f0; }
    .metric-value.positive { color: #06d6a0; }
    .metric-value.negative { color: #ef4444; }
    .metric-value.neutral  { color: #f59e0b; }
    .positive { color: #06d6a0; }
    .negative { color: #ef4444; }
    .action-buy  { background: linear-gradient(135deg, #064e3b, #065f46); border: 1px solid #06d6a0; border-radius: 12px; padding: 1.5rem; text-align: center; }
    .action-sell { background: linear-gradient(135deg, #450a0a, #7f1d1d); border: 1px solid #ef4444; border-radius: 12px; padding: 1.5rem; text-align: center; }
    .action-hold { background: linear-gradient(135deg, #1c1f2e, #252a3d); border: 1px solid #f59e0b; border-radius: 12px; padding: 1.5rem; text-align: center; }
    .action-text { font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 700; }
    .pred-card {
        background: linear-gradient(135deg, #0d1525 0%, #111827 100%);
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 1.5rem;
    }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
    div[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; }
    .section-header {
        border-left: 4px solid #3b82f6;
        padding-left: 1rem;
        margin: 1.5rem 0 1rem 0;
        font-family: 'Space Grotesk', sans-serif;
        color: #94a3b8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.15em;
    }
    .live-badge {
        display: inline-block;
        background: #064e3b;
        border: 1px solid #06d6a0;
        color: #06d6a0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        margin-left: 0.8rem;
        vertical-align: middle;
        animation: pulse 2s infinite;
    }
    .retrain-badge {
        display: inline-block;
        background: #1c1028;
        border: 1px solid #8b5cf6;
        color: #8b5cf6;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        margin-left: 0.8rem;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.5; }
    }
</style>
""", unsafe_allow_html=True)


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
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        ticker = st.text_input(
            "Stock Symbol", value=config.data.default_ticker,
            help="Yahoo Finance symbol, e.g. ^NSEI, RELIANCE.NS, TCS.NS",
        ).strip().upper() or config.data.default_ticker
        period = st.selectbox(
            "Chart Period (5-minute bars)", options=PERIOD_OPTIONS, index=2,
            help="Yahoo Finance provides at most 60 days of 5-minute history.",
        )
        show_agent_votes = st.checkbox("Show per-agent votes", value=True)

        st.markdown("---")
        st.markdown("### 📡 Live Feed")
        scheduler = get_scheduler()
        last = scheduler.last_refresh(ticker)
        if scheduler.is_running():
            st.success("Refreshing every 5 minutes")
            st.caption(f"Last fetch: {last.strftime('%H:%M:%S') if last else 'pending...'}")
        else:
            st.info("Feed starting...")
        if st.button("Force Refresh Now", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        st.markdown("---")
        st.markdown("### 💼 Paper Portfolio")
        st.caption(f"Starting capital: ₹{config.env.initial_balance:,.0f} · "
                   f"position size ≤ {config.risk.max_position_pct:.0%}")
        if st.button("Reset Paper Portfolio", width="stretch"):
            get_live_predictor(ticker).reset_portfolio(clear_history=True)
            st.rerun()

        st.markdown("---")
        st.markdown("### 🔄 End-of-Day Retrain")
        render_retrain_controls(ticker)

        st.markdown("---")
        with st.expander("⚠️ Risk Parameters"):
            st.markdown(f"Stop-Loss: **{config.risk.stop_loss_pct:.0%}**")
            st.markdown(f"Max Drawdown: **{config.risk.max_drawdown_pct:.0%}**")
            st.markdown(f"Position Limit: **{config.risk.max_position_pct:.0%}**")
            st.markdown(f"Max Trades/Day: **{config.risk.max_trades_per_day}**")
            st.markdown(f"Sentiment Veto: **≤ {config.risk.sentiment_veto_threshold:+.1f}**")

        st.markdown("---")
        st.caption("Intelligent Stock Trading System v2.1")
        st.caption("RL Ensemble · Sentiment · Sliding-Window Retrain")

    return ticker, period, show_agent_votes


def render_retrain_controls(ticker: str):
    job = get_retrain_job()
    state = RetrainState()
    last_time = state.get_last_trained_time(ticker)
    if last_time:
        st.caption(f"Last training: {last_time[:16].replace('T', ' ')}")
        st.caption(f"Data up to: {(state.get_last_bar_time(ticker) or '')[:16]}")
    else:
        st.caption("No training recorded for this ticker yet.")

    agents = st.multiselect("Agents to retrain", ["ppo", "dqn", "ddqn", "a2c"],
                            default=["ppo", "dqn", "ddqn", "a2c"], key="retrain_agents")
    steps = st.number_input("Retrain timesteps", min_value=1_000, max_value=200_000,
                            value=config.retrain.retrain_timesteps, step=1_000)
    force = st.checkbox("Force (ignore new-bar threshold)")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Retrain", width="stretch", disabled=job.running or not agents):
            job.start(ticker=ticker, force=force, timesteps=int(steps), agents=agents)
            st.rerun()
    with c2:
        if st.button("↺ Reload", width="stretch", help="Reload models from disk"):
            get_live_predictor(ticker).reload_models()
            st.success("Models reloaded")

    if job.running:
        st.info(f"⏳ Retraining... {job.progress}")
    elif job.result:
        if job.result.get("success"):
            st.success(f"✓ Retrained {', '.join(job.result['agents_trained'])} "
                       f"in {job.result['elapsed_sec']:.0f}s")
        else:
            st.warning(f"⚠ {job.result.get('error', 'Unknown error')}")


# ─────────────────────────────────────────────────────────────────────────────
# PANELS
# ─────────────────────────────────────────────────────────────────────────────

def metric_card(label: str, value: str, sub: str = "", value_class: str = "",
                value_style: str = "") -> str:
    sub_html = f'<div style="color:#64748b;font-size:0.75rem">{sub}</div>' if sub else ""
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {value_class}" style="{value_style}">{value}</div>
        {sub_html}
    </div>"""


def render_market_overview(df: pd.DataFrame, sentiment_score: float):
    st.markdown('<div class="section-header">📊 Market Overview</div>', unsafe_allow_html=True)
    price = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2])
    change_pct = (price / prev - 1) * 100
    rsi = float(df["rsi"].iloc[-1])
    atr = float(df["atr"].iloc[-1])

    sent_class = "positive" if sentiment_score > 0.1 else "negative" if sentiment_score < -0.1 else "neutral"
    sent_label = "Bullish" if sentiment_score > 0.1 else "Bearish" if sentiment_score < -0.1 else "Neutral"
    rsi_class = "negative" if rsi > 70 else "positive" if rsi < 30 else "neutral"
    rsi_label = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"
    arrow, cls = ("▲", "positive") if change_pct >= 0 else ("▼", "negative")

    cols = st.columns(5)
    cards = [
        metric_card("Last Price", f"₹{price:,.2f}",
                    f'<span class="{cls}">{arrow} {abs(change_pct):.2f}% vs prev bar</span>'),
        metric_card("News Sentiment", f"{sentiment_score:+.3f}", sent_label, sent_class),
        metric_card("RSI (14)", f"{rsi:.1f}", rsi_label, rsi_class),
        metric_card("Period High / Low",
                    f"₹{df['High'].max():,.0f} / ₹{df['Low'].min():,.0f}",
                    value_style="font-size:1.1rem"),
        metric_card("Last Bar", df.index[-1].strftime("%d %b %H:%M"), f"ATR: ₹{atr:.2f}",
                    "neutral", "font-size:1.1rem"),
    ]
    for col, html in zip(cols, cards):
        col.markdown(html, unsafe_allow_html=True)


def render_prediction_panel(predictor: LivePredictor, ticker: str, show_agent_votes: bool):
    st.markdown('<div class="section-header">🤖 Live 5-Min Prediction Engine</div>',
                unsafe_allow_html=True)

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

    col_action, col_details, col_votes = st.columns([1.2, 1.5, 2])

    with col_action:
        action = latest.final_action
        cls = {HOLD: "hold", BUY: "buy", SELL: "sell"}[action]
        emoji = {HOLD: "⏸", BUY: "🟢", SELL: "🔴"}[action]
        color = ACTION_COLORS[latest.action_name]
        note = "executed on paper" if latest.executed else "no trade executed"
        st.markdown(f"""
        <div class="action-{cls}">
            <div style="font-size:3rem;margin-bottom:0.5rem">{emoji}</div>
            <div class="action-text" style="color:{color}">{latest.action_name}</div>
            <div style="font-family:JetBrains Mono;color:#94a3b8;font-size:0.85rem;margin-top:0.5rem">
                Ensemble: {latest.ensemble_action or latest.action_name} · {latest.confidence:.0%} of vote
            </div>
            <div style="font-family:JetBrains Mono;color:#64748b;font-size:0.7rem;margin-top:0.3rem">
                bar {latest.bar_time[5:16]} · {note}
            </div>
        </div>""", unsafe_allow_html=True)

    with col_details:
        risk_color = "#06d6a0" if latest.risk_signal == "OK" else "#ef4444" \
            if latest.risk_signal in ("STOP_LOSS", "MAX_DRAWDOWN") else "#f59e0b"
        s = latest.sentiment_score
        sent_color = "#06d6a0" if s > 0.1 else "#ef4444" if s < -0.1 else "#f59e0b"
        st.markdown(f"""
        <div class="pred-card">
            <div style="margin-bottom:0.8rem">
                <div class="metric-label">Price at Prediction</div>
                <div style="font-family:JetBrains Mono;font-size:1.3rem;color:#e2e8f0">
                    ₹{latest.current_price:,.2f}</div>
            </div>
            <div style="margin-bottom:0.8rem">
                <div class="metric-label">Sentiment</div>
                <div style="font-family:JetBrains Mono;font-size:1.1rem;color:{sent_color}">{s:+.3f}</div>
            </div>
            <div style="margin-bottom:0.8rem">
                <div class="metric-label">Risk Signal</div>
                <div style="font-family:JetBrains Mono;font-size:0.9rem;color:{risk_color}">
                    {latest.risk_signal}</div>
            </div>
            <div style="background:#0a0e1a;border-radius:6px;padding:0.5rem;margin-top:0.5rem">
                <div style="font-family:JetBrains Mono;font-size:0.65rem;color:#475569">
                    {latest.risk_reason[:90]}</div>
            </div>
        </div>""", unsafe_allow_html=True)

    with col_votes:
        st.markdown("**Weighted Vote**")
        votes = latest.vote_scores or {}
        for label in ("BUY", "HOLD", "SELL"):
            score = float(votes.get(label, 0.0))
            color = ACTION_COLORS[label]
            winner = label == (latest.ensemble_action or latest.action_name)
            border = f"border:1px solid {color};" if winner else ""
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:0.6rem;margin:0.3rem 0;
                background:#1a1f35;border-radius:6px;padding:0.4rem 0.6rem;{border}">
                <span style="font-family:JetBrains Mono;font-size:0.75rem;color:{color};width:40px;
                    font-weight:{'700' if winner else '400'}">{label}</span>
                <div style="background:#0d1220;border-radius:4px;flex:1;height:20px;overflow:hidden">
                    <div style="background:{color};height:100%;width:{score * 100:.0f}%;opacity:0.85"></div>
                </div>
                <span style="font-family:JetBrains Mono;font-size:0.7rem;color:#94a3b8;width:40px">
                    {score:.2f}</span>
            </div>""", unsafe_allow_html=True)

        if show_agent_votes and latest.agent_votes:
            st.markdown("**Per-Agent Votes**")
            items = list(latest.agent_votes.items())
            cols = st.columns(len(items))
            for col, (name, vote) in zip(cols, items):
                an = vote.get("action_name", "HOLD")
                c = ACTION_COLORS.get(an, "#94a3b8")
                col.markdown(f"""
                <div style="background:#0d1220;border:1px solid {c};border-radius:8px;
                    padding:0.5rem;text-align:center">
                    <div style="font-family:JetBrains Mono;font-size:0.65rem;color:#64748b">{name.upper()}</div>
                    <div style="font-family:JetBrains Mono;font-size:0.75rem;color:{c};font-weight:700">{an}</div>
                    <div style="font-family:JetBrains Mono;font-size:0.6rem;color:#475569">
                        w={vote.get('weight', 0.0):.2f}</div>
                </div>""", unsafe_allow_html=True)

    with st.expander("📋 Prediction History", expanded=False):
        hist = predictor.get_history_df()
        if hist.empty:
            st.caption("No predictions recorded yet.")
        else:
            st.dataframe(hist.iloc[::-1], width="stretch", hide_index=True)


def render_portfolio(predictor: LivePredictor, price: float):
    st.markdown('<div class="section-header">💼 Paper Portfolio (risk-managed)</div>',
                unsafe_allow_html=True)
    snap = predictor.portfolio_snapshot(price)
    pnl_cls = "positive" if snap["pnl"] >= 0 else "negative"
    position = (f"{snap['shares']:.4f} @ ₹{snap['entry_price']:,.2f}"
                if snap["shares"] > 0 else "Flat")
    status = "HALTED (drawdown)" if snap["trading_halted"] else "Active"

    cols = st.columns(5)
    cards = [
        metric_card("Portfolio Value", f"₹{snap['portfolio_value']:,.0f}",
                    f"cash ₹{snap['cash']:,.0f}", value_style="font-size:1.3rem"),
        metric_card("P&L", f"{snap['pnl_pct']:+.2%}", f"₹{snap['pnl']:+,.0f}", pnl_cls,
                    "font-size:1.3rem"),
        metric_card("Drawdown", f"{snap['drawdown']:.2%}",
                    f"halt at -{config.risk.max_drawdown_pct:.0%}",
                    "negative" if snap["drawdown"] < -0.05 else "", "font-size:1.3rem"),
        metric_card("Position", position, f"₹{snap['position_value']:,.0f}",
                    value_style="font-size:0.95rem"),
        metric_card("Executed Trades", str(snap["trades"]), status,
                    value_style="font-size:1.3rem"),
    ]
    for col, html in zip(cols, cards):
        col.markdown(html, unsafe_allow_html=True)


def render_model_performance():
    data = load_backtest_results()
    if not data:
        return
    st.markdown('<div class="section-header">🧪 Model Performance (held-out test period)</div>',
                unsafe_allow_html=True)
    rows = []
    for name, m in data["strategies"].items():
        rows.append({
            "Strategy": "Buy & Hold" if name == "buy_hold" else name.upper(),
            "Total Return": f"{m['total_return']:+.2%}",
            "Sharpe": f"{m['sharpe_ratio']:.2f}",
            "Max Drawdown": f"{m['max_drawdown']:.2%}",
            "Win Rate": f"{m['win_rate']:.0%}",
            "Trades": int(m["trade_count"]),
            "Time in Market": f"{m.get('exposure', 0):.0%}",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        f"Test window {data.get('test_start', '')[:10]} → {data.get('test_end', '')[:10]} "
        f"({data.get('test_bars', '?')} bars, {data.get('ticker', '')}) · "
        f"updated {data.get('updated_at', '')[:16].replace('T', ' ')} · "
        "backtests use full allocation and 0.1% cost per side"
    )


# ─────────────────────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────────────────────

def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
        font=dict(family="JetBrains Mono", color="#94a3b8"),
        xaxis_rangeslider_visible=False, showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, bgcolor="rgba(0,0,0,0)"),
        height=height, margin=dict(l=0, r=0, t=30, b=0),
    )
    fig.update_xaxes(gridcolor="#1e2439", zerolinecolor="#1e2439",
                     rangebreaks=[dict(bounds=["sat", "mon"]),
                                  dict(bounds=[15.5, 9.25], pattern="hour")])
    fig.update_yaxes(gridcolor="#1e2439", zerolinecolor="#1e2439")
    return fig


def _wall_clock(ts) -> pd.Timestamp:
    """Exchange-local (IST) wall-clock time without tz info, for Plotly rangebreaks."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
    return ts


def build_candlestick_chart(df: pd.DataFrame, predictor: LivePredictor) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25],
                        vertical_spacing=0.03, subplot_titles=["Price", "Volume"])
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", increasing_line_color="#06d6a0", decreasing_line_color="#ef4444",
    ), row=1, col=1)
    for col, name, color in (("ema_12", "EMA 12", "#3b82f6"), ("ema_26", "EMA 26", "#8b5cf6")):
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name,
                                 line=dict(color=color, width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["bb_high"], name="BB Upper",
                             line=dict(color="#f59e0b", width=1, dash="dot"), opacity=0.7), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["bb_low"], name="BB Lower",
                             line=dict(color="#f59e0b", width=1, dash="dot"),
                             fill="tonexty", fillcolor="rgba(245,158,11,0.05)", opacity=0.7), row=1, col=1)

    # Executed paper trades, plotted at the bar they were made on
    trades = [r for r in predictor.get_history() if r.executed and r.bar_time]
    start = df.index.min()
    for action, symbol, color, label in ((BUY, "triangle-up", "#06d6a0", "Paper BUY"),
                                         (SELL, "triangle-down", "#ef4444", "Paper SELL")):
        pts = [(_wall_clock(r.bar_time), r.current_price) for r in trades if r.final_action == action]
        pts = [(t, p) for t, p in pts if t >= start]
        if pts:
            fig.add_trace(go.Scatter(
                x=[t for t, _ in pts], y=[p for _, p in pts], mode="markers", name=label,
                marker=dict(symbol=symbol, size=14, color=color, line=dict(width=1, color="#fff")),
            ), row=1, col=1)

    vol_colors = np.where(df["Close"] >= df["Open"], "#06d6a0", "#ef4444")
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker_color=vol_colors, opacity=0.6), row=2, col=1)
    return _layout(fig, 550)


def build_indicator_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5],
                        subplot_titles=["RSI (14)", "MACD"], vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=df.index, y=df["rsi"], name="RSI",
                             line=dict(color="#f59e0b", width=2)), row=1, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef4444", annotation_text="Overbought", row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#06d6a0", annotation_text="Oversold", row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["macd"], name="MACD",
                             line=dict(color="#3b82f6", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["macd_signal"], name="Signal",
                             line=dict(color="#8b5cf6", width=1.5, dash="dash")), row=2, col=1)
    fig.add_trace(go.Bar(x=df.index, y=df["macd_hist"], name="Histogram",
                         marker_color=np.where(df["macd_hist"] >= 0, "#06d6a0", "#ef4444"),
                         opacity=0.6), row=2, col=1)
    return _layout(fig, 380)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if AUTOREFRESH_AVAILABLE:
        st_autorefresh(interval=60_000, limit=None, key="data_refresh")

    job = get_retrain_job()
    retrain_badge = '<span class="retrain-badge">⟳ RETRAINING</span>' if job.running else ""
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0d1220 0%,#1a1f35 50%,#0d1220 100%);
        border:1px solid #2a3050;border-radius:16px;padding:2rem;margin-bottom:2rem;text-align:center">
        <div style="font-family:'Space Grotesk',sans-serif;font-size:2rem;font-weight:700;
            background:linear-gradient(90deg,#3b82f6,#06d6a0,#8b5cf6);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:0.5rem">
            📈 Intelligent Stock Trading System <span class="live-badge">● LIVE</span> {retrain_badge}
        </div>
        <div style="font-family:JetBrains Mono;color:#64748b;font-size:0.85rem">
            Reinforcement Learning • Sentiment Analysis • Ensemble • Sliding Window Retrain
        </div>
    </div>""", unsafe_allow_html=True)

    ticker, period, show_agent_votes = render_sidebar()

    predictor = get_live_predictor(ticker)
    ensure_live_feed(ticker)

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
    chart_df.index = [_wall_clock(t) for t in chart_df.index]

    render_market_overview(df, sentiment_score)
    render_prediction_panel(predictor, ticker, show_agent_votes)
    render_portfolio(predictor, float(df["Close"].iloc[-1]))

    st.markdown('<div class="section-header">📉 Price Chart (with paper trades)</div>',
                unsafe_allow_html=True)
    st.plotly_chart(build_candlestick_chart(chart_df, predictor), width="stretch")

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown('<div class="section-header">📊 Technical Indicators</div>', unsafe_allow_html=True)
        st.plotly_chart(build_indicator_chart(chart_df), width="stretch")
    with c2:
        st.markdown('<div class="section-header">📋 Latest Values</div>', unsafe_allow_html=True)
        last = df.iloc[-1]
        rows = [{"Indicator": label, "Value": f"{float(last[col]):,.2f}"} for col, label in [
            ("rsi", "RSI(14)"), ("macd", "MACD"), ("macd_signal", "MACD Signal"),
            ("ema_12", "EMA(12)"), ("ema_26", "EMA(26)"), ("bb_high", "BB Upper"),
            ("bb_low", "BB Lower"), ("atr", "ATR(14)"),
        ]]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    render_model_performance()

    st.markdown("---")
    f1, f2, f3 = st.columns(3)
    f1.caption(f"Data: {len(df)} bars | {ticker} | {period} @ 5m")
    f2.caption(f"Rendered: {datetime.now().strftime('%H:%M:%S')}")
    f3.caption("Paper trading only. Not financial advice. Educational purposes.")


if __name__ == "__main__":
    main()
