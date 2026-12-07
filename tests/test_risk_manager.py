import pytest

from config import config
from env import BUY, HOLD, SELL
from risk_manager import PortfolioState, RiskManager, RiskSignal


def flat(price=100.0, cash=100_000.0, **kw):
    return PortfolioState(cash_balance=cash, shares_held=0.0, current_price=price, **kw)


def holding(price=100.0, entry=100.0, shares=100.0, cash=90_000.0, **kw):
    return PortfolioState(cash_balance=cash, shares_held=shares, current_price=price,
                          entry_price=entry, **kw)


@pytest.fixture
def rm():
    r = RiskManager()
    r.reset(100_000)
    return r


def test_buy_from_flat_is_approved(rm):
    action, signal, _ = rm.apply(BUY, flat())
    assert (action, signal) == (BUY, RiskSignal.OK)
    assert rm.trades_today == 1


def test_non_actionable_signals_are_not_counted(rm):
    """Old bug: SELL while flat counted as a trade and triggered OVERTRADING."""
    for _ in range(20):
        action, signal, _ = rm.apply(SELL, flat())
        assert signal == RiskSignal.OK
    for _ in range(20):
        rm.apply(BUY, holding())
    assert rm.trades_today == 0


def test_overtrading_limit(rm):
    for _ in range(config.risk.max_trades_per_day):
        assert rm.apply(BUY, flat())[1] == RiskSignal.OK
    action, signal, _ = rm.apply(BUY, flat())
    assert (action, signal) == (HOLD, RiskSignal.OVERTRADING)


def test_stop_loss_forces_sell(rm):
    state = holding(price=94.0, entry=100.0)
    action, signal, _ = rm.apply(HOLD, state)
    assert (action, signal) == (SELL, RiskSignal.STOP_LOSS)


def test_drawdown_halt_liquidates_then_blocks(rm):
    rm.peak_portfolio = 200_000
    action, signal, _ = rm.apply(HOLD, holding(price=100.0, cash=90_000.0))
    assert (action, signal) == (SELL, RiskSignal.MAX_DRAWDOWN)
    assert rm.trading_halted
    action, signal, _ = rm.apply(BUY, flat(cash=100_000))
    assert (action, signal) == (HOLD, RiskSignal.MAX_DRAWDOWN)


def test_sentiment_gate_blocks_buys(rm):
    action, signal, _ = rm.apply(BUY, flat(sentiment=-0.8))
    assert (action, signal) == (HOLD, RiskSignal.SENTIMENT)
    assert rm.apply(BUY, flat(sentiment=-0.2))[1] == RiskSignal.OK


def test_position_size_respects_cap(rm):
    state = flat(cash=100_000)
    assert rm.position_size(state) == pytest.approx(100_000 * config.risk.max_position_pct)
