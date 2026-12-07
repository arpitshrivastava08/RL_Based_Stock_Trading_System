"""
live_runner.py — Background market-data refresh (+ optional Socket.IO push).

A single DataRefreshScheduler thread per process polls Yahoo Finance every
5 minutes for each subscribed ticker and calls the registered callback for
that ticker (the dashboard registers the ticker's LivePredictor).

`start_live_feed()` is idempotent: calling it again from another Streamlit
session or rerun only adds new tickers, it never starts a second thread or
registers a duplicate callback.

Socket.IO is optional — install `python-socketio` and `eventlet` to push each
new bar to browser clients on port 5001.
"""

import threading
from datetime import datetime
from typing import Callable, Dict, List, Optional

import pandas as pd

from config import config
from data_loader import StockDataLoader
from logger import get_logger

logger = get_logger(__name__)

try:
    import eventlet
    import socketio
    SOCKETIO_AVAILABLE = True
except ImportError:
    SOCKETIO_AVAILABLE = False

REFRESH_INTERVAL_SEC = config.live.prediction_interval_sec
SOCKETIO_PORT = 5001


class SocketIOServer:
    """Pushes the latest bar to connected Socket.IO clients."""

    def __init__(self):
        self.sio = None
        self.connected_clients: set = set()
        self._started = False
        if not SOCKETIO_AVAILABLE:
            return
        self.sio = socketio.Server(cors_allowed_origins="*", async_mode="eventlet",
                                   logger=False, engineio_logger=False)
        self.app = socketio.WSGIApp(self.sio)

        @self.sio.event
        def connect(sid, environ):
            self.connected_clients.add(sid)
            logger.info(f"Client connected: {sid}")

        @self.sio.event
        def disconnect(sid):
            self.connected_clients.discard(sid)
            logger.info(f"Client disconnected: {sid}")

    def start(self):
        if self.sio is None or self._started:
            return
        self._started = True

        def _run():
            logger.info(f"Socket.IO server listening on :{SOCKETIO_PORT}")
            try:
                eventlet.wsgi.server(eventlet.listen(("0.0.0.0", SOCKETIO_PORT)),
                                     self.app, log_output=False)
            except Exception as e:
                logger.error(f"Socket.IO server stopped: {e}")

        threading.Thread(target=_run, daemon=True, name="socketio").start()

    def push(self, ticker: str, df: pd.DataFrame):
        if self.sio is None or df is None or df.empty or not self.connected_clients:
            return
        try:
            row = df.iloc[-1]
            self.sio.emit("data_update", {
                "ticker": ticker,
                "timestamp": str(df.index[-1]),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]),
                "rows_total": len(df),
            })
        except Exception as e:
            logger.error(f"Push error: {e}")

    def heartbeat(self):
        if self.sio is not None and self.connected_clients:
            self.sio.emit("heartbeat", {"time": datetime.now().isoformat()})


class DataRefreshScheduler:
    """Background loop that refreshes data for every subscribed ticker."""

    def __init__(self, sio_server: SocketIOServer):
        self.sio = sio_server
        self.loader = StockDataLoader()
        self._callbacks: Dict[str, Callable] = {}
        self._cache: Dict[str, pd.DataFrame] = {}
        self._last_refresh: Dict[str, datetime] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def tickers(self) -> List[str]:
        with self._lock:
            return list(self._callbacks)

    def subscribe(self, ticker: str, callback: Optional[Callable] = None) -> bool:
        """Subscribe a ticker (one callback per ticker). Returns True if new."""
        with self._lock:
            is_new = ticker not in self._callbacks
            if is_new or callback is not None:
                self._callbacks[ticker] = callback or self._callbacks.get(ticker)
        if is_new:
            logger.info(f"Subscribed: {ticker}")
            self._wake.set()  # fetch the new ticker right away
        return is_new

    def get_latest(self, ticker: str) -> Optional[pd.DataFrame]:
        return self._cache.get(ticker)

    def last_refresh(self, ticker: str) -> Optional[datetime]:
        return self._last_refresh.get(ticker)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.is_running():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="data-refresh")
        self._thread.start()
        logger.info("Data refresh scheduler started")

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=10)
        logger.info("Data refresh scheduler stopped")

    def _loop(self):
        while not self._stop.is_set():
            self._fetch_due()
            self.sio.heartbeat()
            self._wake.wait(timeout=30)
            self._wake.clear()

    def _fetch_due(self):
        now = datetime.now()
        for ticker in self.tickers:
            last = self._last_refresh.get(ticker)
            if last is not None and (now - last).total_seconds() < REFRESH_INTERVAL_SEC:
                continue
            self._last_refresh[ticker] = now
            try:
                df = self.loader.load(ticker=ticker, period=config.live.live_period,
                                      interval=config.data.default_interval,
                                      force_download=True)
            except Exception as e:
                logger.error(f"Refresh failed for {ticker}: {e}")
                continue
            self._cache[ticker] = df
            self.sio.push(ticker, df)
            callback = self._callbacks.get(ticker)
            if callback is not None:
                try:
                    callback(ticker, df)
                except Exception as e:
                    logger.error(f"Callback error for {ticker}: {e}", exc_info=True)


_sio_server = SocketIOServer()
_scheduler = DataRefreshScheduler(_sio_server)


def start_live_feed(tickers: List[str] = None, callback: Callable = None) -> DataRefreshScheduler:
    """Subscribe `tickers` (with `callback`) and make sure the loop is running."""
    for t in tickers or [config.data.default_ticker]:
        _scheduler.subscribe(t, callback)
    _sio_server.start()
    _scheduler.start()
    return _scheduler


def stop_live_feed():
    _scheduler.stop()


def get_scheduler() -> DataRefreshScheduler:
    return _scheduler
