"""
data_loader.py — Market data download, caching and archiving.

* `load()` fetches OHLCV bars from Yahoo Finance and caches them as CSV.
  Recent downloads (younger than config.data.cache_ttl_minutes) are reused.
  If Yahoo is unreachable, the last cached CSV is used instead.
* Yahoo only serves ~60 days of 5-minute history, so every intraday download
  is also merged into a per-ticker archive (data/<TICKER>_<interval>_archive.csv).
  `load_history()` returns that archive, which grows every time the system
  runs. This is what training and the sliding-window retrainer use.

No synthetic data is ever generated: if real data is unavailable the loader
raises a clear error instead of silently returning made-up prices.
"""

import os
import time
from datetime import datetime
from typing import Optional

import pandas as pd

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:  # pragma: no cover - yfinance is a hard requirement
    YFINANCE_AVAILABLE = False

from config import config
from logger import get_logger

logger = get_logger(__name__)

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
MARKET_TZ = "Asia/Kolkata"


class DataUnavailableError(RuntimeError):
    """Raised when neither Yahoo Finance nor the local cache has data."""


class StockDataLoader:

    def __init__(self, data_dir: str = None):
        self.data_dir = data_dir or config.data.csv_dir
        os.makedirs(self.data_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def load(
        self,
        ticker: str = "^NSEI",
        period: str = "60d",
        interval: str = None,
        force_download: bool = False,
    ) -> pd.DataFrame:
        """
        Return OHLCV bars for `ticker`.

        Args:
            ticker: Yahoo Finance symbol (e.g. ^NSEI, RELIANCE.NS)
            period: Yahoo period string (e.g. 5d, 60d, 1y). Intraday periods
                longer than 60 days are capped to 60 days — use
                load_history() for longer intraday history.
            interval: Bar size (5m, 15m, 1h, 1d ...). Defaults to config.
            force_download: Skip the short-lived CSV cache.
        """
        interval = self._normalize_interval(interval or config.data.default_interval)
        period = self._normalize_period(period, interval)
        csv_path = self._csv_path(ticker, period, interval)

        if not force_download and os.path.exists(csv_path):
            age_min = self._file_age_minutes(csv_path)
            if age_min < config.data.cache_ttl_minutes:
                logger.info(f"Loading {ticker} from cache ({age_min:.1f} min old)")
                cached = self._load_csv(csv_path)
                if cached is not None and not cached.empty:
                    return cached

        df = self._download_from_api(ticker, period, interval)

        if df is None or df.empty:
            logger.warning(f"Download failed for {ticker}; trying local cache {csv_path}")
            df = self._load_csv(csv_path)
            if (df is None or df.empty) and self._is_intraday(interval):
                df = self._load_csv(self._archive_path(ticker, interval))
            if df is None or df.empty:
                raise DataUnavailableError(
                    f"No data available for {ticker} ({period}, {interval}): "
                    "Yahoo Finance returned nothing and there is no local cache."
                )
            return df

        df.to_csv(csv_path)
        logger.info(f"Saved {ticker}: {len(df)} rows -> {csv_path}")
        if self._is_intraday(interval):
            self._merge_into_archive(ticker, interval, df)
        return df

    def load_history(
        self,
        ticker: str = "^NSEI",
        interval: str = None,
        refresh: bool = True,
    ) -> pd.DataFrame:
        """
        Return the longest available history for `ticker`.

        Intraday: refreshes the archive with the latest 60 days (if `refresh`)
        and returns the whole archive. Daily or longer: downloads the maximum
        period directly.
        """
        interval = self._normalize_interval(interval or config.data.default_interval)
        if not self._is_intraday(interval):
            return self.load(ticker, period="max", interval=interval)

        if refresh:
            try:
                self.load(ticker, period=f"{config.data.max_intraday_days}d", interval=interval)
            except DataUnavailableError as e:
                logger.warning(f"Archive refresh failed: {e}")

        archive = self._load_csv(self._archive_path(ticker, interval))
        if archive is None or archive.empty:
            raise DataUnavailableError(
                f"No intraday history for {ticker} ({interval}). "
                "Run once with internet access to build the local archive."
            )
        logger.info(
            f"History for {ticker} ({interval}): {len(archive)} bars "
            f"{archive.index.min()} -> {archive.index.max()}"
        )
        return archive

    # ------------------------------------------------------------------
    # DOWNLOAD
    # ------------------------------------------------------------------

    def _download_from_api(self, ticker: str, period: str, interval: str) -> Optional[pd.DataFrame]:
        if not YFINANCE_AVAILABLE:
            logger.warning("yfinance not installed.")
            return None

        logger.info(f"Downloading {ticker} ({period}, {interval})")
        for attempt in range(1, 4):
            try:
                df = yf.download(
                    ticker, period=period, interval=interval,
                    auto_adjust=False, progress=False, threads=False,
                )
                if df is None or df.empty:
                    # The per-ticker endpoint sometimes works when download() fails.
                    df = yf.Ticker(ticker).history(
                        period=period, interval=interval, auto_adjust=False,
                    )
                if df is not None and not df.empty:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
                    df = self._standardize(df)
                    if not df.empty:
                        return df
            except Exception as e:
                logger.warning(f"Attempt {attempt}/3 failed for {ticker}: {e}")
            if attempt < 3:
                time.sleep(1.5 * attempt)
        return None

    # ------------------------------------------------------------------
    # ARCHIVE
    # ------------------------------------------------------------------

    def _merge_into_archive(self, ticker: str, interval: str, new_df: pd.DataFrame) -> None:
        path = self._archive_path(ticker, interval)
        old = self._load_csv(path)
        merged = new_df if old is None or old.empty else pd.concat([old, new_df])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged.index.name = "Datetime"
        merged.to_csv(path)
        added = len(merged) - (0 if old is None else len(old))
        logger.info(f"Archive {os.path.basename(path)}: {len(merged)} bars (+{added})")

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_interval(interval: str) -> str:
        i = str(interval).strip().lower()
        alias = {"1min": "1m", "2min": "2m", "5min": "5m", "15min": "15m",
                 "30min": "30m", "60min": "60m"}
        return alias.get(i, i)

    @staticmethod
    def _is_intraday(interval: str) -> bool:
        return interval.endswith("m") and not interval.endswith("mo") or interval.endswith("h")

    @staticmethod
    def _period_to_days(period: str) -> Optional[int]:
        p = str(period).strip().lower()
        try:
            if p.endswith("mo"):
                return int(p[:-2]) * 30
            if p.endswith("d"):
                return int(p[:-1])
            if p.endswith("y"):
                return int(p[:-1]) * 365
        except ValueError:
            return None
        return None

    def _normalize_period(self, period: str, interval: str) -> str:
        """Yahoo serves at most ~60 days of sub-hourly bars; cap the request."""
        p = str(period).strip().lower()
        if self._is_intraday(interval) and not interval.endswith("h"):
            days = self._period_to_days(p)
            limit = config.data.max_intraday_days
            if p == "max" or days is None or days > limit:
                if p != f"{limit}d":
                    logger.info(f"Intraday period '{p}' capped to {limit}d (Yahoo limit)")
                return f"{limit}d"
            return f"{days}d"
        return p

    def _load_csv(self, filepath: str) -> Optional[pd.DataFrame]:
        if not os.path.exists(filepath):
            return None
        try:
            df = pd.read_csv(filepath, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True).tz_convert(MARKET_TZ)
            return self._standardize(df)
        except Exception as e:
            logger.warning(f"Could not read {filepath}: {e}")
            return None

    @staticmethod
    def _standardize(df: pd.DataFrame) -> pd.DataFrame:
        """Canonical OHLCV columns, numeric dtype, sorted tz-aware index."""
        rename = {}
        for col in df.columns:
            c = str(col).strip().lower()
            if c in ("open", "high", "low", "close", "volume"):
                rename[col] = c.capitalize()
            elif c == "adj close" and "Close" not in df.columns and "close" not in df.columns:
                rename[col] = "Close"
        df = df.rename(columns=rename)
        df = df[[c for c in OHLCV if c in df.columns]].copy()
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=[c for c in ["Open", "High", "Low", "Close"] if c in df.columns])
        if "Volume" in df.columns:
            df["Volume"] = df["Volume"].fillna(0)

        idx = pd.to_datetime(df.index)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        df.index = idx.tz_convert(MARKET_TZ)
        df.index.name = "Datetime"
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df

    def _csv_path(self, ticker: str, period: str, interval: str) -> str:
        return os.path.join(self.data_dir, f"{self._safe(ticker)}_{period}_{interval}.csv")

    def _archive_path(self, ticker: str, interval: str) -> str:
        return os.path.join(self.data_dir, f"{self._safe(ticker)}_{interval}_archive.csv")

    @staticmethod
    def _safe(ticker: str) -> str:
        return ticker.replace("^", "IDX_").replace(".", "_").replace("&", "_")

    @staticmethod
    def _file_age_minutes(filepath: str) -> float:
        return (datetime.now().timestamp() - os.path.getmtime(filepath)) / 60.0
