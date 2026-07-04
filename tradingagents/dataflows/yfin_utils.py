"""Yahoo Finance helpers (prices + fundamentals) built on ``yfinance``.

Price fetches are cached both in-memory (per process) and on disk so a single
analysis run doesn't re-download the same window for every indicator, and so an
offline / cached mode can replay past data reproducibly.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta

import pandas as pd

# In-memory cache: (symbol, start, end) -> DataFrame
_MEM_CACHE: dict[tuple[str, str, str], pd.DataFrame] = {}


def _ticker(symbol: str):
    import yfinance as yf

    return yf.Ticker(symbol.upper())


def _cache_paths(symbol: str, start_date: str, end_date: str):
    from .config import get_config

    cfg = get_config()
    cache_dir = cfg["data_cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    key = f"{symbol.upper()}_{start_date}_{end_date}"
    digest = hashlib.md5(key.encode()).hexdigest()[:16]
    return cache_dir, os.path.join(cache_dir, f"price_{symbol.upper()}_{digest}.csv")


def get_price_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Return OHLCV data for ``symbol`` between the two dates (inclusive).

    Honours the ``online_tools`` config flag: when False, data is served purely
    from cache (memory then disk) and never downloaded.
    """

    from .config import get_config

    symbol = symbol.upper()
    key = (symbol, start_date, end_date)
    if key in _MEM_CACHE:
        return _MEM_CACHE[key].copy()

    online = get_config().get("online_tools", True)
    _, disk_path = _cache_paths(symbol, start_date, end_date)

    # Try the disk cache first.
    if os.path.exists(disk_path):
        try:
            df = pd.read_csv(disk_path, index_col=0, parse_dates=True)
            _MEM_CACHE[key] = df
            return df.copy()
        except Exception:  # noqa: BLE001
            pass

    if not online:
        return pd.DataFrame()  # offline and not cached -> empty

    import yfinance as yf

    # yfinance treats ``end`` as exclusive; add a day so end_date is included.
    end_inclusive = (
        datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
    ).strftime("%Y-%m-%d")

    data = yf.download(
        symbol,
        start=start_date,
        end=end_inclusive,
        auto_adjust=True,
        progress=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    _MEM_CACHE[key] = data
    if not data.empty:
        try:
            data.to_csv(disk_path)
        except Exception:  # noqa: BLE001
            pass
    return data.copy()


def get_price_report(symbol: str, start_date: str, end_date: str) -> str:
    df = get_price_data(symbol, start_date, end_date)
    if df.empty:
        return f"No price data available for {symbol} between {start_date} and {end_date}."

    df = df.reset_index().round(2)
    header = (
        f"## Daily price data for {symbol.upper()} "
        f"({start_date} to {end_date})\n\n"
    )
    return header + df.to_string(index=False)


def get_fundamentals_report(symbol: str) -> str:
    """Summarise key fundamentals using yfinance's ``info`` dictionary."""

    try:
        info = _ticker(symbol).info or {}
    except Exception as exc:  # noqa: BLE001
        return f"Could not retrieve fundamentals for {symbol}: {exc}"

    fields = [
        ("Company", "longName"),
        ("Sector", "sector"),
        ("Industry", "industry"),
        ("Market Cap", "marketCap"),
        ("Trailing P/E", "trailingPE"),
        ("Forward P/E", "forwardPE"),
        ("PEG Ratio", "pegRatio"),
        ("Price/Book", "priceToBook"),
        ("Profit Margin", "profitMargins"),
        ("Return on Equity", "returnOnEquity"),
        ("Revenue Growth", "revenueGrowth"),
        ("Earnings Growth", "earningsGrowth"),
        ("Debt/Equity", "debtToEquity"),
        ("Current Ratio", "currentRatio"),
        ("Free Cash Flow", "freeCashflow"),
        ("Dividend Yield", "dividendYield"),
        ("52w High", "fiftyTwoWeekHigh"),
        ("52w Low", "fiftyTwoWeekLow"),
        ("Beta", "beta"),
        ("Analyst Target", "targetMeanPrice"),
        ("Recommendation", "recommendationKey"),
    ]

    lines = [f"## Fundamental snapshot for {symbol.upper()}\n", "| Metric | Value |", "| --- | --- |"]
    for label, key in fields:
        val = info.get(key)
        if val is not None:
            lines.append(f"| {label} | {val} |")

    summary = info.get("longBusinessSummary")
    if summary:
        lines.append("\n### Business summary\n")
        lines.append(summary)

    return "\n".join(lines)
