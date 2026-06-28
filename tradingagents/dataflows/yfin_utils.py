"""Yahoo Finance helpers (prices + fundamentals) built on ``yfinance``."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd


def _ticker(symbol: str):
    import yfinance as yf

    return yf.Ticker(symbol.upper())


def get_price_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Return OHLCV data for ``symbol`` between the two dates (inclusive)."""

    import yfinance as yf

    # yfinance treats ``end`` as exclusive; add a day so end_date is included.
    end_inclusive = (
        datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
    ).strftime("%Y-%m-%d")

    data = yf.download(
        symbol.upper(),
        start=start_date,
        end=end_inclusive,
        auto_adjust=True,
        progress=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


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
