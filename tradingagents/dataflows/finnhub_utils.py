"""Optional Finnhub helpers.

These functions enrich the news and insider-sentiment reports when a
``FINNHUB_API_KEY`` environment variable is available. Without a key they
degrade gracefully and return an informative message instead of raising.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import requests

_BASE = "https://finnhub.io/api/v1"


def _api_key() -> str | None:
    return os.getenv("FINNHUB_API_KEY")


def _get(path: str, params: dict):
    key = _api_key()
    if not key:
        return None
    params = {**params, "token": key}
    try:
        resp = requests.get(f"{_BASE}/{path}", params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception:  # noqa: BLE001
        return None


def get_company_news(symbol: str, curr_date: str, look_back_days: int = 7) -> str:
    if not _api_key():
        return ""  # silently skip; Google News already covers headlines

    end = datetime.strptime(curr_date, "%Y-%m-%d")
    start = end - timedelta(days=look_back_days)
    data = _get(
        "company-news",
        {
            "symbol": symbol.upper(),
            "from": start.strftime("%Y-%m-%d"),
            "to": curr_date,
        },
    )
    if not data:
        return ""

    lines = [f"## Finnhub company news for {symbol.upper()} (last {look_back_days} days)\n"]
    for item in data[:25]:
        headline = item.get("headline", "")
        summary = item.get("summary", "")
        source = item.get("source", "")
        lines.append(f"- **{headline}** ({source})\n  {summary}")
    return "\n".join(lines)


def get_insider_sentiment(symbol: str, curr_date: str, look_back_days: int = 30) -> str:
    if not _api_key():
        return ""

    end = datetime.strptime(curr_date, "%Y-%m-%d")
    start = end - timedelta(days=look_back_days)
    data = _get(
        "stock/insider-sentiment",
        {
            "symbol": symbol.upper(),
            "from": start.strftime("%Y-%m-%d"),
            "to": curr_date,
        },
    )
    if not data or not data.get("data"):
        return ""

    lines = [f"## Insider sentiment for {symbol.upper()}\n", "| Period | Net change (MSPR) | Net shares |", "| --- | --- | --- |"]
    for row in data["data"]:
        period = f"{row.get('year')}-{row.get('month'):02d}"
        lines.append(f"| {period} | {row.get('mspr')} | {row.get('change')} |")
    return "\n".join(lines)
