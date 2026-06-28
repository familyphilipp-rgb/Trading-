"""High-level data interface used by the agent toolkit.

Each function returns a Markdown string suitable for handing directly to an
LLM. They compose the lower-level utility modules and degrade gracefully when
optional data sources (Finnhub, Reddit) are unavailable.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from . import finnhub_utils, googlenews_utils, reddit_utils, stockstats_utils, yfin_utils
from .config import get_config


def _offset_date(curr_date: str, days: int) -> str:
    return (datetime.strptime(curr_date, "%Y-%m-%d") - timedelta(days=days)).strftime(
        "%Y-%m-%d"
    )


# --------------------------------------------------------------------------- #
# Market / technical data
# --------------------------------------------------------------------------- #
def get_yfin_data(symbol: str, start_date: str, end_date: str) -> str:
    return yfin_utils.get_price_report(symbol, start_date, end_date)


def get_yfin_data_window(symbol: str, curr_date: str, look_back_days: int = 30) -> str:
    return yfin_utils.get_price_report(
        symbol, _offset_date(curr_date, look_back_days), curr_date
    )


def get_stockstats_indicators_report(
    symbol: str, indicators, curr_date: str, look_back_days: int = 30
) -> str:
    return stockstats_utils.get_indicators_report(
        symbol, indicators, curr_date, look_back_days
    )


# --------------------------------------------------------------------------- #
# Fundamentals
# --------------------------------------------------------------------------- #
def get_fundamentals(symbol: str, curr_date: str) -> str:
    return yfin_utils.get_fundamentals_report(symbol)


# --------------------------------------------------------------------------- #
# News
# --------------------------------------------------------------------------- #
def get_company_news(symbol: str, curr_date: str, look_back_days: int = 7) -> str:
    parts = [googlenews_utils.get_news_report(symbol, curr_date)]
    finnhub_report = finnhub_utils.get_company_news(symbol, curr_date, look_back_days)
    if finnhub_report:
        parts.append(finnhub_report)
    return "\n\n".join(parts)


def get_global_news(curr_date: str, look_back_days: int = 7) -> str:
    return googlenews_utils.get_news_report(
        "world economy markets macroeconomics federal reserve", curr_date
    )


# --------------------------------------------------------------------------- #
# Social-media sentiment
# --------------------------------------------------------------------------- #
def get_social_sentiment(symbol: str, curr_date: str, look_back_days: int = 14) -> str:
    parts = []
    reddit_report = reddit_utils.get_reddit_report(symbol, curr_date)
    if reddit_report:
        parts.append(reddit_report)

    insider = finnhub_utils.get_insider_sentiment(symbol, curr_date, look_back_days)
    if insider:
        parts.append(insider)

    if not parts:
        # Fall back to news-derived sentiment when no social source is reachable.
        parts.append(
            googlenews_utils.get_news_report(f"{symbol} stock sentiment", curr_date)
        )
    return "\n\n".join(parts)
