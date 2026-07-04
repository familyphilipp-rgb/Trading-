"""Data-flow package: live and cached market-data access for the agents."""

from .config import get_config, set_config
from .interface import (
    get_company_news,
    get_fundamentals,
    get_global_news,
    get_social_sentiment,
    get_stockstats_indicators_report,
    get_yfin_data,
    get_yfin_data_window,
)

__all__ = [
    "get_config",
    "set_config",
    "get_company_news",
    "get_fundamentals",
    "get_global_news",
    "get_social_sentiment",
    "get_stockstats_indicators_report",
    "get_yfin_data",
    "get_yfin_data_window",
]
