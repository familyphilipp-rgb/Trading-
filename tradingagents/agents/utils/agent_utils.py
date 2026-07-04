"""Toolkit of LangChain tools exposed to the analyst agents."""

from __future__ import annotations

from typing import Annotated, List

from langchain_core.messages import RemoveMessage
from langchain_core.tools import tool

from tradingagents.dataflows import interface
from tradingagents.default_config import DEFAULT_CONFIG


def create_msg_delete():
    """Node that clears the message history between analysts.

    Each analyst runs its own tool-calling loop; we wipe the messages (leaving a
    single placeholder so the graph stays valid) before the next analyst starts
    so their tool calls don't bleed into one another.
    """

    def delete_messages(state):
        messages = state["messages"]
        removals = [RemoveMessage(id=m.id) for m in messages if m.id is not None]
        from langchain_core.messages import HumanMessage

        return {"messages": removals + [HumanMessage(content="Continue.")]}

    return delete_messages


class Toolkit:
    """Bundles the data-access tools and shares config with them."""

    _config = DEFAULT_CONFIG.copy()

    @classmethod
    def update_config(cls, config: dict):
        cls._config.update(config)

    @property
    def config(self):
        return self._config

    def __init__(self, config: dict | None = None):
        if config:
            self.update_config(config)

    # ----- Market / technical ------------------------------------------ #
    @staticmethod
    @tool
    def get_YFin_data(
        symbol: Annotated[str, "ticker symbol of the company"],
        curr_date: Annotated[str, "current trading date, YYYY-MM-DD"],
    ) -> str:
        """Retrieve recent daily OHLCV price data for a ticker (last 30 days)."""
        return interface.get_yfin_data_window(symbol, curr_date, look_back_days=30)

    @staticmethod
    @tool
    def get_stockstats_indicators_report(
        symbol: Annotated[str, "ticker symbol of the company"],
        curr_date: Annotated[str, "current trading date, YYYY-MM-DD"],
        indicators: Annotated[
            List[str],
            "list of technical indicators to compute, e.g. ['close_50_sma','macd','rsi','boll_ub','atr']",
        ],
    ) -> str:
        """Compute a report of technical indicators (SMA/EMA/MACD/RSI/Bollinger/ATR/...)."""
        return interface.get_stockstats_indicators_report(
            symbol, indicators, curr_date, look_back_days=30
        )

    # ----- Fundamentals ------------------------------------------------- #
    @staticmethod
    @tool
    def get_fundamentals(
        symbol: Annotated[str, "ticker symbol of the company"],
        curr_date: Annotated[str, "current trading date, YYYY-MM-DD"],
    ) -> str:
        """Retrieve a fundamentals snapshot (valuation, margins, growth, balance sheet)."""
        return interface.get_fundamentals(symbol, curr_date)

    # ----- News --------------------------------------------------------- #
    @staticmethod
    @tool
    def get_company_news(
        symbol: Annotated[str, "ticker symbol of the company"],
        curr_date: Annotated[str, "current trading date, YYYY-MM-DD"],
    ) -> str:
        """Retrieve recent company-specific news headlines."""
        return interface.get_company_news(symbol, curr_date, look_back_days=7)

    @staticmethod
    @tool
    def get_global_news(
        curr_date: Annotated[str, "current trading date, YYYY-MM-DD"],
    ) -> str:
        """Retrieve recent macroeconomic / global-markets news relevant to trading."""
        return interface.get_global_news(curr_date, look_back_days=7)

    # ----- Social sentiment --------------------------------------------- #
    @staticmethod
    @tool
    def get_social_sentiment(
        symbol: Annotated[str, "ticker symbol of the company"],
        curr_date: Annotated[str, "current trading date, YYYY-MM-DD"],
    ) -> str:
        """Retrieve social-media / insider sentiment for the company."""
        return interface.get_social_sentiment(symbol, curr_date, look_back_days=14)
