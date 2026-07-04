"""Typed state objects flowing through the TradingAgents LangGraph."""

from typing import Annotated

from langgraph.graph import MessagesState
from typing_extensions import TypedDict


class InvestDebateState(TypedDict):
    """State for the bull vs. bear research debate."""

    bull_history: Annotated[str, "Bull researcher conversation history"]
    bear_history: Annotated[str, "Bear researcher conversation history"]
    history: Annotated[str, "Full debate conversation history"]
    current_response: Annotated[str, "Most recent debater response"]
    judge_decision: Annotated[str, "Research manager's final decision"]
    count: Annotated[int, "Number of debate exchanges so far"]


class RiskDebateState(TypedDict):
    """State for the risky / safe / neutral risk-management debate."""

    risky_history: Annotated[str, "Aggressive analyst conversation history"]
    safe_history: Annotated[str, "Conservative analyst conversation history"]
    neutral_history: Annotated[str, "Neutral analyst conversation history"]
    history: Annotated[str, "Full risk debate conversation history"]
    latest_speaker: Annotated[str, "The risk analyst who spoke most recently"]
    current_risky_response: Annotated[str, "Latest aggressive analyst response"]
    current_safe_response: Annotated[str, "Latest conservative analyst response"]
    current_neutral_response: Annotated[str, "Latest neutral analyst response"]
    judge_decision: Annotated[str, "Risk manager's final decision"]
    count: Annotated[int, "Number of risk debate exchanges so far"]


class AgentState(MessagesState):
    """The shared state object passed between every node in the graph.

    Inherits the ``messages`` field from :class:`MessagesState` so individual
    agents can use tools through the standard LangGraph message-passing loop.
    """

    company_of_interest: Annotated[str, "Ticker symbol being analysed"]
    trade_date: Annotated[str, "Date the analysis is run for (YYYY-MM-DD)"]

    sender: Annotated[str, "Agent that produced the most recent message"]

    # --- Analyst team reports -------------------------------------------
    market_report: Annotated[str, "Technical / market analyst report"]
    sentiment_report: Annotated[str, "Social-media sentiment analyst report"]
    news_report: Annotated[str, "News analyst report"]
    fundamentals_report: Annotated[str, "Fundamentals analyst report"]

    # --- Research team --------------------------------------------------
    investment_debate_state: Annotated[
        InvestDebateState, "Bull/bear debate state"
    ]
    investment_plan: Annotated[str, "Research manager's investment plan"]

    # --- Trader ---------------------------------------------------------
    trader_investment_plan: Annotated[str, "Trader's proposed plan"]

    # --- Risk management team -------------------------------------------
    risk_debate_state: Annotated[RiskDebateState, "Risk debate state"]
    final_trade_decision: Annotated[str, "Final BUY/SELL/HOLD decision"]
