"""Initial-state construction and graph invocation arguments."""

from langchain_core.messages import HumanMessage


class Propagator:
    """Builds the initial :class:`AgentState` and graph run config."""

    def __init__(self, max_recur_limit: int = 100):
        self.max_recur_limit = max_recur_limit

    def create_initial_state(self, company_name: str, trade_date: str) -> dict:
        return {
            "messages": [HumanMessage(content=f"Analyse {company_name} for {trade_date}.")],
            "company_of_interest": company_name,
            "trade_date": str(trade_date),
            "sender": "",
            "market_report": "",
            "sentiment_report": "",
            "news_report": "",
            "fundamentals_report": "",
            "investment_debate_state": {
                "history": "",
                "bull_history": "",
                "bear_history": "",
                "current_response": "",
                "judge_decision": "",
                "count": 0,
            },
            "investment_plan": "",
            "trader_investment_plan": "",
            "risk_debate_state": {
                "history": "",
                "risky_history": "",
                "safe_history": "",
                "neutral_history": "",
                "latest_speaker": "",
                "current_risky_response": "",
                "current_safe_response": "",
                "current_neutral_response": "",
                "judge_decision": "",
                "count": 0,
            },
            "final_trade_decision": "",
        }

    def get_graph_args(self) -> dict:
        return {
            "stream_mode": "values",
            "config": {"recursion_limit": self.max_recur_limit},
        }
