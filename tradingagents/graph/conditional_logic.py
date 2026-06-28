"""Routing logic that controls how the graph transitions between nodes."""


class ConditionalLogic:
    def __init__(self, max_debate_rounds: int = 1, max_risk_discuss_rounds: int = 1):
        self.max_debate_rounds = max_debate_rounds
        self.max_risk_discuss_rounds = max_risk_discuss_rounds

    # --- Analyst tool loops --------------------------------------------- #
    def _should_continue_analyst(self, state, tools_node: str, clear_node: str):
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return tools_node
        return clear_node

    def should_continue_market(self, state):
        return self._should_continue_analyst(state, "tools_market", "Msg Clear Market")

    def should_continue_social(self, state):
        return self._should_continue_analyst(state, "tools_social", "Msg Clear Social")

    def should_continue_news(self, state):
        return self._should_continue_analyst(state, "tools_news", "Msg Clear News")

    def should_continue_fundamentals(self, state):
        return self._should_continue_analyst(
            state, "tools_fundamentals", "Msg Clear Fundamentals"
        )

    # --- Research (bull/bear) debate ------------------------------------ #
    def should_continue_debate(self, state) -> str:
        debate = state["investment_debate_state"]
        if debate["count"] >= 2 * self.max_debate_rounds:
            return "Research Manager"
        # Bull speaks first; alternate based on who spoke last.
        if debate["current_response"].startswith("Bull"):
            return "Bear Researcher"
        return "Bull Researcher"

    # --- Risk-management debate ----------------------------------------- #
    def should_continue_risk_analysis(self, state) -> str:
        risk = state["risk_debate_state"]
        if risk["count"] >= 3 * self.max_risk_discuss_rounds:
            return "Risk Judge"
        # Order: Risky -> Safe -> Neutral -> Risky ...
        speaker = risk["latest_speaker"]
        if speaker == "Risky":
            return "Safe Analyst"
        if speaker == "Safe":
            return "Neutral Analyst"
        return "Risky Analyst"
