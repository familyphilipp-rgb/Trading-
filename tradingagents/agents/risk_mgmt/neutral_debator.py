"""Neutral risk-management debator."""

from tradingagents.agents.utils.prompt_utils import build_reports_block, context_invoke


def create_neutral_debator(llm):
    def neutral_node(state):
        risk_state = state["risk_debate_state"]
        history = risk_state.get("history", "")
        neutral_history = risk_state.get("neutral_history", "")
        current_risky = risk_state.get("current_risky_response", "")
        current_safe = risk_state.get("current_safe_response", "")

        reports_block = build_reports_block(state)
        trader_decision = state["trader_investment_plan"]

        instruction = f"""As the Neutral Risk Analyst, you provide a balanced perspective, weighing both the upside and the downside of the trader's decision against a moderate, sustainable strategy. Using the analyst reports above, challenge both the risky and safe analysts where their views are too extreme, advocating a measured path.

Trader's decision:
{trader_decision}

Current risky analyst argument: {current_risky}
Current safe analyst argument: {current_safe}
Conversation history so far: {history}

Respond conversationally as if speaking, directly engaging the others. Output only your argument (no preamble)."""

        response = context_invoke(llm, reports_block, instruction)
        argument = f"Neutral Analyst: {response.content}"

        new_state = {
            **risk_state,
            "history": history + "\n" + argument,
            "neutral_history": neutral_history + "\n" + argument,
            "latest_speaker": "Neutral",
            "current_neutral_response": argument,
            "count": risk_state.get("count", 0) + 1,
        }
        return {"risk_debate_state": new_state}

    return neutral_node
