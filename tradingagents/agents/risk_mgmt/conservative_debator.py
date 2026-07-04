"""Conservative (safe) risk-management debator."""

from tradingagents.agents.utils.prompt_utils import build_reports_block, context_invoke


def create_safe_debator(llm):
    def safe_node(state):
        risk_state = state["risk_debate_state"]
        history = risk_state.get("history", "")
        safe_history = risk_state.get("safe_history", "")
        current_risky = risk_state.get("current_risky_response", "")
        current_neutral = risk_state.get("current_neutral_response", "")

        reports_block = build_reports_block(state)
        trader_decision = state["trader_investment_plan"]

        instruction = f"""As the Safe (conservative) Risk Analyst, your priority is protecting assets, minimising volatility, and ensuring steady, reliable growth. Using the analyst reports above, scrutinise the high-risk elements of the trader's decision below and argue for a more cautious approach where the downside outweighs the reward. Directly counter the risky and neutral analysts.

Trader's decision:
{trader_decision}

Current risky analyst argument: {current_risky}
Current neutral analyst argument: {current_neutral}
Conversation history so far: {history}

Respond conversationally as if speaking, directly challenging the others. Output only your argument (no preamble)."""

        response = context_invoke(llm, reports_block, instruction)
        argument = f"Safe Analyst: {response.content}"

        new_state = {
            **risk_state,
            "history": history + "\n" + argument,
            "safe_history": safe_history + "\n" + argument,
            "latest_speaker": "Safe",
            "current_safe_response": argument,
            "count": risk_state.get("count", 0) + 1,
        }
        return {"risk_debate_state": new_state}

    return safe_node
