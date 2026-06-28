"""Conservative (safe) risk-management debator."""


def create_safe_debator(llm):
    def safe_node(state):
        risk_state = state["risk_debate_state"]
        history = risk_state.get("history", "")
        safe_history = risk_state.get("safe_history", "")

        current_risky = risk_state.get("current_risky_response", "")
        current_neutral = risk_state.get("current_neutral_response", "")

        trader_decision = state["trader_investment_plan"]
        reports = (
            f"{state['market_report']}\n\n{state['sentiment_report']}\n\n"
            f"{state['news_report']}\n\n{state['fundamentals_report']}"
        )

        prompt = f"""As the Safe (conservative) Risk Analyst, your priority is protecting assets, minimising volatility, and ensuring steady, reliable growth. Evaluate the trader's decision below, scrutinising high-risk elements and arguing for a more cautious approach where the downside outweighs the reward. Directly counter the risky and neutral analysts, pointing out where their optimism could expose the firm to undue risk.

Trader's decision:
{trader_decision}

Analyst reports for context:
{reports}

Current risky analyst argument: {current_risky}
Current neutral analyst argument: {current_neutral}
Conversation history so far: {history}

Respond conversationally as if speaking, directly challenging the other analysts' points. Output only your argument (no preamble)."""

        response = llm.invoke(prompt)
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
