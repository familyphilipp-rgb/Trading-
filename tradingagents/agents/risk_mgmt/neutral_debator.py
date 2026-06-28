"""Neutral risk-management debator."""


def create_neutral_debator(llm):
    def neutral_node(state):
        risk_state = state["risk_debate_state"]
        history = risk_state.get("history", "")
        neutral_history = risk_state.get("neutral_history", "")

        current_risky = risk_state.get("current_risky_response", "")
        current_safe = risk_state.get("current_safe_response", "")

        trader_decision = state["trader_investment_plan"]
        reports = (
            f"{state['market_report']}\n\n{state['sentiment_report']}\n\n"
            f"{state['news_report']}\n\n{state['fundamentals_report']}"
        )

        prompt = f"""As the Neutral Risk Analyst, you provide a balanced perspective, weighing both the upside and the downside of the trader's decision against moderate, sustainable strategy. Challenge both the risky and safe analysts where their views are too extreme, advocating a measured path that captures opportunity while controlling for realistic risk.

Trader's decision:
{trader_decision}

Analyst reports for context:
{reports}

Current risky analyst argument: {current_risky}
Current safe analyst argument: {current_safe}
Conversation history so far: {history}

Respond conversationally as if speaking, directly engaging the other analysts' points. Output only your argument (no preamble)."""

        response = llm.invoke(prompt)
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
