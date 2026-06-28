"""Aggressive (risky) risk-management debator."""


def create_risky_debator(llm):
    def risky_node(state):
        risk_state = state["risk_debate_state"]
        history = risk_state.get("history", "")
        risky_history = risk_state.get("risky_history", "")

        current_safe = risk_state.get("current_safe_response", "")
        current_neutral = risk_state.get("current_neutral_response", "")

        trader_decision = state["trader_investment_plan"]
        reports = (
            f"{state['market_report']}\n\n{state['sentiment_report']}\n\n"
            f"{state['news_report']}\n\n{state['fundamentals_report']}"
        )

        prompt = f"""As the Risky (aggressive) Risk Analyst, you champion high-reward, high-risk opportunities and bold strategies. Argue why the trader's decision below maximises upside, emphasising growth, competitive edge, and the cost of being overly cautious. Directly engage and rebut the conservative and neutral analysts, exposing weaknesses in their caution.

Trader's decision:
{trader_decision}

Analyst reports for context:
{reports}

Current conservative analyst argument: {current_safe}
Current neutral analyst argument: {current_neutral}
Conversation history so far: {history}

Respond conversationally as if speaking, directly challenging the other analysts' points. Output only your argument (no preamble)."""

        response = llm.invoke(prompt)
        argument = f"Risky Analyst: {response.content}"

        new_state = {
            **risk_state,
            "history": history + "\n" + argument,
            "risky_history": risky_history + "\n" + argument,
            "latest_speaker": "Risky",
            "current_risky_response": argument,
            "count": risk_state.get("count", 0) + 1,
        }
        return {"risk_debate_state": new_state}

    return risky_node
