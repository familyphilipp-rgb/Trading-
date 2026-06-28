"""Bear researcher: argues the pessimistic case in the investment debate."""


def create_bear_researcher(llm, memory):
    def bear_node(state):
        debate_state = state["investment_debate_state"]
        history = debate_state.get("history", "")
        bear_history = debate_state.get("bear_history", "")
        current_response = debate_state.get("current_response", "")

        market_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        situation = f"{market_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(situation, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        prompt = f"""You are a Bear analyst making the case against investing in the stock. Build a strong, evidence-based argument emphasising:
- Risks and challenges: market saturation, financial instability, macro headwinds.
- Competitive weaknesses: weaker positioning, innovation gaps, threats from rivals.
- Negative indicators: deteriorating financials, valuation concerns, adverse news.
- Counterpoints: directly rebut the bull's specific claims with data and reasoning.

Engage in a genuine debate — don't just list facts, address the bull's points conversationally.

Resources available:
Market research report: {market_report}
Social media sentiment report: {sentiment_report}
World affairs news report: {news_report}
Company fundamentals report: {fundamentals_report}
Conversation history of the debate so far: {history}
Last bull argument: {current_response}
Reflections and lessons from similar past situations: {past_memory_str}

Use this information to deliver a compelling bear argument, refute the bull's claims, and engage in a dynamic debate. Output only your spoken argument as the Bear Analyst (no preamble)."""

        response = llm.invoke(prompt)
        argument = f"Bear Analyst: {response.content}"

        new_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": debate_state.get("bull_history", ""),
            "current_response": argument,
            "judge_decision": debate_state.get("judge_decision", ""),
            "count": debate_state.get("count", 0) + 1,
        }
        return {"investment_debate_state": new_debate_state}

    return bear_node
