"""Risk manager (portfolio manager): judges the risk debate and finalises the trade."""


def create_risk_manager(llm, memory):
    def risk_manager_node(state):
        risk_state = state["risk_debate_state"]
        history = risk_state.get("history", "")

        trader_plan = state["trader_investment_plan"]
        market_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        situation = f"{market_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(situation, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        prompt = f"""As the Risk Management Judge and Portfolio Manager, evaluate the debate between the Risky, Neutral, and Safe risk analysts and decide on the best course of action for the trader. Your decision must yield a clear recommendation: BUY, SELL, or HOLD. Choose HOLD only when strongly justified by specific arguments, not as a fallback when all sides seem valid.

Guidelines:
1. Summarise the key arguments, pulling the strongest, most relevant point from each analyst.
2. Provide your rationale, citing direct quotes or paraphrases from the debate.
3. Refine the trader's original plan into a concrete, actionable recommendation, adjusting it where the risk debate warrants.
4. Learn from past mistakes (below) to sharpen your judgement.

Trader's proposed plan:
{trader_plan}

Risk analysts' debate history:
{history}

Reflections and lessons from similar past situations:
{past_memory_str}

Deliver a decisive, well-reasoned final recommendation. End your response with exactly: 'FINAL TRANSACTION PROPOSAL: **BUY/SELL/HOLD**'. Write conversationally without special formatting headers."""

        response = llm.invoke(prompt)

        new_state = {
            **risk_state,
            "judge_decision": response.content,
        }
        return {
            "risk_debate_state": new_state,
            "final_trade_decision": response.content,
        }

    return risk_manager_node
