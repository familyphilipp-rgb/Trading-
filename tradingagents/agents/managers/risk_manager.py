"""Risk manager (portfolio manager): judges the risk debate and finalises the trade."""

from tradingagents.agents.utils.prompt_utils import build_reports_block, context_invoke


def create_risk_manager(llm, memory):
    def risk_manager_node(state):
        risk_state = state["risk_debate_state"]
        history = risk_state.get("history", "")
        trader_plan = state["trader_investment_plan"]

        reports_block = build_reports_block(state)
        past_memories = memory.get_memories(reports_block, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        instruction = f"""As the Risk Management Judge and Portfolio Manager, evaluate the debate between the Risky, Neutral, and Safe risk analysts (grounded in the analyst reports above) and decide the best course of action for the trader. Your decision must yield a clear recommendation: BUY, SELL, or HOLD. Choose HOLD only when strongly justified, not as a fallback.

Guidelines:
1. Summarise the key arguments, pulling the strongest point from each analyst.
2. Provide your rationale, citing the debate.
3. Refine the trader's plan into a concrete, actionable recommendation.
4. Learn from past mistakes (below) to sharpen your judgement.

Trader's proposed plan:
{trader_plan}

Risk analysts' debate history:
{history}

Reflections and lessons from similar past situations:
{past_memory_str}

Deliver a decisive, well-reasoned final recommendation. End with exactly: 'FINAL TRANSACTION PROPOSAL: **BUY/SELL/HOLD**'. Write conversationally without special formatting headers."""

        response = context_invoke(llm, reports_block, instruction)

        new_state = {**risk_state, "judge_decision": response.content}
        return {
            "risk_debate_state": new_state,
            "final_trade_decision": response.content,
        }

    return risk_manager_node
