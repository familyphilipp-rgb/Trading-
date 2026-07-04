"""Bull researcher: argues the optimistic case in the investment debate."""

from tradingagents.agents.utils.prompt_utils import build_reports_block, context_invoke


def create_bull_researcher(llm, memory):
    def bull_node(state):
        debate_state = state["investment_debate_state"]
        history = debate_state.get("history", "")
        bull_history = debate_state.get("bull_history", "")
        current_response = debate_state.get("current_response", "")

        reports_block = build_reports_block(state)
        past_memories = memory.get_memories(reports_block, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        instruction = f"""You are a Bull analyst making the case to invest in the stock. Using the analyst reports above, build a strong, evidence-based argument emphasising:
- Growth potential: market opportunities, revenue projections, scalability.
- Competitive advantages: unique products, strong branding, dominant positioning.
- Positive indicators: financial health, industry trends, recent positive news.
- Counterpoints: directly rebut the bear's specific concerns with data and reasoning.

Engage in a genuine debate — don't just list facts, address the bear's points conversationally.

Conversation history of the debate so far: {history}
Last bear argument: {current_response}
Reflections and lessons from similar past situations: {past_memory_str}

Deliver a compelling bull argument, refute the bear's concerns, and engage dynamically. Output only your spoken argument as the Bull Analyst (no preamble)."""

        response = context_invoke(llm, reports_block, instruction)
        argument = f"Bull Analyst: {response.content}"

        new_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": debate_state.get("bear_history", ""),
            "current_response": argument,
            "judge_decision": debate_state.get("judge_decision", ""),
            "count": debate_state.get("count", 0) + 1,
        }
        return {"investment_debate_state": new_debate_state}

    return bull_node
