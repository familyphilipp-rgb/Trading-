"""Research manager: judges the bull/bear debate and writes the investment plan."""

from tradingagents.agents.utils.prompt_utils import build_reports_block, context_invoke


def create_research_manager(llm, memory):
    def research_manager_node(state):
        debate_state = state["investment_debate_state"]
        history = debate_state.get("history", "")

        reports_block = build_reports_block(state)
        past_memories = memory.get_memories(reports_block, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        instruction = f"""As the research manager and portfolio strategist, critically evaluate the debate between the bull and bear analysts (using the analyst reports above for grounding) and make a definitive decision: align with the bull, the bear, or choose Hold only if it is strongly justified by the specific arguments (not as a lazy compromise).

Summarise the strongest points from both sides concisely, then commit to a recommendation. Develop a detailed investment plan that includes:
1. Recommendation: a decisive BUY, SELL, or HOLD stance.
2. Rationale: why this conclusion follows from the most compelling arguments.
3. Strategic actions: concrete steps to implement the recommendation.

Account for lessons from past mistakes (below) to refine your judgement.

Debate history:
{history}

Reflections and lessons from similar past situations:
{past_memory_str}

Write your analysis conversationally and decisively, without special formatting headers."""

        response = context_invoke(llm, reports_block, instruction)

        new_debate_state = {**debate_state, "judge_decision": response.content}
        return {
            "investment_debate_state": new_debate_state,
            "investment_plan": response.content,
        }

    return research_manager_node
