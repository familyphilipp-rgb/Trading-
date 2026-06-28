"""Research manager: judges the bull/bear debate and writes the investment plan."""


def create_research_manager(llm, memory):
    def research_manager_node(state):
        debate_state = state["investment_debate_state"]
        history = debate_state.get("history", "")

        market_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        situation = f"{market_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(situation, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        prompt = f"""As the research manager and portfolio strategist, critically evaluate the debate between the bull and bear analysts and make a definitive decision: align with the bull, the bear, or choose Hold only if it is strongly justified by the specific arguments (not as a lazy compromise).

Summarise the strongest points from both sides concisely, then commit to a recommendation. Develop a detailed investment plan that includes:
1. Recommendation: a decisive BUY, SELL, or HOLD stance.
2. Rationale: why this conclusion follows from the most compelling arguments.
3. Strategic actions: concrete steps to implement the recommendation.

Account for lessons from past mistakes (below) to refine your judgement and avoid repeating errors.

Debate history:
{history}

Reflections and lessons from similar past situations:
{past_memory_str}

Write your analysis conversationally and decisively, as if speaking, without special formatting headers."""

        response = llm.invoke(prompt)

        new_debate_state = {
            **debate_state,
            "judge_decision": response.content,
        }
        return {
            "investment_debate_state": new_debate_state,
            "investment_plan": response.content,
        }

    return research_manager_node
