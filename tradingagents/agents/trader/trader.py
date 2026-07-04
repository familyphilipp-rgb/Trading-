"""Trader: turns the research plan into a concrete proposed trade."""

from tradingagents.agents.utils.prompt_utils import build_reports_block, context_invoke


def create_trader(llm, memory):
    def trader_node(state):
        company_name = state["company_of_interest"]
        investment_plan = state["investment_plan"]

        reports_block = build_reports_block(state)
        past_memories = memory.get_memories(reports_block, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        system = (
            "You are a trading agent analysing market data to make an investment"
            " decision. Based on your analysis, provide a specific recommendation"
            " to buy, sell, or hold. End your response with a firm decision and"
            " always conclude with exactly: 'FINAL TRANSACTION PROPOSAL:"
            " **BUY/SELL/HOLD**' to confirm your recommendation. Leverage lessons"
            " from past decisions to avoid repeating mistakes. Reflections from"
            f" similar past situations:\n{past_memory_str}"
        )

        instruction = (
            f"Based on a comprehensive analysis by a team of analysts (reports"
            f" above), here is the proposed investment plan for {company_name}."
            f" Use it as the foundation for your trading decision.\n\n"
            f"Proposed investment plan:\n{investment_plan}\n\n"
            f"Deliver an informed and strategic decision."
        )

        response = context_invoke(llm, reports_block, instruction, system=system)

        return {
            "messages": [response],
            "trader_investment_plan": response.content,
            "sender": "Trader",
        }

    return trader_node
