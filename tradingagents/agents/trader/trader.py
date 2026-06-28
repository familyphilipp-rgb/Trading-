"""Trader: turns the research plan into a concrete proposed trade."""


def create_trader(llm, memory):
    def trader_node(state):
        company_name = state["company_of_interest"]
        investment_plan = state["investment_plan"]

        market_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        situation = f"{market_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(situation, n_matches=2)
        past_memory_str = "\n\n".join(m["recommendation"] for m in past_memories) or "No past memories found."

        context = (
            f"Based on a comprehensive analysis by a team of analysts, here is an"
            f" investment plan tailored for {company_name}. This plan incorporates"
            f" current technical market trends, macroeconomic indicators, and"
            f" social-media sentiment. Use it as a foundation for your trading"
            f" decision.\n\nProposed investment plan:\n{investment_plan}\n\n"
            f"Leverage these insights to make an informed and strategic decision."
        )

        system = (
            "You are a trading agent analysing market data to make an investment"
            " decision. Based on your analysis, provide a specific recommendation"
            " to buy, sell, or hold. End your response with a firm decision and"
            " always conclude with exactly: 'FINAL TRANSACTION PROPOSAL:"
            " **BUY/SELL/HOLD**' to confirm your recommendation. Do not forget"
            " to leverage lessons from past decisions to avoid repeating"
            f" mistakes. Here are reflections from similar past situations:\n{past_memory_str}"
        )

        response = llm.invoke(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": context},
            ]
        )

        return {
            "messages": [response],
            "trader_investment_plan": response.content,
            "sender": "Trader",
        }

    return trader_node
