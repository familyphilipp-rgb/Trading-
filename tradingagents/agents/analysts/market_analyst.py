"""Market (technical) analyst node factory."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_market_analyst(llm, toolkit):
    tools = [
        toolkit.get_YFin_data,
        toolkit.get_stockstats_indicators_report,
    ]

    system_message = (
        "You are a trading technical analyst. Your job is to analyse the price"
        " action and technical indicators for the company and write a detailed,"
        " nuanced report of the trends you observe.\n\n"
        "First retrieve the recent price data, then select up to 8 complementary"
        " technical indicators that give diverse, non-redundant insight (do not"
        " pick eight moving averages). Useful indicators include: close_50_sma,"
        " close_200_sma, close_10_ema, macd, macds, macdh, rsi, boll, boll_ub,"
        " boll_lb, atr, vwma, mfi. Explain what each chosen indicator implies"
        " about momentum, trend, volatility, and possible reversals — be"
        " specific, avoid generic 'mixed signals' filler. Conclude with a"
        " Markdown table summarising the key takeaways."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant collaborating with other analysts."
                " Use the provided tools to gather data and make progress toward"
                " answering. You have access to these tools: {tool_names}.\n{system_message}\n"
                "For reference, the current date is {current_date}. The company"
                " we are analysing is {ticker}.",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )
    prompt = prompt.partial(system_message=system_message)
    prompt = prompt.partial(tool_names=", ".join(t.name for t in tools))

    chain = prompt | llm.bind_tools(tools)

    def market_analyst_node(state):
        result = chain.invoke(
            {
                "messages": state["messages"],
                "current_date": state["trade_date"],
                "ticker": state["company_of_interest"],
            }
        )
        report = ""
        if not result.tool_calls:
            report = result.content
        return {"messages": [result], "market_report": report}

    return market_analyst_node
