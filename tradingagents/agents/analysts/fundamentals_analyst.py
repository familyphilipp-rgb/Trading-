"""Fundamentals analyst node factory."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_fundamentals_analyst(llm, toolkit):
    tools = [toolkit.get_fundamentals]

    system_message = (
        "You are a fundamentals analyst. Analyse the company's financial"
        " statements, valuation multiples, profitability, growth, and balance"
        " sheet health. Write a comprehensive report on the company's"
        " fundamental condition and what it implies for the stock. Provide as"
        " much fine-grained detail as the data allows — do not give generic"
        " commentary. End with a Markdown table summarising the key points."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant collaborating with other analysts."
                " Use the provided tools to gather data. You have access to these"
                " tools: {tool_names}.\n{system_message}\n"
                "The current date is {current_date}. The company is {ticker}.",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )
    prompt = prompt.partial(system_message=system_message)
    prompt = prompt.partial(tool_names=", ".join(t.name for t in tools))

    chain = prompt | llm.bind_tools(tools)

    def fundamentals_analyst_node(state):
        result = chain.invoke(
            {
                "messages": state["messages"],
                "current_date": state["trade_date"],
                "ticker": state["company_of_interest"],
            }
        )
        report = "" if result.tool_calls else result.content
        return {"messages": [result], "fundamentals_report": report}

    return fundamentals_analyst_node
