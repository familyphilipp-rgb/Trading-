"""News analyst node factory."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_news_analyst(llm, toolkit):
    tools = [toolkit.get_company_news, toolkit.get_global_news]

    system_message = (
        "You are a news analyst. Review recent company-specific news and the"
        " broader macroeconomic backdrop over the past week. Write a"
        " comprehensive report on the current state of the world relevant to"
        " trading this company and macro conditions. Connect headlines to"
        " likely price impact rather than just summarising them. End with a"
        " Markdown table organising the key points and their trading"
        " implications."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant collaborating with other analysts."
                " Use the provided tools to gather data. You have access to these"
                " tools: {tool_names}.\n{system_message}\n"
                "The current date is {current_date}. We are looking at {ticker}.",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )
    prompt = prompt.partial(system_message=system_message)
    prompt = prompt.partial(tool_names=", ".join(t.name for t in tools))

    chain = prompt | llm.bind_tools(tools)

    def news_analyst_node(state):
        result = chain.invoke(
            {
                "messages": state["messages"],
                "current_date": state["trade_date"],
                "ticker": state["company_of_interest"],
            }
        )
        report = "" if result.tool_calls else result.content
        return {"messages": [result], "news_report": report}

    return news_analyst_node
