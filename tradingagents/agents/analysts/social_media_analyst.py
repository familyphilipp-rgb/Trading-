"""Social-media / sentiment analyst node factory."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_social_media_analyst(llm, toolkit):
    tools = [toolkit.get_social_sentiment]

    system_message = (
        "You are a social-media and public-sentiment analyst. Analyse social"
        " media chatter, retail-investor mood, and insider sentiment for the"
        " company over the past week. Look at what the data implies for the"
        " stock and write a comprehensive report of your findings and"
        " implications for traders. Try to surface fine-grained signals — do"
        " not simply state that sentiment is mixed. End with a Markdown table"
        " summarising the key points."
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

    def social_media_analyst_node(state):
        result = chain.invoke(
            {
                "messages": state["messages"],
                "current_date": state["trade_date"],
                "ticker": state["company_of_interest"],
            }
        )
        report = "" if result.tool_calls else result.content
        return {"messages": [result], "sentiment_report": report}

    return social_media_analyst_node
