"""Run a single analyst's tool-calling loop to completion (for parallel mode).

The analyst node factories are reused verbatim; this driver just supplies the
manual tool loop that LangGraph's ``ToolNode`` provides in the sequential graph,
so the four independent analysts can run concurrently in threads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, ToolMessage


def run_analyst_to_completion(
    node_fn, tools, ticker: str, trade_date: str, report_field: str, max_iter: int = 6
):
    """Drive one analyst node + its tools until it emits a report."""

    tool_map = {t.name: t for t in tools}
    state = {
        "messages": [HumanMessage(content=f"Analyse {ticker} for {trade_date}.")],
        "company_of_interest": ticker,
        "trade_date": str(trade_date),
    }

    for _ in range(max_iter):
        out = node_fn(state)
        result = out["messages"][-1]
        state["messages"].append(result)

        if out.get(report_field):
            return report_field, out[report_field]

        tool_calls = getattr(result, "tool_calls", None) or []
        if not tool_calls:
            return report_field, getattr(result, "content", "")

        for tc in tool_calls:
            tool = tool_map.get(tc["name"])
            try:
                content = tool.invoke(tc["args"]) if tool else f"Unknown tool {tc['name']}"
            except Exception as exc:  # noqa: BLE001
                content = f"Tool error ({tc['name']}): {exc}"
            state["messages"].append(
                ToolMessage(content=str(content), tool_call_id=tc["id"])
            )

    # Exhausted iterations without a clean report; return last content.
    return report_field, getattr(state["messages"][-1], "content", "")


def run_analysts_parallel(runners, ticker: str, trade_date: str) -> dict:
    """Run several analyst runners concurrently. Returns {report_field: text}."""

    reports: dict[str, str] = {}
    if not runners:
        return reports

    with ThreadPoolExecutor(max_workers=len(runners)) as pool:
        futures = [
            pool.submit(
                run_analyst_to_completion, node_fn, tools, ticker, trade_date, field
            )
            for (_key, node_fn, tools, field, _label) in runners
        ]
        for fut in futures:
            field, text = fut.result()
            reports[field] = text
    return reports
