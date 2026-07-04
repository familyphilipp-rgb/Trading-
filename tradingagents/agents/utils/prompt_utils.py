"""Helpers for building prompts with Anthropic prompt caching.

The four analyst reports are identical context for every downstream agent
(bull, bear, research manager, trader, the three risk debators, and the risk
manager — ~9 calls). Sending them as a cached content block means Anthropic
writes the prefix once and reads it back at ~0.1x cost on every subsequent
call, cutting both cost and latency substantially.

Providers other than Anthropic (or an unexpected error) fall back to a plain
string prompt, so nothing breaks if caching is unavailable.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage


def is_anthropic(llm) -> bool:
    return type(llm).__name__ == "ChatAnthropic"


def build_reports_block(state) -> str:
    """The stable analyst-reports context, byte-identical across all agents."""
    return (
        "# Analyst team reports\n\n"
        f"## Market / technical analysis\n{state.get('market_report', '')}\n\n"
        f"## Social-media sentiment\n{state.get('sentiment_report', '')}\n\n"
        f"## News\n{state.get('news_report', '')}\n\n"
        f"## Fundamentals\n{state.get('fundamentals_report', '')}"
    )


def context_invoke(llm, reports_block: str, instruction: str, system: str | None = None):
    """Invoke ``llm`` with the reports as a cached prefix + a task instruction.

    On Anthropic, the reports block carries ``cache_control`` so it is cached;
    on any other provider (or on error) we fall back to a plain concatenated
    prompt.
    """

    if is_anthropic(llm):
        messages = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": reports_block,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": instruction},
                ]
            )
        )
        try:
            return llm.invoke(messages)
        except Exception:  # noqa: BLE001 - fall back to plain prompt
            pass

    prompt = (f"{system}\n\n" if system else "") + f"{reports_block}\n\n{instruction}"
    return llm.invoke(prompt)
