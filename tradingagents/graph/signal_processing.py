"""Extract a clean BUY/SELL/HOLD signal from the final decision text."""

import re


class SignalProcessor:
    def __init__(self, llm):
        self.llm = llm

    def process_signal(self, full_signal: str) -> str:
        # Fast path: look for the explicit proposal line.
        match = re.search(
            r"FINAL TRANSACTION PROPOSAL:\s*\*?\*?\s*(BUY|SELL|HOLD)",
            full_signal or "",
            re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()

        # Fallback: ask the quick-thinking LLM to extract the decision.
        response = self.llm.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "You extract the final investment decision from an"
                        " analyst's report. Respond with exactly one word: BUY,"
                        " SELL, or HOLD."
                    ),
                },
                {"role": "user", "content": full_signal or ""},
            ]
        )
        text = (response.content or "").strip().upper()
        for token in ("BUY", "SELL", "HOLD"):
            if token in text:
                return token
        return "HOLD"
