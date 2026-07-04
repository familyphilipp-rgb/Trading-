"""Reflection: turn realised P&L into lessons stored in each team's memory.

After a trade's outcome is known, the framework reflects on the full decision
trace and the returns, extracting a concise lesson. That lesson is embedded and
stored so future decisions in similar situations can retrieve it (the learning
loop described in the paper).
"""


class Reflector:
    def __init__(self, llm):
        self.llm = llm

    def _reflection_prompt(self) -> str:
        return (
            "You are an expert financial analyst reviewing a past trading"
            " decision and its outcome. Determine whether the decision was"
            " correct given the realised returns, diagnose the most important"
            " reasons for success or failure, and distil one concise, reusable"
            " lesson that would improve future decisions in similar market"
            " situations. Be specific and actionable. Respond with the lesson"
            " only."
        )

    def _reflect(self, situation: str, decision: str, returns_losses) -> str:
        user = (
            f"Market situation and analysis:\n{situation}\n\n"
            f"Decision / reasoning made:\n{decision}\n\n"
            f"Realised return / outcome: {returns_losses}\n\n"
            "Provide the lesson learned."
        )
        response = self.llm.invoke(
            [
                {"role": "system", "content": self._reflection_prompt()},
                {"role": "user", "content": user},
            ]
        )
        return response.content

    @staticmethod
    def _situation(state) -> str:
        return (
            f"{state['market_report']}\n\n{state['sentiment_report']}\n\n"
            f"{state['news_report']}\n\n{state['fundamentals_report']}"
        )

    def reflect_and_remember(self, current_state, returns_losses, memories):
        """Reflect on a finished run and append lessons to the given memories.

        ``memories`` maps a decision-text getter to a
        :class:`FinancialSituationMemory` instance:
        ``[(decision_text, memory), ...]``.
        """

        situation = self._situation(current_state)
        for decision_text, memory in memories:
            if not decision_text:
                continue
            lesson = self._reflect(situation, decision_text, returns_losses)
            memory.add_situations([(situation, lesson)])
