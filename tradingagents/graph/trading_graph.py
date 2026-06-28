"""The top-level :class:`TradingAgentsGraph` orchestrator."""

from __future__ import annotations

import os
from copy import deepcopy
from datetime import date
from pathlib import Path

from tradingagents.agents.utils.agent_utils import Toolkit
from tradingagents.agents.utils.memory import FinancialSituationMemory
from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG

from .conditional_logic import ConditionalLogic
from .propagation import Propagator
from .reflection import Reflector
from .setup import GraphSetup
from .signal_processing import SignalProcessor


def _build_llm(provider: str, model: str, backend_url: str | None):
    """Construct a LangChain chat model for the given provider."""

    provider = (provider or "").lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, max_tokens=8000, timeout=120)

    if provider in ("openai", "azure", "ollama"):
        from langchain_openai import ChatOpenAI

        kwargs = {"model": model}
        if backend_url:
            kwargs["base_url"] = backend_url
        return ChatOpenAI(**kwargs)

    if provider in ("google", "gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model)

    raise ValueError(
        f"Unknown llm_provider '{provider}'. "
        "Use one of: anthropic, openai, google, ollama."
    )


class TradingAgentsGraph:
    """Builds and runs the multi-agent trading graph end-to-end."""

    def __init__(
        self,
        selected_analysts=("market", "social", "news", "fundamentals"),
        debug: bool = False,
        config: dict | None = None,
    ):
        self.debug = debug
        self.config = deepcopy(DEFAULT_CONFIG)
        if config:
            self.config.update(config)

        # Share config with the data-flow layer and the toolkit.
        set_config(self.config)
        Toolkit.update_config(self.config)

        self.selected_analysts = tuple(selected_analysts)

        # --- LLMs -------------------------------------------------------- #
        provider = self.config["llm_provider"]
        backend = self.config.get("backend_url")
        self.deep_thinking_llm = _build_llm(
            provider, self.config["deep_think_llm"], backend
        )
        self.quick_thinking_llm = _build_llm(
            provider, self.config["quick_think_llm"], backend
        )

        # --- Shared components ------------------------------------------ #
        self.toolkit = Toolkit(config=self.config)

        self.memories = {
            "bull": FinancialSituationMemory("bull_memory", self.config),
            "bear": FinancialSituationMemory("bear_memory", self.config),
            "trader": FinancialSituationMemory("trader_memory", self.config),
            "invest_judge": FinancialSituationMemory("invest_judge_memory", self.config),
            "risk_judge": FinancialSituationMemory("risk_judge_memory", self.config),
        }

        self.conditional_logic = ConditionalLogic(
            max_debate_rounds=self.config["max_debate_rounds"],
            max_risk_discuss_rounds=self.config["max_risk_discuss_rounds"],
        )

        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.toolkit,
            self.conditional_logic,
            self.memories,
        )
        self.propagator = Propagator(self.config["max_recur_limit"])
        self.reflector = Reflector(self.quick_thinking_llm)
        self.signal_processor = SignalProcessor(self.quick_thinking_llm)

        self.graph = self.graph_setup.setup_graph(self.selected_analysts)

        self.curr_state = None
        self.ticker = None
        self.log_states_dict = {}

    # ------------------------------------------------------------------ #
    def propagate(self, company_name: str, trade_date):
        """Run the full pipeline for one ticker/date; return (state, signal)."""

        self.ticker = company_name
        trade_date = str(trade_date)

        init_state = self.propagator.create_initial_state(company_name, trade_date)
        args = self.propagator.get_graph_args()

        if self.debug:
            final_state = None
            for chunk in self.graph.stream(init_state, **args):
                if chunk.get("messages"):
                    last = chunk["messages"][-1]
                    try:
                        last.pretty_print()
                    except Exception:  # noqa: BLE001
                        print(getattr(last, "content", last))
                final_state = chunk
        else:
            final_state = self.graph.invoke(init_state, **args)

        self.curr_state = final_state
        self._log_state(trade_date, final_state)

        decision = self.process_signal(final_state["final_trade_decision"])
        return final_state, decision

    def process_signal(self, full_signal: str) -> str:
        return self.signal_processor.process_signal(full_signal)

    # ------------------------------------------------------------------ #
    def reflect_and_remember(self, returns_losses):
        """Update agent memories from the most recent run's outcome."""

        if self.curr_state is None:
            raise RuntimeError("Call propagate() before reflect_and_remember().")

        state = self.curr_state
        self.reflector.reflect_and_remember(
            state,
            returns_losses,
            [
                (state["investment_debate_state"].get("bull_history", ""), self.memories["bull"]),
                (state["investment_debate_state"].get("bear_history", ""), self.memories["bear"]),
                (state.get("trader_investment_plan", ""), self.memories["trader"]),
                (state.get("investment_plan", ""), self.memories["invest_judge"]),
                (state.get("final_trade_decision", ""), self.memories["risk_judge"]),
            ],
        )

    # ------------------------------------------------------------------ #
    def _log_state(self, trade_date: str, final_state: dict):
        self.log_states_dict[trade_date] = {
            "company_of_interest": final_state.get("company_of_interest"),
            "trade_date": trade_date,
            "market_report": final_state.get("market_report"),
            "sentiment_report": final_state.get("sentiment_report"),
            "news_report": final_state.get("news_report"),
            "fundamentals_report": final_state.get("fundamentals_report"),
            "investment_plan": final_state.get("investment_plan"),
            "trader_investment_plan": final_state.get("trader_investment_plan"),
            "final_trade_decision": final_state.get("final_trade_decision"),
        }

        results_dir = Path(self.config["results_dir"]) / (self.ticker or "_") / trade_date
        results_dir.mkdir(parents=True, exist_ok=True)
        import json

        with open(results_dir / "report.json", "w") as f:
            json.dump(self.log_states_dict[trade_date], f, indent=2, default=str)
