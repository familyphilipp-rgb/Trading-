"""The top-level :class:`TradingAgentsGraph` orchestrator."""

from __future__ import annotations

import os
from copy import deepcopy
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
from .usage import new_usage_callback
from .usage import summarize as summarize_usage

ANALYST_LABELS = {
    "market_report": "Market Analyst",
    "sentiment_report": "Social-Media Analyst",
    "news_report": "News Analyst",
    "fundamentals_report": "Fundamentals Analyst",
}


def _chunk_text(msg) -> str:
    """Extract plain text from a streamed message chunk (str or block list)."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return ""


def _build_llm(
    provider: str,
    model: str,
    backend_url: str | None,
    thinking: bool = False,
    max_tokens: int = 8000,
):
    """Construct a LangChain chat model for the given provider.

    ``thinking=True`` enables Anthropic adaptive extended thinking (used for the
    deep-thinking model that drives the debate judges) for stronger reasoning.
    """

    provider = (provider or "").lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if thinking:
            try:
                # Adaptive thinking needs headroom in max_tokens and no temperature.
                return ChatAnthropic(
                    model=model,
                    max_tokens=max(max_tokens, 16000),
                    timeout=300,
                    thinking={"type": "adaptive"},
                )
            except Exception:  # noqa: BLE001 - older lib: fall back to no thinking
                pass
        return ChatAnthropic(model=model, max_tokens=max_tokens, timeout=180)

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
            provider,
            self.config["deep_think_llm"],
            backend,
            thinking=self.config.get("enable_deep_thinking", True),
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

        # Load any persisted lessons from previous runs.
        self.memory_dir = self.config.get("memory_dir") or os.path.join(
            self.config["results_dir"], "memory"
        )
        for key, mem in self.memories.items():
            mem.load(os.path.join(self.memory_dir, f"{key}.json"))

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

        # Parallel mode: run analysts concurrently, then a downstream-only graph.
        self.parallel_analysts = self.config.get("parallel_analysts", False)
        if self.parallel_analysts:
            self.analyst_runners = self.graph_setup.build_analyst_runners(
                self.selected_analysts
            )
            self.graph = self.graph_setup.setup_downstream_graph()
        else:
            self.analyst_runners = None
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

        handler = new_usage_callback()
        if handler is not None:
            args.setdefault("config", {}).setdefault("callbacks", []).append(handler)

        if self.parallel_analysts:
            self._prefill_parallel_analysts(company_name, trade_date, init_state)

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
        self.last_usage = summarize_usage(handler)
        self._log_state(trade_date, final_state)

        decision = self.process_signal(final_state["final_trade_decision"])
        return final_state, decision

    def process_signal(self, full_signal: str) -> str:
        return self.signal_processor.process_signal(full_signal)

    def _prefill_parallel_analysts(self, company_name: str, trade_date: str, init_state: dict):
        """Run analysts concurrently and seed the initial state with their reports."""
        from tradingagents.agents.utils.analyst_runner import run_analysts_parallel

        reports = run_analysts_parallel(self.analyst_runners, company_name, trade_date)
        init_state.update(reports)
        return reports

    # ------------------------------------------------------------------ #
    def _state_events(self, chunk, seen, last):
        """Diff one accumulated state chunk into incremental UI events."""
        analyst_fields = [
            ("market_report", "Market Analyst"),
            ("sentiment_report", "Social-Media Analyst"),
            ("news_report", "News Analyst"),
            ("fundamentals_report", "Fundamentals Analyst"),
        ]

        for field, label in analyst_fields:
            val = chunk.get(field)
            if val and not seen.get(field):
                seen[field] = True
                yield {"type": "report", "section": field, "label": label, "content": val}

        debate = chunk.get("investment_debate_state") or {}
        current = debate.get("current_response", "")
        if current and current != last.get("invest"):
            last["invest"] = current
            speaker = "Bull" if current.startswith("Bull") else "Bear"
            yield {"type": "debate", "team": "research", "speaker": speaker, "content": current}

        if chunk.get("investment_plan") and not seen.get("invest_plan"):
            seen["invest_plan"] = True
            yield {
                "type": "plan",
                "section": "investment_plan",
                "label": "Research Manager — Investment Plan",
                "content": chunk["investment_plan"],
            }

        if chunk.get("trader_investment_plan") and not seen.get("trader"):
            seen["trader"] = True
            yield {
                "type": "plan",
                "section": "trader",
                "label": "Trader — Proposed Trade",
                "content": chunk["trader_investment_plan"],
            }

        risk = chunk.get("risk_debate_state") or {}
        speaker = risk.get("latest_speaker", "")
        rr = {
            "Risky": risk.get("current_risky_response", ""),
            "Safe": risk.get("current_safe_response", ""),
            "Neutral": risk.get("current_neutral_response", ""),
        }.get(speaker, "")
        if rr and rr != last.get("risk"):
            last["risk"] = rr
            yield {"type": "debate", "team": "risk", "speaker": speaker, "content": rr}

    def stream_analysis(self, company_name: str, trade_date, stream_tokens: bool = False):
        """Run the pipeline and yield incremental events as agents finish.

        Each yielded item is a small JSON-serialisable dict with a ``type``
        field (``report`` / ``debate`` / ``plan`` / ``final`` / ``token`` /
        ``usage``). With ``stream_tokens=True`` the graph additionally streams
        per-token deltas (LangGraph ``messages`` mode) as ``token`` events.
        """

        self.ticker = company_name
        trade_date = str(trade_date)

        init_state = self.propagator.create_initial_state(company_name, trade_date)
        args = self.propagator.get_graph_args()
        run_config = args.get("config", {})

        handler = new_usage_callback()
        if handler is not None:
            run_config.setdefault("callbacks", []).append(handler)

        seen: dict[str, bool] = {}
        last: dict[str, str] = {}
        final_state = None

        # Parallel mode: run analysts concurrently up front, emit their reports,
        # then stream only the downstream (research → trader → risk) graph.
        if self.parallel_analysts:
            reports = self._prefill_parallel_analysts(company_name, trade_date, init_state)
            for field, label in ANALYST_LABELS.items():
                if reports.get(field):
                    seen[field] = True
                    yield {
                        "type": "report",
                        "section": field,
                        "label": label,
                        "content": reports[field],
                    }

        if stream_tokens:
            stream = self.graph.stream(
                init_state, stream_mode=["values", "messages"], config=run_config
            )
            for mode, data in stream:
                if mode == "values":
                    final_state = data
                    yield from self._state_events(data, seen, last)
                elif mode == "messages":
                    msg = data[0] if isinstance(data, tuple) else data
                    meta = data[1] if isinstance(data, tuple) and len(data) > 1 else {}
                    text = _chunk_text(msg)
                    if text:
                        yield {
                            "type": "token",
                            "node": (meta or {}).get("langgraph_node", ""),
                            "text": text,
                        }
        else:
            for chunk in self.graph.stream(init_state, **args):
                final_state = chunk
                yield from self._state_events(chunk, seen, last)

        # --- Finalise ---------------------------------------------------- #
        if final_state is not None:
            self.curr_state = final_state
            self.last_usage = summarize_usage(handler)
            self._log_state(trade_date, final_state)
            decision = self.process_signal(final_state.get("final_trade_decision", ""))
            yield {
                "type": "final",
                "decision": decision,
                "label": "Risk Manager — Final Decision",
                "content": final_state.get("final_trade_decision", ""),
            }
            yield {"type": "usage", **self.last_usage}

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

        # Persist the updated memories so lessons survive across runs.
        for key, mem in self.memories.items():
            mem.save(os.path.join(self.memory_dir, f"{key}.json"))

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
