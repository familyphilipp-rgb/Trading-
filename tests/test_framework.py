"""Offline tests: validate graph wiring, memory, and signal extraction.

These run without any LLM API key or network access by stubbing the LLM
factory, so they're suitable for CI.
"""

from unittest.mock import MagicMock

import pytest


@pytest.fixture
def patched_llm(monkeypatch):
    import tradingagents.graph.trading_graph as tg

    def fake_llm(provider, model, backend):
        m = MagicMock()
        m.bind_tools = lambda tools: m
        return m

    monkeypatch.setattr(tg, "_build_llm", fake_llm)
    return tg


@pytest.mark.parametrize(
    "analysts,expected_min_nodes",
    [
        (("market", "social", "news", "fundamentals"), 20),
        (("market", "news"), 12),
        (("market",), 8),
    ],
)
def test_graph_compiles(patched_llm, analysts, expected_min_nodes):
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    ta = TradingAgentsGraph(selected_analysts=analysts, debug=False)
    nodes = list(ta.graph.get_graph().nodes)
    assert len(nodes) >= expected_min_nodes


def test_initial_state():
    from tradingagents.graph.propagation import Propagator

    st = Propagator().create_initial_state("NVDA", "2024-05-10")
    assert st["company_of_interest"] == "NVDA"
    assert st["investment_debate_state"]["count"] == 0
    assert st["risk_debate_state"]["count"] == 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("FINAL TRANSACTION PROPOSAL: **BUY**", "BUY"),
        ("some reasoning ... FINAL TRANSACTION PROPOSAL: SELL", "SELL"),
        ("FINAL TRANSACTION PROPOSAL: **HOLD**", "HOLD"),
    ],
)
def test_signal_extraction(text, expected):
    from tradingagents.graph.signal_processing import SignalProcessor

    sp = SignalProcessor(MagicMock())
    assert sp.process_signal(text) == expected


def test_debate_routing():
    from tradingagents.graph.conditional_logic import ConditionalLogic

    cl = ConditionalLogic(max_debate_rounds=1)
    assert (
        cl.should_continue_debate(
            {"investment_debate_state": {"count": 0, "current_response": "Bull: hi"}}
        )
        == "Bear Researcher"
    )
    assert (
        cl.should_continue_debate(
            {"investment_debate_state": {"count": 2, "current_response": "Bear: hi"}}
        )
        == "Research Manager"
    )


def test_risk_routing():
    from tradingagents.graph.conditional_logic import ConditionalLogic

    cl = ConditionalLogic(max_risk_discuss_rounds=1)
    assert (
        cl.should_continue_risk_analysis(
            {"risk_debate_state": {"count": 1, "latest_speaker": "Risky"}}
        )
        == "Safe Analyst"
    )
    assert (
        cl.should_continue_risk_analysis(
            {"risk_debate_state": {"count": 3, "latest_speaker": "Neutral"}}
        )
        == "Risk Judge"
    )


def test_stream_analysis_events(patched_llm, tmp_path):
    """stream_analysis should turn accumulated graph state into ordered events."""
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    ta = TradingAgentsGraph(selected_analysts=("market", "social"), debug=False)
    ta.config["results_dir"] = str(tmp_path)  # don't pollute the repo

    def base():
        return {
            "company_of_interest": "NVDA",
            "trade_date": "2024-05-10",
            "market_report": "",
            "sentiment_report": "",
            "news_report": "",
            "fundamentals_report": "",
            "investment_debate_state": {"current_response": "", "count": 0},
            "investment_plan": "",
            "trader_investment_plan": "",
            "risk_debate_state": {
                "latest_speaker": "",
                "current_risky_response": "",
                "current_safe_response": "",
                "current_neutral_response": "",
                "count": 0,
            },
            "final_trade_decision": "",
        }

    # Simulate LangGraph "values" mode: each chunk is the full accumulated state.
    chunks = []
    s = base(); s["market_report"] = "Market report"; chunks.append(dict(s))
    s["sentiment_report"] = "Sentiment report"; chunks.append(dict(s))
    s["investment_debate_state"] = {"current_response": "Bull Analyst: buy it", "count": 1}; chunks.append(dict(s))
    s["investment_debate_state"] = {"current_response": "Bear Analyst: risky", "count": 2}; chunks.append(dict(s))
    s["investment_plan"] = "Investment plan"; chunks.append(dict(s))
    s["trader_investment_plan"] = "Trader plan"; chunks.append(dict(s))
    s["risk_debate_state"] = {"latest_speaker": "Risky", "current_risky_response": "go big", "count": 1}; chunks.append(dict(s))
    s["final_trade_decision"] = "Reasoning. FINAL TRANSACTION PROPOSAL: **BUY**"; chunks.append(dict(s))

    class FakeGraph:
        def stream(self, init_state, **kwargs):
            yield from chunks

    ta.graph = FakeGraph()

    events = list(ta.stream_analysis("NVDA", "2024-05-10"))
    kinds = [(e["type"], e.get("section") or e.get("speaker") or e.get("decision")) for e in events]

    assert ("report", "market_report") in kinds
    assert ("report", "sentiment_report") in kinds
    assert ("debate", "Bull") in kinds
    assert ("debate", "Bear") in kinds
    assert ("plan", "investment_plan") in kinds
    assert ("plan", "trader") in kinds
    assert ("debate", "Risky") in kinds
    assert events[-1]["type"] == "final" and events[-1]["decision"] == "BUY"


def test_memory_retrieval():
    from tradingagents.agents.utils.memory import FinancialSituationMemory

    m = FinancialSituationMemory("test")
    m.add_situations(
        [
            ("High P/E tech, strong growth, bullish", "Trimmed; momentum reversed."),
            ("Low valuation energy, weak demand", "Avoided; thesis held."),
        ]
    )
    res = m.get_memories("growth tech high valuation bullish mood", n_matches=1)
    assert res and "Trimmed" in res[0]["recommendation"]
