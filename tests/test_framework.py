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
