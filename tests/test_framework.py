"""Offline tests: validate graph wiring, memory, and signal extraction.

These run without any LLM API key or network access by stubbing the LLM
factory, so they're suitable for CI.
"""

from unittest.mock import MagicMock

import pytest


@pytest.fixture
def patched_llm(monkeypatch):
    import tradingagents.graph.trading_graph as tg

    def fake_llm(provider, model, backend, thinking=False, max_tokens=8000):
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
    final = next(e for e in events if e["type"] == "final")
    assert final["decision"] == "BUY"
    # A usage summary is emitted after the final decision.
    assert any(e["type"] == "usage" for e in events)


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


def test_web_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from webapp.server import app

    c = TestClient(app)

    cfg = c.get("/api/config").json()
    assert "parallel_analysts" in cfg["defaults"]

    assert "runs" in c.get("/api/history").json()
    assert c.get("/api/report", params={"ticker": "ZZZZ", "trade_date": "1999-01-01"}).status_code == 404

    # Missing ticker/analysts -> streamed error + done, never a crash.
    with c.stream("GET", "/api/analyze", params={"ticker": "", "analysts": ""}) as r:
        assert r.status_code == 200
        frames = []
        for line in r.iter_lines():
            if line and line.startswith("data: "):
                import json as _json

                frames.append(_json.loads(line[6:])["type"])
                if frames[-1] == "done":
                    break
    assert frames[0] == "error" and frames[-1] == "done"


def test_parallel_downstream_graph(patched_llm):
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    ta = TradingAgentsGraph(
        selected_analysts=("market", "social", "news", "fundamentals"),
        config={"parallel_analysts": True},
    )
    nodes = list(ta.graph.get_graph().nodes)
    assert "Bull Researcher" in nodes and "Risk Judge" in nodes
    assert "Market Analyst" not in nodes  # analysts run outside the graph
    assert len(ta.analyst_runners) == 4


def test_analyst_runner_tool_loop():
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    from tradingagents.agents.utils.analyst_runner import run_analyst_to_completion

    calls = {"n": 0}

    @tool
    def echo(x: str) -> str:
        """Echo helper."""
        return f"tool:{x}"

    def node(state):
        calls["n"] += 1
        if calls["n"] == 1:
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "echo", "args": {"x": "hi"}, "id": "t1"}],
            )
            return {"messages": [msg]}
        return {"messages": [AIMessage(content="done")], "market_report": "final report"}

    field, text = run_analyst_to_completion(node, [echo], "NVDA", "2024-05-10", "market_report")
    assert field == "market_report" and text == "final report"
    assert calls["n"] == 2  # looped once through the tool call


def test_memory_persistence(tmp_path):
    from tradingagents.agents.utils.memory import FinancialSituationMemory

    path = str(tmp_path / "mem.json")
    m1 = FinancialSituationMemory("m")
    m1.add_situations([("bullish tech growth", "Took profits early.")])
    m1.save(path)

    m2 = FinancialSituationMemory("m")
    m2.load(path)
    res = m2.get_memories("bullish tech growth", n_matches=1)
    assert res and res[0]["recommendation"] == "Took profits early."


def test_usage_summarize():
    from tradingagents.graph.usage import summarize

    class FakeHandler:
        usage_metadata = {
            "claude-opus-4-8": {
                "input_tokens": 1_000_000,
                "output_tokens": 100_000,
                "total_tokens": 1_100_000,
                "input_token_details": {"cache_read": 0},
            }
        }

    s = summarize(FakeHandler())
    # 1M input @ $5 + 100k output @ $25/1M = 5.0 + 2.5 = 7.5
    assert s["input_tokens"] == 1_000_000
    assert abs(s["estimated_cost_usd"] - 7.5) < 1e-6
    assert summarize(None)["total_tokens"] == 0


def test_prompt_utils_provider_paths():
    from unittest.mock import MagicMock

    from tradingagents.agents.utils.prompt_utils import context_invoke, is_anthropic

    llm = MagicMock()  # not ChatAnthropic -> plain string path
    assert is_anthropic(llm) is False
    context_invoke(llm, "REPORTS", "INSTRUCTION", system="SYS")
    called_with = llm.invoke.call_args[0][0]
    assert "REPORTS" in called_with and "INSTRUCTION" in called_with and "SYS" in called_with


def test_backtest_math(monkeypatch):

    from tradingagents import backtest

    # Forward return is fixed at +10% for every decision date.
    monkeypatch.setattr(backtest, "forward_return", lambda *a, **k: 0.10)

    decisions = iter(["BUY", "SELL", "HOLD"])

    class FakeGraph:
        def __init__(self, *a, **k):
            pass

        def propagate(self, ticker, date):
            return {}, next(decisions)

        def reflect_and_remember(self, r):
            pass

    monkeypatch.setattr(backtest, "TradingAgentsGraph", FakeGraph, raising=False)
    # TradingAgentsGraph is imported inside run_backtest; patch the source module too.
    import tradingagents.graph.trading_graph as tgmod
    monkeypatch.setattr(tgmod, "TradingAgentsGraph", FakeGraph)

    res = backtest.run_backtest("NVDA", ["2024-01-01", "2024-01-08", "2024-01-15"])
    s = res.summary()
    # BUY(+0.10) + SELL(-0.10) + HOLD(0) = 0.0 cumulative; hit_rate: BUY won, SELL lost -> 0.5
    assert s["n_runs"] == 3
    assert abs(s["cumulative_strategy_return"] - 0.0) < 1e-9
    assert s["hit_rate"] == 0.5
    assert s["decisions"] == {"BUY": 1, "SELL": 1, "HOLD": 1}


def test_date_schedule():
    from tradingagents.backtest import date_schedule

    ds = date_schedule("2024-01-01", "2024-01-15", 7)
    assert ds == ["2024-01-01", "2024-01-08", "2024-01-15"]


def test_forward_return(monkeypatch):
    import pandas as pd

    from tradingagents import backtest
    from tradingagents.dataflows import yfin_utils

    monkeypatch.setattr(
        yfin_utils,
        "get_price_data",
        lambda *a, **k: pd.DataFrame({"Close": [100.0, 101, 102, 103, 104, 110.0]}),
    )
    r = backtest.forward_return("NVDA", "2024-01-01", horizon_days=5)
    assert abs(r - 0.10) < 1e-9  # 100 -> 110


def test_price_cache_offline(monkeypatch, tmp_path):
    """Offline mode returns cached data and never downloads."""
    import pandas as pd

    from tradingagents.dataflows import config as dfconfig
    from tradingagents.dataflows import yfin_utils

    dfconfig.set_config({"data_cache_dir": str(tmp_path), "online_tools": False})
    yfin_utils._MEM_CACHE.clear()

    # Seed the in-memory cache and confirm no yfinance import/download happens.
    df = pd.DataFrame({"Close": [1.0, 2.0]})
    yfin_utils._MEM_CACHE[("AAA", "2024-01-01", "2024-01-10")] = df
    out = yfin_utils.get_price_data("AAA", "2024-01-01", "2024-01-10")
    assert list(out["Close"]) == [1.0, 2.0]

    # A cache miss in offline mode yields an empty frame (no network).
    empty = yfin_utils.get_price_data("BBB", "2024-01-01", "2024-01-10")
    assert empty.empty
