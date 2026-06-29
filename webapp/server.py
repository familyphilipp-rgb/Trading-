"""FastAPI web server for the TradingAgents framework.

Serves a single-page UI and a Server-Sent-Events endpoint that streams the
multi-agent analysis live as each agent finishes.

Run with:
    uvicorn webapp.server:app --reload
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, StreamingResponse

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

app = FastAPI(title="TradingAgents", version="0.1.0")

STATIC_DIR = Path(__file__).parent / "static"
ALL_ANALYSTS = ["market", "social", "news", "fundamentals"]


def _sse(obj: dict) -> str:
    """Format a dict as a Server-Sent-Events ``data:`` frame."""
    return f"data: {json.dumps(obj)}\n\n"


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def config():
    """Defaults the UI uses to pre-fill the form."""
    return {
        "defaults": {
            "provider": DEFAULT_CONFIG["llm_provider"],
            "deep_model": DEFAULT_CONFIG["deep_think_llm"],
            "quick_model": DEFAULT_CONFIG["quick_think_llm"],
            "date": date.today().strftime("%Y-%m-%d"),
            "analysts": ALL_ANALYSTS,
            "max_debate_rounds": DEFAULT_CONFIG["max_debate_rounds"],
            "max_risk_discuss_rounds": DEFAULT_CONFIG["max_risk_discuss_rounds"],
        },
        "anthropic_key_set": bool(os.getenv("ANTHROPIC_API_KEY")),
        "openai_key_set": bool(os.getenv("OPENAI_API_KEY")),
        "google_key_set": bool(os.getenv("GOOGLE_API_KEY")),
        "finnhub_key_set": bool(os.getenv("FINNHUB_API_KEY")),
    }


@app.get("/api/analyze")
def analyze(
    ticker: str = Query(...),
    trade_date: str = Query(default=date.today().strftime("%Y-%m-%d")),
    analysts: str = Query(default="market,social,news,fundamentals"),
    provider: str = Query(default=DEFAULT_CONFIG["llm_provider"]),
    deep_model: str = Query(default=DEFAULT_CONFIG["deep_think_llm"]),
    quick_model: str = Query(default=DEFAULT_CONFIG["quick_think_llm"]),
    debate_rounds: int = Query(default=DEFAULT_CONFIG["max_debate_rounds"]),
    risk_rounds: int = Query(default=DEFAULT_CONFIG["max_risk_discuss_rounds"]),
):
    """Stream the full multi-agent analysis for one ticker/date as SSE."""

    selected = [a.strip() for a in analysts.split(",") if a.strip() in ALL_ANALYSTS]
    ticker = (ticker or "").strip().upper()

    def gen():
        if not ticker:
            yield _sse({"type": "error", "message": "No ticker provided."})
            yield _sse({"type": "done"})
            return
        if not selected:
            yield _sse({"type": "error", "message": "No valid analysts selected."})
            yield _sse({"type": "done"})
            return

        config = DEFAULT_CONFIG.copy()
        config.update(
            {
                "llm_provider": provider,
                "deep_think_llm": deep_model,
                "quick_think_llm": quick_model,
                "max_debate_rounds": max(1, int(debate_rounds)),
                "max_risk_discuss_rounds": max(1, int(risk_rounds)),
            }
        )

        yield _sse(
            {
                "type": "status",
                "message": f"Starting analysis for {ticker} on {trade_date}…",
                "ticker": ticker,
                "trade_date": trade_date,
                "analysts": selected,
            }
        )

        try:
            ta = TradingAgentsGraph(selected_analysts=selected, config=config)
            for event in ta.stream_analysis(ticker, trade_date):
                yield _sse(event)
        except Exception as exc:  # noqa: BLE001
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

        yield _sse({"type": "done"})

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",  # disable proxy buffering for live streaming
    }
    return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)
