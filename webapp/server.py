"""FastAPI web server for the TradingAgents framework.

Serves a single-page UI and a Server-Sent-Events endpoint that streams the
multi-agent analysis live. Also exposes price data (for the chart), run history,
and saved reports.

Run with:
    uvicorn webapp.server:app --reload
"""

from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

app = FastAPI(title="TradingAgents", version="0.2.0")

STATIC_DIR = Path(__file__).parent / "static"
ALL_ANALYSTS = ["market", "social", "news", "fundamentals"]
RESULTS_DIR = Path(DEFAULT_CONFIG["results_dir"])

# Limit concurrent analyses so a burst of users can't exhaust the workers.
_MAX_CONCURRENT = int(os.getenv("TRADINGAGENTS_MAX_CONCURRENT_RUNS", "2"))
_run_sem = threading.Semaphore(_MAX_CONCURRENT)


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def _f(v):
    try:
        return round(float(v), 2)
    except Exception:  # noqa: BLE001
        return None


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def config():
    return {
        "defaults": {
            "provider": DEFAULT_CONFIG["llm_provider"],
            "deep_model": DEFAULT_CONFIG["deep_think_llm"],
            "quick_model": DEFAULT_CONFIG["quick_think_llm"],
            "date": date.today().strftime("%Y-%m-%d"),
            "analysts": ALL_ANALYSTS,
            "max_debate_rounds": DEFAULT_CONFIG["max_debate_rounds"],
            "max_risk_discuss_rounds": DEFAULT_CONFIG["max_risk_discuss_rounds"],
            "parallel_analysts": DEFAULT_CONFIG["parallel_analysts"],
        },
        "anthropic_key_set": bool(os.getenv("ANTHROPIC_API_KEY")),
        "openai_key_set": bool(os.getenv("OPENAI_API_KEY")),
        "google_key_set": bool(os.getenv("GOOGLE_API_KEY")),
        "finnhub_key_set": bool(os.getenv("FINNHUB_API_KEY")),
    }


@app.get("/api/prices")
def prices(
    ticker: str = Query(...),
    trade_date: str = Query(default=date.today().strftime("%Y-%m-%d")),
    days: int = Query(default=90),
):
    """Daily OHLC for the chart. Returns an empty list if data is unavailable."""
    from tradingagents.dataflows.yfin_utils import get_price_data

    ticker = ticker.strip().upper()
    try:
        start = (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=days)).strftime(
            "%Y-%m-%d"
        )
        df = get_price_data(ticker, start, trade_date)
    except Exception:  # noqa: BLE001
        df = None

    points = []
    if df is not None and not df.empty:
        for ts, row in df.iterrows():
            d = ts.date().isoformat() if hasattr(ts, "date") else str(ts)
            points.append(
                {
                    "date": d,
                    "open": _f(row.get("Open")),
                    "high": _f(row.get("High")),
                    "low": _f(row.get("Low")),
                    "close": _f(row.get("Close")),
                    "volume": _f(row.get("Volume")),
                }
            )
    return {"ticker": ticker, "points": points}


@app.get("/api/history")
def history():
    """List past runs saved under the results directory."""
    runs = []
    if RESULTS_DIR.exists():
        for tick_dir in RESULTS_DIR.iterdir():
            if not tick_dir.is_dir():
                continue
            for date_dir in tick_dir.iterdir():
                if (date_dir / "report.json").exists():
                    runs.append({"ticker": tick_dir.name, "date": date_dir.name})
    runs.sort(key=lambda r: (r["ticker"], r["date"]), reverse=True)
    return {"runs": runs[:100]}


@app.get("/api/report")
def report(ticker: str = Query(...), trade_date: str = Query(...)):
    p = RESULTS_DIR / ticker.upper() / trade_date / "report.json"
    if p.exists():
        return json.loads(p.read_text())
    return JSONResponse({"error": "not found"}, status_code=404)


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
    parallel: bool = Query(default=False),
    stream_tokens: bool = Query(default=False),
):
    """Stream the full multi-agent analysis for one ticker/date as SSE."""

    selected = [a.strip() for a in analysts.split(",") if a.strip() in ALL_ANALYSTS]
    ticker = (ticker or "").strip().upper()

    def gen():
        if not ticker or not selected:
            yield _sse({"type": "error", "message": "Ticker and at least one analyst are required."})
            yield _sse({"type": "done"})
            return

        if not _run_sem.acquire(blocking=False):
            yield _sse(
                {
                    "type": "busy",
                    "message": f"Server is at capacity ({_MAX_CONCURRENT} concurrent runs). Try again shortly.",
                }
            )
            yield _sse({"type": "done"})
            return

        try:
            config = DEFAULT_CONFIG.copy()
            config.update(
                {
                    "llm_provider": provider,
                    "deep_think_llm": deep_model,
                    "quick_think_llm": quick_model,
                    "max_debate_rounds": max(1, int(debate_rounds)),
                    "max_risk_discuss_rounds": max(1, int(risk_rounds)),
                    "parallel_analysts": bool(parallel),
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

            ta = TradingAgentsGraph(selected_analysts=selected, config=config)
            for event in ta.stream_analysis(ticker, trade_date, stream_tokens=stream_tokens):
                yield _sse(event)
        except Exception as exc:  # noqa: BLE001
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            _run_sem.release()

        yield _sse({"type": "done"})

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)
