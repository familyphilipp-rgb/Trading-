# TradingAgents

A multi-agent LLM financial-trading framework — an open implementation of
[**TradingAgents: Multi-Agents LLM Financial Trading Framework**](https://arxiv.org/abs/2412.20138)
(Xiao et al., 2024) and the [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents)
project.

The framework mirrors the structure of a real-world trading firm: a team of
specialised LLM agents gathers data, debates, and reaches a collective
**BUY / SELL / HOLD** decision. It is built on **LangGraph** so the whole firm
is a single stateful graph you can run, stream, and inspect.

> ⚠️ **Research / educational use only.** This is not financial advice and makes
> no guarantees of trading performance. Markets are risky; do your own research.

---

## Architecture

```
                ┌──────────────────── Analyst Team ────────────────────┐
                │  Market   │  Social   │   News    │  Fundamentals     │
                │ (technical│ sentiment │ headlines │  financials)      │
                └─────┬───────────┬──────────┬───────────┬─────────────┘
                      └───────────┴────┬─────┴───────────┘
                                       ▼
                        ┌──────── Research Team ────────┐
                        │  Bull  ⇄  Bear   (debate N×)  │
                        │            ▼                  │
                        │     Research Manager          │  → investment plan
                        └───────────────┬───────────────┘
                                        ▼
                                     Trader            → proposed trade
                                        ▼
                  ┌──────────── Risk-Management Team ───────────┐
                  │ Risky ⇄ Safe ⇄ Neutral  (debate N×)         │
                  │                  ▼                          │
                  │            Risk Manager                     │ → FINAL decision
                  └─────────────────────────────────────────────┘
```

Each team's manager retrieves **lessons from similar past situations** from a
long-term memory before deciding, and after a trade's outcome is known the
`Reflector` distils a new lesson back into memory — the learning loop from the
paper.

### Code layout

| Path | Purpose |
| --- | --- |
| `tradingagents/agents/analysts/` | Market, social, news, fundamentals analysts |
| `tradingagents/agents/researchers/` | Bull & bear researchers |
| `tradingagents/agents/managers/` | Research manager & risk manager (judges) |
| `tradingagents/agents/trader/` | Trader |
| `tradingagents/agents/risk_mgmt/` | Aggressive / conservative / neutral risk debators |
| `tradingagents/agents/utils/` | Shared state, toolkit, memory |
| `tradingagents/dataflows/` | Market data (yfinance, stockstats, Google News, Finnhub, Reddit) |
| `tradingagents/graph/` | LangGraph wiring, conditional logic, reflection, signal extraction |
| `cli/` | Rich/Typer command-line interface |
| `webapp/` | FastAPI server + single-page streaming UI |
| `tradingagents/backtest.py` | Walk-forward backtest harness |
| `main.py` | Minimal example entry point |

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or: pip install -e .
cp .env.example .env                      # then fill in your API key(s)
```

By default the framework uses **Anthropic Claude** (`claude-opus-4-8` for deep
reasoning, `claude-sonnet-4-6` for quick steps). Set `ANTHROPIC_API_KEY`.
OpenAI / Google / Ollama backends are also supported (see configuration below).

Only `yfinance` + Google News are needed for data — both work without keys.
A `FINNHUB_API_KEY` adds company news and insider sentiment if present.

---

## Usage

### CLI

```bash
# Full team on NVDA for today
python -m cli.main analyze NVDA

# Specific date, subset of analysts, stream intermediate steps
python -m cli.main analyze AAPL --date 2024-05-10 --analysts market,news --debug

# Use a different model / provider
python -m cli.main analyze TSLA --provider anthropic --deep-model claude-opus-4-8
```

### Python API

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

config = DEFAULT_CONFIG.copy()
config["max_debate_rounds"] = 2          # deeper bull/bear debate

ta = TradingAgentsGraph(
    selected_analysts=["market", "news", "fundamentals"],
    debug=True,
    config=config,
)

final_state, decision = ta.propagate("NVDA", "2024-05-10")
print(decision)                          # 'BUY' | 'SELL' | 'HOLD'
print(final_state["final_trade_decision"])

# Later, once you know the realised return, feed it back to memory:
ta.reflect_and_remember(returns_losses=+0.043)
```

### Quick example

```bash
python main.py NVDA 2024-05-10
```

### Web app

A FastAPI server + single-page UI (no build step) that streams the agents'
work live via Server-Sent Events as each analyst report and debate turn
finishes.

```bash
pip install -r requirements.txt          # includes fastapi + uvicorn
export ANTHROPIC_API_KEY=...             # the server reads this at run time
uvicorn webapp.server:app --reload       # then open http://127.0.0.1:8000
```

Enter a ticker and date, pick the analyst team and models, and watch the
analyst reports → bull/bear debate → trader plan → risk debate → final
BUY/SELL/HOLD verdict stream in. The UI pre-fills sensible defaults from
`GET /api/config` and warns if no API key is set on the server.

The UI also shows a **price chart** (hover crosshair), **token/cost usage**,
a **past-runs** browser, **JSON/Markdown export**, a **cancel** button, and
optional **parallel analysts** / **live token streaming** toggles. Concurrent
runs are capped (`TRADINGAGENTS_MAX_CONCURRENT_RUNS`, default 2).

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Single-page UI |
| `GET /api/config` | Defaults + which API keys are present |
| `GET /api/analyze?ticker=&trade_date=&analysts=&parallel=&stream_tokens=` | SSE stream of the analysis |
| `GET /api/prices?ticker=&trade_date=&days=` | Daily OHLC for the chart |
| `GET /api/history` / `GET /api/report?ticker=&trade_date=` | Past runs + saved reports |

`webapp/server.py` wraps `TradingAgentsGraph.stream_analysis()`, which yields
incremental JSON events (`report`, `debate`, `plan`, `final`) suitable for any
streaming front-end.

---

## Configuration

All knobs live in `tradingagents/default_config.py` and can be overridden via
the `config` dict, the CLI flags, or environment variables:

| Key | Default | Meaning |
| --- | --- | --- |
| `llm_provider` | `anthropic` | `anthropic` / `openai` / `google` / `ollama` |
| `deep_think_llm` | `claude-opus-4-8` | Model for judges, debate, reflection |
| `quick_think_llm` | `claude-sonnet-4-6` | Model for analysts, trader, signal parsing |
| `max_debate_rounds` | `1` | Bull/bear exchanges before the research manager judges |
| `max_risk_discuss_rounds` | `1` | Risky/safe/neutral rounds before the risk manager judges |
| `online_tools` | `True` | Fetch live data vs. read from cache (offline) |
| `enable_deep_thinking` | `True` | Anthropic adaptive extended thinking on the deep model |
| `parallel_analysts` | `False` | Run the four analysts concurrently |
| `memory_dir` | `./memory_store` | Where learned lessons persist between runs |
| `results_dir` | `./results` | Where per-run JSON reports are written |

## Advanced features

- **Prompt caching (Anthropic).** The four analyst reports are sent as a cached
  content block to all ~9 downstream agents, so the shared prefix is written
  once and read back at ~0.1× cost — large savings in cost and latency. Falls
  back to plain prompts on other providers.
- **Adaptive extended thinking.** The deep-thinking model (debate judges,
  research/risk managers) runs with Anthropic adaptive thinking for stronger
  reasoning (`enable_deep_thinking`).
- **Price + data caching.** yfinance data is cached in-memory and on disk keyed
  by `(symbol, start, end)`, so a run doesn't re-download the same window for
  every indicator; `online_tools=False` replays purely from cache.
- **Persistent memory.** Lessons learned via reflection are saved to
  `memory_dir` and reloaded on the next run, so the learning loop compounds.
- **Token + cost tracking.** Every run reports token usage and an estimated
  USD cost (surfaced in the web UI and on `stream_analysis`).
- **Live token streaming.** Opt in (`stream_tokens=True` / UI checkbox) to see
  agents' output stream token-by-token.
- **Parallel analysts.** Run the independent analysts concurrently for a large
  latency cut (`parallel_analysts=True` / UI checkbox).

### Backtesting

Walk-forward over a date range: run the pipeline at each point, score the
decision against the realised forward return, and feed the outcome back into
memory (the paper's learning loop).

```bash
python -m cli.main backtest NVDA --start 2024-01-01 --end 2024-03-01 --step 7 --horizon 5
```

```python
from tradingagents.backtest import date_schedule, run_backtest
res = run_backtest("NVDA", date_schedule("2024-01-01", "2024-03-01", 7), horizon_days=5)
print(res.summary())   # cumulative return, hit rate, decision counts
```

### Docker

```bash
docker build -t tradingagents .
docker run -e ANTHROPIC_API_KEY=... -p 8000:8000 tradingagents
```

---

## How it works (mapping to the paper)

1. **Analyst team** — each analyst runs its own tool-calling loop (LangGraph
   `ToolNode`) to gather technical, sentiment, news, and fundamental data, then
   writes a report. Messages are cleared between analysts so their tool calls
   stay isolated.
2. **Research debate** — bull and bear researchers argue across configurable
   rounds; a research manager judges and writes the investment plan.
3. **Trader** — converts the plan into a concrete proposed trade.
4. **Risk debate** — aggressive, conservative, and neutral analysts stress-test
   the trade; the risk manager (portfolio manager) issues the final decision.
5. **Reflection & memory** — every team learns from realised outcomes via the
   `Reflector`, storing lessons retrieved on future similar setups.

---

## License

Apache-2.0. Implementation inspired by and credited to TauricResearch's
TradingAgents and the accompanying paper (arXiv:2412.20138).
