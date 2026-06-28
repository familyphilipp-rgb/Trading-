"""Rich/Typer command-line interface for TradingAgents."""

from __future__ import annotations

from datetime import date

import typer
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

app = typer.Typer(add_completion=False, help="Multi-agent LLM trading analysis.")
console = Console()

_ALL_ANALYSTS = ["market", "social", "news", "fundamentals"]


@app.command()
def analyze(
    ticker: str = typer.Argument(..., help="Ticker symbol, e.g. NVDA"),
    trade_date: str = typer.Option(
        date.today().strftime("%Y-%m-%d"), "--date", "-d", help="Analysis date YYYY-MM-DD"
    ),
    analysts: str = typer.Option(
        "market,social,news,fundamentals",
        "--analysts",
        "-a",
        help="Comma-separated analyst team (subset of market,social,news,fundamentals).",
    ),
    provider: str = typer.Option(
        DEFAULT_CONFIG["llm_provider"], "--provider", help="LLM provider."
    ),
    deep_model: str = typer.Option(
        DEFAULT_CONFIG["deep_think_llm"], "--deep-model", help="Deep-thinking model."
    ),
    quick_model: str = typer.Option(
        DEFAULT_CONFIG["quick_think_llm"], "--quick-model", help="Quick-thinking model."
    ),
    debate_rounds: int = typer.Option(1, "--rounds", help="Research debate rounds."),
    risk_rounds: int = typer.Option(1, "--risk-rounds", help="Risk debate rounds."),
    debug: bool = typer.Option(False, "--debug", help="Stream intermediate steps."),
):
    """Run the full multi-agent analysis for one ticker on one date."""

    selected = [a.strip() for a in analysts.split(",") if a.strip()]
    invalid = [a for a in selected if a not in _ALL_ANALYSTS]
    if invalid:
        console.print(f"[red]Unknown analyst(s): {', '.join(invalid)}[/red]")
        raise typer.Exit(code=1)

    config = DEFAULT_CONFIG.copy()
    config.update(
        {
            "llm_provider": provider,
            "deep_think_llm": deep_model,
            "quick_think_llm": quick_model,
            "max_debate_rounds": debate_rounds,
            "max_risk_discuss_rounds": risk_rounds,
        }
    )

    console.print(
        Panel.fit(
            f"[bold]TradingAgents[/bold]\nTicker: [cyan]{ticker.upper()}[/cyan]\n"
            f"Date: {trade_date}\nAnalysts: {', '.join(selected)}\n"
            f"Provider: {provider}  (deep={deep_model}, quick={quick_model})",
            title="Configuration",
        )
    )

    ta = TradingAgentsGraph(selected_analysts=selected, debug=debug, config=config)

    with console.status("[bold green]Running multi-agent analysis...", spinner="dots"):
        final_state, decision = ta.propagate(ticker.upper(), trade_date)

    _render(final_state, decision)


def _render(state: dict, decision: str):
    color = {"BUY": "green", "SELL": "red", "HOLD": "yellow"}.get(decision, "white")
    sections = [
        ("Market analyst", state.get("market_report")),
        ("Social-media analyst", state.get("sentiment_report")),
        ("News analyst", state.get("news_report")),
        ("Fundamentals analyst", state.get("fundamentals_report")),
        ("Research manager (investment plan)", state.get("investment_plan")),
        ("Trader plan", state.get("trader_investment_plan")),
        ("Risk manager (final decision)", state.get("final_trade_decision")),
    ]
    for title, body in sections:
        if body:
            console.print(Panel(Markdown(body), title=title, border_style="blue"))

    console.print(
        Panel.fit(
            f"[bold {color}]FINAL DECISION: {decision}[/bold {color}]",
            title=f"{state.get('company_of_interest')} @ {state.get('trade_date')}",
        )
    )


if __name__ == "__main__":
    app()
