"""Rich/Typer command-line interface for TradingAgents."""

from __future__ import annotations

from datetime import date

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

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


@app.command()
def backtest(
    ticker: str = typer.Argument(..., help="Ticker symbol, e.g. NVDA"),
    start: str = typer.Option(..., "--start", help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="End date YYYY-MM-DD"),
    step: int = typer.Option(7, "--step", help="Days between decision points."),
    horizon: int = typer.Option(5, "--horizon", help="Forward-return horizon (trading days)."),
    analysts: str = typer.Option("market,news,fundamentals", "--analysts", "-a"),
    provider: str = typer.Option(DEFAULT_CONFIG["llm_provider"], "--provider"),
    no_reflect: bool = typer.Option(False, "--no-reflect", help="Disable the learning loop."),
):
    """Walk-forward backtest: run the pipeline over a date range and score it."""
    from rich.table import Table

    from tradingagents.backtest import date_schedule, run_backtest

    selected = [a.strip() for a in analysts.split(",") if a.strip() in _ALL_ANALYSTS]
    dates = date_schedule(start, end, step)
    config = DEFAULT_CONFIG.copy()
    config.update({"llm_provider": provider})

    table = Table(title=f"Backtest {ticker.upper()}  ({start} → {end}, {len(dates)} runs)")
    for col in ("Date", "Decision", "Fwd return", "Strategy return"):
        table.add_column(col)

    def on_result(row):
        color = {"BUY": "green", "SELL": "red", "HOLD": "yellow"}.get(row["decision"], "white")
        table.add_row(
            row["date"],
            f"[{color}]{row['decision']}[/{color}]",
            "—" if row["forward_return"] is None else f"{row['forward_return']:+.2%}",
            "—" if row["strategy_return"] is None else f"{row['strategy_return']:+.2%}",
        )

    console.print(f"[dim]Running {len(dates)} analyses… this can take a while.[/dim]")
    result = run_backtest(
        ticker.upper(), dates, horizon_days=horizon, config=config, reflect=not no_reflect,
        selected_analysts=selected, on_result=on_result,
    )
    console.print(table)

    s = result.summary()
    console.print(
        Panel.fit(
            f"Runs: {s['n_runs']}  Graded: {s['n_graded']}\n"
            f"Cumulative strategy return: [bold]{s['cumulative_strategy_return']:+.2%}[/bold]\n"
            f"Avg / run: {s['avg_strategy_return']}\n"
            f"Hit rate (non-HOLD): {s['hit_rate']}\n"
            f"Decisions: {s['decisions']}",
            title="Backtest summary",
        )
    )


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
