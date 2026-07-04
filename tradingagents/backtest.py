"""A simple walk-forward backtest harness.

For each date in a schedule it runs the full agent pipeline, records the
BUY/SELL/HOLD decision, computes the realised forward return from price data,
feeds that outcome back into the agents' memory via reflection, and tallies a
naive strategy P&L (long on BUY, short on SELL, flat on HOLD).

This exercises the paper's learning loop: later decisions can retrieve lessons
from earlier ones in similar market situations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, List, Optional

_POSITION = {"BUY": 1.0, "SELL": -1.0, "HOLD": 0.0}


def forward_return(symbol: str, entry_date: str, horizon_days: int = 5) -> Optional[float]:
    """Return the fractional price change over ``horizon_days`` trading days."""
    from .dataflows.yfin_utils import get_price_data

    end = (
        datetime.strptime(entry_date, "%Y-%m-%d") + timedelta(days=horizon_days + 7)
    ).strftime("%Y-%m-%d")
    df = get_price_data(symbol, entry_date, end)
    if df is None or df.empty or "Close" not in df:
        return None

    closes = df["Close"].dropna()
    if len(closes) < 2:
        return None

    entry_price = float(closes.iloc[0])
    exit_price = float(closes.iloc[min(horizon_days, len(closes) - 1)])
    if entry_price == 0:
        return None
    return (exit_price - entry_price) / entry_price


def date_schedule(start: str, end: str, step_days: int = 7) -> List[str]:
    """Generate a list of dates from ``start`` to ``end`` every ``step_days``."""
    cur = datetime.strptime(start, "%Y-%m-%d")
    stop = datetime.strptime(end, "%Y-%m-%d")
    out = []
    while cur <= stop:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=step_days)
    return out


@dataclass
class BacktestResult:
    rows: List[dict] = field(default_factory=list)

    def summary(self) -> dict:
        graded = [r for r in self.rows if r["strategy_return"] is not None]
        acted = [r for r in graded if r["decision"] != "HOLD"]
        wins = [r for r in acted if r["strategy_return"] > 0]
        total = sum(r["strategy_return"] for r in graded)
        decisions = {}
        for r in self.rows:
            decisions[r["decision"]] = decisions.get(r["decision"], 0) + 1
        return {
            "n_runs": len(self.rows),
            "n_graded": len(graded),
            "cumulative_strategy_return": round(total, 4),
            "avg_strategy_return": round(total / len(graded), 4) if graded else None,
            "hit_rate": round(len(wins) / len(acted), 3) if acted else None,
            "decisions": decisions,
        }


def run_backtest(
    ticker: str,
    dates: List[str],
    horizon_days: int = 5,
    config: Optional[dict] = None,
    reflect: bool = True,
    selected_analysts=("market", "social", "news", "fundamentals"),
    on_result: Optional[Callable[[dict], None]] = None,
) -> BacktestResult:
    """Run the pipeline over ``dates`` and return a :class:`BacktestResult`."""
    from .graph.trading_graph import TradingAgentsGraph

    ta = TradingAgentsGraph(selected_analysts=tuple(selected_analysts), config=config)
    result = BacktestResult()

    for d in dates:
        _state, decision = ta.propagate(ticker, d)
        fret = forward_return(ticker, d, horizon_days)
        position = _POSITION.get(decision, 0.0)
        sret = position * fret if fret is not None else None

        if reflect and fret is not None:
            ta.reflect_and_remember(fret)

        row = {
            "date": d,
            "decision": decision,
            "forward_return": round(fret, 4) if fret is not None else None,
            "strategy_return": round(sret, 4) if sret is not None else None,
        }
        result.rows.append(row)
        if on_result:
            on_result(row)

    return result
