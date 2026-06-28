"""Minimal example entry point for the TradingAgents framework.

Usage:
    python main.py                 # analyse the default ticker/date
    python main.py NVDA 2024-05-10 # analyse a specific ticker and date

Requires an LLM API key in the environment (by default, ANTHROPIC_API_KEY).
"""

import sys
from datetime import date

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    trade_date = sys.argv[2] if len(sys.argv) > 2 else date.today().strftime("%Y-%m-%d")

    # Customise the configuration here if you like.
    config = DEFAULT_CONFIG.copy()
    # config["llm_provider"] = "anthropic"
    # config["deep_think_llm"] = "claude-opus-4-8"
    # config["quick_think_llm"] = "claude-sonnet-4-6"
    # config["max_debate_rounds"] = 1

    ta = TradingAgentsGraph(debug=True, config=config)
    final_state, decision = ta.propagate(ticker, trade_date)

    print("\n" + "=" * 70)
    print(f"FINAL DECISION for {ticker} on {trade_date}: {decision}")
    print("=" * 70)
    print(final_state["final_trade_decision"])


if __name__ == "__main__":
    main()
