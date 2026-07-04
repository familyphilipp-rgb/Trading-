"""Default configuration for the TradingAgents framework.

Values can be overridden by passing a ``config`` dict to
:class:`tradingagents.graph.trading_graph.TradingAgentsGraph` or via the
environment variables referenced below.
"""

import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_CONFIG = {
    # --- Paths -----------------------------------------------------------
    "project_dir": _THIS_DIR,
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", "./results"),
    "data_dir": os.getenv("TRADINGAGENTS_DATA_DIR", "./data"),
    "data_cache_dir": os.path.join(_THIS_DIR, "dataflows", "data_cache"),
    # Where agent memories are persisted between runs (defaults under results_dir).
    "memory_dir": os.getenv("TRADINGAGENTS_MEMORY_DIR", "./memory_store"),
    # --- LLM settings ----------------------------------------------------
    # Provider is one of: "anthropic", "openai", "google", "ollama".
    # We default to Anthropic Claude (the most capable models available).
    "llm_provider": os.getenv("TRADINGAGENTS_LLM_PROVIDER", "anthropic"),
    "deep_think_llm": os.getenv("TRADINGAGENTS_DEEP_MODEL", "claude-opus-4-8"),
    "quick_think_llm": os.getenv("TRADINGAGENTS_QUICK_MODEL", "claude-sonnet-4-6"),
    # Override the API base URL (used by OpenAI-compatible / Ollama backends).
    "backend_url": os.getenv("TRADINGAGENTS_BACKEND_URL", None),
    # Enable Anthropic adaptive extended thinking on the deep-thinking model
    # (debate judges / research & risk managers) for stronger reasoning.
    "enable_deep_thinking": os.getenv("TRADINGAGENTS_DEEP_THINKING", "1")
    not in ("0", "false", "False"),
    # --- Debate / reasoning controls ------------------------------------
    "max_debate_rounds": int(os.getenv("TRADINGAGENTS_MAX_DEBATE_ROUNDS", "1")),
    "max_risk_discuss_rounds": int(
        os.getenv("TRADINGAGENTS_MAX_RISK_ROUNDS", "1")
    ),
    "max_recur_limit": 100,
    # --- Tool settings ---------------------------------------------------
    # When True, analysts fetch live data; when False, they read cached data
    # from ``data_dir`` (useful for reproducible backtests).
    "online_tools": os.getenv("TRADINGAGENTS_ONLINE_TOOLS", "1") not in ("0", "false", "False"),
    # Run the independent analysts concurrently (faster) instead of in series.
    "parallel_analysts": os.getenv("TRADINGAGENTS_PARALLEL_ANALYSTS", "0")
    not in ("0", "false", "False"),
}
