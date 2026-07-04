"""Token-usage aggregation and rough cost estimation for a run."""

from __future__ import annotations

# USD per 1M tokens (input, output). Extend as needed.
_PRICES = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-fable-5": (10.0, 50.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
}


def _price_for(model: str):
    for key, price in _PRICES.items():
        if key in (model or ""):
            return price
    return None


def new_usage_callback():
    """Return a fresh LangChain usage-metadata callback handler, or None."""
    try:
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        return UsageMetadataCallbackHandler()
    except Exception:  # noqa: BLE001
        return None


def summarize(handler) -> dict:
    """Turn a UsageMetadataCallbackHandler into a totals + cost summary dict."""

    result = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cache_read_tokens": 0,
        "estimated_cost_usd": 0.0,
        "per_model": {},
    }
    if handler is None:
        return result

    usage = getattr(handler, "usage_metadata", None) or {}
    for model, u in usage.items():
        inp = int(u.get("input_tokens", 0) or 0)
        out = int(u.get("output_tokens", 0) or 0)
        details = u.get("input_token_details", {}) or {}
        cache_read = int(details.get("cache_read", 0) or 0)

        price = _price_for(model)
        cost = None
        if price:
            # Cache reads are billed at ~0.1x input price.
            billable_input = inp - cache_read
            cost = (
                billable_input * price[0] / 1_000_000
                + cache_read * price[0] * 0.1 / 1_000_000
                + out * price[1] / 1_000_000
            )
            result["estimated_cost_usd"] += cost

        result["input_tokens"] += inp
        result["output_tokens"] += out
        result["total_tokens"] += int(u.get("total_tokens", inp + out) or 0)
        result["cache_read_tokens"] += cache_read
        result["per_model"][model] = {
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cache_read,
            "estimated_cost_usd": round(cost, 4) if cost is not None else None,
        }

    result["estimated_cost_usd"] = round(result["estimated_cost_usd"], 4)
    return result
