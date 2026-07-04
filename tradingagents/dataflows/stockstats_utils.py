"""Technical-indicator reports built on ``stockstats`` over yfinance data."""

from __future__ import annotations

from datetime import datetime, timedelta

from .yfin_utils import get_price_data

# Human-readable descriptions for the indicators the market analyst may request.
INDICATOR_DESCRIPTIONS = {
    "close_50_sma": "50-day simple moving average: medium-term trend direction and dynamic support/resistance.",
    "close_200_sma": "200-day simple moving average: long-term trend benchmark; golden/death-cross confirmation.",
    "close_10_ema": "10-day exponential moving average: responsive short-term momentum.",
    "macd": "MACD: momentum via EMA differences; watch for crossovers and divergence.",
    "macds": "MACD signal line: EMA of MACD; crossovers trigger trade signals.",
    "macdh": "MACD histogram: gap between MACD and signal; momentum strength / early divergence.",
    "rsi": "Relative Strength Index: overbought (>70) / oversold (<30) momentum oscillator.",
    "boll": "Bollinger middle band (20 SMA): basis for the volatility bands.",
    "boll_ub": "Bollinger upper band: potential overbought / breakout zone.",
    "boll_lb": "Bollinger lower band: potential oversold / breakdown zone.",
    "atr": "Average True Range: volatility measure for position sizing and stops.",
    "vwma": "Volume-weighted moving average: trend confirmation incorporating volume.",
    "mfi": "Money Flow Index: volume-weighted RSI; overbought/oversold with volume.",
}


def get_indicator_value(symbol: str, indicator: str, curr_date: str, look_back_days: int = 30) -> str:
    """Return a time-series of one indicator over a look-back window."""

    if indicator not in INDICATOR_DESCRIPTIONS:
        return (
            f"Indicator '{indicator}' is not supported. "
            f"Supported indicators: {', '.join(INDICATOR_DESCRIPTIONS)}"
        )

    end = datetime.strptime(curr_date, "%Y-%m-%d")
    # pull extra history so moving averages have warm-up data
    start = end - timedelta(days=look_back_days + 280)

    df = get_price_data(symbol, start.strftime("%Y-%m-%d"), curr_date)
    if df.empty:
        return f"No price data for {symbol} up to {curr_date}."

    try:
        from stockstats import wrap

        sdf = wrap(df.copy())
        sdf[indicator]  # triggers computation
    except Exception as exc:  # noqa: BLE001
        return f"Could not compute {indicator} for {symbol}: {exc}"

    window_start = end - timedelta(days=look_back_days)
    series = sdf[indicator]
    series.index = df.index
    series = series[series.index >= window_start]

    lines = [f"### {indicator} for {symbol.upper()} (last {look_back_days} days)", ""]
    lines.append(INDICATOR_DESCRIPTIONS[indicator])
    lines.append("")
    for ts, val in series.items():
        if val == val:  # skip NaN
            lines.append(f"{ts.date()}: {round(float(val), 4)}")
    return "\n".join(lines)


def get_indicators_report(symbol: str, indicators, curr_date: str, look_back_days: int = 30) -> str:
    parts = [f"## Technical indicator report for {symbol.upper()} as of {curr_date}\n"]
    for ind in indicators:
        parts.append(get_indicator_value(symbol, ind, curr_date, look_back_days))
        parts.append("")
    return "\n".join(parts)
