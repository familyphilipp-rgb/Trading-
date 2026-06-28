"""Fetch news headlines from the public Google News RSS feed.

No API key required. Returns a list of dicts with title/source/date/link.
"""

from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import List

import requests

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; TradingAgents/1.0)"}


def fetch_google_news(query: str, max_items: int = 20) -> List[dict]:
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception:  # noqa: BLE001
        return []

    items = []
    for item in root.iter("item"):
        title = item.findtext("title") or ""
        link = item.findtext("link") or ""
        pub = item.findtext("pubDate") or ""
        source_el = item.find("source")
        source = source_el.text if source_el is not None else ""
        items.append({"title": title, "link": link, "date": pub, "source": source})
        if len(items) >= max_items:
            break
    return items


def get_news_report(query: str, curr_date: str, max_items: int = 20) -> str:
    news = fetch_google_news(query, max_items=max_items)
    if not news:
        return f"No recent news found for query '{query}'."

    lines = [f"## Recent news for '{query}' (as of {curr_date})\n"]
    for n in news:
        src = f" — {n['source']}" if n["source"] else ""
        lines.append(f"- **{n['title']}**{src} ({n['date']})\n  {n['link']}")
    return "\n".join(lines)
