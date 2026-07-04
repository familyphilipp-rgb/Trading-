"""Optional Reddit sentiment helper.

Uses Reddit's public JSON search endpoint (no auth needed for low volume).
Degrades gracefully if the request fails or is rate-limited.
"""

from __future__ import annotations

from typing import List

import requests

_HEADERS = {"User-Agent": "TradingAgents/1.0 (sentiment fetcher)"}
_SUBREDDITS = ["stocks", "investing", "wallstreetbets", "StockMarket"]


def fetch_reddit_posts(query: str, max_items: int = 15) -> List[dict]:
    posts: List[dict] = []
    for sub in _SUBREDDITS:
        url = f"https://www.reddit.com/r/{sub}/search.json"
        params = {
            "q": query,
            "restrict_sr": "on",
            "sort": "relevance",
            "t": "month",
            "limit": 10,
        }
        try:
            resp = requests.get(url, headers=_HEADERS, params=params, timeout=15)
            resp.raise_for_status()
            children = resp.json().get("data", {}).get("children", [])
        except Exception:  # noqa: BLE001
            continue
        for c in children:
            d = c.get("data", {})
            posts.append(
                {
                    "title": d.get("title", ""),
                    "score": d.get("score", 0),
                    "num_comments": d.get("num_comments", 0),
                    "subreddit": sub,
                    "selftext": (d.get("selftext", "") or "")[:300],
                }
            )
        if len(posts) >= max_items:
            break

    posts.sort(key=lambda p: p["score"], reverse=True)
    return posts[:max_items]


def get_reddit_report(query: str, curr_date: str, max_items: int = 15) -> str:
    posts = fetch_reddit_posts(query, max_items=max_items)
    if not posts:
        return ""  # let caller fall back to other sources

    lines = [f"## Reddit discussion for '{query}' (as of {curr_date})\n"]
    for p in posts:
        lines.append(
            f"- [{p['score']}↑ / {p['num_comments']}💬 r/{p['subreddit']}] "
            f"**{p['title']}**"
        )
        if p["selftext"]:
            lines.append(f"  {p['selftext']}")
    return "\n".join(lines)
