"""Market research search utilities: Tavily (preferred) → DuckDuckGo fallback."""

from __future__ import annotations
import os
from typing import List, Dict, Any

from config import config


def search_market_research(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Run a market/competitor research search.
    Tries Tavily first, falls back to DuckDuckGo.
    Returns list of {title, url, snippet} dicts.
    """
    if config.TAVILY_API_KEY:
        return _tavily_search(query, max_results)
    return _ddg_search(query, max_results)


def _tavily_search(query: str, max_results: int) -> List[Dict[str, Any]]:
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        response = client.search(query=query, max_results=max_results)
        results = []
        for r in response.get("results", []):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("content", "")[:400],
            })
        return results
    except Exception as e:
        print(f"[Tavily] Error: {e}. Falling back to DuckDuckGo.")
        return _ddg_search(query, max_results)


def _ddg_search(query: str, max_results: int) -> List[Dict[str, Any]]:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", "")[:400],
            }
            for r in raw
        ]
    except Exception as e:
        print(f"[DuckDuckGo] Error: {e}")
        return []


def format_search_results(results: List[Dict[str, Any]]) -> str:
    """Format search results into a compact string for LLM context."""
    if not results:
        return "No search results available."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}\n   {r['snippet']}\n   Source: {r['url']}")
    return "\n\n".join(lines)
