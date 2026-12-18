"""Medical-info search wrapper.

Tries Tavily first (if TAVILY_API_KEY is set; better quality, real medical sources),
falls back to DuckDuckGo (no key required, rate-limited).

Both backends constrain queries to trusted domains:
medlineplus.gov, who.int, cdc.gov, nih.gov, mayoclinic.org.
"""
from __future__ import annotations

import logging
import os
import re
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


_TRUSTED_DOMAINS = (
    "medlineplus.gov",
    "who.int",
    "cdc.gov",
    "nih.gov",
    "mayoclinic.org",
    "nhs.uk",
)

# Site filter for DuckDuckGo / Tavily query construction
_SITE_FILTER = " OR ".join(f"site:{d}" for d in _TRUSTED_DOMAINS)


def configured_backend(tavily_api_key: str | None = None) -> str:
    """Return the search backend the chain will try first.

    "tavily" if a Tavily key is configured, else "duckduckgo". This is the
    *intended* backend — at query time DDG may rate-limit and the chain will
    fall through to the deterministic stub. Use `effective_backend()` after a
    query to see which one actually produced results.
    """
    if tavily_api_key or os.getenv("TAVILY_API_KEY"):
        return "tavily"
    return "duckduckgo"


def effective_backend(results: list[dict]) -> str:
    """Return the backend that actually produced these results.

    Reads the per-result `source` field. Returns "stub" if every result is
    stub, the first non-stub source otherwise, "unknown" on empty input.
    """
    if not results:
        return "unknown"
    sources = {r.get("source", "unknown") for r in results}
    non_stub = sources - {"stub"}
    if non_stub:
        return next(iter(non_stub))
    return "stub"


def _unique_results(results: list[dict]) -> list[dict]:
    """Normalize provider links before assigning source numbers and composing text."""
    seen = set()
    unique = []
    for result in results:
        url = re.sub(r"(?:%20)+$", "", (result.get("url") or "").strip())
        if not url:
            continue
        parsed = urlsplit(url)
        # Mayo's print view and article are the same source. Other sites can
        # use p=1 as a page or article ID, so leave their queries intact.
        if (parsed.hostname in {"www.mayoclinic.org", "mayoclinic.org"}
                and parsed.path.startswith("/diseases-conditions/") and parsed.query == "p=1"):
            url = parsed._replace(query="").geturl()
        if url not in seen:
            seen.add(url)
            unique.append({**result, "url": url})
    return unique


def medical_search(
    query: str,
    *,
    top_k: int = 4,
    tavily_api_key: str | None = None,
) -> list[dict]:
    """Run a medical-info search. Returns list of {title, snippet, url, source}.

    Tries Tavily first if a key is provided, then DuckDuckGo, then a deterministic
    stub (so the graph still completes when no internet is available).

    Empty results from a real backend (e.g. DDG rate-limited and returns []
    without raising) are treated the same as exceptions — fall through to the
    next backend rather than letting the caller see an empty list. The stub
    is the floor; we never hand back []
    """
    tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY")

    if tavily_api_key:
        try:
            results = _unique_results(_tavily_search(query, tavily_api_key, top_k))
            if results:
                return results
            logger.warning("Tavily returned empty results — falling back to DuckDuckGo")
        except Exception as exc:
            logger.warning("Tavily search failed: %s — falling back to DuckDuckGo", exc)

    try:
        results = _unique_results(_ddg_search(query, top_k))
        if results:
            return results
        logger.warning("DuckDuckGo returned empty results — falling back to stub")
    except Exception as exc:
        logger.warning("DuckDuckGo search failed: %s — falling back to stub", exc)

    return _stub_search(query, top_k)


def _tavily_search(query: str, api_key: str, top_k: int) -> list[dict]:
    """Use Tavily API directly via requests (no SDK dep).

    `include_domains` does the domain restriction at the API level — we
    don't also embed `(site:medlineplus.gov OR site:who.int ...)` in the
    query string, which double-constrained the match and was returning 0
    results for simple queries like "symptoms of pneumonia".
    """
    import requests

    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": top_k,
            "search_depth": "basic",
            "include_domains": list(_TRUSTED_DOMAINS),
        },
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    results = []
    for r in data.get("results", [])[:top_k]:
        results.append({
            "title": r.get("title", ""),
            "snippet": r.get("content", "")[:500],
            "url": r.get("url", ""),
            "source": "tavily",
        })
    return results


def _ddg_search(query: str, top_k: int) -> list[dict]:
    """DuckDuckGo via ddgs (new) or duckduckgo_search (old). No API key required.

    Tries the newer `ddgs` package first; falls back to the deprecated
    `duckduckgo_search` if `ddgs` isn't installed or trips an SSL/TLS issue
    (some Python builds + LibreSSL combos can't negotiate TLS 1.3).
    """
    DDGS = None
    last_exc: Exception | None = None

    try:
        from ddgs import DDGS as _DDGS  # type: ignore
        DDGS = _DDGS
    except Exception as exc:  # ImportError, ValueError (TLS), etc.
        last_exc = exc
        try:
            from duckduckgo_search import DDGS as _DDGS  # type: ignore
            DDGS = _DDGS
        except ImportError as exc2:
            raise RuntimeError(
                "Neither `ddgs` nor `duckduckgo_search` is installed. "
                "Install one: `pip install ddgs` (preferred) "
                "or `pip install duckduckgo-search` (legacy)."
            ) from exc2

    full_query = f"{query} {_SITE_FILTER}"
    results: list[dict] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(full_query, max_results=top_k):
                # Field names: ddgs uses 'title'/'body'/'href'; new ddgs may use 'description'/'url'
                title = r.get("title") or r.get("name") or ""
                snippet = r.get("body") or r.get("description") or r.get("snippet") or ""
                url = r.get("href") or r.get("url") or r.get("link") or ""
                results.append({
                    "title": title,
                    "snippet": str(snippet)[:500],
                    "url": url,
                    "source": "duckduckgo",
                })
    except Exception as exc:
        # Re-raise so the caller falls through to stub_search
        if last_exc and not results:
            raise RuntimeError(f"ddgs failed ({last_exc}), legacy DDG also failed: {exc}") from exc
        raise

    return results


def _stub_search(query: str, top_k: int) -> list[dict]:
    """Deterministic placeholder when no real backend is reachable.

    Keeps the graph testable end-to-end without internet. The returned
    snippets are clearly marked as stub so the composer can flag them.
    """
    return [
        {
            "title": f"[stub] Overview of '{query}'",
            "snippet": (
                "[STUB SEARCH RESULT — no internet/Tavily/DuckDuckGo available]. "
                f"In a real run this would be a synthesized snippet from MedlinePlus or WHO "
                f"about: {query}."
            ),
            "url": "https://medlineplus.gov/",
            "source": "stub",
        }
    ][:top_k]


# CLI: python -m tools.medical_search "query"
if __name__ == "__main__":
    import json as _json
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if len(sys.argv) < 2:
        print("Usage: python -m tools.medical_search 'your query'")
        sys.exit(1)
    print(_json.dumps(medical_search(" ".join(sys.argv[1:])), indent=2))
