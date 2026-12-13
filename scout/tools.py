"""The jobs API exposed to the model as a LangChain tool.

The model decides WHICH calls to make (which title, which page, how far back). The provider layer
(scout/providers.py) does one call safely: authenticate, cache, retry transient failures, clean the data.
"""
from __future__ import annotations

from langchain_core.tools import tool

from scout import providers


@tool(response_format="content_and_artifact", parse_docstring=True)
def search_jobs(
    what: str,
    where: str = "",
    country: str = "gb",
    page: int = 1,
    max_days_old: int = 30,
    results_per_page: int = 50,
) -> tuple[str, list[dict]]:
    """Search real job postings. Returns one page per call (about 10 to 50 postings, depending on the data source).

    Args:
        what: Job title or keywords to search for, e.g. "data analyst".
        where: City or region, e.g. "Bangalore". Empty string searches the whole country.
        country: Market code such as "in", "us", "gb", "au", "ca".
        page: Page number starting at 1; use page 2, 3... to get more results for the same query.
        max_days_old: Only postings newer than this many days.
        results_per_page: Page size to ask for (max 50); some data sources use a fixed page size and ignore this.
    """
    result = providers.get_provider().search(
        what=what, where=where, country=country, page=max(1, int(page)),
        max_days_old=int(max_days_old), per_page=max(1, min(int(results_per_page), 50)))
    if result.error:
        return f"ERROR calling jobs API for what={what!r} where={where!r} page={page}: {result.error}", []
    sample = "; ".join(p["title"] for p in result.postings[:5])
    total = f" Total matching on the API: {result.total}." if result.total is not None else ""
    summary = (f"OK: {len(result.postings)} postings returned for what={what!r} where={where!r} country={country} "
               f"page={page}.{total} Sample titles: {sample or 'none'}."
               + (" (served from local cache)" if result.from_cache else "")
               + (f" [live API calls this month: {result.live_calls_this_month}]" if result.live_calls_this_month else ""))
    return summary, result.postings
