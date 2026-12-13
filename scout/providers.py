"""Jobs-data providers. The rest of the app depends only on `get_provider().search(...)`, so switching from
Adzuna to another jobs API means adding one class here, not touching the graph, state or analysis."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field

import httpx

from scout import cache, config
from scout.pay_text import pay_from_text

RETRYABLE = {429, 500, 502, 503, 504}
_sleep = time.sleep          # indirection so tests can skip real waiting


@dataclass
class SearchResult:
    postings: list[dict] = field(default_factory=list)   # dicts shaped like scout.schemas.Posting
    total: int | None = None                              # how many matches exist on the provider
    error: str | None = None
    from_cache: bool = False
    live_calls_this_month: int = 0                        # live API calls made so far this month (0 = unknown / cached)


def _make_client() -> httpx.Client:
    """Separate function so tests can swap in a fake transport."""
    return httpx.Client(timeout=15.0)


def get_json_with_retries(url: str, params: dict, headers: dict | None = None, attempts: int = 3):
    """GET with exponential backoff on rate limits (429), server errors and timeouts.
    Returns (json, None) on success or (None, human-readable error)."""
    last = "unknown error"
    with _make_client() as client:
        for i in range(attempts):
            try:
                response = client.get(url, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = f"network error ({type(exc).__name__})"
            else:
                if response.status_code == 200:
                    try:
                        return response.json(), None
                    except ValueError:
                        return None, "API returned invalid JSON"
                if response.status_code not in RETRYABLE:
                    return None, f"HTTP {response.status_code}: {response.text[:200]}"   # retrying will not help
                last = f"HTTP {response.status_code}"
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    _sleep(min(int(retry_after), 10))
                    continue
            if i < attempts - 1:
                _sleep(2 ** i)
    return None, f"gave up after {attempts} attempts ({last})"


class AdzunaProvider:
    name = "adzuna"
    URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"

    @staticmethod
    def to_posting_dict(raw: dict) -> dict:
        """Map one raw Adzuna result onto our Posting fields."""
        return {
            "id": str(raw.get("id", "")),
            "title": raw.get("title", "") or "",
            "company": (raw.get("company") or {}).get("display_name", "") or "",
            "location": (raw.get("location") or {}).get("display_name", "") or "",
            "created": raw.get("created"),
            "salary_min": raw.get("salary_min"),
            "salary_max": raw.get("salary_max"),
            "salary_is_predicted": raw.get("salary_is_predicted") in ("1", 1, True),   # Adzuna's own estimate
            "description": raw.get("description", "") or "",
            "url": raw.get("redirect_url"),
            "contract_time": raw.get("contract_time"),
            "category": (raw.get("category") or {}).get("label"),
        }

    def search(self, *, what: str, where: str, country: str, page: int, max_days_old: int, per_page: int) -> SearchResult:
        if not (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY):
            return SearchResult(error="ADZUNA_APP_ID / ADZUNA_APP_KEY are not set.")
        query = {"what": what, "results_per_page": per_page, "max_days_old": max_days_old,
                 "sort_by": "date", "content-type": "application/json"}
        if where:
            query["where"] = where
        url = self.URL.format(country=country.lower(), page=page)
        cache_key = json.dumps([self.name, url, query], sort_keys=True)      # no credentials in the key
        hit = cache.get(cache_key)
        if hit is not None:
            return SearchResult(postings=hit["postings"], total=hit["total"], from_cache=True)
        data, error = get_json_with_retries(url, {**query, "app_id": config.ADZUNA_APP_ID, "app_key": config.ADZUNA_APP_KEY})
        if error:
            return SearchResult(error=error)
        used = cache.bump_usage(self.name)
        postings = [self.to_posting_dict(r) for r in data.get("results", [])]
        total = data.get("count", len(postings))
        cache.put(cache_key, {"postings": postings, "total": total})
        return SearchResult(postings=postings, total=total, live_calls_this_month=used)


# JSearch (OpenWeb Ninja) reports pay with a period; we convert everything to ANNUAL so all providers look alike.
ANNUALISE = {"YEAR": 1, "MONTH": 12, "WEEK": 52, "DAY": 260, "HOUR": 2080}
DATE_BUCKETS = ((1, "today"), (3, "3days"), (7, "week"))           # anything older uses "month"


class JSearchProvider:
    """JSearch via OpenWeb Ninja: Google-for-Jobs data. 10 postings per page, 1 request credit per page.
    Written against a real response (see tests/test_jsearch.py for the fields we rely on)."""
    name = "jsearch"

    @staticmethod
    def _date_bucket(days: int) -> str:
        for limit, bucket in DATE_BUCKETS:
            if days <= limit:
                return bucket
        return "month"

    @staticmethod
    def to_posting_dict(raw: dict, market_currency: str | None) -> dict:
        low, high = raw.get("job_min_salary"), raw.get("job_max_salary")
        period = (raw.get("job_salary_period") or "").upper()
        currency = (raw.get("job_salary_currency") or "").upper() or None
        factor = ANNUALISE.get(period, 1)                         # unknown period: leave as is; downstream guards catch slips
        if currency and market_currency and currency != market_currency:
            low = high = None                                     # different currency: cannot compare, so do not mix it in
        raw_pay = {k: raw.get(k) for k in ("job_min_salary", "job_max_salary", "job_salary_period", "job_salary_currency")}
        low, high = (low * factor if low else None), (high * factor if high else None)
        source = "structured" if (low or high) else None
        if source is None:                                        # no structured pay: look for a stated range in the ad text
            found = pay_from_text(raw.get("job_description") or "", market_currency)
            if found:
                low, high = found
                source = "ad_text"
        location = raw.get("job_location") or ", ".join(
            x for x in (raw.get("job_city"), raw.get("job_state"), raw.get("job_country")) if x)
        types = raw.get("job_employment_types") or []
        return {
            "id": str(raw.get("job_id") or raw.get("job_uid") or ""),
            "title": raw.get("job_title") or "",
            "company": raw.get("employer_name") or "",
            "location": location or "",
            "created": raw.get("job_posted_at_datetime_utc"),
            "salary_min": low,
            "salary_max": high,
            "salary_source": source,                              # "structured" | "ad_text" | None
            "raw_pay": raw_pay,                                   # kept so pay handling can be audited later
            "salary_is_predicted": False,                         # JSearch only returns pay found in the posting
            "description": raw.get("job_description") or "",
            "url": raw.get("job_apply_link"),
            "contract_time": raw.get("job_employment_type") or (types[0] if types else None),
            "category": None,
        }

    def search(self, *, what: str, where: str, country: str, page: int, max_days_old: int, per_page: int) -> SearchResult:
        if not config.JSEARCH_API_KEY:
            return SearchResult(error="JSEARCH_API_KEY is not set.")
        query = {"query": f"{what} in {where}" if where else what, "page": page, "num_pages": 1,
                 "country": country.lower(), "date_posted": self._date_bucket(max_days_old)}
        cache_key = json.dumps([self.name, config.JSEARCH_URL, query], sort_keys=True)     # the API key is NOT part of it
        hit = cache.get(cache_key)
        if hit is not None:
            market_currency = config.COUNTRY_CURRENCY.get(country.lower())
            return SearchResult(postings=[upgrade_cached_posting(x, market_currency) for x in hit["postings"]],
                                total=None, from_cache=True)
        data, error = get_json_with_retries(config.JSEARCH_URL, query, headers={"x-api-key": config.JSEARCH_API_KEY})
        if error:
            return SearchResult(error=error)
        if data.get("status") not in (None, "OK"):
            return SearchResult(error=f"JSearch status {data.get('status')}: {str(data.get('error') or data)[:200]}")
        used = cache.bump_usage(self.name)                         # this call spent real quota, even if it returned nothing
        body = data.get("data")
        raw_jobs = body.get("jobs", []) if isinstance(body, dict) else (body or [])
        market_currency = config.COUNTRY_CURRENCY.get(country.lower())
        postings = [self.to_posting_dict(j, market_currency) for j in raw_jobs]
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_days_old)
        postings = [p for p in postings if _newer_than(p["created"], cutoff)]    # the API's buckets are coarse; be exact
        cache.put(cache_key, {"postings": postings})
        return SearchResult(postings=postings, total=None, live_calls_this_month=used)


def upgrade_cached_posting(p: dict, market_currency: str | None) -> dict:
    """Postings cached before pay-from-text existed have no `salary_source`. Fill it in from the cached description,
    so an old cache entry does not hide pay (and re-fetching would waste API credits)."""
    if "salary_source" in p:
        return p
    p = dict(p)
    if p.get("salary_min") or p.get("salary_max"):
        p["salary_source"] = "structured"
        return p
    found = pay_from_text(p.get("description") or "", market_currency)
    p["salary_source"] = "ad_text" if found else None
    if found:
        p["salary_min"], p["salary_max"] = found
    return p


def _newer_than(created: str | None, cutoff: datetime) -> bool:
    if not created:
        return True                                               # no date: keep it, we cannot prove it is old
    try:
        return datetime.fromisoformat(created.replace("Z", "+00:00")) >= cutoff
    except ValueError:
        return True


_PROVIDERS = {"adzuna": AdzunaProvider, "jsearch": JSearchProvider}


def get_provider():
    try:
        return _PROVIDERS[config.JOBS_PROVIDER]()
    except KeyError:
        raise ValueError(f"Unknown JOBS_PROVIDER '{config.JOBS_PROVIDER}'. Available: {sorted(_PROVIDERS)}")
