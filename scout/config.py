"""All settings and thresholds in one place, so every number we can be asked about is easy to find."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


# --- secrets / providers (read from .env, never committed) ---
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "")
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
JSEARCH_API_KEY = os.getenv("JSEARCH_API_KEY", "")
JSEARCH_URL = os.getenv("JSEARCH_URL", "https://api.openwebninja.com/jsearch/search-v2")
JOBS_PROVIDER = os.getenv("JOBS_PROVIDER", "jsearch")          # "jsearch" or "adzuna"
JOBS_CACHE_DIR = os.getenv("JOBS_CACHE_DIR", ".cache/jobs")      # set to empty to disable the response cache
JOBS_CACHE_HOURS = _int("JOBS_CACHE_HOURS", 24)

# --- graph behaviour ---
MAX_CLARIFY_ROUNDS = 2        # after this many question rounds we proceed with assumptions
MAX_BROADEN_RETRIES = 2       # spec: broaden and re-fetch at most twice
MAX_TOOL_ROUNDS = 5           # model <-> tool turns allowed inside one fetch step
MAX_TOOL_CALLS = 10           # hard budget of API calls per fetch step (cost + rate limit)
MIN_RELEVANT_POSTINGS = _int("MIN_RELEVANT_POSTINGS", 20)   # "enough postings?" threshold
TARGET_POSTINGS = _int("TARGET_POSTINGS", 100)
MIN_FOR_OUTLOOK = 5           # below this many relevant postings we refuse to give an outlook

# --- analysis ---
BATCH_SIZE = _int("BATCH_SIZE", 8)                 # postings per LLM call (small: free LLM tiers cap tokens per request)
MAX_POSTINGS_ANALYSED = _int("MAX_POSTINGS_ANALYSED", 600)   # cost cap; the rest are counted, not analysed
MAX_PARALLEL_BATCHES = _int("MAX_PARALLEL_BATCHES", 1)   # LLM batches at once; 1 is safe for free tiers with per-minute token caps
DESCRIPTION_CHARS = _int("DESCRIPTION_CHARS", 1000)   # how much of each description the LLM sees
MIN_SKILL_POSTINGS = 5        # below this many postings with skill data we show no skill ranking (too thin to mean anything)
LLM_DEBUG = os.getenv("LLM_DEBUG", "") not in ("", "0", "false")   # print every LLM error in full to stderr

# --- confidence thresholds (justified in the README): based on how many postings stand behind a claim ---
CONF_HIGH_N = 30              # >= 30 postings: medians/shares are stable enough to share
CONF_MEDIUM_N = 10            # 10-29: usable with a caveat; < 10: directional only
MIN_DISCLOSURE_FOR_HIGH_PAY = 0.25   # if < 25% of postings show pay, pay claims are capped at Medium

# Adzuna market -> local currency. Adzuna salaries are ANNUAL and in the market's local currency.
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "nz": "NZD",
    "de": "EUR", "fr": "EUR", "at": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "be": "EUR",
    "pl": "PLN", "br": "BRL", "za": "ZAR", "sg": "SGD", "mx": "MXN", "ch": "CHF",
}
SUPPORTED_COUNTRIES = tuple(COUNTRY_CURRENCY)

# Plausible ANNUAL salary range per market, used to catch hourly/monthly values mixed in with annual ones.
SALARY_BOUNDS = {
    "in": (120_000, 50_000_000),
    "us": (15_000, 1_000_000),
    "gb": (10_000, 500_000),
    "default": (1_000, 10_000_000),
}


def require_keys() -> list[str]:
    """Return the names of any missing required settings (checked at startup so we fail early, clearly)."""
    missing = []
    if not LLM_MODEL:
        missing.append("LLM_MODEL")
    if JOBS_PROVIDER == "jsearch" and not JSEARCH_API_KEY:
        missing.append("JSEARCH_API_KEY")
    if JOBS_PROVIDER == "adzuna":
        if not ADZUNA_APP_ID:
            missing.append("ADZUNA_APP_ID")
        if not ADZUNA_APP_KEY:
            missing.append("ADZUNA_APP_KEY")
    return missing
