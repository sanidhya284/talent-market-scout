"""Pure-code data work: dedupe, relevance, salary normalisation, skill merging, statistics, number guard.

Nothing here calls an LLM or the network, so every function is deterministic and unit-tested.
This is where every number in the final brief comes from.
"""
from __future__ import annotations

import difflib
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable

from scout import config
from scout.schemas import EmployerStat, MarketStats, Posting, PostingFacts, SkillStat

# ======================================================================== text helpers
_WORD = re.compile(r"[a-z0-9+#]+")
# Words that should not decide whether a title matches (seniority is handled separately).
_TITLE_STOP = {"a", "an", "the", "and", "of", "for", "in", "at", "to", "senior", "sr", "junior", "jr",
               "lead", "principal", "staff", "associate", "i", "ii", "iii", "iv", "intern", "trainee"}


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


_COMPANY_SUFFIX = {"ltd", "limited", "inc", "llc", "llp", "pvt", "private", "corp", "corporation", "co", "plc", "gmbh"}


def normalize_company(name: str) -> str:
    return " ".join(t for t in tokens(name) if t not in _COMPANY_SUFFIX)


# ======================================================================== dedupe + relevance
def dedupe(postings: Iterable[Posting]) -> tuple[list[Posting], int]:
    """Remove repeats. Two postings are the same if they share an API id, OR the same title, company and
    location AND the same opening words of the description (the same job is often syndicated under several ids).
    Requiring the description too is deliberately conservative: a firm hiring five analysts in one city usually
    writes five different ads, and merging them would understate demand.
    Returns (unique postings in first-seen order, number removed)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str, str]] = set()
    unique: list[Posting] = []
    removed = 0
    for p in postings:
        key = (" ".join(tokens(p.title)), normalize_company(p.company), " ".join(tokens(p.location)),
               " ".join(tokens(p.description))[:120])
        if p.id in seen_ids or key in seen_keys:
            removed += 1
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        unique.append(p)
    return unique, removed


def is_title_relevant(title: str, variants: list[str]) -> bool:
    """Cheap, explainable relevance test used BEFORE spending LLM tokens.
    A title matches a variant if every non-seniority word of the variant appears in the title,
    or the two are very similar strings."""
    title_tokens = set(tokens(title))
    title_norm = " ".join(tokens(title))
    for variant in variants:
        needed = [t for t in tokens(variant) if t not in _TITLE_STOP]
        if needed and all(t in title_tokens for t in needed):
            return True
        if difflib.SequenceMatcher(None, title_norm, " ".join(tokens(variant))).ratio() >= 0.85:
            return True
    return False


def count_relevant(postings: list[Posting], variants: list[str]) -> int:
    return sum(1 for p in postings if is_title_relevant(p.title, variants))


_SECTION_WORDS = ("requirement", "qualification", "what you", "you will have", "you have", "skills", "responsibilit",
                  "essential", "must have", "who you are", "experience")


def description_excerpt(text: str, limit: int) -> str:
    """The part of a posting the LLM should read. Postings usually open with company boilerplate and put the skills in a
    later 'Requirements' or 'Responsibilities' section, so a plain head-cut misses them. Take the start of the first such
    section; if none is found, take the head."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    low = text.lower()
    hits = [i for i in (low.find(w) for w in _SECTION_WORDS) if i != -1]
    start = min(hits) if hits else 0
    start = start if start + limit <= len(text) else max(0, len(text) - limit)
    return text[start:start + limit]


SENIORITY_WORDS = {"senior", "sr", "lead", "principal", "staff", "junior", "jr", "associate", "intern", "trainee",
                   "head", "manager", "ii", "iii", "iv", "director", "fresher", "entry"}


def has_seniority(title: str) -> bool:
    return any(t in SENIORITY_WORDS for t in tokens(title))


def choose_title(suggested: str, requested_role: str, requested_seniority: str | None) -> str:
    """The title to recommend. Use the model's suggestion only if it is a plain version of what was asked for: it must
    contain every word of the requested role, add at most one extra word, and not add a seniority level nobody asked for.
    Otherwise use the requested role. (Postings often say 'Senior Java Software Engineer'; that is one ad, not the market.)"""
    want, got = tokens(requested_role), tokens(suggested)
    plain = (all(w in got for w in want) and len(got) <= len(want) + 1
             and (requested_seniority or not has_seniority(suggested) or has_seniority(requested_role)))
    return suggested.strip() if plain else requested_role.strip()


def clean_title(title: str) -> str:
    """Job boards often append the location to a title ('Data Analyst | Bangalore, IN'). Drop that suffix for display
    and for grouping, so the same role is not counted as two titles."""
    return title.split(" | ")[0].strip() or title.strip()


# ======================================================================== salary
PERIOD_FACTOR = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080, "unknown": 1}


def annual_salary(p: Posting, period_hint: str, country: str | None) -> tuple[float | None, str]:
    """Return (annual salary or None, status).

    status: 'undisclosed' (no pay shown), 'predicted' (Adzuna's estimate - NOT employer-disclosed, so excluded),
            'ok', 'corrected' (a monthly/hourly value converted to annual), 'dropped' (implausible).
    Adzuna normally returns annual values, but real data is messy, so we sanity-check against a per-market range."""
    if p.salary_is_predicted:
        return None, "predicted"
    values = [v for v in (p.salary_min, p.salary_max) if v and v > 0]
    if not values:
        return None, "undisclosed"
    mid = sum(values) / len(values)
    low, high = config.SALARY_BOUNDS.get(country or "", config.SALARY_BOUNDS["default"])
    # Try the period the text stated first, then plain annual, then the usual unit slips (monthly, hourly).
    hint_factor = PERIOD_FACTOR.get(period_hint, 1)
    for factor in dict.fromkeys([hint_factor, 1, 12, 2080]):
        candidate = mid * factor
        if low <= candidate <= high:
            return candidate, "ok" if factor == 1 else "corrected"
    return None, "dropped"


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q between 0 and 1) of an already sorted list."""
    if not sorted_values:
        raise ValueError("empty list")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (pos - lower)


# ======================================================================== skills
# Spelling variants merged into one canonical name. Keys are "compact" forms (lowercase, no spaces or dots).
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js",
    "react": "React", "reactjs": "React",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "gcp": "Google Cloud", "googlecloud": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "aws": "AWS", "amazonwebservices": "AWS",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI",
    "advancedsql": "SQL", "sqlqueries": "SQL", "sqlskills": "SQL", "strongsql": "SQL",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "mongo": "MongoDB", "mongodb": "MongoDB",
    "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server",
    "py": "Python", "python3": "Python", "python": "Python",
    "sklearn": "scikit-learn", "scikitlearn": "scikit-learn",
    "sql": "SQL", "mysql": "MySQL", "tableau": "Tableau", "java": "Java", "docker": "Docker",
    "cplusplus": "C++", "c++": "C++", "c#": "C#", "csharp": "C#", "dotnet": ".NET", "net": ".NET",
    "springboot": "Spring Boot", "spring": "Spring", "git": "Git", "linux": "Linux",
    "llm": "LLMs", "llms": "LLMs", "nlp": "NLP", "genai": "Generative AI",
    "generativeai": "Generative AI", "ai": "AI", "pytorch": "PyTorch", "tensorflow": "TensorFlow",
    "pandas": "pandas", "numpy": "NumPy", "spark": "Spark", "apachespark": "Spark", "pyspark": "Spark",
    "etl": "ETL", "dbt": "dbt", "airflow": "Airflow", "apacheairflow": "Airflow",
    "rest": "REST APIs", "restapi": "REST APIs", "restapis": "REST APIs", "restful": "REST APIs",
}
# Generic soft skills are noise for a market brief; the prompt asks for technical skills, this is the backstop.
SKILL_STOPLIST = {"communication", "teamwork", "problemsolving", "leadership", "collaboration", "english",
                  "timemanagement", "attentiontodetail", "interpersonalskills"}


def compact_skill_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", raw.lower())


def canonical_skill(raw: str) -> tuple[str, str] | None:
    """Return (merge key, display name) for a raw skill string, or None if it is empty/generic."""
    key = compact_skill_key(raw)
    if not key or key in SKILL_STOPLIST:
        return None
    if key in SKILL_ALIASES:
        display = SKILL_ALIASES[key]
        return compact_skill_key(display), display
    return key, raw.strip()


def count_skills(per_posting_skills: list[list[str]], top_n: int = 15) -> tuple[list[SkillStat], int]:
    """Count each skill ONCE per posting (a posting that says 'Python' five times still counts once),
    merging spelling variants. Returns (top skills, number of postings that named at least one skill)."""
    counts: Counter[str] = Counter()
    surface: dict[str, Counter[str]] = {}
    with_skills = 0
    for raw_list in per_posting_skills:
        keys_in_this_posting: set[str] = set()
        for raw in raw_list:
            result = canonical_skill(raw)
            if result is None:
                continue
            key, display = result
            keys_in_this_posting.add(key)
            surface.setdefault(key, Counter())[display] += 1
        if keys_in_this_posting:
            with_skills += 1
        counts.update(keys_in_this_posting)
    stats = []
    for key, n in counts.most_common(top_n):
        display = surface[key].most_common(1)[0][0]
        stats.append(SkillStat(skill=display, postings=n, share=round(n / with_skills, 4) if with_skills else 0.0))
    return stats, with_skills


# ======================================================================== statistics
def _parse_time(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def select_relevant(postings: list[Posting], facts: dict[str, PostingFacts], variants: list[str]) -> list[Posting]:
    """A posting is relevant if its title matches AND the LLM did not judge it off-topic.
    (Postings with no LLM verdict, e.g. a failed batch, fall back to the title test alone.)"""
    out = []
    for p in postings:
        if not is_title_relevant(p.title, variants):
            continue
        f = facts.get(p.id)
        if f is not None and not f.is_relevant:
            continue
        out.append(p)
    return out


def compute_stats(
    *,
    relevant: list[Posting],
    facts: dict[str, PostingFacts],
    country: str | None,
    fetched: int,
    after_dedupe: int,
    now: datetime | None = None,
) -> MarketStats:
    """Turn relevant postings + LLM-extracted facts into every number the brief may quote."""
    now = now or datetime.now(timezone.utc)
    currency = config.COUNTRY_CURRENCY.get(country or "")
    stats = MarketStats(
        country=country, currency=currency, postings_fetched=fetched,
        postings_after_dedupe=after_dedupe, postings_relevant=len(relevant),
        postings_analysed_by_llm=sum(1 for p in relevant if p.id in facts),
    )
    if not relevant:
        return stats

    # --- demand: recency and employers
    ages = []
    for p in relevant:
        dt = _parse_time(p.created)
        if dt is not None:
            ages.append(max((now - dt).total_seconds() / 86400, 0.0))
    stats.dated_postings = len(ages)
    if ages:
        stats.median_age_days = round(statistics.median(ages), 1)
        stats.share_posted_last_14_days = round(sum(1 for a in ages if a <= 14) / len(ages), 4)

    employers: Counter[str] = Counter()
    display: dict[str, Counter[str]] = {}
    for p in relevant:
        key = normalize_company(p.company)
        if not key:
            continue
        employers[key] += 1
        display.setdefault(key, Counter())[p.company.strip()] += 1
    stats.employers_n = len(employers)
    stats.top_employers = [EmployerStat(name=display[k].most_common(1)[0][0], postings=n)
                           for k, n in employers.most_common(8)]
    titles: Counter[str] = Counter()
    title_display: dict[str, str] = {}
    for p in relevant:
        shown = clean_title(p.title)
        k = " ".join(tokens(shown))
        titles[k] += 1
        title_display.setdefault(k, shown)
    stats.top_titles = [title_display[k] for k, _ in titles.most_common(5)]

    # --- compensation (only employer-disclosed pay, one currency, annual)
    annual_values: list[float] = []
    disclosed = corrected = dropped = 0
    for p in relevant:
        f = facts.get(p.id)
        value, status = annual_salary(p, f.salary_period if f else "unknown", country)
        if status in ("ok", "corrected"):
            annual_values.append(value)
            disclosed += 1
            corrected += status == "corrected"
        elif status == "dropped":
            disclosed += 1
            dropped += 1
    annual_values.sort()
    stats.salary_n = len(annual_values)
    stats.salary_corrected = corrected
    stats.salary_dropped = dropped
    stats.salary_disclosure_share = round(disclosed / len(relevant), 4)
    if annual_values:
        stats.salary_median = round(statistics.median(annual_values))
        stats.salary_p25 = round(percentile(annual_values, 0.25))
        stats.salary_p75 = round(percentile(annual_values, 0.75))

    # --- skills
    skill_lists = [facts[p.id].skills for p in relevant if p.id in facts]
    stats.top_skills, stats.skills_n = count_skills(skill_lists)
    if stats.skills_n < config.MIN_SKILL_POSTINGS:
        stats.top_skills = []                       # a ranking from a handful of postings would be noise
    return stats


# ======================================================================== confidence tags
def confidence_for(n: int, *, low_coverage: bool = False) -> str:
    """Confidence from how many postings stand behind a claim. Thresholds live in config and the README explains them.
    low_coverage caps at Medium (e.g. pay shown in few postings: the ones that disclose may not represent the rest)."""
    if n >= config.CONF_HIGH_N:
        label = "High"
    elif n >= config.CONF_MEDIUM_N:
        label = "Medium"
    else:
        label = "Low"
    if low_coverage and label == "High":
        label = "Medium"
    return label


def evidence_count(metric: str, stats: MarketStats) -> int:
    """How many postings stand behind an insight about this metric."""
    return {
        "compensation": stats.salary_n,
        "skills": stats.skills_n,
        "recency": stats.dated_postings,
    }.get(metric, stats.postings_relevant)


# ======================================================================== number guard
_NUMBER = re.compile(
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:\s*(%|k\b|m\b|million|lakhs?|lpa|crores?|cr\b))?(\s+(?:postings?|jobs?|roles?|listings?))?",
    re.IGNORECASE,
)
_MULTIPLIER = {"k": 1e3, "m": 1e6, "million": 1e6, "lakh": 1e5, "lakhs": 1e5, "lpa": 1e5,
               "crore": 1e7, "crores": 1e7, "cr": 1e7}


def extract_numbers(text: str) -> list[tuple[str, float, bool]]:
    """Find numbers in prose. Returns (text as written, numeric value, must_be_checked).
    Small plain integers like 'top 5' are not checked unless they claim a posting count ('7 postings')."""
    found = []
    for m in _NUMBER.finditer(text):
        raw_digits, unit, counted_noun = m.group(1), m.group(2), m.group(3)
        try:
            value = float(raw_digits.replace(",", ""))
        except ValueError:
            continue
        if unit and unit.lower() in _MULTIPLIER:
            value *= _MULTIPLIER[unit.lower()]
        is_plain_small = value <= 10 and float(value).is_integer() and not unit and not counted_noun
        found.append((m.group(0).strip(), value, not is_plain_small))
    return found


def allowed_numbers(*objects) -> set[float]:
    """Every numeric value in the given stats/plan objects, plus percentage forms of fractions."""
    allowed: set[float] = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            allowed.add(float(x))
            if 0 < abs(x) <= 1:                      # shares are stored as fractions, prose says 43%
                allowed.update({round(x * 100, 1), round(x * 100)})
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                walk(v)
        elif hasattr(x, "model_dump"):
            walk(x.model_dump())

    for o in objects:
        walk(o)
    return allowed


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.5, 0.02 * abs(b))


def unsupported_numbers(text: str, allowed: set[float]) -> list[str]:
    """Numbers in `text` that do not match any allowed value (within 2%, to allow rounding like '11.9 lakh')."""
    bad = []
    for written, value, must_check in extract_numbers(text):
        if not must_check:
            continue
        if not any(_close(value, a) for a in allowed):
            bad.append(written)
    return bad
