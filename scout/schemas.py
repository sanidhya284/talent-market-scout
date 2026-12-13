import re
"""Pydantic models: the shapes of everything that crosses a boundary (user input, LLM output, final brief).

Rule of thumb used throughout: the LLM fills *judgement* fields (is this clear? which skills are named?
what is the outlook?), and CODE fills every *number* (counts, medians, shares, confidence tags).
"""
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from scout.config import SUPPORTED_COUNTRIES

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill", "Insufficient data"]


# ---------------------------------------------------------------- user input and clarification
class HiringRequest(BaseModel):
    role: str = Field(description="Job title or role the client wants to hire")
    location: str = Field(default="", description="City, state or country; empty if not given")
    seniority: str | None = None
    work_mode: Literal["remote", "onsite", "hybrid"] | None = None
    currency: str | None = Field(default=None, description="Preferred currency code, e.g. INR")
    notes: str | None = None

    @field_validator("role", "location")
    @classmethod
    def _tidy(cls, v: str) -> str:
        """'software Engineer' -> 'Software Engineer', 'austin' -> 'Austin'. Only all-lowercase words are capitalised, so
        mixed-case words such as 'iOS', 'DevOps' and 'SDE' are left alone."""
        return " ".join(w.capitalize() if w.islower() else w for w in v.split())


class QA(BaseModel):
    question: str
    answer: str


class ClarityCheck(BaseModel):
    """LLM output of the 'is this request clear?' decision."""

    is_clear: bool
    reason: str = Field(description="One line: why it is clear, or what is ambiguous")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions if not clear")
    request: HiringRequest = Field(description="The request normalised, with any answers folded in")

    @model_validator(mode="after")
    def _questions_match_clarity(self):
        if self.is_clear:
            self.questions = []
        else:
            self.questions = [q.strip() for q in self.questions if q.strip()][:3]
            if not self.questions:
                raise ValueError("is_clear is false but no questions were given")
        return self


# ---------------------------------------------------------------- search plan
class SearchPlan(BaseModel):
    country: str | None = Field(
        description=f"Adzuna market code, one of {list(SUPPORTED_COUNTRIES)}, or null if the location is in none of them"
    )
    where: str = Field(description="Location string passed to the jobs API (city or region), '' for whole country")
    title_variants: list[str] = Field(description="2-5 alternative job titles to search")
    max_days_old: int = Field(default=30, description="Only postings from the last N days (1-180)")
    target_postings: int = Field(default=100, description="How many postings to aim for")
    rationale: str = Field(default="", description="One line on why this plan")

    @field_validator("country")
    @classmethod
    def _known_country(cls, v):
        if v is None:
            return None
        v = v.lower().strip()
        if v not in SUPPORTED_COUNTRIES:
            raise ValueError(f"country must be one of {list(SUPPORTED_COUNTRIES)} or null")
        return v

    @field_validator("title_variants")
    @classmethod
    def _clean_titles(cls, v):
        seen, out = set(), []
        for t in v:
            t = re.sub(r"\s*[\(\[].*?[\)\]]", "", t).strip()      # "Data Analyst (SQL)" -> "Data Analyst": real ad titles have no brackets
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if not out:
            raise ValueError("title_variants is empty")
        return out[:6]

    @field_validator("max_days_old")
    @classmethod
    def _clamp_days(cls, v):
        return max(1, min(int(v), 180))

    @field_validator("target_postings")
    @classmethod
    def _clamp_target(cls, v):
        return max(10, min(int(v), 500))


# ---------------------------------------------------------------- raw data
class Posting(BaseModel):
    id: str
    title: str
    company: str = ""
    location: str = ""
    created: str | None = None            # ISO timestamp from the API
    salary_min: float | None = None
    salary_max: float | None = None
    salary_source: str | None = None      # "structured" (provider field) | "ad_text" (parsed from the description) | None
    raw_pay: dict | None = None           # the provider's untouched pay fields, kept for auditing
    salary_is_predicted: bool = False     # True = Adzuna's own estimate, NOT disclosed by the employer
    description: str = ""
    url: str | None = None
    contract_time: str | None = None
    category: str | None = None


class PostingFacts(BaseModel):
    """What the LLM extracts per posting (judgement from messy text). Counting is done in code later.
    The schema is deliberately forgiving: providers validate tool arguments against it BEFORE we see them, so a strict
    enum or a required list would turn a harmless slip ('annual', null) into a failed batch. We normalise here instead."""

    posting_id: str
    is_relevant: bool = Field(default=True, description="True if the posting is really for the requested role")
    skills: list[str] = Field(default_factory=list, description="Skills/tools/technologies named in the text, as written (max 12)")
    salary_period: str = Field(
        default="unknown", description="Pay period if the text states one: year, month, week, day or hour; else unknown"
    )

    @field_validator("skills", mode="before")
    @classmethod
    def _skills_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [x for x in v.replace(";", ",").split(",")]
        return [str(x).strip() for x in v if str(x).strip()][:12]

    @field_validator("salary_period", mode="before")
    @classmethod
    def _period(cls, v):
        text = str(v or "").lower()
        for key, words in (("year", ("year", "annum", "annual", "pa")), ("month", ("month",)), ("week", ("week",)),
                           ("day", ("day", "daily")), ("hour", ("hour",))):
            if any(w in text for w in words):
                return key
        return "unknown"


class BatchFacts(BaseModel):
    items: list[PostingFacts]


# ---------------------------------------------------------------- computed statistics (code only)
class SkillStat(BaseModel):
    skill: str
    postings: int
    share: float          # fraction of postings that name the skill (each posting counted once)


class EmployerStat(BaseModel):
    name: str
    postings: int


class MarketStats(BaseModel):
    country: str | None = None
    currency: str | None = None
    postings_fetched: int = 0
    postings_after_dedupe: int = 0
    postings_relevant: int = 0
    postings_analysed_by_llm: int = 0
    median_age_days: float | None = None
    share_posted_last_14_days: float | None = None
    dated_postings: int = 0
    employers_n: int = 0                      # number of DISTINCT employers (top_employers is capped at 8, so it is not a count)
    top_employers: list[EmployerStat] = Field(default_factory=list)
    top_titles: list[str] = Field(default_factory=list)
    salary_n: int = 0
    salary_disclosure_share: float = 0.0
    salary_median: float | None = None
    salary_p25: float | None = None
    salary_p75: float | None = None
    salary_corrected: int = 0
    salary_dropped: int = 0
    skills_n: int = 0
    top_skills: list[SkillStat] = Field(default_factory=list)


# ---------------------------------------------------------------- the brief
class InsightDraft(BaseModel):
    statement: str = Field(description="One finding. Use only numbers from the provided stats, copied exactly.")
    metric: Literal["demand", "compensation", "skills", "employers", "recency", "other"]


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers, confidence tags and the salary band are added by code afterwards."""

    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(description="3-6 findings")
    suggested_title: str
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line justifying the outlook from the stats")


    @field_validator("insights")
    @classmethod
    def _need_insights(cls, v):
        if not v:
            raise ValueError("at least one insight is required")
        return v[:8]


class Insight(BaseModel):
    statement: str
    metric: str
    confidence: Confidence
    postings_behind: int


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: str = "year"
    basis: str


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: SalaryBand | None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[QA] = Field(default_factory=list)
    postings_analysed: int = 0
    search_attempts: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    stats: MarketStats
    run_notes: RunNotes
