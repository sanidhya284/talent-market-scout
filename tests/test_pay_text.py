"""Pay stated in the ad text: parsed only when clear, in the market's own currency."""
import pytest

from scout.pay_text import pay_from_text
from scout.providers import JSearchProvider


@pytest.mark.parametrize("text,currency,expected", [
    ("Pay range: $163,500 - $190,500 per year", "USD", (163500, 190500)),
    ("Salary $175,000 – $185,000", "USD", (175000, 185000)),
    ("$120K to $150K base", "USD", (120000, 150000)),
    ("Pay is $50 - $60 per hour", "USD", (50 * 2080, 60 * 2080)),
    ("Compensation: ₹12-18 LPA", "INR", (1200000, 1800000)),
    ("12 - 18 LPA", "INR", (1200000, 1800000)),
    ("INR 1,200,000 - 1,800,000 per year", "INR", (1200000, 1800000)),
])
def test_clear_ranges_are_parsed(text, currency, expected):
    assert pay_from_text(text, currency) == expected


@pytest.mark.parametrize("text,currency", [
    ("Bonus up to $5,000 for referrals", "USD"),            # not a range
    ("We pay $50-60", "USD"),                               # bare small numbers: hourly or not? skip
    ("Between $50 and $5,000", "USD"),                      # wildly different ends: not a band
    ("£40,000 - £50,000", "USD"),                           # other currency symbol
    ("$100,000 - $120,000", "GBP"),                         # market currency we do not parse
    ("", "USD"),
])
def test_ambiguous_text_returns_none(text, currency):
    assert pay_from_text(text, currency) is None


def test_structured_pay_wins_and_text_is_the_fallback():
    base = {"job_id": "1", "job_title": "Engineer", "employer_name": "Co", "job_description": "Pay $90,000 - $110,000 a year",
            "job_location": "Austin, TX"}
    from_text = JSearchProvider.to_posting_dict(dict(base, job_min_salary=None, job_max_salary=None), "USD")
    assert (from_text["salary_min"], from_text["salary_max"], from_text["salary_source"]) == (90000, 110000, "ad_text")
    structured = JSearchProvider.to_posting_dict(
        dict(base, job_min_salary=50, job_max_salary=60, job_salary_period="HOUR", job_salary_currency="USD"), "USD")
    assert (structured["salary_min"], structured["salary_source"]) == (50 * 2080, "structured")
    assert structured["raw_pay"]["job_salary_period"] == "HOUR"       # raw fields are kept for auditing


def test_wrong_currency_in_text_is_not_used():
    p = JSearchProvider.to_posting_dict({"job_id": "1", "job_title": "x", "job_description": "₹12-18 LPA"}, "USD")
    assert p["salary_min"] is None and p["salary_source"] is None


def test_old_cache_entries_are_upgraded_without_a_new_api_call():
    from scout.providers import upgrade_cached_posting
    old = {"id": "1", "title": "x", "description": "Pay: $90,000 - $110,000 per year", "salary_min": None, "salary_max": None}
    new = upgrade_cached_posting(old, "USD")
    assert (new["salary_min"], new["salary_max"], new["salary_source"]) == (90000, 110000, "ad_text")
    done = {"id": "2", "description": "", "salary_min": 5, "salary_max": 6, "salary_source": "structured"}
    assert upgrade_cached_posting(done, "USD") is done


def test_title_variants_lose_brackets():
    from scout.schemas import SearchPlan
    plan = SearchPlan(country="in", where="Bangalore", title_variants=["Data Analyst (SQL)", "Data Analyst", "Business Analyst [Remote]"],
                      max_days_old=30, target_postings=100, rationale="r")
    assert plan.title_variants == ["Data Analyst", "Business Analyst"]
