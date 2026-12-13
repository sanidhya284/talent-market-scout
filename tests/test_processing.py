from datetime import datetime, timezone

import pytest

from scout import config
from scout.processing import (
    allowed_numbers, annual_salary, canonical_skill, compute_stats, confidence_for, count_skills, dedupe,
    is_title_relevant, percentile, select_relevant, unsupported_numbers,
)
from scout.schemas import Posting, PostingFacts


def P(**kw):
    base = dict(id="1", title="Data Analyst", company="Acme Pvt Ltd", location="Bangalore")
    base.update(kw)
    return Posting(**base)


def test_dedupe_by_id_and_by_title_company_location():
    a = P(id="1")
    same_id = P(id="1", title="Different")
    same_job_new_id = P(id="2", company="ACME Limited")        # same title+location, company suffix differs
    other = P(id="3", title="Data Engineer")
    unique, removed = dedupe([a, same_id, same_job_new_id, other])
    assert [p.id for p in unique] == ["1", "3"] and removed == 2


def test_dedupe_keeps_separate_openings_with_different_ads():
    first = P(id="1", description="Build dashboards in Power BI for the sales team")
    second = P(id="2", description="Analyse churn using Python and SQL for the product team")
    syndicated = P(id="3", description="Build dashboards in Power BI for the sales team")
    unique, removed = dedupe([first, second, syndicated])
    assert [p.id for p in unique] == ["1", "2"] and removed == 1


@pytest.mark.parametrize("title,expected", [
    ("Senior Data Analyst", True), ("Data Analyst II", True), ("Analyst, Data", True),
    ("Sales Executive", False), ("Data Engineer", False),
])
def test_title_relevance(title, expected):
    assert is_title_relevant(title, ["Data Analyst"]) is expected


def test_salary_statuses():
    assert annual_salary(P(salary_min=600000, salary_max=800000), "unknown", "in") == (700000, "ok")
    assert annual_salary(P(salary_min=1, salary_max=1, salary_is_predicted=True), "unknown", "in")[1] == "predicted"
    assert annual_salary(P(), "unknown", "in") == (None, "undisclosed")
    # monthly value mixed in with annual ones: 60,000/month -> 720,000/year
    assert annual_salary(P(salary_min=60000, salary_max=60000), "unknown", "in") == (720000, "corrected")
    # text said "per hour": 400/hour -> 832,000/year
    assert annual_salary(P(salary_min=400, salary_max=400), "hour", "in") == (832000, "corrected")
    # a hint that contradicts an already-annual value must not blow it up
    assert annual_salary(P(salary_min=800000, salary_max=800000), "hour", "in") == (800000, "ok")
    assert annual_salary(P(salary_min=5, salary_max=5), "unknown", "in")[1] == "dropped"


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([10, 20], 0.25) == 12.5
    assert percentile([7], 0.75) == 7


def test_skill_variants_merge_and_count_once_per_posting():
    assert canonical_skill("Postgres")[1] == "PostgreSQL" == canonical_skill("PostgreSQL")[1]
    assert canonical_skill("communication") is None
    stats, with_skills = count_skills([["Postgres", "PostgreSQL", "Python"], ["PostgreSQL"], ["sql"], []])
    by = {s.skill: s for s in stats}
    assert by["PostgreSQL"].postings == 2          # twice in posting 1, still counted once
    assert with_skills == 3 and by["PostgreSQL"].share == pytest.approx(2 / 3, abs=1e-3)


def test_confidence_thresholds():
    assert confidence_for(30) == "High" and confidence_for(29) == "Medium"
    assert confidence_for(10) == "Medium" and confidence_for(9) == "Low"
    assert confidence_for(100, low_coverage=True) == "Medium"


def test_compute_stats_numbers():
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    posts = [P(id=str(i), company=f"C{i % 2}", created="2026-12-09T00:00:00Z",
               salary_min=600000 + i * 100000, salary_max=600000 + i * 100000) for i in range(4)]
    posts.append(P(id="9", created="2026-10-01T00:00:00Z"))                      # old, no salary
    posts.append(P(id="10", salary_min=500000, salary_max=500000, salary_is_predicted=True))   # Adzuna estimate
    facts = {p.id: PostingFacts(posting_id=p.id, is_relevant=True, skills=["Python"]) for p in posts}
    s = compute_stats(relevant=posts, facts=facts, country="in", fetched=10, after_dedupe=6, now=now)
    assert s.postings_relevant == 6 and s.salary_n == 4
    assert s.salary_disclosure_share == pytest.approx(4 / 6, abs=1e-3)   # the predicted one does NOT count as disclosed
    assert s.salary_median == 750000 and s.salary_p25 == 675000 and s.salary_p75 == 825000
    assert s.currency == "INR" and s.skills_n == 6 and s.top_skills[0].share == 1.0
    assert s.dated_postings == 5 and s.share_posted_last_14_days == pytest.approx(4 / 5, abs=1e-3)   # 4 of 5 dated are recent


def test_select_relevant_uses_llm_verdict_but_falls_back_to_title():
    a, b, c = P(id="a"), P(id="b"), P(id="c")
    facts = {"a": PostingFacts(posting_id="a", is_relevant=True), "b": PostingFacts(posting_id="b", is_relevant=False)}
    assert [p.id for p in select_relevant([a, b, c], facts, ["Data Analyst"])] == ["a", "c"]


def test_number_guard():
    allowed = allowed_numbers({"n": 87, "share": 0.43, "median": 1_210_000})
    assert unsupported_numbers("87 postings, 43% name Python, median 12.1 lakh", allowed) == []
    assert unsupported_numbers("About 50% of postings", allowed) == ["50%"]
    assert unsupported_numbers("Top 5 skills", allowed) == []                 # small plain integers are ordinals
    assert unsupported_numbers("only 7 postings", allowed) == ["7 postings"]  # ...unless they claim a count


def test_clean_title_drops_a_location_suffix():
    from scout.processing import clean_title
    assert clean_title("Data Analyst | Bangalore, IN") == "Data Analyst"
    assert clean_title("Senior Data Analyst") == "Senior Data Analyst"
    assert clean_title(" | Bangalore") == "| Bangalore"          # never returns an empty title


def test_description_excerpt_jumps_past_boilerplate_to_the_requirements():
    from scout.processing import description_excerpt
    text = "About us. " + "We are a great company. " * 40 + "Requirements: SQL, Python and Tableau. " + "More text. " * 10
    got = description_excerpt(text, 120)
    assert "SQL" in got and len(got) <= 120
    assert description_excerpt("short text", 120) == "short text"
    assert description_excerpt("x" * 500, 100) == "x" * 100          # no section words: take the head


def test_facts_schema_forgives_harmless_slips():
    from scout.schemas import PostingFacts
    f = PostingFacts.model_validate({"posting_id": "1", "skills": None, "salary_period": "per annum"})
    assert f.skills == [] and f.salary_period == "year" and f.is_relevant is True
    g = PostingFacts.model_validate({"posting_id": "2", "skills": "SQL; Python, Excel", "salary_period": "Hourly"})
    assert g.skills == ["SQL", "Python", "Excel"] and g.salary_period == "hour"
    assert PostingFacts.model_validate({"posting_id": "3", "skills": ["a"] * 30}).skills == ["a"] * 12
    assert PostingFacts.model_validate({"posting_id": "4", "salary_period": "weird"}).salary_period == "unknown"


def test_distinct_employer_count_is_not_capped_at_the_top_list():
    from scout.processing import compute_stats
    from scout.schemas import Posting
    posts = [Posting(id=str(i), title="Data Analyst", company=f"Company {i}", created=None) for i in range(12)]
    stats = compute_stats(relevant=posts, facts={}, country="in", fetched=12, after_dedupe=12)
    assert stats.employers_n == 12 and len(stats.top_employers) == 8          # 12 employers, but only 8 are listed


def test_sql_variants_merge():
    from scout.processing import count_skills
    top, n = count_skills([["advanced SQL"], ["SQL"], ["Strong SQL", "Excel"]])
    assert top[0].skill == "SQL" and top[0].postings == 3


def test_suggested_title_stays_close_to_what_was_asked():
    from scout.processing import choose_title
    assert choose_title("Senior Java Software Engineer", "Software Engineer", None) == "Software Engineer"
    assert choose_title("Data Analyst", "Data Analyst", None) == "Data Analyst"
    assert choose_title("Software Engineer II", "Software Engineer", None) == "Software Engineer"
    assert choose_title("Backend Software Engineer", "Software Engineer", None) == "Backend Software Engineer"   # one extra word is fine
    assert choose_title("Senior Data Analyst", "Data Analyst", "senior") == "Senior Data Analyst"             # senior was requested
    assert choose_title("Product Manager", "Data Analyst", None) == "Data Analyst"                            # unrelated: use the request
