"""JSearch provider. The fake response copies the SHAPE of a real response (data.jobs[], job_* fields, null pay)."""
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from scout import config, providers
from scout.tools import search_jobs


def iso(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def job(i, **over):
    base = {"job_id": f"id{i}", "job_title": f"Data Analyst {i}", "employer_name": f"Co{i}", "job_publisher": "LinkedIn",
            "job_employment_type": None, "job_employment_types": [], "job_apply_link": f"https://x.example/{i}",
            "job_description": "SQL and Python", "job_location": "Bengaluru, Karnataka, India", "job_city": "Bengaluru",
            "job_state": "Karnataka", "job_country": "IN", "job_posted_at_datetime_utc": iso(2),
            "job_min_salary": None, "job_max_salary": None, "job_salary_period": None}
    base.update(over)
    return base


@pytest.fixture
def fake_jsearch(monkeypatch):
    state = {"jobs": [job(1), job(2)], "requests": [], "headers": [], "status": 200, "body_status": "OK"}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(dict(request.url.params))
        state["headers"].append(dict(request.headers))
        if state["status"] != 200:
            return httpx.Response(state["status"], text="nope")
        return httpx.Response(200, json={"status": state["body_status"], "request_id": "r", "parameters": {},
                                         "data": {"jobs": state["jobs"], "cursor": "abc"}})

    monkeypatch.setattr(providers, "_make_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(providers, "_sleep", lambda s: None)
    monkeypatch.setattr(config, "JOBS_PROVIDER", "jsearch")
    monkeypatch.setattr(config, "JSEARCH_API_KEY", "secret-test-key")
    return state


def call(**kw):
    args = {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "max_days_old": 30}
    args.update(kw)
    return search_jobs.invoke({"name": "search_jobs", "args": args, "id": "1", "type": "tool_call"})


def test_maps_real_shape_and_sends_key_in_header_not_in_url(fake_jsearch):
    msg = call()
    assert str(msg.content).startswith("OK: 2 postings")
    p = msg.artifact[0]
    assert (p["id"], p["title"], p["company"]) == ("id1", "Data Analyst 1", "Co1")
    assert p["location"].startswith("Bengaluru") and p["url"] == "https://x.example/1" and p["description"] == "SQL and Python"
    assert p["salary_min"] is None and p["salary_is_predicted"] is False
    req, headers = fake_jsearch["requests"][0], fake_jsearch["headers"][0]
    assert req["query"] == "Data Analyst in Bangalore" and req["country"] == "in" and req["page"] == "1"
    assert headers["x-api-key"] == "secret-test-key" and "secret-test-key" not in str(req)


def test_pay_is_converted_to_annual(fake_jsearch):
    fake_jsearch["jobs"] = [job(1, job_min_salary=50_000, job_max_salary=70_000, job_salary_period="MONTH"),
                            job(2, job_min_salary=40, job_max_salary=60, job_salary_period="HOUR"),
                            job(3, job_min_salary=900_000, job_max_salary=1_200_000, job_salary_period="YEAR")]
    got = {p["id"]: p for p in call().artifact}
    assert (got["id1"]["salary_min"], got["id1"]["salary_max"]) == (600_000, 840_000)
    assert got["id2"]["salary_min"] == 83_200
    assert got["id3"]["salary_min"] == 900_000


def test_pay_in_another_currency_is_dropped_not_mixed_in(fake_jsearch):
    fake_jsearch["jobs"] = [job(1, job_min_salary=90_000, job_max_salary=110_000, job_salary_period="YEAR", job_salary_currency="USD")]
    p = call(country="in").artifact[0]
    assert p["salary_min"] is None and p["salary_max"] is None


def test_exact_age_filter_and_date_bucket(fake_jsearch):
    fake_jsearch["jobs"] = [job(1, job_posted_at_datetime_utc=iso(2)), job(2, job_posted_at_datetime_utc=iso(20)),
                            job(3, job_posted_at_datetime_utc=None)]
    assert {p["id"] for p in call(max_days_old=7).artifact} == {"id1", "id3"}       # 20-day-old one removed, undated kept
    assert fake_jsearch["requests"][0]["date_posted"] == "week"
    call(max_days_old=1, what="x"); call(max_days_old=3, what="y"); call(max_days_old=90, what="z")
    assert [r["date_posted"] for r in fake_jsearch["requests"][1:]] == ["today", "3days", "month"]


def test_second_identical_call_is_free_and_error_not_cached(fake_jsearch):
    call(); call()
    assert len(fake_jsearch["requests"]) == 1
    fake_jsearch["status"] = 500
    assert str(call(what="other").content).startswith("ERROR")
    fake_jsearch["status"] = 200
    assert str(call(what="other").content).startswith("OK")


def test_error_paths(fake_jsearch, monkeypatch):
    fake_jsearch["status"] = 403
    assert "HTTP 403" in str(call().content)
    assert len(fake_jsearch["requests"]) == 1                                         # 4xx is not retried
    fake_jsearch["status"] = 200; fake_jsearch["body_status"] = "ERROR"
    assert "JSearch status ERROR" in str(call(what="b").content)
    monkeypatch.setattr(config, "JSEARCH_API_KEY", "")
    assert "not set" in str(call(what="c").content)


def test_live_call_counter_in_message(fake_jsearch):
    assert "live API calls this month: 1" in str(call(what="a").content)
    assert "live API calls this month: 2" in str(call(what="b").content)
    assert "served from local cache" in str(call(what="a").content)


def test_unknown_provider_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(config, "JOBS_PROVIDER", "nope")
    with pytest.raises(ValueError, match="Unknown JOBS_PROVIDER"):
        providers.get_provider()
