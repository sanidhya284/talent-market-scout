from scout import config
from scout.tools import search_jobs


def call(**kw):
    args = {"what": "data analyst", "where": "Bangalore", "country": "in", **kw}
    return search_jobs.invoke({"name": "search_jobs", "id": "x", "type": "tool_call", "args": args})


def test_success_maps_fields_and_predicted_flag(fake_api):
    msg = call()
    assert str(msg.content).startswith("OK: 50 postings")
    first, = [p for p in msg.artifact if p["id"].endswith("-1-0")]
    assert first["company"].startswith("Company") and first["salary_is_predicted"] is False
    predicted = [p for p in msg.artifact if p["salary_is_predicted"]]
    assert predicted, "salary_is_predicted '1' must map to True"


def test_retries_rate_limit_then_succeeds(fake_api):
    fake_api["mode"] = "flaky"
    msg = call()
    assert str(msg.content).startswith("OK") and len(fake_api["requests"]) == 2


def test_gives_up_on_persistent_server_errors_without_crashing(fake_api):
    fake_api["mode"] = "500"
    msg = call()
    assert str(msg.content).startswith("ERROR") and msg.artifact == [] and len(fake_api["requests"]) == 3


def test_auth_error_is_not_retried(fake_api):
    fake_api["mode"] = "401"
    msg = call()
    assert "401" in str(msg.content) and len(fake_api["requests"]) == 1


def test_missing_credentials_reported(fake_api, monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "")
    msg = call()
    assert str(msg.content).startswith("ERROR") and "not set" in str(msg.content)


def test_second_identical_call_is_served_from_cache_and_costs_no_request(fake_api):
    first = call()
    assert len(fake_api["requests"]) == 1 and "cache" not in str(first.content)
    second = call()
    assert len(fake_api["requests"]) == 1                      # no new HTTP request
    assert "served from local cache" in str(second.content) and second.artifact == first.artifact


def test_different_query_is_not_a_cache_hit(fake_api):
    call(what="data analyst")
    call(what="data engineer")
    call(what="data analyst", page=2)
    assert len(fake_api["requests"]) == 3


def test_errors_are_never_cached(fake_api):
    fake_api["mode"] = "500"
    call()
    fake_api["mode"] = "ok"
    assert str(call().content).startswith("OK")


def test_cache_files_never_contain_credentials(fake_api, tmp_path):
    call()
    files = list((tmp_path / "cache").iterdir())
    assert files
    assert not any(b"app_key" in f.read_bytes() or b'"key"' in f.read_bytes() for f in files)


def test_cache_can_be_disabled(fake_api, monkeypatch):
    monkeypatch.setattr(config, "JOBS_CACHE_DIR", "")
    call(); call()
    assert len(fake_api["requests"]) == 2
