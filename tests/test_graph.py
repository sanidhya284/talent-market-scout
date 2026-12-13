"""End-to-end tests of the real graph, with a scripted LLM and a fake jobs API."""
import json
import math

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout import config
from scout.cli import run_agent
from scout.graph import build_graph
from scout.schemas import BriefDraft, HiringRequest, InsightDraft, MarketBrief


def never_ask(payload):
    raise AssertionError(f"the agent should not have paused: {payload}")


def brief_of(state) -> MarketBrief:
    return MarketBrief.model_validate(state["brief"])


# --------------------------------------------------------------------------------------------- happy path
def test_clear_request_runs_straight_through(install_fake_llm, fake_api):
    fake = install_fake_llm(request_clear=True)
    state = run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask)
    brief = brief_of(state)
    assert "SearchPlan" in fake.calls                                    # ran the whole pipeline; never_ask proves no pause
    assert brief.stats.postings_relevant > 20 and brief.hiring_outlook.label == "Competitive"
    # numbers come from code: the confidence tag is derived from the posting count behind the claim
    demand = next(i for i in brief.insights if i.metric == "demand")
    assert demand.postings_behind == brief.stats.postings_relevant and demand.confidence == "High"
    assert brief.recommendations.salary_band is not None and brief.recommendations.salary_band.currency == "INR"
    assert "PostgreSQL" in {s.skill for s in brief.stats.top_skills}      # 'postgres' + 'PostgreSQL' merged
    assert brief.run_notes.questions_asked == []
    assert not any("Hallucinated" in s.skill for s in brief.stats.top_skills)    # invented posting ids dropped


# --------------------------------------------------------------------------------------------- pause / resume
def test_ambiguous_request_pauses_and_resumes_on_same_thread(install_fake_llm, fake_api):
    install_fake_llm(clarity_script=[(False, ["Which kind of engineer?", "Whole state or one city?"]), (True, [])],
                     variants=("Software Engineer",), country="us")
    graph = build_graph(MemorySaver())
    cfg = {"configurable": {"thread_id": "t-1"}}
    paused = graph.invoke({"request": HiringRequest(role="Engineer", location="Texas").model_dump()}, cfg)

    intr = paused["__interrupt__"][0].value
    assert intr["type"] == "clarify" and len(intr["questions"]) == 2
    assert graph.get_state(cfg).next == ("clarify",)                       # parked at the pause, state saved

    done = graph.invoke(Command(resume=["Software", "Whole state"]), cfg)   # same thread_id -> continues
    brief = brief_of(done)
    assert [(q.question, q.answer) for q in brief.run_notes.questions_asked] == [
        ("Which kind of engineer?", "Software"), ("Whole state or one city?", "Whole state")]
    assert graph.get_state(cfg).next == ()


def test_vague_answers_do_not_loop_forever(install_fake_llm, fake_api):
    # the assessor keeps saying "unclear"; after MAX_CLARIFY_ROUNDS the graph proceeds and says so
    install_fake_llm(clarity_script=[(False, ["What do you mean?"])] * 5)
    asked = []

    def ask(payload):
        asked.append(payload["questions"])
        return ["whatever"]

    brief = brief_of(run_agent(HiringRequest(role="Engineer", location="Texas"), ask))
    assert len(asked) == config.MAX_CLARIFY_ROUNDS
    assert any("Proceeded" in n or "Interpretation" in n for n in brief.run_notes.assumptions)


def test_blank_answer_is_recorded_not_crashed(install_fake_llm, fake_api):
    install_fake_llm(clarity_script=[(False, ["Which city?"]), (True, [])])
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location=""), lambda p: [""]))
    assert brief.run_notes.questions_asked[0].answer == "(no answer given)"


def test_second_pause_lets_user_edit_the_plan(install_fake_llm, fake_api):
    install_fake_llm()
    seen = {}

    def ask(payload):
        seen["type"] = payload["type"]
        return {"plan": {"max_days_old": 60}}

    state = run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), ask, approve_plan=True)
    assert seen["type"] == "approve_plan" and state["plan"]["max_days_old"] == 60
    assert all(r["max_days_old"] == "60" for r in fake_api["requests"])    # the edit really reached the API


# --------------------------------------------------------------------------------------------- retry loop
def test_broadens_at_most_twice_then_continues_and_says_so(install_fake_llm, fake_api):
    fake_api.update(pages=1, per_page=8)                    # only 8 postings per query: never reaches 20 relevant
    fake = install_fake_llm()
    state = run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask)
    assert fake.calls.count("SearchPlan") == 1 + config.MAX_BROADEN_RETRIES      # 1 plan + 2 broadenings
    assert state["retry_count"] == config.MAX_BROADEN_RETRIES
    brief = brief_of(state)
    assert any("broadened" in n for n in brief.run_notes.assumptions)
    assert any("ended up covering" in n for n in brief.run_notes.assumptions)       # the final wider search is disclosed
    assert sum("Fetch attempt" in a for a in brief.run_notes.search_attempts) == 3


def test_enough_postings_means_no_broadening(install_fake_llm, fake_api):
    fake = install_fake_llm()
    state = run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask)
    assert fake.calls.count("SearchPlan") == 1 and state["retry_count"] == 0


# --------------------------------------------------------------------------------------------- big + empty + failing
def test_more_than_200_postings_are_batched_and_merged(install_fake_llm, fake_api, monkeypatch):
    fake_api.update(pages=3)                                # 3 pages x 50 per title variant
    fake = install_fake_llm(variants=("Data Analyst", "Business Analyst", "BI Analyst"),
                            tool_args=[{"what": w, "where": "Bangalore", "country": "in", "page": p}
                                       for w in ("data analyst", "business analyst", "bi analyst") for p in (1, 2, 3)])
    monkeypatch.setattr(config, "MAX_TOOL_CALLS", 20)
    state = run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask)
    brief = brief_of(state)
    analysed = len(state["analysis_postings"])
    assert analysed > 200
    assert len(fake.batch_sizes) == math.ceil(analysed / config.BATCH_SIZE) and max(fake.batch_sizes) <= config.BATCH_SIZE
    assert sum(fake.batch_sizes) == analysed
    assert brief.stats.postings_analysed_by_llm == brief.stats.postings_relevant
    assert brief.stats.top_skills[0].postings <= brief.stats.skills_n       # counted once per posting


def test_api_down_degrades_to_an_honest_brief(install_fake_llm, fake_api):
    fake_api["mode"] = "500"
    install_fake_llm()
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask))
    assert brief.hiring_outlook.label == "Insufficient data"
    assert any("failed" in w.lower() for w in brief.run_notes.warnings)
    assert any("Last error:" in w and "HTTP 500" in w for w in brief.run_notes.warnings)   # the reason is visible, not hidden


def test_unsupported_location_makes_no_api_calls(install_fake_llm, fake_api):
    install_fake_llm(country=None)
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Lagos"), never_ask))
    assert fake_api["requests"] == [] and brief.hiring_outlook.label == "Insufficient data"
    assert any("not in a market" in w for w in brief.run_notes.warnings)


def test_failed_batch_is_reported_not_fatal(install_fake_llm, fake_api):
    install_fake_llm(fail_batches=True)
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask))
    assert brief.stats.postings_relevant > 0 and brief.stats.skills_n == 0
    assert any("failed after retries" in w for w in brief.run_notes.warnings)


# --------------------------------------------------------------------------------------------- number guard
def test_invented_number_is_corrected_on_retry(install_fake_llm, fake_api):
    def draft(call_no, messages):
        statement = "Exactly 9,999 postings exist." if call_no == 1 else "Many postings were found."
        return BriefDraft(summary="A market summary.", insights=[InsightDraft(statement=statement, metric="demand")],
                          suggested_title="Data Analyst", outlook="Competitive", outlook_reason="Mixed signals.")
    fake = install_fake_llm(brief_draft=draft)
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask))
    assert fake.brief_calls == 2 and "9,999" not in brief.insights[0].statement


def test_persistent_invented_number_is_removed_with_a_warning(install_fake_llm, fake_api):
    def draft(call_no, messages):
        return BriefDraft(summary="A market summary.",
                          insights=[InsightDraft(statement="Exactly 9,999 postings exist.", metric="demand"),
                                    InsightDraft(statement="Python is common.", metric="skills")],
                          suggested_title="Totally Unrelated Title", outlook="Competitive", outlook_reason="Mixed signals.")
    install_fake_llm(brief_draft=draft)
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask))
    assert [i.statement for i in brief.insights] == ["Python is common."]
    assert any("unsupported figure" in w for w in brief.run_notes.warnings)
    assert brief.recommendations.suggested_title != "Totally Unrelated Title"     # titles stay grounded in postings


def test_save_outputs_writes_all_files(install_fake_llm, fake_api, tmp_path):
    from scout.cli import save_outputs
    install_fake_llm(clarity_script=[(False, ["Which city?"]), (True, [])])
    state = run_agent(HiringRequest(role="Data Analyst", location=""), lambda p: ["Bangalore"])
    save_outputs(tmp_path / "run", state, brief_of(state))
    names = {f.name for f in (tmp_path / "run").iterdir()}
    assert names == {"brief.json", "brief.md", "questions.md", "postings.json", "facts.json"}
    saved = json.loads((tmp_path / "run" / "postings.json").read_text())
    assert saved and all("description" not in p for p in saved)             # job-ad text is never written into the sample folder
    assert "Which city?" in (tmp_path / "run" / "questions.md").read_text()
    assert MarketBrief.model_validate_json((tmp_path / "run" / "brief.json").read_text())


def test_batch_too_large_is_split_and_still_analysed(install_fake_llm, fake_api):
    fake = install_fake_llm(max_batch=3)
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask))
    assert brief.stats.skills_n > 0                                   # skills were extracted despite the size limit
    assert not any("failed after retries" in w for w in brief.run_notes.warnings)
    assert max(fake.batch_sizes) > 3 and any(size <= 3 for size in fake.batch_sizes)   # tried big, then split


def test_single_oversized_posting_degrades_instead_of_looping(install_fake_llm, fake_api):
    install_fake_llm(max_batch=0.5)                                   # even one posting is "too large"
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask))
    assert any("failed after retries" in w for w in brief.run_notes.warnings) and brief.stats.skills_n == 0


def test_thin_skill_data_shows_no_skill_ranking_or_skill_claims(install_fake_llm, fake_api, monkeypatch):
    monkeypatch.setattr(config, "MIN_SKILL_POSTINGS", 10_000)
    install_fake_llm()
    brief = brief_of(run_agent(HiringRequest(role="Data Analyst", location="Bangalore"), never_ask))
    assert brief.stats.top_skills == [] and brief.recommendations.lead_skills == []
    assert all(i.metric != "skills" for i in brief.insights)


def test_model_sees_short_numbers_not_huge_posting_ids(install_fake_llm):
    from scout.nodes import _extract_facts
    fake = install_fake_llm()
    long_ids = ["Zm9v" * 80 + str(i) for i in range(3)]                      # ~320-character ids, like the real API
    batch = [{"id": pid, "title": "Data Analyst", "company": "Co", "description": "SQL and Python"} for pid in long_ids]
    items = _extract_facts(batch, "Data Analyst", "Bangalore")
    assert "[id=1]" in fake.batch_texts[0] and "Zm9v" not in fake.batch_texts[0]       # the model never sees the long id
    assert [i.posting_id for i in items] == long_ids                                     # ...but results map back to it


def test_postings_the_model_skipped_are_asked_for_again(install_fake_llm):
    from scout.nodes import _extract_facts
    fake = install_fake_llm(lazy_items=2)                                    # model only ever answers for 2 postings per call
    batch = [{"id": f"p{i}", "title": "Data Analyst", "company": "Co", "description": "SQL"} for i in range(8)]
    items = _extract_facts(batch, "Data Analyst", "Bangalore")
    assert {i.posting_id for i in items} == {"p0", "p1", "p2", "p3", "p4", "p5"}      # 2 + 2 + 2 over three rounds (cap is 2 re-asks)
    assert fake.batch_sizes == [8, 6, 4] and "exactly 8 postings" in fake.batch_texts[0]


def test_a_model_that_rejects_most_postings_is_flagged(install_fake_llm, fake_api):
    from scout.nodes import compute_stats_node
    postings = [{"id": f"p{i}", "title": "Data Analyst", "company": f"C{i}", "location": "X", "description": "d",
                 "created": None, "salary_min": None, "salary_max": None, "salary_is_predicted": False} for i in range(10)]
    facts = [{"posting_id": f"p{i}", "is_relevant": i < 2, "skills": [], "salary_period": "unknown"} for i in range(10)]
    plan = {"country": "in", "where": "X", "title_variants": ["Data Analyst"], "max_days_old": 30, "target_postings": 100,
            "rationale": ""}
    out = compute_stats_node({"plan": plan, "postings": postings, "batch_facts": facts, "fetched_total": 10})
    assert out["stats"]["postings_relevant"] == 2 and "8 of 10" in out["warnings"][0]
    facts_ok = [{**f, "is_relevant": True} for f in facts]
    assert "warnings" not in compute_stats_node({"plan": plan, "postings": postings, "batch_facts": facts_ok, "fetched_total": 10})


def test_brief_prompt_states_the_scope_actually_searched(install_fake_llm, fake_api):
    seen = []

    def draft(call, messages):
        seen.append(json.loads(messages[1].content))
        return BriefDraft(summary="s", insights=[InsightDraft(statement="x", metric="demand")], suggested_title="Data Analyst",
                          outlook="Competitive", outlook_reason="r")

    install_fake_llm(brief_draft=draft)
    fake_api["pages"] = 1
    brief_of(run_agent(HiringRequest(role="data analyst", location="bangalore"), never_ask))
    scope = seen[0]["search_scope"]
    assert set(scope) == {"place_searched", "days_searched", "requested_location", "search_was_widened"}
    assert scope["requested_location"] == "Bangalore"                           # capitalised by the request model


def test_request_text_is_tidied():
    r = HiringRequest(role="software Engineer", location="austin")
    assert (r.role, r.location) == ("Software Engineer", "Austin")
    assert HiringRequest(role="SDE iOS", location="").role == "SDE iOS"
