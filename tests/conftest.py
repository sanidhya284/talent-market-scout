"""Test doubles: a scripted fake LLM, and a fake jobs API served through httpx.MockTransport.
Nothing here touches the network or a real model, so the whole graph can be tested offline."""
import json
import re

import httpx
import pytest
from langchain_core.messages import AIMessage

from scout import config, llm, providers
from scout.schemas import (
    BatchFacts, BriefDraft, ClarityCheck, HiringRequest, InsightDraft, PostingFacts, SearchPlan,
)


# ----------------------------------------------------------------------------------- fake LLM
class FakeClient:
    """Stands in for LLMClient. `structured` answers by schema name; `chat_with_tools` asks for the scripted tool calls
    on its first turn of each fetch and says DONE afterwards."""

    def __init__(self, request_clear=True, country="in", variants=("Data Analyst",), tool_args=None,
                 clarity_script=None, fail_batches=False, brief_draft=None, max_batch=None, lazy_items=None):
        self.clarity_script = list(clarity_script or [])
        self.request_clear = request_clear
        self.country = country
        self.variants = list(variants)
        self.tool_args = tool_args
        self.fail_batches = fail_batches
        self.lazy_items = lazy_items                 # simulate a model that answers for only the first N postings per call
        self.max_batch = max_batch                  # simulate a provider limit: bigger batches get HTTP 413
        self.brief_draft = brief_draft
        self.calls: list[str] = []
        self.batch_sizes: list[int] = []
        self.batch_texts: list[str] = []
        self.brief_calls = 0
        self._tool_round = {}

    # -- structured outputs
    def structured(self, schema, messages, retries=2):
        self.calls.append(schema.__name__)
        return getattr(self, f"_make_{schema.__name__}")(messages)

    def _make_ClarityCheck(self, messages):
        text = messages[-1].content
        req = json.loads(re.search(r"Request: (\{.*\})", text).group(1))
        if self.clarity_script:
            clear, questions = self.clarity_script.pop(0)
        else:
            clear, questions = self.request_clear, []
        return ClarityCheck(is_clear=clear, reason="test reason", questions=questions,
                            request=HiringRequest(**req))

    def _make_SearchPlan(self, messages):
        # the broaden prompt contains 'Previous plan'; return a slightly wider plan then
        text = messages[-1].content
        if "Previous plan" in text:
            old = json.loads(re.search(r"Previous plan: (\{.*\})\n", text).group(1))
            old["max_days_old"] = min(old["max_days_old"] + 30, 90)
            old["rationale"] = "widen window"
            return SearchPlan(**old)
        return SearchPlan(country=self.country, where="Bangalore", title_variants=self.variants,
                          max_days_old=30, target_postings=100, rationale="test plan")

    def _make_BatchFacts(self, messages):
        text = messages[-1].content
        ids = re.findall(r"\[id=([^\]]+)\]", text)
        self.batch_sizes.append(len(ids))
        self.batch_texts.append(text)
        if self.max_batch and len(ids) > self.max_batch:
            raise llm.LLMRequestTooLarge("Error code: 413 - Request too large")
        if self.fail_batches:
            raise llm.LLMOutputError("scripted failure")
        skill_sets = [["Python", "SQL", "Excel"], ["postgres", "SQL"], ["PostgreSQL", "Tableau", "python3"]]
        items = []
        for i, pid in enumerate(ids):
            line = next(l for l in text.splitlines() if f"[id={pid}]" in l)
            items.append(PostingFacts(posting_id=pid, is_relevant="Sales" not in line,
                                      skills=skill_sets[i % 3], salary_period="unknown"))
        if self.lazy_items:
            items = items[:self.lazy_items]
        items.append(PostingFacts(posting_id="made-up-id", is_relevant=True, skills=["Hallucinated"]))
        return BatchFacts(items=items)

    def _make_BriefDraft(self, messages):
        self.brief_calls += 1
        if self.brief_draft is not None:
            return self.brief_draft(self.brief_calls, messages)
        ctx = json.loads(messages[1].content)
        s = ctx["statistics"]
        return BriefDraft(
            summary=f"There are {s['postings_relevant']} relevant postings in this market.",
            insights=[InsightDraft(statement=f"{s['postings_relevant']} relevant postings were found.", metric="demand"),
                      InsightDraft(statement="Python and SQL lead the skills.", metric="skills")],
            suggested_title="Data Analyst", outlook="Competitive",
            outlook_reason="Many employers are posting for the same profile.")

    # -- tool calling
    def chat_with_tools(self, tools_, messages):
        key = id(messages[1])                     # one script per fetch attempt (new message list each time)
        turn = self._tool_round.get(key, 0)
        self._tool_round[key] = turn + 1
        if turn == 0:
            plan = json.loads(re.search(r"Search plan: (\{.*\})\n", messages[1].content).group(1))
            args_list = self.tool_args or [{"what": v, "where": plan["where"], "country": self.country,
                                            "max_days_old": plan["max_days_old"]} for v in self.variants]
            calls = [{"name": "search_jobs", "args": a, "id": f"c{i}", "type": "tool_call"} for i, a in enumerate(args_list)]
            return AIMessage(content="", tool_calls=calls)
        return AIMessage(content="DONE")


@pytest.fixture
def install_fake_llm():
    def _install(**kwargs):
        client = FakeClient(**kwargs)
        llm.set_client(client)
        return client
    yield _install
    llm.set_client(None)


# ----------------------------------------------------------------------------------- fake jobs API
def make_results(what: str, page: int, per_page: int, total_pages: int, base_id: str = ""):
    if page > total_pages:
        return []
    out = []
    for i in range(per_page):
        n = (page - 1) * per_page + i
        title = [f"{what.title()}", f"Senior {what.title()}", f"{what.title()} II", "Sales Executive"][n % 4]
        salary = {}
        if n % 3 == 0:
            salary = {"salary_min": 600_000 + n * 1000, "salary_max": 900_000 + n * 1000, "salary_is_predicted": "0"}
        elif n % 7 == 0:
            salary = {"salary_min": 500_000, "salary_max": 500_000, "salary_is_predicted": "1"}
        out.append({
            "id": f"{base_id}{what}-{page}-{i}", "title": title, "company": {"display_name": f"Company {n % 9} Pvt Ltd"},
            "location": {"display_name": "Bengaluru, Karnataka"}, "created": "2026-12-01T10:00:00Z",
            "description": f"Work with Python and SQL ... opening {page}-{i}", "redirect_url": "https://example.com/x",
            "contract_time": "full_time", "category": {"label": "IT Jobs"}, **salary,
        })
    return out


@pytest.fixture
def fake_api(monkeypatch):
    """Install a fake Adzuna. Configure with state['pages'] (pages available per query) and state['mode']."""
    state = {"pages": 2, "per_page": 50, "mode": "ok", "requests": [], "fail_count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        state["requests"].append(params)
        if state["mode"] == "500":
            return httpx.Response(500, text="boom")
        if state["mode"] == "401":
            return httpx.Response(401, text="bad key")
        if state["mode"] == "flaky" and state["fail_count"] < 1:
            state["fail_count"] += 1
            return httpx.Response(429, headers={"Retry-After": "1"}, text="slow down")
        page = int(request.url.path.rsplit("/", 1)[-1])
        results = make_results(params["what"], page, min(int(params["results_per_page"]), state["per_page"]), state["pages"])
        return httpx.Response(200, json={"count": 1000, "results": results})

    monkeypatch.setattr(providers, "_make_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(providers, "_sleep", lambda s: None)
    monkeypatch.setattr(config, "JOBS_PROVIDER", "adzuna")
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "key")
    return state


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    """Every test gets its own empty cache directory, so cached responses never leak between tests."""
    monkeypatch.setattr(config, "JOBS_CACHE_DIR", str(tmp_path / "cache"))
