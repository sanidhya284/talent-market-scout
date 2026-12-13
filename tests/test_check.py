from langchain_core.messages import AIMessage

from scout.check import run_checks
from scout.schemas import BriefDraft, ClarityCheck, HiringRequest, InsightDraft, SearchPlan


class GoodClient:
    def structured(self, schema, messages, retries=2):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, reason="ok", request=HiringRequest(role="Data Analyst", location="Bangalore"))
        if schema is SearchPlan:
            return SearchPlan(country="in", where="Bangalore", title_variants=["Data Analyst"])
        return BriefDraft(summary="s", insights=[InsightDraft(statement="x", metric="demand")],
                          suggested_title="Data Analyst", outlook="Competitive", outlook_reason="r")

    def chat_with_tools(self, tools, messages):
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "data analyst"}, "id": "1", "type": "tool_call"}])


class BrokenToolsClient(GoodClient):
    def chat_with_tools(self, tools, messages):
        return AIMessage(content="I will not call tools")


def test_all_checks_pass_with_a_healthy_client():
    results = run_checks(GoodClient())
    assert len(results) == 4 and all(ok for _, ok, _ in results)


def test_failures_are_reported_not_raised():
    results = dict((name, ok) for name, ok, _ in run_checks(BrokenToolsClient()))
    assert results["tool calling: search_jobs"] is False and results["structured output: SearchPlan"] is True
