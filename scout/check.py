"""Smoke test for your LLM setup: a few tiny calls, NO jobs-API calls.

    python -m scout.check

It checks the two things the agent depends on and that differ between providers: structured output
(Pydantic schemas) and tool calling. Run it before your first real run so a provider/schema problem
shows up here, cheaply, instead of in the middle of an agent run."""
from __future__ import annotations

import json
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from scout import config, prompts
from scout.llm import get_client
from scout.schemas import BriefDraft, ClarityCheck, SearchPlan
from scout.tools import search_jobs

REQUEST = {"role": "Data Analyst", "location": "Bangalore"}


def run_checks(client=None) -> list[tuple[str, bool, str]]:
    client = client or get_client()
    results: list[tuple[str, bool, str]] = []

    def attempt(name, fn):
        try:
            results.append((name, True, fn()))
        except Exception as exc:                                  # report, do not crash: we want ALL results
            results.append((name, False, f"{type(exc).__name__}: {str(exc)[:300]}"))

    attempt("structured output: ClarityCheck", lambda: str(client.structured(ClarityCheck, [
        SystemMessage(prompts.ASSESS_SYSTEM),
        HumanMessage(f"Request: {json.dumps(REQUEST)}\nAnswers so far: none\nQuestion rounds used: 0 of 2.")]).is_clear))
    attempt("structured output: SearchPlan", lambda: str(client.structured(SearchPlan, [
        SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(f"Hiring request: {json.dumps(REQUEST)}")]).country))
    attempt("structured output: BriefDraft", lambda: client.structured(BriefDraft, [
        SystemMessage(prompts.BRIEF_SYSTEM),
        HumanMessage(json.dumps({"request": REQUEST, "statistics": {"postings_relevant": 12}}))]).outlook)

    def tool_call():
        ai = client.chat_with_tools([search_jobs], [
            SystemMessage(prompts.FETCH_SYSTEM),
            HumanMessage('Search plan: {"country": "in", "where": "Bangalore", "title_variants": ["Data Analyst"], '
                         '"max_days_old": 30}. Make your first search call now.')])
        if not ai.tool_calls:
            raise RuntimeError("the model did not call the tool")
        return f"called {ai.tool_calls[0]['name']} with {ai.tool_calls[0]['args']}"   # we do NOT execute it

    attempt("tool calling: search_jobs", tool_call)
    return results


def main() -> int:
    if not config.LLM_MODEL:
        print("Set LLM_MODEL in .env first (see .env.example).", file=sys.stderr)
        return 2
    print(f"Checking model: {config.LLM_MODEL}\n")
    results = run_checks()
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
