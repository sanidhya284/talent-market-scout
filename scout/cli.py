"""Command line interface: runs the graph, and handles the human-in-the-loop pauses in the terminal.

    python -m scout.cli "Data Analyst, Bangalore"
    python -m scout.cli "Engineer, Texas" --save samples/ambiguous-engineer-texas
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout import config
from scout.graph import build_graph
from scout.llm import LLMOutputError, LLMQuotaExceeded
from scout.render import to_markdown
from scout.schemas import HiringRequest, MarketBrief


def parse_request_text(text: str) -> HiringRequest:
    """'Data Analyst, Bangalore' -> role='Data Analyst', location='Bangalore'. No comma -> role only (the agent will ask)."""
    role, _, location = text.partition(",")
    return HiringRequest(role=role.strip(), location=location.strip())


def run_agent(request: HiringRequest, ask: Callable[[dict], object], *, approve_plan: bool = False,
              thread_id: str | None = None, graph=None) -> dict:
    """Run the graph to completion. Whenever it pauses, call ask(payload) and resume with the return value.

    `ask` receives {'type': 'clarify', 'questions': [...]} or {'type': 'approve_plan', 'plan': {...}}.
    Returns the final graph state (contains 'brief')."""
    graph = graph or build_graph(MemorySaver())
    run_config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}, "recursion_limit": 60,
                  "max_concurrency": config.MAX_PARALLEL_BATCHES}   # batches run one at a time by default (rate limits)
    result = graph.invoke({"request": request.model_dump(), "approve_plan": approve_plan}, run_config)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=ask(payload)), run_config)   # same thread_id -> resumes the saved run
    return result


def terminal_ask(payload: dict):
    if payload["type"] == "clarify":
        print("\nThe agent needs a little more information:")
        answers = []
        for i, q in enumerate(payload["questions"], 1):
            answers.append(input(f"  {i}. {q}\n     > "))
        return answers
    if payload["type"] == "approve_plan":
        plan = payload["plan"]
        print("\nProposed search plan:")
        print(json.dumps(plan, indent=2))
        raw = input("Press Enter to approve, or type edits as JSON (e.g. {\"max_days_old\": 60}): ").strip()
        return {"plan": json.loads(raw)} if raw else True
    raise ValueError(f"unknown pause type {payload['type']}")


def save_outputs(folder: Path, state: dict, brief: MarketBrief) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(to_markdown(brief), encoding="utf-8")
    qa = state.get("clarifications", [])
    text = ("The request was clear, so the agent asked no questions.\n" if not qa else
            "\n".join(f"Q: {x['question']}\nA: {x['answer']}\n" for x in qa))
    (folder / "questions.md").write_text(text, encoding="utf-8")
    # the postings behind the numbers, WITHOUT the job-ad text (that belongs to the job sites/employers and has no place in a
    # public repo). Enough to recompute counts, dates and pay by hand.
    postings = state.get("analysis_postings", [])
    keep = ("id", "title", "company", "location", "created", "url", "salary_min", "salary_max", "salary_source", "contract_time")
    (folder / "postings.json").write_text(json.dumps([{k: p.get(k) for k in keep} for p in postings], indent=1), encoding="utf-8")
    # the full version, for debugging with `python -m scout.check_batch`; lives in the git-ignored cache folder
    full = Path(config.JOBS_CACHE_DIR or ".cache") / "last_run_postings_full.json"
    try:
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(json.dumps(postings), encoding="utf-8")
    except OSError:
        pass
    # what the LLM extracted per posting (relevance verdict, skills, pay period): lets you audit its judgements
    (folder / "facts.json").write_text(json.dumps(state.get("batch_facts", []), indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout agent")
    parser.add_argument("request", help='e.g. "Data Analyst, Bangalore" (role, then location)')
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", choices=["remote", "onsite", "hybrid"])
    parser.add_argument("--currency")
    parser.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan before fetching")
    parser.add_argument("--save", metavar="FOLDER", help="write brief.json, brief.md, questions.md, postings.json, facts.json to this folder")
    args = parser.parse_args(argv)

    missing = config.require_keys()
    if missing:
        print(f"Missing settings in .env: {', '.join(missing)} (see .env.example)", file=sys.stderr)
        return 2

    request = parse_request_text(args.request)
    request.seniority, request.work_mode, request.currency = args.seniority, args.work_mode, args.currency
    try:
        state = run_agent(request, terminal_ask, approve_plan=args.approve_plan)
    except LLMQuotaExceeded as exc:
        print(f"\nStopped: {exc}", file=sys.stderr)
        return 1
    except LLMOutputError as exc:
        print(f"The model kept returning invalid output: {exc}", file=sys.stderr)
        return 1
    brief = MarketBrief.model_validate(state["brief"])
    print("\n" + to_markdown(brief))
    if args.save:
        save_outputs(Path(args.save), state, brief)
        print(f"Saved to {args.save}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
