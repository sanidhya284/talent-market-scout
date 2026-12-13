# Talent Market Scout: write-up

_Draft: edit this so every sentence is true of YOUR runs. Replace the bracketed parts after your real test runs._

## Architecture
A LangGraph `StateGraph` with a typed state (`scout/state.py`). Nodes: intake, assess_request, clarify, plan_search,
approve_plan, fetch_postings, broaden_search, prepare_analysis, analyze_batch (parallel via `Send`), compute_stats,
write_brief. The two required decisions are **conditional edges in the graph** (`route_after_assess`, `route_after_fetch`),
not instructions inside a prompt, so they are testable and visible.

The main design rule is a split of labour: **the LLM handles messy language** (is the request clear? which skills does
this text name? write the prose) and **code handles every number** (counts, median and quartiles, disclosure share,
recency, confidence tags, salary band). Every figure in the brief therefore traces to postings, and a number guard
rejects any figure in the prose that is not in the computed statistics. This is the same principle I used in an earlier
project where the model extracts and explains but code decides.

State fields written by several nodes (clarifications, batch facts, logs, warnings) use append reducers; the rest are
owned by one node. Values are plain dicts so the checkpointer can save them safely.

## Human-in-the-loop
`clarify` calls `interrupt()` with 1-3 questions. The checkpointer (`MemorySaver`) stores the run under its `thread_id`;
the caller resumes with `Command(resume=answers)` on the same thread. The node re-runs from its first line on resume, so
nothing with side effects sits before `interrupt()`. After at most two question rounds the agent proceeds with a stated
assumption, so vague or blank answers cannot loop forever. An optional second pause lets the user edit the search plan.

## Failure modes (what it gets wrong)
- Adzuna truncates descriptions, so skills are undercounted; shares are lower bounds.
- Pay: only employer-disclosed salaries are used and disclosure is often low; no currency conversion.
- The hiring outlook is a proxy from demand signals only; there is no supply-side data.
- Title matching is a heuristic and can miss unusual titles or admit near-misses.
- The number guard cannot verify non-numeric claims such as "most employers".
- The clarify decision is an LLM judgement: it can over-ask or under-ask.
- In-memory checkpointing: a paused run is lost on restart. CLI only, no web UI.
- [Add anything you observed in your real runs: wrong titles, odd salaries, bad skills, API errors.]

## What's next
A web UI that handles the pause; a persistent checkpointer; a LangGraph Store for user preferences such as currency;
FX conversion; fetching full job descriptions; an evaluation set of roles with known answers to catch regressions;
LangSmith traces.

## How this was built
[State plainly how you built it, e.g. "I built this with an AI coding assistant, then read and ran every part and can
explain each component."  Only keep sentences that are true.]
