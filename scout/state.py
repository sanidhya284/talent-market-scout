"""The graph's shared memory. Every node reads from it and returns a PARTIAL update.

Fields marked `Annotated[..., operator.add]` have a reducer: updates from different nodes (or parallel
batch workers) are APPENDED instead of overwriting. All values are plain JSON-friendly dicts/lists so the
checkpointer can save and restore them safely; nodes turn them into Pydantic models at their boundary.
"""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- input
    request: dict                      # HiringRequest: role, location, seniority, work_mode, currency, notes
    approve_plan: bool                 # if true, pause a second time so the user can approve/edit the search plan

    # ---- Step 2: clarification loop
    clarifications: Annotated[list[dict], operator.add]   # [{question, answer}] appended each round
    clarify_rounds: int                # how many times we have asked the user (capped)
    is_clear: bool                     # routing flag set by assess_request
    pending_questions: list[str]       # the 1-3 questions shown to the user at the pause

    # ---- Step 3: plan + fetch
    plan: dict                         # SearchPlan: country, where, title_variants, max_days_old, target_postings
    postings: list[dict]               # deduplicated postings collected so far (across retries)
    fetched_total: int                 # raw postings returned by the API before dedupe (cumulative)
    relevant_count: int                # postings whose title matches the plan -> drives "enough postings?"
    retry_count: int                   # how many times we broadened the search (max 2)
    search_log: Annotated[list[str], operator.add]        # human-readable trail of what the agent did

    # ---- Step 4: analysis
    analysis_postings: list[dict]      # title-relevant postings sent to the LLM in batches
    batch_facts: Annotated[list[dict], operator.add]      # per-posting facts; parallel batch workers append here
    stats: dict                        # MarketStats computed by code

    # ---- Step 5: output
    brief: dict                        # MarketBrief
    notes: Annotated[list[str], operator.add]             # assumptions made along the way
    warnings: Annotated[list[str], operator.add]          # things that went wrong but did not stop the run
