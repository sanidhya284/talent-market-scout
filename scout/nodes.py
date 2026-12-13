"""Graph nodes and routing functions.

A node is a function: state in -> PARTIAL state update out. A routing function reads the state and returns
the NAME of the next node (that is what makes an edge "conditional"). Keeping decisions in these small,
named functions - instead of inside a prompt - is the point of building this as a graph.
"""
from __future__ import annotations

import hashlib
import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt

from scout import config, prompts
from scout.llm import LLMOutputError, LLMQuotaExceeded, LLMRequestTooLarge, get_client
from scout.processing import (
    allowed_numbers, choose_title, compute_stats, confidence_for, count_relevant, dedupe, description_excerpt, evidence_count,
    is_title_relevant, select_relevant, unsupported_numbers,
)
from scout.schemas import (
    QA, BatchFacts, BriefDraft, ClarityCheck, HiringOutlook, HiringRequest, Insight, MarketBrief,
    MarketStats, Posting, PostingFacts, Recommendations, RunNotes, SalaryBand, SearchPlan,
)
from scout.tools import search_jobs


# =============================================================================== Step 1 + 2: intake, clarify
def intake(state: dict) -> dict:
    """Validate the incoming request and reset the counters. Fails fast if there is no role at all."""
    request = HiringRequest.model_validate(state["request"])
    if not request.role.strip():
        raise ValueError("A hiring request needs at least a role.")
    return {"request": request.model_dump(), "clarify_rounds": 0, "retry_count": 0,
            "fetched_total": 0, "relevant_count": 0, "postings": []}


def _merge_request(old: dict, new: HiringRequest) -> dict:
    """Keep optional details the user gave even if the LLM dropped them when normalising."""
    merged = new.model_dump()
    for key in ("seniority", "work_mode", "currency", "notes"):
        if merged.get(key) is None and old.get(key) is not None:
            merged[key] = old[key]
    return merged


def assess_request(state: dict) -> dict:
    """DECISION 1 (the LLM judges, the graph routes): is the request clear enough to search?
    Also folds any answers from earlier rounds into a normalised request."""
    rounds = state.get("clarify_rounds", 0)
    answers = state.get("clarifications", [])
    last_round = rounds >= config.MAX_CLARIFY_ROUNDS
    human = (
        f"Request: {json.dumps(state['request'])}\n"
        f"Answers so far: {json.dumps(answers) if answers else 'none'}\n"
        f"Question rounds used: {rounds} of {config.MAX_CLARIFY_ROUNDS}."
        + (" This is the LAST allowed round: you must mark the request clear." if last_round else "")
    )
    check = get_client().structured(ClarityCheck, [SystemMessage(prompts.ASSESS_SYSTEM), HumanMessage(human)])
    update: dict = {"request": _merge_request(state["request"], check.request)}
    if check.is_clear or last_round:
        update.update(is_clear=True, pending_questions=[])
        if answers:   # we got answers (possibly vague ones): record how we interpreted them
            update["notes"] = [f"Interpretation after clarification: {check.reason}"]
        elif not check.is_clear:
            update["notes"] = [f"Proceeded without clarification: {check.reason}"]
    else:
        update.update(is_clear=False, pending_questions=check.questions)
    return update


def route_after_assess(state: dict) -> str:
    """ROUTING DECISION 1: clarify or skip."""
    return "plan_search" if state.get("is_clear") else "clarify"


def _normalise_answers(raw, questions: list[str]) -> list[str]:
    """Accept a string, a list, or a {question: answer} dict from the UI; always return one answer per question."""
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, dict):
        raw = [raw.get(q, "") for q in questions]
    raw = list(raw or [])
    raw += [""] * (len(questions) - len(raw))
    return [(str(a).strip() or "(no answer given)") for a in raw[: len(questions)]]


def clarify(state: dict) -> dict:
    """HUMAN-IN-THE-LOOP PAUSE. interrupt() stops the graph here and hands the questions to the caller.
    The run is saved by the checkpointer under its thread_id. When the caller resumes with
    Command(resume=answers), THIS NODE RUNS AGAIN FROM ITS FIRST LINE and interrupt() now returns the answers.
    That is why nothing with side effects may sit above the interrupt() call."""
    questions = state["pending_questions"]
    rounds = state.get("clarify_rounds", 0)
    raw = interrupt({"type": "clarify", "round": rounds + 1, "questions": questions})
    answers = _normalise_answers(raw, questions)
    return {
        "clarifications": [{"question": q, "answer": a} for q, a in zip(questions, answers)],
        "clarify_rounds": rounds + 1,
    }


# =============================================================================== Step 3: plan + fetch
def plan_search(state: dict) -> dict:
    request = state["request"]
    plan = get_client().structured(SearchPlan, [
        SystemMessage(prompts.PLAN_SYSTEM),
        HumanMessage(f"Hiring request: {json.dumps(request)}\nClarifications: {json.dumps(state.get('clarifications', []))}"),
    ])
    plan.target_postings = config.TARGET_POSTINGS
    log = [f"Plan: market={plan.country}, where='{plan.where}', titles={plan.title_variants}, "
           f"last {plan.max_days_old} days. {plan.rationale}"]
    update: dict = {"plan": plan.model_dump(), "search_log": log}
    if plan.country is None:
        update["warnings"] = [f"Location '{request.get('location')}' is not in a market the jobs API covers; no postings could be fetched."]
    return update


def approve_plan(state: dict) -> dict:
    """OPTIONAL SECOND PAUSE: show the user the search plan before spending API calls. The user can approve
    (resume with True or {}) or edit fields (resume with {'plan': {...changed fields...}})."""
    if not state.get("approve_plan"):
        return {}
    decision = interrupt({"type": "approve_plan", "plan": state["plan"]})
    edits = decision.get("plan") if isinstance(decision, dict) else None
    if not edits:
        return {"search_log": ["Plan approved by user."]}
    try:
        edited = SearchPlan.model_validate({**state["plan"], **edits})
    except Exception as exc:
        return {"warnings": [f"Plan edit rejected ({str(exc)[:120]}); kept the original plan."]}
    return {"plan": edited.model_dump(), "search_log": [f"Plan edited by user: {json.dumps(edits)}"]}


def _to_postings(dicts: list[dict]) -> tuple[list[Posting], int]:
    out, skipped = [], 0
    for d in dicts:
        try:
            p = Posting.model_validate(d)
        except Exception:
            skipped += 1
            continue
        if not p.id:   # messy data: synthesise a stable id
            p.id = "gen-" + hashlib.md5(f"{p.title}|{p.company}|{p.created}".encode()).hexdigest()[:10]
        out.append(p)
    return out, skipped


def fetch_postings(state: dict) -> dict:
    """TOOL CALLING. The model is bound to the search_jobs tool and decides which calls to make; code executes
    them, enforces a call budget, collects the raw postings (the tool's `artifact`) and dedupes."""
    plan = SearchPlan.model_validate(state["plan"])
    attempt = state.get("retry_count", 0)
    if plan.country is None:
        return {"search_log": ["Fetch skipped: location is outside the supported job markets."]}

    existing, _ = _to_postings(state.get("postings", []))
    messages = [
        SystemMessage(prompts.FETCH_SYSTEM),
        HumanMessage(
            f"Search plan: {json.dumps(plan.model_dump())}\n"
            f"Target: about {plan.target_postings} postings. Already collected from earlier attempts: {len(existing)}.\n"
            f"This is attempt {attempt + 1}. Call budget: {config.MAX_TOOL_CALLS} tool calls."
        ),
    ]
    client = get_client()
    collected: list[dict] = []
    calls = 0
    errors = 0
    last_error = ""
    for _ in range(config.MAX_TOOL_ROUNDS):
        ai = client.chat_with_tools([search_jobs], messages)
        messages.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            if calls >= config.MAX_TOOL_CALLS:
                messages.append(ToolMessage(content="Call budget used up. Reply DONE.", tool_call_id=call["id"]))
                continue
            calls += 1
            try:
                result = search_jobs.invoke(call)               # returns a ToolMessage (content + artifact)
            except Exception as exc:                            # bad arguments etc.: tell the model, keep going
                errors += 1
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                messages.append(ToolMessage(content=f"ERROR: {str(exc)[:200]}", tool_call_id=call["id"]))
                continue
            if str(result.content).startswith("ERROR"):
                errors += 1
                last_error = str(result.content)[:300]
            collected.extend(result.artifact or [])
            messages.append(result)

    log = []
    if calls == 0:   # the model never used the tool: do one default search so the run still makes progress
        log.append("Model made no tool calls; ran a default search with the first title variant.")
        result = search_jobs.invoke({"name": "search_jobs", "id": "default", "type": "tool_call", "args": {
            "what": plan.title_variants[0], "where": plan.where, "country": plan.country,
            "max_days_old": plan.max_days_old}})
        calls = 1
        if str(result.content).startswith("ERROR"):
            errors += 1
            last_error = str(result.content)[:300]
        collected.extend(result.artifact or [])

    new_postings, skipped = _to_postings(collected)
    merged, removed = dedupe(existing + new_postings)
    relevant = count_relevant(merged, plan.title_variants)
    log.append(
        f"Fetch attempt {attempt + 1}: {calls} API calls ({errors} failed), {len(new_postings)} postings returned, "
        f"{removed} duplicates removed, {skipped} malformed skipped; {len(merged)} unique, "
        f"{relevant} relevant by title (need {config.MIN_RELEVANT_POSTINGS})."
    )
    update = {"postings": [p.model_dump() for p in merged],
              "fetched_total": state.get("fetched_total", 0) + len(new_postings),
              "relevant_count": relevant, "search_log": log}
    if errors and not new_postings and not existing:
        update["warnings"] = ["The jobs API failed on every call in this attempt (rate limit, timeout or error)."
                              + (f" Last error: {last_error}" if last_error else "")]
    return update


def route_after_fetch(state: dict) -> str:
    """ROUTING DECISION 2: enough postings, or broaden and fetch again (at most twice)?"""
    if state["plan"].get("country") is None:
        return "prepare_analysis"                              # broadening cannot fix an unsupported market
    if state.get("relevant_count", 0) >= config.MIN_RELEVANT_POSTINGS:
        return "prepare_analysis"
    if state.get("retry_count", 0) < config.MAX_BROADEN_RETRIES:
        return "broaden_search"
    return "prepare_analysis"                                   # retries used up: continue with what we have


def broaden_search(state: dict) -> dict:
    """Ask the LLM for a broader plan, then enforce guardrails in code (never narrower; must actually change)."""
    old = SearchPlan.model_validate(state["plan"])
    attempt = state.get("retry_count", 0) + 1
    new = get_client().structured(SearchPlan, [
        SystemMessage(prompts.BROADEN_SYSTEM),
        HumanMessage(f"Previous plan: {json.dumps(old.model_dump())}\n"
                     f"Relevant postings found so far: {state.get('relevant_count', 0)} (needed {config.MIN_RELEVANT_POSTINGS}).\n"
                     f"Broadening attempt {attempt} of {config.MAX_BROADEN_RETRIES}."),
    ])
    new.country = old.country or new.country
    new.max_days_old = max(new.max_days_old, old.max_days_old)
    new.target_postings = config.TARGET_POSTINGS
    unchanged = (new.where == old.where and new.max_days_old == old.max_days_old
                 and {t.lower() for t in new.title_variants} <= {t.lower() for t in old.title_variants})
    if unchanged:   # the model returned the same plan: widen mechanically so a retry is never wasted
        if old.max_days_old < 90:
            new.max_days_old = min(old.max_days_old * 3, 90)
            new.rationale = f"Fallback: widened the date window to {new.max_days_old} days."
        else:
            new.where = ""
            new.rationale = "Fallback: searched the whole country."
    return {"plan": new.model_dump(), "retry_count": attempt,
            "search_log": [f"Broadened search (attempt {attempt}): {new.rationale}"]}


# =============================================================================== Step 4: analysis
def prepare_analysis(state: dict) -> dict:
    """Pure code: dedupe, keep title-relevant postings, apply the cost cap, and record what we are knowingly doing."""
    plan = SearchPlan.model_validate(state["plan"])
    postings, _ = _to_postings(state.get("postings", []))
    unique, _ = dedupe(postings)
    relevant = [p for p in unique if is_title_relevant(p.title, plan.title_variants)]
    capped = relevant[: config.MAX_POSTINGS_ANALYSED]
    warnings, notes = [], []
    if len(relevant) > len(capped):
        warnings.append(f"{len(relevant)} relevant postings found; only the newest {len(capped)} were analysed by the LLM (cost cap).")
    if state.get("retry_count", 0) >= config.MAX_BROADEN_RETRIES and len(relevant) < config.MIN_RELEVANT_POSTINGS and plan.country:
        notes.append(f"Only {len(relevant)} relevant postings were found after {config.MAX_BROADEN_RETRIES} broadened searches "
                     f"(wanted {config.MIN_RELEVANT_POSTINGS}); the brief uses what was available.")
    return {"analysis_postings": [p.model_dump() for p in capped], "warnings": warnings, "notes": notes}


def fan_out(state: dict):
    """Split the postings into batches and run one analyze_batch worker per batch IN PARALLEL (Send API).
    With nothing to analyse we skip straight to the statistics step."""
    postings = state.get("analysis_postings", [])
    if not postings:
        return "compute_stats"
    size = config.BATCH_SIZE
    request = state["request"]
    return [
        Send("analyze_batch", {"batch": postings[i:i + size], "index": i // size,
                               "role": request["role"], "location": request.get("location", "")})
        for i in range(0, len(postings), size)
    ]


def _extract_facts(batch: list[dict], role: str, location: str, _round: int = 0) -> list:
    """Ask the LLM for the facts of one batch. If the provider says the request is too large (a per-request token
    limit, common on free tiers), split the batch in half and try each half, down to a single posting.

    The model is given SHORT numbers (1, 2, 3...), never the real posting ids: some job APIs use ids of 300+ characters,
    and a model that must copy those exactly will garble or cut them, which breaks its JSON. We map the numbers back."""
    lines = [f"[id={i}] title: {p['title']} | company: {p['company']} | text: {description_excerpt(p['description'], config.DESCRIPTION_CHARS)}"
             for i, p in enumerate(batch, start=1)]
    human = (f"Requested role: {role} in {location}\n\nThere are exactly {len(batch)} postings below, numbered 1 to {len(batch)}. "
             f"Return exactly {len(batch)} items, one for each number.\n\nPostings:\n" + "\n".join(lines))
    try:
        returned = get_client().structured(BatchFacts, [SystemMessage(prompts.ANALYZE_SYSTEM), HumanMessage(human)]).items
    except LLMRequestTooLarge:
        if len(batch) == 1:
            raise
        mid = len(batch) // 2
        return _extract_facts(batch[:mid], role, location, _round) + _extract_facts(batch[mid:], role, location, _round)
    real_id = {str(i): p["id"] for i, p in enumerate(batch, start=1)}
    mapped = []
    for item in returned:
        if item.posting_id in real_id:                          # unknown numbers (hallucinated) are dropped
            mapped.append(item.model_copy(update={"posting_id": real_id[item.posting_id]}))
    done = {m.posting_id for m in mapped}
    missing = [p for p in batch if p["id"] not in done]
    if missing and _round < 2:                                  # models sometimes answer for only a few: ask again for the rest
        mapped += _extract_facts(missing, role, location, _round + 1)
    return mapped


def analyze_batch(payload: dict) -> dict:
    """One worker. The LLM extracts per-posting facts (relevance, skills, pay period); code does all counting later.
    A failed batch degrades gracefully: its postings stay in the counts, just without skill data."""
    batch = payload["batch"]
    try:
        returned = _extract_facts(batch, payload["role"], payload["location"])
    except (LLMOutputError, LLMRequestTooLarge, LLMQuotaExceeded) as exc:
        return {"warnings": [f"Batch {payload['index']} failed after retries ({str(exc)[:250]}); "
                             f"its {len(batch)} postings are counted but have no skill data."]}
    valid = {p["id"] for p in batch}
    seen, items = set(), []
    for item in returned:
        if item.posting_id in valid and item.posting_id not in seen:   # drop hallucinated ids and repeats
            seen.add(item.posting_id)
            items.append(item.model_dump())
    update: dict = {"batch_facts": items}
    if len(items) < len(batch):
        update["warnings"] = [f"Batch {payload['index']}: the model returned facts for {len(items)} of {len(batch)} postings."]
    return update


def compute_stats_node(state: dict) -> dict:
    """The merge step. Combines every batch's facts and computes ALL numbers in code."""
    plan = SearchPlan.model_validate(state["plan"])
    postings, _ = _to_postings(state.get("postings", []))
    unique, _ = dedupe(postings)
    facts = {f["posting_id"]: PostingFacts.model_validate(f) for f in state.get("batch_facts", [])}
    relevant = select_relevant(unique, facts, plan.title_variants)
    stats = compute_stats(relevant=relevant, facts=facts, country=plan.country,
                          fetched=state.get("fetched_total", 0), after_dedupe=len(unique))
    update: dict = {"stats": stats.model_dump()}
    title_matches = [p for p in unique if is_title_relevant(p.title, plan.title_variants)]
    judged = [p for p in title_matches if p.id in facts]
    vetoed = [p for p in judged if not facts[p.id].is_relevant]
    if len(judged) >= 5 and len(vetoed) / len(judged) > 0.4:      # a model that rejects most title matches is suspect: say so
        update["warnings"] = [f"The model judged {len(vetoed)} of {len(judged)} title-matching postings to be a different role "
                              "and they were excluded; if that looks too strict, compare with postings.json and facts.json."]
    return update


# =============================================================================== Step 5: the brief
def _draft_problems(draft: BriefDraft, allowed: set[float]) -> dict[str, list[str]]:
    """Which parts of the LLM's text quote a number that is not in the statistics?"""
    texts = [("summary", draft.summary), ("outlook_reason", draft.outlook_reason)]
    texts += [(f"insight_{i}", ins.statement) for i, ins in enumerate(draft.insights)]
    problems = {}
    for label, text in texts:
        bad = unsupported_numbers(text, allowed)
        if bad:
            problems[label] = bad
    return problems


def _fmt_money(value: float | None, currency: str | None) -> str:
    return "n/a" if value is None else f"{currency or ''} {value:,.0f}".strip()


def _plain_summary(request: dict, stats: MarketStats) -> str:
    return (f"{stats.postings_relevant} relevant postings were found for {request['role']} in {request.get('location') or 'the market'}; "
            "see the insights for demand, pay and skills.")


def write_brief(state: dict) -> dict:
    """Generate the structured brief. The LLM writes prose and judgement; CODE attaches numbers, confidence tags
    and the salary band, and a number guard rejects any figure that is not in the statistics."""
    request = state["request"]
    stats = MarketStats.model_validate(state["stats"])
    plan = SearchPlan.model_validate(state["plan"])
    warnings = list(state.get("warnings", []))
    notes = list(state.get("notes", []))

    if stats.postings_relevant < config.MIN_FOR_OUTLOOK:
        brief = _brief_without_enough_data(state, stats, warnings, notes)
        return {"brief": brief.model_dump()}

    allowed = allowed_numbers(stats, [14, plan.max_days_old])
    scope = {"place_searched": plan.where or "the whole country", "days_searched": plan.max_days_old,
             "requested_location": request.get("location", ""),
             "search_was_widened": state.get("retry_count", 0) > 0}
    context = json.dumps({"request": request, "search_scope": scope, "statistics": stats.model_dump()})
    messages = [SystemMessage(prompts.BRIEF_SYSTEM), HumanMessage(context)]
    client = get_client()
    draft = client.structured(BriefDraft, messages)
    for _ in range(2):                                    # number guard with up to two corrective retries
        problems = _draft_problems(draft, allowed)
        if not problems:
            break
        messages_retry = messages + [HumanMessage(
            f"These figures are NOT in the statistics: {json.dumps(problems)}. Rewrite using only provided numbers.")]
        draft = client.structured(BriefDraft, messages_retry)

    problems = _draft_problems(draft, allowed)
    keep = []
    for i, ins in enumerate(draft.insights):
        if f"insight_{i}" in problems:
            warnings.append(f"Removed an insight that quoted an unsupported figure: {problems[f'insight_{i}']}")
        else:
            keep.append(ins)
    if not stats.top_skills:                              # no trustworthy skill ranking: do not keep skill claims either
        keep = [ins for ins in keep if ins.metric != "skills"]
    summary = draft.summary
    if "summary" in problems:
        warnings.append(f"Replaced the summary (unsupported figures {problems['summary']}) with a plain template.")
        summary = _plain_summary(request, stats)
    reason = draft.outlook_reason
    if "outlook_reason" in problems:
        warnings.append(f"Replaced the outlook reason (unsupported figures {problems['outlook_reason']}).")
        reason = f"Based on {stats.postings_relevant} relevant postings; see insights for the supporting numbers."

    insights = []
    for ins in keep:
        n = evidence_count(ins.metric, stats)
        low_coverage = ins.metric == "compensation" and stats.salary_disclosure_share < config.MIN_DISCLOSURE_FOR_HIGH_PAY
        insights.append(Insight(statement=ins.statement, metric=ins.metric,
                                confidence=confidence_for(n, low_coverage=low_coverage), postings_behind=n))
    if not insights:
        insights.append(_demand_insight(stats))

    title = draft.suggested_title
    known = stats.top_titles + plan.title_variants
    if not is_title_relevant(title, known):               # keep the title grounded in real postings
        title = stats.top_titles[0] if stats.top_titles else request["role"]
    title = choose_title(title, request["role"], request.get("seniority"))     # never a narrower, more senior title than asked
    brief = MarketBrief(
        request=HiringRequest.model_validate(request), summary=summary, insights=insights,
        recommendations=_recommendations(title, stats),
        hiring_outlook=HiringOutlook(label=draft.outlook, reason=reason),
        stats=stats, run_notes=_run_notes(state, stats, warnings, notes),
    )
    return {"brief": brief.model_dump()}


def _demand_insight(stats: MarketStats) -> Insight:
    return Insight(statement=f"{stats.postings_relevant} relevant postings were found.", metric="demand",
                   confidence=confidence_for(stats.postings_relevant), postings_behind=stats.postings_relevant)


def _recommendations(title: str, stats: MarketStats) -> Recommendations:
    band = None
    if stats.salary_n >= 5 and stats.salary_p25 is not None:
        band = SalaryBand(low=stats.salary_p25, high=stats.salary_p75, currency=stats.currency or "",
                          basis=f"middle 50% of {stats.salary_n} employer-disclosed annual salaries")
    return Recommendations(suggested_title=title, salary_band=band,
                           lead_skills=[s.skill for s in stats.top_skills[:5]])


def _run_notes(state: dict, stats: MarketStats, warnings: list[str], notes: list[str]) -> RunNotes:
    request = state["request"]
    assumptions = list(notes)
    if state.get("retry_count", 0) > 0 and state.get("plan"):
        plan = state["plan"]
        assumptions.append(f"The search was broadened to get enough postings: it ended up covering "
                           f"'{plan.get('where') or 'the whole country'}' over the last {plan.get('max_days_old')} days, "
                           "so the figures describe that wider search, not only the originally requested place and period.")
    if stats.currency:
        assumptions.append(f"Pay is shown in {stats.currency}, the local currency of the searched market, as annual figures. "
                           "Pay that a data source only estimates is excluded; only employer-disclosed pay is used.")
        wanted = (request.get("currency") or "").upper()
        if wanted and wanted != stats.currency:
            assumptions.append(f"Requested currency {wanted} was NOT applied: no exchange-rate source is used.")
    if stats.salary_corrected:
        assumptions.append(f"{stats.salary_corrected} salaries looked monthly/hourly and were converted to annual.")
    if stats.salary_dropped:
        assumptions.append(f"{stats.salary_dropped} implausible salaries were dropped.")
    return RunNotes(
        questions_asked=[QA.model_validate(q) for q in state.get("clarifications", [])],
        postings_analysed=stats.postings_relevant,
        search_attempts=list(state.get("search_log", [])),
        assumptions=assumptions, warnings=warnings,
    )


def _brief_without_enough_data(state: dict, stats: MarketStats, warnings: list[str], notes: list[str]) -> MarketBrief:
    """Too few postings to say anything responsible: a deterministic brief, no LLM, no invented outlook."""
    request = state["request"]
    n = stats.postings_relevant
    warnings = warnings + [f"Only {n} relevant postings; fewer than the {config.MIN_FOR_OUTLOOK} needed for an outlook."]
    return MarketBrief(
        request=HiringRequest.model_validate(request),
        summary=(f"Only {n} relevant postings were found for {request['role']} in {request.get('location') or 'the requested area'}, "
                 "which is too few to describe the market reliably. Treat anything below as directional only."),
        insights=[_demand_insight(stats)],
        recommendations=Recommendations(suggested_title=(stats.top_titles[0] if stats.top_titles else request["role"]),
                                        salary_band=None, lead_skills=[s.skill for s in stats.top_skills[:5]]),
        hiring_outlook=HiringOutlook(label="Insufficient data", reason="Too few relevant postings to judge difficulty."),
        stats=stats, run_notes=_run_notes(state, stats, warnings, notes),
    )
