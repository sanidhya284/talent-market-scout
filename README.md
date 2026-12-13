# Talent Market Scout

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request such as
`"Data Analyst, Bangalore"` into an evidence-backed **talent market brief**: how many jobs are open, what they pay,
which skills employers ask for, and how hard the role is likely to be to hire.

The agent asks the user for anything it needs, fetches real postings from the Adzuna API with a model-driven tool,
analyses them in parallel batches, and writes a structured brief (JSON + Markdown). **Every number in the brief is
computed by code from the postings**; the LLM only judges and writes.

## How it works

```
START -> intake -> assess_request --(clear?)--> plan_search -> approve_plan -> fetch_postings
                        ^    no |                                               |   ^
                        |       v                                  enough? yes  |   | no, retries left (max 2)
                        +--- clarify   (PAUSE: interrupt)                       v   |
                                                                  prepare_analysis  broaden_search
                                                                        |
                                              Send x N batches -> analyze_batch (parallel workers)
                                                                        |
                                                            compute_stats -> write_brief -> END
```

| Step | Node | Who decides |
|---|---|---|
| Intake | `intake` | code |
| Clear? | `assess_request` + `route_after_assess` | LLM judges (structured output), **graph routes** |
| Pause | `clarify` calls `interrupt()` | the user answers; resumes with `Command(resume=...)` |
| Plan | `plan_search` (+ optional `approve_plan` pause) | LLM, validated by Pydantic |
| Fetch | `fetch_postings` | the model **chooses the tool calls**; code runs them, dedupes, enforces a call budget |
| Enough? | `route_after_fetch` | **graph routes**: broaden (max 2) or continue |
| Analyse | `prepare_analysis` -> `analyze_batch` (via `Send`) -> `compute_stats` | LLM extracts per-posting facts; **code counts** |
| Brief | `write_brief` | LLM writes prose; code adds numbers, confidence tags, salary band |

### State (`scout/state.py`)
A `TypedDict` with JSON-friendly values. Fields that several nodes or parallel workers write to
(`clarifications`, `batch_facts`, `search_log`, `notes`, `warnings`) use an `operator.add` reducer so updates are
appended. Everything else is overwritten by the node that owns it.

### Human-in-the-loop
`clarify` calls `interrupt({...questions...})`. LangGraph saves the state in the **checkpointer** (`MemorySaver`) under
the run's `thread_id` and returns control to the caller. The caller resumes with `graph.invoke(Command(resume=answers), same_config)`.
On resume the node re-runs from its first line and `interrupt()` returns the answers, so nothing with side effects sits above it.
A vague or blank answer is recorded and the agent proceeds with a stated assumption after at most 2 question rounds
(it never loops forever). A second, optional pause (`--approve-plan`) lets the user approve or edit the search plan.

### Where the numbers come from
`scout/processing.py` is pure code with unit tests: dedupe, title relevance, salary normalisation (employer-disclosed
pay only, monthly/hourly values converted to annual, implausible values dropped), skill-variant merging (counted once per
posting), percentiles, recency, employer counts. A **number guard** extracts every figure from the LLM's prose and checks
it against those statistics; unsupported figures trigger a corrective retry, and if they persist the offending insight
is removed and a warning recorded.

### Confidence tags
Set by code from the number of postings behind the claim:
**High** >= 30, **Medium** 10-29, **Low** < 10. Rationale: with fewer than ~10 postings a median or a share swings
wildly with one posting; around 30 it becomes stable enough to share. Pay claims are capped at **Medium** when fewer
than 25% of postings disclose pay (employers who disclose may differ from those who don't). Thresholds are in `scout/config.py`.

### Hiring outlook
`Favourable / Competitive / Hard to fill`, chosen by the LLM against a rubric using only the computed statistics.
**Deviation from the brief:** with fewer than 5 relevant postings the agent returns `Insufficient data` instead of
guessing one of the three labels. Job postings measure demand only, so the outlook is a proxy (see limitations).

## Setup

Requires Python 3.10+ (developed and tested on 3.13).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install langchain-google-genai      # OR langchain-anthropic OR langchain-openai (match LLM_MODEL)
cp .env.example .env                    # then fill in the keys
```

1. Jobs API. Default: JSearch via OpenWeb Ninja (`JOBS_PROVIDER=jsearch`, key in `JSEARCH_API_KEY`). Its free plan is a
   small monthly request quota (one request = one page of about 10 postings), so the response cache matters: a full run
   uses up to 10 requests. Adzuna is also supported (`JOBS_PROVIDER=adzuna`, `ADZUNA_APP_ID`/`ADZUNA_APP_KEY`); check your
   plan limits on its dashboard. Another provider is one class in `scout/providers.py` (see "Switching the jobs API").
2. An LLM key for one provider and a matching `LLM_MODEL` in `provider:model` form (see `.env.example`).
   Model names change often, so look up a current one in your provider's console. Gemini keys created in Google AI
   Studio have a free tier.
3. Check your LLM setup before the first real run (a few tiny LLM calls, no jobs-API calls):
   `python -m scout.check`

## Run

```bash
python -m scout.cli "Data Analyst, Bangalore"                 # clear request: runs straight through
python -m scout.cli "Engineer, Texas"                         # ambiguous: pauses and asks 1-3 questions in the terminal
python -m scout.cli "Data Analyst, Bangalore" --approve-plan  # also pauses to approve/edit the search plan
python -m scout.cli "Engineer, Texas" --save samples/ambiguous-engineer-texas   # write brief.json, brief.md, questions.md
```

## Switching the jobs API and the response cache
The graph never talks to a specific API. `scout/tools.py` (the LangChain tool the model sees) calls
`providers.get_provider().search(...)`, and `scout/providers.py` holds one class per API (`JSearchProvider`, `AdzunaProvider`).
Every provider converts pay to annual figures and drops pay in a different currency from the market's, so the analysis code sees one shape.
JSearch pay is only what the posting states; in India most postings state none, and the brief then says so instead of guessing.
To use another API, add a class with the same `search` method that returns postings shaped like `scout.schemas.Posting`,
register it in `_PROVIDERS`, and set `JOBS_PROVIDER` in `.env`.

Successful API responses are cached on disk (`.cache/jobs`, 24 hours, keys contain no credentials) so reruns and demos
do not spend API calls. Set `JOBS_CACHE_DIR=` (empty) to disable it.

## Tests

```bash
pytest -q
```
The tests run the **real graph** against a scripted fake LLM and a fake jobs API (no keys, no network): clear path,
pause and resume on the same thread, vague answers, the broaden-at-most-twice loop, more than 200 postings in batches,
API failures, an unsupported location, a failed batch, the number guard, the response cache, and the LLM retry/fallback wrapper.
They check the agent's *logic*; they cannot check how a real model behaves. The sample runs below do that.

## Sample runs

`samples/` is generated by running the commands above with real keys (see `samples/README.md`).

## Project layout

```
scout/graph.py        the StateGraph wiring (start here)
scout/state.py        typed state with reducers
scout/nodes.py        node functions and the two routing functions
scout/processing.py   pure-code stats, salary and skill logic, number guard
scout/tools.py        the jobs API as a LangChain @tool the model can call
scout/providers.py    one class per jobs API (Adzuna), HTTP retries with backoff
scout/cache.py        on-disk cache of API responses
scout/check.py        smoke test for your LLM (structured output + tool calling)
scout/schemas.py      Pydantic models for input, LLM output and the brief
scout/llm.py          model wrapper: structured output with retry + fallback model
scout/prompts.py      all prompts
scout/render.py       brief -> Markdown
scout/cli.py          terminal interface, handles the pauses
tests/                offline tests with fakes
```

## Known limitations

- **Adzuna returns truncated descriptions**, so skills come only from the text available; skill shares are lower bounds.
- **Only employer-disclosed pay is used** (Adzuna's predicted salaries are excluded). Disclosure is often low and may be biased.
  Pay is in the market's local currency; **no currency conversion** is done.
- **The outlook is a proxy.** Postings show demand, not talent supply or time-to-hire.
- Title relevance is a heuristic (plus an LLM check): unusual titles can be missed or wrongly matched.
- Dedupe is conservative, so some cross-listed duplicates may remain; the same city spelled differently is not merged.
- The number guard checks **figures**, not wording: a sentence like "most employers..." is not verified.
- `MemorySaver` is in memory: a paused run is lost if the process exits. Use a persistent checkpointer to survive restarts.
- No web UI and no long-term memory store in this version.
- Salary plausibility ranges are tuned for India, US and UK only; other markets use a wide default range.


## Pay data
JSearch's structured pay fields are often empty, so when they are, `scout/pay_text.py` reads an explicit pay range from the ad text
(for example "$163,500 - $190,500", "$50-$60 per hour", "12-18 LPA"). It only accepts the market's own currency and skips anything
ambiguous. Each posting records `salary_source` (`structured`, `ad_text` or none) and keeps the provider's raw pay fields in `raw_pay`.
