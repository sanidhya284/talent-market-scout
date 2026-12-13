"""Debug ONE analysis batch on postings you already saved. Uses no jobs-API calls (only a little LLM quota).

    python -m scout.check_batch .cache/jobs/last_run_postings_full.json         # first batch of the last run
    python -m scout.check_batch .cache/jobs/last_run_postings_full.json 3 5     # 5 postings starting at index 3

It turns on full LLM error printing, runs the same step the agent runs for each batch, and shows what the model
returned for each posting, or exactly why it failed."""
from __future__ import annotations

import json
import sys

from scout import config
from scout.nodes import _extract_facts


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    start = int(argv[1]) if len(argv) > 1 else 0
    size = int(argv[2]) if len(argv) > 2 else config.BATCH_SIZE
    postings = json.loads(open(argv[0], encoding="utf-8").read())[start:start + size]
    if not postings:
        print("No postings in that range.")
        return 2
    config.LLM_DEBUG = True
    print(f"Model: {config.LLM_MODEL}   postings: {len(postings)}   chars per description: {config.DESCRIPTION_CHARS}\n")
    try:
        items = _extract_facts(postings, "Data Analyst", "Bangalore")
    except Exception as exc:
        print(f"\nFAILED: {type(exc).__name__}: {exc}")
        return 1
    by_id = {p["id"]: p for p in postings}
    for item in items:
        title = by_id.get(item.posting_id, {}).get("title", "?")
        print(f"- {title[:50]:50} relevant={item.is_relevant} period={item.salary_period} skills={item.skills}")
    print(f"\nOK: {len(items)} of {len(postings)} postings returned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
