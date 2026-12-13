# Sample runs

Generate these with real API keys (do not hand-write or fake them; the agent's real behaviour is the point):

```bash
python -m scout.cli "Data Analyst, Bangalore" --save samples/clear-data-analyst-bangalore
python -m scout.cli "Engineer, Texas"          --save samples/ambiguous-engineer-texas
```

Each folder gets `brief.json`, `brief.md`, `questions.md` (the questions the agent asked and your answers, if any) and `postings.json` (the raw postings behind every number, so you can recompute a median by hand).
