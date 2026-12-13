"""Turn the MarketBrief into readable Markdown. The JSON is the source of truth; this is just presentation."""
from scout.schemas import MarketBrief


def _money(value: float | None, currency: str | None) -> str:
    return "n/a" if value is None else f"{currency or ''} {value:,.0f}".strip()


def to_markdown(brief: MarketBrief) -> str:
    r, s = brief.request, brief.stats
    place = r.location or "unspecified location"
    out = [f"# Talent Market Brief: {r.role}, {place}", ""]
    out += [f"**Hiring outlook: {brief.hiring_outlook.label}** - {brief.hiring_outlook.reason}", ""]
    out += ["## Summary", brief.summary, ""]

    out += ["## Insights", "", "| # | Insight | Confidence | Postings behind it |", "|---|---|---|---|"]
    for i, ins in enumerate(brief.insights, 1):
        out.append(f"| {i} | {ins.statement} | {ins.confidence} | {ins.postings_behind} |")
    out.append("")

    rec = brief.recommendations
    out += ["## Recommendations", f"- **Suggested job title:** {rec.suggested_title}"]
    if rec.salary_band:
        b = rec.salary_band
        out.append(f"- **Suggested salary band:** {_money(b.low, b.currency)} to {_money(b.high, b.currency)} per {b.period} ({b.basis})")
    else:
        out.append("- **Suggested salary band:** not given - too few employer-disclosed salaries")
    out.append("- **Lead the job description with:** " + (", ".join(rec.lead_skills) or "not enough skill data"))
    out.append("")

    out += ["## The numbers behind it (computed from postings, not written by the model)"]
    out.append(f"- Postings: {s.postings_fetched} fetched, {s.postings_after_dedupe} after removing duplicates, "
               f"{s.postings_relevant} relevant")
    if s.median_age_days is not None:
        out.append(f"- Recency: median age {s.median_age_days} days; {s.share_posted_last_14_days:.0%} posted in the last 14 days "
                   f"(of {s.dated_postings} dated postings)")
    if s.salary_median is not None:
        out.append(f"- Pay (employer-disclosed, annual, {s.currency}): median {_money(s.salary_median, s.currency)}, "
                   f"middle 50% {_money(s.salary_p25, s.currency)} to {_money(s.salary_p75, s.currency)}, "
                   f"n={s.salary_n}; {s.salary_disclosure_share:.0%} of relevant postings disclose pay")
    else:
        out.append(f"- Pay: no usable employer-disclosed salaries ({s.salary_disclosure_share:.0%} of relevant postings disclose pay)")
    if s.employers_n:
        out.append(f"- Employers posting: {s.employers_n} distinct")
    if s.top_employers:
        out.append("- Top employers: " + ", ".join(f"{e.name} ({e.postings})" for e in s.top_employers[:5]))
    if s.top_skills:
        out += ["", "| Skill | Postings | Share |", "|---|---|---|"]
        out += [f"| {k.skill} | {k.postings} | {k.share:.0%} |" for k in s.top_skills[:10]]
        out.append(f"\n_Skill shares are out of the {s.skills_n} postings with skill data; each posting counts once per skill._")
    out.append("")

    n = brief.run_notes
    out += ["## Run notes"]
    if n.questions_asked:
        out.append("**Questions asked and answers given**")
        out += [f"- Q: {qa.question}  \n  A: {qa.answer}" for qa in n.questions_asked]
    else:
        out.append("**Questions asked:** none (the request was clear)")
    out.append(f"\n**Postings analysed:** {n.postings_analysed}")
    if n.search_attempts:
        out += ["", "**What the agent did**"] + [f"- {x}" for x in n.search_attempts]
    if n.assumptions:
        out += ["", "**Assumptions**"] + [f"- {x}" for x in n.assumptions]
    if n.warnings:
        out += ["", "**Warnings**"] + [f"- {x}" for x in n.warnings]
    return "\n".join(out) + "\n"
