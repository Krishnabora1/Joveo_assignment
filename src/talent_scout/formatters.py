"""Formatters to render MarketBrief as readable Markdown and pretty JSON."""

from __future__ import annotations

from talent_scout.schemas import MarketBrief


def format_salary(amount: float | None, currency: str) -> str:
    """Format an annual salary figure with currency code."""
    if amount is None:
        return "N/A"
    return f"{currency} {amount:,.0f}"


def brief_to_json(brief: MarketBrief) -> str:
    """Serialize MarketBrief to indented JSON."""
    return brief.model_dump_json(indent=2)


def brief_to_markdown(brief: MarketBrief) -> str:
    """Render a client-ready Markdown Talent Market Brief."""
    st = brief.stats
    cur = st.salary_currency
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.rating}` — {brief.hiring_outlook.reason}",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Market Snapshot (Grounded Metrics)",
        f"- **Postings Analysed:** {st.relevant_count} relevant (from {st.total_deduped} deduplicated / {st.total_fetched} fetched)",
        f"- **Recency:** {st.recency_summary}",
        f"- **Pay Transparency:** {st.salary_disclosed_count}/{st.relevant_count} postings ({st.salary_disclosure_rate_pct:.1f}%) disclose pay",
    ]

    if st.salary_median is not None:
        lines.extend([
            f"- **Annual Compensation ({cur}, normalized):** "
            f"Median **{format_salary(st.salary_median, cur)}** | "
            f"Middle 50% (P25–P75): {format_salary(st.salary_p25, cur)} – {format_salary(st.salary_p75, cur)} | "
            f"Range: {format_salary(st.salary_min, cur)} – {format_salary(st.salary_max, cur)}",
        ])
    else:
        lines.append(f"- **Annual Compensation ({cur}):** Insufficient disclosed salary data in fetched postings")

    if st.top_employers:
        emp_str = ", ".join(f"{e.company} ({e.posting_count})" for e in st.top_employers[:5])
        lines.append(f"- **Top Hiring Employers:** {emp_str}")

    if st.top_skills:
        lines.extend(["", "## Most-Requested Skills (Counted Once Per Posting)"])
        lines.append("| Skill | Postings | Share |")
        lines.append("|---|---:|---:|")
        for sk in st.top_skills[:10]:
            lines.append(f"| {sk.skill} | {sk.posting_count} | {sk.share_pct:.1f}% |")

    lines.extend(["", "## Key Insights"])
    for ins in brief.insights:
        lines.append(
            f"- **[{ins.confidence} Confidence · {ins.supporting_postings} postings · {ins.category.title()}]** "
            f"{ins.finding}"
        )

    rec = brief.recommendations
    lines.extend([
        "",
        "## Recommendations for Client",
        f"- **Suggested Job Title:** {rec.suggested_job_title}",
        f"- **Target Salary Band:** {rec.salary_band}",
        f"- **Top Skills to Lead With:** {', '.join(rec.top_skills_to_lead)}",
        f"- **Posting Strategy:** {rec.posting_strategy_note}",
    ])

    rn = brief.run_notes
    lines.extend(["", "## Run Notes & Audit Trail"])
    lines.append(f"- **Data Sources:** {', '.join(rn.data_sources) if rn.data_sources else 'None'}")
    lines.append(
        f"- **Pipeline Counts:** {rn.postings_fetched} fetched → {rn.postings_deduped} deduplicated → "
        f"{rn.postings_analysed} analysed (search retries: {rn.search_retries})"
    )
    if rn.clarifying_qa:
        lines.append("- **Clarifying Questions & Answers:**")
        for qa in rn.clarifying_qa:
            lines.append(f"  - *Q:* {qa.question} → *A:* {qa.answer}")
    else:
        lines.append("- **Clarifying Questions:** None needed (request was sufficiently specific)")

    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")

    if rn.limitations:
        lines.append("- **Limitations / Edge Cases Noted:**")
        for lim in rn.limitations:
            lines.append(f"  - {lim}")

    return "\n".join(lines) + "\n"
