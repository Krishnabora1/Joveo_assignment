"""Unit tests for schemas, salary normalization, deduplication, stats, and formatters."""

from __future__ import annotations

from talent_scout.config import confidence_for_count
from talent_scout.formatters import brief_to_json, brief_to_markdown
from talent_scout.schemas import (
    BatchAnalysisOutput,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketInsight,
    PostingSkillsItem,
    Recommendations,
    RunNotes,
)
from talent_scout.tools.jobs_api import (
    canonicalize_skill,
    compute_market_stats,
    deduplicate_postings,
    _normalize_salary_values,
    _parse_remotive_salary,
)


def test_salary_normalization_hourly_and_annual() -> None:
    lo, hi, period, mid = _normalize_salary_values(50.0, 60.0, "USD")
    assert period == "hourly"
    assert lo == 50.0 and hi == 60.0
    assert mid == 55.0 * 2080.0

    lo2, hi2, period2, mid2 = _normalize_salary_values(100000.0, 120000.0, "USD")
    assert period2 == "annual"
    assert mid2 == 110000.0


def test_parse_remotive_salary_variants() -> None:
    lo, hi, cur, period = _parse_remotive_salary("$90k - $120k / year")
    assert (lo, hi, cur, period) == (90000.0, 120000.0, "USD", "annual")

    lo2, hi2, cur2, period2 = _parse_remotive_salary("£60,000 - £75,000")
    assert (lo2, hi2, cur2) == (60000.0, 75000.0, "GBP")

    lo3, hi3, cur3, period3 = _parse_remotive_salary("$45/hr")
    assert (lo3, hi3, cur3, period3) == (45.0, 45.0, "USD", "hourly")


def test_deduplication_prefers_salary_record() -> None:
    p1 = JobPosting(
        id="adzuna:1",
        source="adzuna",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        description="Short desc",
    )
    p2 = JobPosting(
        id="adzuna:2",
        source="adzuna",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore, India",
        annual_salary_mid=1200000.0,
        salary_currency="INR",
        description="Richer desc with salary",
    )
    deduped = deduplicate_postings([p1, p2])
    assert len(deduped) == 1
    assert deduped[0].id == "adzuna:2"


def test_compute_market_stats_counts_skills_once_per_posting() -> None:
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("js") == "JavaScript"

    postings = [
        JobPosting(
            id="p1",
            source="adzuna",
            title="Data Analyst",
            company="Alpha",
            location="Bangalore",
            age_days=3,
            annual_salary_mid=1000000.0,
            salary_currency="INR",
        ),
        JobPosting(
            id="p2",
            source="adzuna",
            title="Data Analyst",
            company="Alpha",
            location="Bangalore",
            age_days=10,
            annual_salary_mid=1400000.0,
            salary_currency="INR",
        ),
        JobPosting(
            id="p3",
            source="adzuna",
            title="Senior Data Analyst",
            company="Beta",
            location="Bangalore",
            age_days=20,
            annual_salary_mid=None,
            salary_currency="INR",
        ),
    ]
    batches = [
        BatchAnalysisOutput(
            postings=[
                PostingSkillsItem(posting_id="p1", relevant=True, skills=["SQL", "Postgres", "PostgreSQL"]),
                PostingSkillsItem(posting_id="p2", relevant=True, skills=["SQL", "Python"]),
                PostingSkillsItem(posting_id="p3", relevant=True, skills=["Python", "Tableau"]),
            ]
        )
    ]

    stats = compute_market_stats(total_fetched=4, postings=postings, batch_analyses=batches, target_currency="INR")
    assert stats.relevant_count == 3
    assert stats.salary_disclosed_count == 2
    assert stats.salary_median == 1200000.0
    skill_counts = {s.skill: s.posting_count for s in stats.top_skills}
    # Postgres + PostgreSQL in p1 must merge and count once for p1
    assert skill_counts["PostgreSQL"] == 1
    assert skill_counts["SQL"] == 2
    assert skill_counts["Python"] == 2


def test_confidence_thresholds_and_formatters() -> None:
    assert confidence_for_count(20) == "High"
    assert confidence_for_count(10) == "Medium"
    assert confidence_for_count(3) == "Low"

    stats = compute_market_stats(total_fetched=0, postings=[], batch_analyses=[], target_currency="USD")
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary="Test summary.",
        insights=[
            MarketInsight(
                category="demand",
                finding="Sample insight.",
                confidence="Low",
                supporting_postings=2,
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band="USD 50,000 - 70,000",
            top_skills_to_lead=["SQL", "Python"],
            posting_strategy_note="Disclose pay band.",
        ),
        hiring_outlook=HiringOutlook(rating="Competitive", reason="Active market."),
        run_notes=RunNotes(
            postings_fetched=0,
            postings_deduped=0,
            postings_analysed=0,
            search_retries=0,
        ),
        stats=stats,
    )
    md = brief_to_markdown(brief)
    js = brief_to_json(brief)
    assert "# Talent Market Brief: Data Analyst — Bangalore" in md
    assert '"rating": "Competitive"' in js
