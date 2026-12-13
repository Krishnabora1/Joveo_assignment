"""Pydantic v2 models for inputs, intermediate outputs, and the final MarketBrief."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field


def _coerce_null_str(val: Any) -> Any:
    """Normalize literal null-like strings from free LLMs (e.g. 'None', 'null') to None."""
    if isinstance(val, str) and val.strip().lower() in {"", "none", "null", "n/a", "na", "unspecified"}:
        return None
    return val


OptionalCleanStr = Annotated[str | None, BeforeValidator(_coerce_null_str)]


WorkMode = Literal["remote", "onsite", "hybrid", "any"]
ConfidenceTag = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


class HiringRequest(BaseModel):
    """Normalized intake representation of a hiring request."""

    raw_request: str = Field(description="Original user hiring request text")
    role: str = Field(default="", description="Target job title or role")
    location: str = Field(default="", description="Target city, state, country, or Remote")
    seniority: OptionalCleanStr = Field(default=None, description="Optional seniority level")
    work_mode: WorkMode = Field(default="any", description="Remote, onsite, hybrid, or any")
    currency: OptionalCleanStr = Field(default=None, description="Preferred salary display currency")
    user_id: str = Field(default="default", description="User identifier for long-term Store")


class ClarificationAssessment(BaseModel):
    """LLM assessment of whether the hiring request is specific enough to search."""

    parsed_role: str = Field(description="Extracted role title from the request")
    parsed_location: str = Field(description="Extracted location string from the request")
    country_code: str = Field(
        default="us",
        description="2-letter lowercase ISO country code inferred from location (e.g. 'us', 'in', 'gb')",
    )
    parsed_seniority: OptionalCleanStr = Field(default=None, description="Extracted seniority if stated")
    parsed_work_mode: WorkMode = Field(default="any", description="Extracted work mode if stated")
    parsed_currency: OptionalCleanStr = Field(
        default=None, description="3-letter currency code if stated or implied by country"
    )
    is_clear: bool = Field(
        description=(
            "True if both role specialty and geographic scope are clear enough to search; "
            "False if vague (e.g., generic 'Engineer' or broad state like 'Texas' without clarity)."
        )
    )
    ambiguity_reason: str = Field(description="Short explanation of why clear or ambiguous")
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True",
    )


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling Jobs API tools."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=5,
        description="Job title search queries ordered from most specific to broader",
    )
    location_query: str = Field(description="Location query string for the Jobs API")
    country_code: str = Field(
        default="us", description="2-letter lowercase country code for Adzuna (e.g., us, in, gb)"
    )
    date_range_days: int = Field(default=30, ge=1, le=180, description="Target posting recency window")
    target_postings: int = Field(default=50, ge=5, le=250, description="Desired posting count")
    broadening_notes: str = Field(
        default="", description="Explanation of how this plan was broadened on retry"
    )


class JobPosting(BaseModel):
    """Canonical normalized job posting across any upstream Jobs API."""

    id: str
    source: str = Field(description="Upstream source, e.g. 'adzuna' or 'remotive'")
    title: str
    company: str = Field(default="Unknown")
    location: str = Field(default="Unknown")
    created_at: str | None = None
    age_days: int | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str = Field(default="USD")
    salary_period: Literal["annual", "hourly", "monthly", "daily", "unknown"] = "unknown"
    salary_is_predicted: bool = False
    annual_salary_mid: float | None = Field(
        default=None,
        description="Normalized annual midpoint salary in posting currency",
    )
    description: str = Field(default="")
    url: str = Field(default="")
    dedupe_key: str = Field(default="")


class PostingSkillsItem(BaseModel):
    """Skills and relevance extracted for a single posting."""

    posting_id: str = Field(description="Exact id of the job posting")
    relevant: bool = Field(
        default=True,
        description="Whether this posting genuinely matches the target role",
    )
    skills: list[str] = Field(
        default_factory=list,
        description=(
            "Canonical skill names mentioned in this posting, deduplicated per posting, "
            "with variants merged (e.g. 'PostgreSQL' not 'Postgres', 'Python' not 'Python 3')."
        ),
    )
    seniority: OptionalCleanStr = Field(default=None, description="Inferred seniority level if clear")


class BatchAnalysisOutput(BaseModel):
    """Structured LLM output for one batch of job postings."""

    postings: list[PostingSkillsItem] = Field(default_factory=list)
    qualitative_notes: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Notable market themes observed in this batch",
    )


class EmployerCount(BaseModel):
    """Top hiring employer count."""

    company: str
    posting_count: int


class SkillCount(BaseModel):
    """Skill demand count (each skill counted at most once per posting)."""

    skill: str
    posting_count: int
    share_pct: float


class MarketStats(BaseModel):
    """Deterministic metrics computed directly from deduplicated postings."""

    total_fetched: int
    total_deduped: int
    relevant_count: int
    recency_summary: str
    recent_7d_count: int = 0
    recent_30d_count: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    salary_disclosed_count: int = 0
    salary_disclosure_rate_pct: float = 0.0
    salary_currency: str = "USD"
    salary_period: str = "annual"
    salary_median: float | None = None
    salary_p25: float | None = None
    salary_p75: float | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    top_skills: list[SkillCount] = Field(default_factory=list)


class MarketInsight(BaseModel):
    """Evidence-backed market insight with explicit confidence tag."""

    category: Literal["demand", "compensation", "skills", "competition"]
    finding: str = Field(description="Concrete, specific finding referencing real numbers")
    confidence: ConfidenceTag
    supporting_postings: int = Field(
        ge=0, description="Exact count of postings backing this insight"
    )


class Recommendations(BaseModel):
    """Actionable recommendations for the Customer Success Manager and client."""

    suggested_job_title: str
    salary_band: str = Field(description="Recommended pay band with currency and period")
    top_skills_to_lead: list[str] = Field(min_length=1, max_length=8)
    posting_strategy_note: str


class HiringOutlook(BaseModel):
    """Single overall market difficulty rating with a one-line justification."""

    rating: OutlookRating
    reason: str = Field(description="Concise one-line explanation backed by the data")


class QAItem(BaseModel):
    """Clarifying question asked and user's answer."""

    question: str
    answer: str


class RunNotes(BaseModel):
    """Audit trail of the run for full transparency."""

    clarifying_qa: list[QAItem] = Field(default_factory=list)
    postings_fetched: int
    postings_deduped: int
    postings_analysed: int
    search_retries: int
    data_sources: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class BriefNarrative(BaseModel):
    """Structured LLM-generated portion of the MarketBrief."""

    summary: str = Field(description="2-3 sentence executive summary for this role and location")
    insights: list[MarketInsight] = Field(min_length=3, max_length=8)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Complete deliverable Market Brief (JSON + Markdown source of truth)."""

    role: str
    location: str
    summary: str
    insights: list[MarketInsight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: MarketStats
