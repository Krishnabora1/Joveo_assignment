"""Typed LangGraph state schemas for the main workflow and parallel Send() batches."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from talent_scout.schemas import (
    BatchAnalysisOutput,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketStats,
    QAItem,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    """Main graph state shared across all nodes in the Talent Market Scout graph.

    Every field has a single clear responsibility so the state flow can be
    inspected and explained field-by-field.
    """

    # --- Intake & User Context ---
    raw_request: str  # Original user input string (e.g., "Engineer, Texas")
    user_id: str  # User ID for long-term Store preference lookup/persistence
    hiring_request: HiringRequest  # Structured/parsed intake fields
    require_plan_approval: bool  # Optional 2nd HITL pause before fetching postings

    # --- Step 2: Clarification (HITL) ---
    is_clear: bool  # Routing flag: True skips pause, False triggers interrupt()
    ambiguity_reason: str  # Why the request was deemed clear or ambiguous
    clarifying_questions: list[str]  # 1-3 targeted questions shown during pause
    clarifying_qa: list[QAItem]  # Questions paired with user answers after resume

    # --- Step 3: Search Planning & Tool Calling ---
    search_plan: SearchPlan  # Current search plan (titles, location, country, days)
    search_retries: int  # Broadening retry counter (capped at max_search_retries=2)
    raw_postings: Annotated[list[JobPosting], operator.add]  # Accumulated tool outputs
    deduped_postings: list[JobPosting]  # Deduplicated postings across all fetches
    api_errors: Annotated[list[str], operator.add]  # Non-fatal API/tool errors logged
    data_sources_used: list[str]  # Upstream job sources that returned data

    # --- Step 4: Parallel Batch Analysis (Send API) ---
    batch_analyses: Annotated[list[BatchAnalysisOutput], operator.add]  # Merged Send results
    market_stats: MarketStats  # Deterministic grounded stats + merged skill counts

    # --- Step 5: Final Deliverable ---
    market_brief: MarketBrief  # Final Pydantic brief
    brief_markdown: str  # Rendered Markdown brief
    brief_json: str  # Pretty-printed JSON brief

    # --- Execution Trace ---
    step_log: Annotated[list[str], operator.add]  # Human-readable trace of nodes run


class BatchInputState(TypedDict):
    """Payload sent to each parallel `analyse_batch` worker via LangGraph Send()."""

    batch_index: int
    target_role: str
    target_location: str
    postings: list[dict[str, Any]]
