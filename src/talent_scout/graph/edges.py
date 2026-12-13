"""Conditional edge routing functions for the Talent Market Scout graph."""

from __future__ import annotations

from typing import Literal

from langgraph.types import Send

from talent_scout.config import get_settings
from talent_scout.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Decision 1: Pause for user clarification if ambiguous, otherwise plan search."""
    if state.get("is_clear", False):
        return "plan_search"
    return "clarify"


def route_after_fetch(state: ScoutState) -> Literal["broaden_search", "dispatch_analysis"]:
    """Decision 2: Broaden & retry (max 2 times) if too few postings, else analyse."""
    cfg = get_settings()
    deduped = state.get("deduped_postings", [])
    retries = state.get("search_retries", 0)

    if len(deduped) < cfg.min_postings_threshold and retries < cfg.max_search_retries:
        return "broaden_search"
    return "dispatch_analysis"


def fan_out_batches(state: ScoutState) -> list[Send] | Literal["merge_and_brief"]:
    """Fan out deduplicated postings into parallel `analyse_batch` workers via Send().

    If > 200 postings (or > analysis_batch_size), chunks them cleanly so every
    LLM call stays comfortably inside the context window. If 0 postings were found,
    routes directly to `merge_and_brief` to produce a graceful low-confidence brief.
    """
    cfg = get_settings()
    deduped = state.get("deduped_postings", [])
    if not deduped:
        return "merge_and_brief"

    req = state["hiring_request"]
    batch_size = cfg.analysis_batch_size
    sends: list[Send] = []

    for idx, start in enumerate(range(0, len(deduped), batch_size), start=1):
        chunk = [p.model_dump() for p in deduped[start : start + batch_size]]
        sends.append(
            Send(
                "analyse_batch",
                {
                    "batch_index": idx,
                    "target_role": req.role,
                    "target_location": req.location,
                    "postings": chunk,
                },
            )
        )
    return sends
