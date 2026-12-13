"""StateGraph builder assembling nodes, conditional edges, checkpointer, and Store."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from talent_scout.graph.edges import fan_out_batches, route_after_fetch, route_after_intake
from talent_scout.graph.nodes import (
    analyse_batch_node,
    broaden_search_node,
    clarify_node,
    dispatch_analysis_node,
    fetch_postings_node,
    intake_node,
    merge_and_brief_node,
    plan_search_node,
)
from talent_scout.state import ScoutState


def build_scout_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph:
    """Compile the Talent Market Scout StateGraph.

    Graph topology:
        START -> intake
        intake --(clear)--> plan_search
        intake --(ambiguous)--> clarify (interrupt) -> plan_search
        plan_search -> fetch_postings
        fetch_postings --(too few & retries < 2)--> broaden_search -> fetch_postings
        fetch_postings --(enough or retries exhausted)--> dispatch_analysis
        dispatch_analysis --(Send batches)--> analyse_batch (parallel) -> merge_and_brief -> END
        dispatch_analysis --(0 postings)--> merge_and_brief -> END
    """
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("dispatch_analysis", dispatch_analysis_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("merge_and_brief", merge_and_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "dispatch_analysis": "dispatch_analysis"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges(
        "dispatch_analysis",
        fan_out_batches,
        ["analyse_batch", "merge_and_brief"],
    )
    builder.add_edge("analyse_batch", "merge_and_brief")
    builder.add_edge("merge_and_brief", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store,
    )
