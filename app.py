"""Minimal Streamlit Web UI for the Talent Market Scout Agent with HITL pause/resume."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph.builder import build_scout_graph
from talent_scout.store import PersistentMemoryStore

st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource
def get_runtime() -> tuple[Any, PersistentMemoryStore]:
    """Keep a single compiled graph + checkpointer + Store across Streamlit reruns."""
    mem_store = PersistentMemoryStore()
    graph = build_scout_graph(checkpointer=MemorySaver(), store=mem_store.store)
    return graph, mem_store


def _get_pending_interrupt(graph: Any, thread_id: str, result: dict[str, Any]) -> dict[str, Any] | None:
    if "__interrupt__" in result and result["__interrupt__"]:
        return result["__interrupt__"][0].value
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    for task in getattr(snap, "tasks", []) or []:
        for intr in getattr(task, "interrupts", []) or []:
            return intr.value
    return None


def main() -> None:
    cfg = get_settings()
    graph, mem_store = get_runtime()

    st.title("🎯 Talent Market Scout Agent")
    st.caption("LangGraph HITL agent · OpenRouter + Jobs API · Evidence-backed market briefs")

    if not cfg.has_openrouter_key:
        st.error(
            "OPENROUTER_API_KEY is not configured in `.env`. "
            "Paste your OpenRouter key into `.env` and restart Streamlit."
        )

    with st.sidebar:
        st.header("Configuration")
        user_id = st.text_input("User ID (Long-Term Store)", value="default")
        prefs = mem_store.get_preferences(user_id)
        if prefs:
            st.info(f"Remembered preferences: `{prefs}`")
        require_plan_approval = st.checkbox(
            "Pause for Search Plan Approval (2nd HITL)",
            value=False,
            help="Optional second pause allowing you to inspect or edit the search plan before API calls.",
        )
        st.markdown("---")
        st.markdown(f"**Model:** `{cfg.openrouter_model}`")
        st.markdown(
            f"**Jobs API:** {'Adzuna + Remotive fallback' if cfg.has_adzuna_credentials else 'Remotive (add Adzuna keys in .env for local markets)'}"
        )

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None
    if "graph_result" not in st.session_state:
        st.session_state.graph_result = None
    if "pending_interrupt" not in st.session_state:
        st.session_state.pending_interrupt = None

    with st.form("intake_form"):
        raw_request = st.text_input(
            "Hiring Request",
            placeholder="e.g., Data Analyst, Bangalore  OR  Engineer, Texas",
        )
        submitted = st.form_submit_button("Run Market Scout", type="primary")

    if submitted and raw_request.strip():
        thread_id = f"ui-{uuid.uuid4()}"
        st.session_state.thread_id = thread_id
        with st.spinner("Running intake & planning..."):
            res = graph.invoke(
                {
                    "raw_request": raw_request.strip(),
                    "user_id": user_id.strip() or "default",
                    "require_plan_approval": require_plan_approval,
                },
                config={"configurable": {"thread_id": thread_id}},
            )
        st.session_state.graph_result = res
        st.session_state.pending_interrupt = _get_pending_interrupt(graph, thread_id, res)

    pending = st.session_state.pending_interrupt
    thread_id = st.session_state.thread_id

    if pending and thread_id:
        kind = pending.get("type")
        if kind == "clarify_request":
            st.warning(f"**Clarification Needed:** {pending.get('reason', '')}")
            questions = pending.get("questions") or []
            with st.form("clarify_form"):
                answers = [
                    st.text_input(f"Q{i}. {q}", key=f"clarify_q_{i}")
                    for i, q in enumerate(questions, start=1)
                ]
                resumed = st.form_submit_button("Submit Answers & Resume", type="primary")

            if resumed:
                with st.spinner("Resuming graph, fetching postings, and analyzing..."):
                    res = graph.invoke(
                        Command(resume={"answers": answers}),
                        config={"configurable": {"thread_id": thread_id}},
                    )
                st.session_state.graph_result = res
                st.session_state.pending_interrupt = _get_pending_interrupt(graph, thread_id, res)
                st.rerun()

        elif kind == "approve_plan":
            plan = pending.get("plan") or {}
            st.info("**Review Search Plan Before Fetching**")
            with st.form("approve_plan_form"):
                titles_str = st.text_input(
                    "Title Variants (comma-separated)",
                    value=", ".join(plan.get("title_variants", [])),
                )
                col1, col2, col3 = st.columns(3)
                loc_q = col1.text_input("Location Query", value=str(plan.get("location_query", "")))
                cc = col2.text_input("Country Code", value=str(plan.get("country_code", "us")))
                days = col3.number_input(
                    "Date Range (days)", min_value=1, max_value=180, value=int(plan.get("date_range_days", 30))
                )
                approved = st.form_submit_button("Approve & Fetch Postings", type="primary")

            if approved:
                payload = {
                    "title_variants": [t.strip() for t in titles_str.split(",") if t.strip()],
                    "location_query": loc_q.strip(),
                    "country_code": cc.strip().lower(),
                    "date_range_days": int(days),
                }
                with st.spinner("Fetching postings and generating brief..."):
                    res = graph.invoke(
                        Command(resume=payload),
                        config={"configurable": {"thread_id": thread_id}},
                    )
                st.session_state.graph_result = res
                st.session_state.pending_interrupt = _get_pending_interrupt(graph, thread_id, res)
                st.rerun()

    res = st.session_state.graph_result
    if res and not st.session_state.pending_interrupt and res.get("market_brief"):
        brief = res["market_brief"]
        mem_store.update_preferences(user_id.strip() or "default", {"currency": brief.stats.salary_currency})

        tab_md, tab_json, tab_trace = st.tabs(["📄 Market Brief (Markdown)", "🧱 Structured JSON", "🔍 Execution Trace"])
        with tab_md:
            st.markdown(res.get("brief_markdown", ""))
            st.download_button(
                "Download brief.md",
                data=res.get("brief_markdown", ""),
                file_name="brief.md",
                mime="text/markdown",
            )
        with tab_json:
            st.code(res.get("brief_json", ""), language="json")
            st.download_button(
                "Download brief.json",
                data=res.get("brief_json", ""),
                file_name="brief.json",
                mime="application/json",
            )
        with tab_trace:
            st.write(res.get("step_log", []))


if __name__ == "__main__":
    main()
