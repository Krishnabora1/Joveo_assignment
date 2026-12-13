"""End-to-end graph execution tests (clear path, HITL interrupt/resume, retries, Send batching)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph.builder import build_scout_graph
from talent_scout.schemas import (
    BatchAnalysisOutput,
    BriefNarrative,
    ClarificationAssessment,
    HiringOutlook,
    MarketInsight,
    PostingSkillsItem,
    Recommendations,
    SearchPlan,
)
from talent_scout.store import PersistentMemoryStore


def _make_fake_postings(count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"adzuna:{i}",
            "source": "adzuna",
            "title": f"Data Analyst {i}",
            "company": f"Company {i % 5}",
            "location": "Bangalore",
            "created_at": "2026-12-10T00:00:00Z",
            "age_days": 2,
            "salary_min": 1000000.0 + i * 10000,
            "salary_max": 1400000.0 + i * 10000,
            "salary_currency": "INR",
            "salary_period": "annual",
            "salary_is_predicted": False,
            "annual_salary_mid": 1200000.0 + i * 10000,
            "description": "Requires SQL, Python, PostgreSQL, and Tableau.",
            "url": f"https://example.com/{i}",
            "dedupe_key": f"data analyst {i}|company {i % 5}|bangalore",
        }
        for i in range(count)
    ]


def _fake_brief_narrative() -> BriefNarrative:
    return BriefNarrative(
        summary="Strong demand for Data Analysts in Bangalore with competitive compensation.",
        insights=[
            MarketInsight(
                category="demand",
                finding="Active demand across multiple employers.",
                confidence="High",
                supporting_postings=15,
            ),
            MarketInsight(
                category="compensation",
                finding="Consistent pay bands disclosed across postings.",
                confidence="High",
                supporting_postings=15,
            ),
            MarketInsight(
                category="skills",
                finding="SQL and Python lead required technical skills.",
                confidence="High",
                supporting_postings=15,
            ),
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 1,200,000 - 1,500,000 annual",
            top_skills_to_lead=["SQL", "Python", "PostgreSQL"],
            posting_strategy_note="Highlight analytics stack and pay range.",
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="High employer demand for SQL + Python analysts.",
        ),
        assumptions=["INR annual baseline."],
        limitations=[],
    )


def test_clear_request_end_to_end_with_send_batching(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ANALYSIS_BATCH_SIZE", "10")
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    get_settings.cache_clear()

    fake_postings = _make_fake_postings(25)  # Forces 3 parallel Send() batches (10+10+5)

    def fake_invoke_structured(schema, messages, **kwargs):
        if schema is ClarificationAssessment:
            return ClarificationAssessment(
                parsed_role="Data Analyst",
                parsed_location="Bangalore",
                country_code="in",
                parsed_currency="INR",
                is_clear=True,
                ambiguity_reason="Clear role and city.",
                clarifying_questions=[],
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst", "BI Analyst"],
                location_query="Bangalore",
                country_code="in",
                date_range_days=30,
                target_postings=50,
            )
        if schema is BatchAnalysisOutput:
            # Extract posting_ids from prompt JSON
            prompt_text = messages[-1].content
            batch_json = json.loads(prompt_text.split(":\n", 1)[1])
            return BatchAnalysisOutput(
                postings=[
                    PostingSkillsItem(
                        posting_id=row["posting_id"],
                        relevant=True,
                        skills=["SQL", "Python", "PostgreSQL"],
                    )
                    for row in batch_json
                ],
                qualitative_notes=["Strong SQL + Python demand."],
            )
        if schema is BriefNarrative:
            return _fake_brief_narrative()
        raise AssertionError(f"Unexpected schema {schema}")

    def fake_invoke_with_tools(tools, messages, **kwargs):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "search_remotive_jobs",
                    "args": {"search": "Data Analyst", "limit": 25},
                }
            ],
        )

    class _FakeTool:
        name = "search_remotive_jobs"

        def invoke(self, args):
            return json.dumps({"source": "remotive", "postings": fake_postings, "error": None})

    monkeypatch.setattr("talent_scout.graph.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("talent_scout.graph.nodes.invoke_with_tools", fake_invoke_with_tools)
    monkeypatch.setattr("talent_scout.graph.nodes.JOBS_TOOLS", [_FakeTool()])

    mem_store = PersistentMemoryStore(persist_path=str(tmp_path / "store.json"))
    graph = build_scout_graph(checkpointer=MemorySaver(), store=mem_store.store)
    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "user_id": "tester"},
        config={"configurable": {"thread_id": "clear-1"}},
    )

    assert "__interrupt__" not in result
    brief = result["market_brief"]
    assert brief.stats.relevant_count == 25
    assert len(result["batch_analyses"]) == 3  # 3 parallel Send() workers merged
    assert brief.hiring_outlook.rating == "Competitive"
    assert "Data Analyst" in result["brief_markdown"]
    get_settings.cache_clear()


def test_ambiguous_request_hitl_interrupt_and_resume(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "5")
    get_settings.cache_clear()
    call_count = {"clarify": 0}
    fake_postings = _make_fake_postings(8)

    def fake_invoke_structured(schema, messages, **kwargs):
        if schema is ClarificationAssessment:
            call_count["clarify"] += 1
            if call_count["clarify"] == 1:
                return ClarificationAssessment(
                    parsed_role="Engineer",
                    parsed_location="Texas",
                    country_code="us",
                    is_clear=False,
                    ambiguity_reason="'Engineer' and 'Texas' are too broad.",
                    clarifying_questions=[
                        "Which engineering discipline (e.g., Software, Civil, Mechanical)?",
                        "Target one city like Austin or all of Texas?",
                    ],
                )
            return ClarificationAssessment(
                parsed_role="Software Engineer",
                parsed_location="Austin, TX",
                country_code="us",
                parsed_currency="USD",
                is_clear=True,
                ambiguity_reason="Clarified by user.",
                clarifying_questions=[],
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Software Engineer"],
                location_query="Austin, TX",
                country_code="us",
                date_range_days=30,
                target_postings=50,
            )
        if schema is BatchAnalysisOutput:
            prompt_text = messages[-1].content
            batch_json = json.loads(prompt_text.split(":\n", 1)[1])
            return BatchAnalysisOutput(
                postings=[
                    PostingSkillsItem(posting_id=r["posting_id"], relevant=True, skills=["Python", "AWS"])
                    for r in batch_json
                ],
                qualitative_notes=["Cloud skills common."],
            )
        if schema is BriefNarrative:
            return _fake_brief_narrative()
        raise AssertionError(f"Unexpected schema {schema}")

    class _FakeTool:
        name = "search_remotive_jobs"

        def invoke(self, args):
            return json.dumps({"source": "remotive", "postings": fake_postings, "error": None})

    monkeypatch.setattr("talent_scout.graph.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr(
        "talent_scout.graph.nodes.invoke_with_tools",
        lambda *a, **kw: AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "search_remotive_jobs", "args": {"search": "Software Engineer"}}],
        ),
    )
    monkeypatch.setattr("talent_scout.graph.nodes.JOBS_TOOLS", [_FakeTool()])

    mem_store = PersistentMemoryStore(persist_path=str(tmp_path / "store.json"))
    graph = build_scout_graph(checkpointer=MemorySaver(), store=mem_store.store)
    cfg = {"configurable": {"thread_id": "ambig-1"}}

    paused = graph.invoke({"raw_request": "Engineer, Texas", "user_id": "tester"}, config=cfg)
    assert "__interrupt__" in paused
    intr_val = paused["__interrupt__"][0].value
    assert intr_val["type"] == "clarify_request"
    assert len(intr_val["questions"]) == 2

    resumed = graph.invoke(
        Command(resume={"answers": ["Software Engineer", "Austin, TX"]}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    brief = resumed["market_brief"]
    assert brief.role == "Software Engineer"
    assert len(brief.run_notes.clarifying_qa) == 2
    assert brief.run_notes.clarifying_qa[0].answer == "Software Engineer"
    get_settings.cache_clear()


def test_broaden_retry_capped_at_two_and_zero_postings_graceful(monkeypatch) -> None:
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")
    monkeypatch.setenv("MAX_SEARCH_RETRIES", "2")
    get_settings.cache_clear()

    def fake_invoke_structured(schema, messages, **kwargs):
        if schema is ClarificationAssessment:
            return ClarificationAssessment(
                parsed_role="Underwater Basket Weaver",
                parsed_location="Smalltown",
                country_code="us",
                is_clear=True,
                ambiguity_reason="Clear niche role.",
                clarifying_questions=[],
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Underwater Basket Weaver"],
                location_query="Smalltown",
                country_code="us",
                date_range_days=30,
                target_postings=50,
            )
        raise AssertionError(f"Unexpected schema {schema}")

    class _EmptyTool:
        name = "search_remotive_jobs"

        def invoke(self, args):
            return json.dumps({"source": "remotive", "postings": [], "error": None})

    monkeypatch.setattr("talent_scout.graph.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr(
        "talent_scout.graph.nodes.invoke_with_tools",
        lambda *a, **kw: AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "search_remotive_jobs", "args": {"search": "Niche"}}],
        ),
    )
    monkeypatch.setattr("talent_scout.graph.nodes.JOBS_TOOLS", [_EmptyTool()])

    graph = build_scout_graph(checkpointer=MemorySaver())
    res = graph.invoke(
        {"raw_request": "Underwater Basket Weaver, Smalltown"},
        config={"configurable": {"thread_id": "zero-1"}},
    )

    brief = res["market_brief"]
    assert brief.run_notes.search_retries == 2
    assert brief.stats.relevant_count == 0
    assert brief.hiring_outlook.rating == "Hard to fill"
    assert brief.insights[0].confidence == "Low"
    get_settings.cache_clear()
