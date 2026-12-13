"""Graph node implementations for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from talent_scout.config import (
    HIGH_CONFIDENCE_MIN_POSTINGS,
    MEDIUM_CONFIDENCE_MIN_POSTINGS,
    confidence_for_count,
    get_settings,
)
from talent_scout.formatters import brief_to_json, brief_to_markdown
from talent_scout.llm import invoke_structured, invoke_with_tools
from talent_scout.schemas import (
    BatchAnalysisOutput,
    BriefNarrative,
    ClarificationAssessment,
    HiringOutlook,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketInsight,
    PostingSkillsItem,
    QAItem,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from talent_scout.state import BatchInputState, ScoutState
from talent_scout.tools.jobs_api import (
    COUNTRY_CURRENCY_MAP,
    JOBS_TOOLS,
    compute_market_stats,
    deduplicate_postings,
    search_adzuna_jobs,
    search_remotive_jobs,
)

# Common fallback skill keywords used only if an LLM batch fails all retries
_FALLBACK_SKILL_KEYWORDS = [
    "Python", "SQL", "Excel", "Tableau", "Power BI", "R", "Java", "TypeScript",
    "JavaScript", "React", "Node.js", "AWS", "GCP", "Azure", "Docker", "Kubernetes",
    "PostgreSQL", "Spark", "Airflow", "Snowflake", "dbt", "Git", "Linux",
]


def _default_currency_for_country(country_code: str, fallback: str = "USD") -> str:
    return COUNTRY_CURRENCY_MAP.get(country_code.lower().strip(), fallback)


def _infer_country_from_text(text: str, default: str = "us") -> str:
    lower = text.lower()
    hints = {
        "in": ("india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai"),
        "gb": ("uk", "united kingdom", "london", "manchester", "edinburgh", "birmingham"),
        "ca": ("canada", "toronto", "vancouver", "montreal", "ottawa"),
        "au": ("australia", "sydney", "melbourne", "brisbane", "perth"),
        "de": ("germany", "berlin", "munich", "hamburg", "frankfurt"),
        "sg": ("singapore",),
        "fr": ("france", "paris", "lyon"),
        "nl": ("netherlands", "amsterdam", "rotterdam"),
        "us": ("usa", "united states", "texas", "california", "new york", "austin", "seattle", "chicago", "boston"),
    }
    for code, words in hints.items():
        if any(w in lower for w in words):
            return code
    return default


def intake_node(state: ScoutState, store: BaseStore | None = None) -> dict[str, Any]:
    """Step 1: Parse the hiring request, check long-term Store prefs, and assess clarity."""
    cfg = get_settings()
    raw_request = state.get("raw_request", "").strip()
    user_id = state.get("user_id", "default")

    stored_prefs: dict[str, Any] = {}
    if store is not None:
        item = store.get(("users", user_id), "preferences")
        if item and isinstance(item.value, dict):
            stored_prefs = dict(item.value)

    system = SystemMessage(
        content=(
            "You are a Talent Market Scout intake analyst. Parse the hiring request and decide if it is "
            "clear enough to query a jobs API directly.\n"
            "Rules for `is_clear`:\n"
            "- Set `is_clear=False` if the role is overly generic (e.g., 'Engineer', 'Developer', 'Manager', "
            "'Analyst' without specialization when ambiguous, or missing role entirely) OR if the location is "
            "ambiguous/too broad (e.g., a large state like 'Texas' or 'California' when unclear whether they mean "
            "one metro or statewide, or missing location completely unless Remote).\n"
            "- Set `is_clear=True` if BOTH the role specialty and geographic target are clear "
            "(e.g., 'Data Analyst, Bangalore', 'Senior Backend Python Engineer, Austin TX', 'Product Designer, Remote').\n"
            "- When `is_clear=False`, provide 1 to 3 concise, targeted clarifying questions (e.g. discipline, "
            "city vs. whole state, seniority/remote preference)."
        )
    )
    human = HumanMessage(
        content=(
            f"Hiring request: {raw_request!r}\n"
            f"Stored user preferences (optional defaults): {json.dumps(stored_prefs)}"
        )
    )

    try:
        assessment = invoke_structured(ClarificationAssessment, [system, human], settings=cfg)
    except Exception:  # noqa: BLE001
        # Deterministic fallback if LLM is temporarily unreachable
        tokens = [t.strip() for t in raw_request.split(",") if t.strip()]
        role_guess = tokens[0] if tokens else raw_request
        loc_guess = tokens[1] if len(tokens) > 1 else ""
        cc = _infer_country_from_text(raw_request, cfg.adzuna_default_country)
        is_clear = bool(role_guess and loc_guess and len(role_guess.split()) >= 2)
        questions = [] if is_clear else [
            "What specific role specialization or job title should we search for?",
            "Which city/metro (or Remote) should we target?",
        ]
        assessment = ClarificationAssessment(
            parsed_role=role_guess,
            parsed_location=loc_guess or "Unspecified",
            country_code=cc,
            parsed_currency=stored_prefs.get("currency") or _default_currency_for_country(cc),
            is_clear=is_clear,
            ambiguity_reason="Fallback heuristic check applied.",
            clarifying_questions=questions,
        )

    cc = assessment.country_code.lower().strip() or _infer_country_from_text(
        assessment.parsed_location, cfg.adzuna_default_country
    )
    currency = (
        assessment.parsed_currency
        or stored_prefs.get("currency")
        or _default_currency_for_country(cc)
    )

    hiring_req = HiringRequest(
        raw_request=raw_request,
        role=assessment.parsed_role or raw_request,
        location=assessment.parsed_location,
        seniority=assessment.parsed_seniority,
        work_mode=assessment.parsed_work_mode,
        currency=currency,
        user_id=user_id,
    )

    questions = assessment.clarifying_questions[:3] if not assessment.is_clear else []
    if not assessment.is_clear and not questions:
        questions = [
            f"Could you clarify the specific specialization for '{hiring_req.role}'?",
            f"Should we target a specific city in '{hiring_req.location}' or the entire region?",
        ]

    return {
        "hiring_request": hiring_req,
        "is_clear": assessment.is_clear,
        "ambiguity_reason": assessment.ambiguity_reason,
        "clarifying_questions": questions,
        "search_retries": 0,
        "step_log": [
            f"intake: parsed role='{hiring_req.role}', location='{hiring_req.location}', clear={assessment.is_clear}"
        ],
    }


def _normalize_resume_answers(questions: list[str], resume_value: Any) -> list[QAItem]:
    """Convert whatever payload Command(resume=...) provides into QAItem pairs."""
    if isinstance(resume_value, dict):
        if "answers" in resume_value and isinstance(resume_value["answers"], list):
            ans_list = [str(a).strip() for a in resume_value["answers"]]
            return [
                QAItem(question=q, answer=ans_list[i] if i < len(ans_list) else "No preference")
                for i, q in enumerate(questions)
            ]
        return [
            QAItem(question=q, answer=str(resume_value.get(q, resume_value.get(str(i), "No preference"))).strip())
            for i, q in enumerate(questions)
        ]

    if isinstance(resume_value, list):
        return [
            QAItem(question=q, answer=str(resume_value[i]).strip() if i < len(resume_value) else "No preference")
            for i, q in enumerate(questions)
        ]

    # Single free-text string answering all questions
    text = str(resume_value or "").strip() or "No preference specified"
    if len(questions) == 1:
        return [QAItem(question=questions[0], answer=text)]
    return [QAItem(question=" | ".join(questions), answer=text)]


def clarify_node(state: ScoutState, store: BaseStore | None = None) -> dict[str, Any]:
    """Step 2 (HITL): Pause via interrupt() for 1-3 clarifying questions and resume cleanly."""
    cfg = get_settings()
    questions = state.get("clarifying_questions") or [
        "Please specify the exact job role and target city/location."
    ]
    hiring_req = state["hiring_request"]

    resume_payload = interrupt({
        "type": "clarify_request",
        "reason": state.get("ambiguity_reason", "The hiring request needs clarification."),
        "questions": questions,
        "current_request": hiring_req.model_dump(),
    })

    qa_items = _normalize_resume_answers(questions, resume_payload)
    qa_text = "\n".join(f"Q: {item.question}\nA: {item.answer}" for item in qa_items)

    # Re-parse combined context so search plan gets exact role/location/currency
    system = SystemMessage(
        content=(
            "Merge the original hiring request with the user's clarifying answers to produce a clean, "
            "normalized HiringRequest profile. Always set `is_clear=True` after clarification; if any "
            "answer is still vague (e.g. 'anywhere' or 'no preference'), pick sensible defaults and note it."
        )
    )
    human = HumanMessage(
        content=f"Original request: {hiring_req.raw_request}\n\nClarifying Q&A:\n{qa_text}"
    )

    try:
        updated = invoke_structured(ClarificationAssessment, [system, human], settings=cfg)
        cc = updated.country_code.lower().strip() or _infer_country_from_text(
            updated.parsed_location, cfg.adzuna_default_country
        )
        new_req = HiringRequest(
            raw_request=hiring_req.raw_request,
            role=updated.parsed_role or hiring_req.role,
            location=updated.parsed_location or hiring_req.location,
            seniority=updated.parsed_seniority or hiring_req.seniority,
            work_mode=updated.parsed_work_mode,
            currency=updated.parsed_currency or hiring_req.currency or _default_currency_for_country(cc),
            user_id=hiring_req.user_id,
        )
    except Exception:  # noqa: BLE001
        combined_ans = " ".join(q.answer for q in qa_items)
        new_req = hiring_req.model_copy(
            update={"role": f"{hiring_req.role} ({combined_ans})".strip()}
        )

    # Persist currency preference to long-term Store if provided
    if store is not None and new_req.currency:
        store.put(("users", new_req.user_id), "preferences", {"currency": new_req.currency})

    return {
        "hiring_request": new_req,
        "is_clear": True,
        "clarifying_qa": qa_items,
        "step_log": [f"clarify: resumed with {len(qa_items)} answer(s) -> role='{new_req.role}', location='{new_req.location}'"],
    }


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3a: Draft a SearchPlan (title variants, location, country, date range, target count)."""
    cfg = get_settings()
    req = state["hiring_request"]
    qa_context = "\n".join(f"- {q.question}: {q.answer}" for q in state.get("clarifying_qa", []))

    system = SystemMessage(
        content=(
            "Create a focused SearchPlan to query job APIs.\n"
            "- Provide 2 to 3 clean `title_variants` (avoid overly long boolean strings; use realistic job titles).\n"
            "- Set `country_code` to the 2-letter lowercase ISO country code (e.g. 'in' for India/Bangalore, "
            "'us' for United States/Texas, 'gb' for UK/London).\n"
            "- Set `location_query` to the city/metro/state (or 'Remote' if remote).\n"
            "- Set `date_range_days` to 30 and `target_postings` to 50."
        )
    )
    human = HumanMessage(
        content=(
            f"Role: {req.role}\n"
            f"Location: {req.location}\n"
            f"Seniority: {req.seniority or 'Not specified'}\n"
            f"Work mode: {req.work_mode}\n"
            f"Clarifying context:\n{qa_context or 'None'}"
        )
    )

    try:
        plan = invoke_structured(SearchPlan, [system, human], settings=cfg)
    except Exception:  # noqa: BLE001
        cc = _infer_country_from_text(req.location or req.raw_request, cfg.adzuna_default_country)
        plan = SearchPlan(
            title_variants=[req.role],
            location_query=req.location or "",
            country_code=cc,
            date_range_days=30,
            target_postings=cfg.target_postings,
        )

    # Optional 2nd HITL pause: approve or edit search plan before calling Jobs API
    if state.get("require_plan_approval", False):
        decision = interrupt({
            "type": "approve_plan",
            "plan": plan.model_dump(),
            "message": "Review or edit the search plan before fetching job postings.",
        })
        if isinstance(decision, dict) and any(
            k in decision for k in ("title_variants", "location_query", "country_code", "date_range_days")
        ):
            plan = SearchPlan.model_validate({**plan.model_dump(), **decision})

    return {
        "search_plan": plan,
        "step_log": [
            f"plan_search: titles={plan.title_variants}, location='{plan.location_query}', country='{plan.country_code}'"
        ],
    }


def _execute_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[list[JobPosting], list[str], list[str]]:
    """Invoke LangChain @tool functions requested by the LLM and collect postings/errors."""
    tool_map = {t.name: t for t in JOBS_TOOLS}
    postings: list[JobPosting] = []
    errors: list[str] = []
    sources: list[str] = []

    for call in tool_calls:
        name = call.get("name", "")
        args = call.get("args") or {}
        tool_fn = tool_map.get(name)
        if tool_fn is None:
            errors.append(f"Unknown tool requested by model: {name}")
            continue

        try:
            raw_output = tool_fn.invoke(args)
            parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
            src = parsed.get("source", name)
            if parsed.get("error"):
                errors.append(f"{src}: {parsed['error']}")
            for item in parsed.get("postings") or []:
                postings.append(JobPosting.model_validate(item))
            if parsed.get("postings") and src not in sources:
                sources.append(src)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Tool '{name}' failed with args {args}: {exc}")

    return postings, errors, sources


def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
    """Step 3b: LLM decides tool calls against the Jobs API, then results are deduplicated."""
    cfg = get_settings()
    plan = state["search_plan"]
    req = state["hiring_request"]

    preferred_tool_hint = (
        "Adzuna credentials are configured: call `search_adzuna_jobs` across the title variants "
        "(and `search_remotive_jobs` too if remote or if extra coverage helps)."
        if cfg.has_adzuna_credentials
        else "Adzuna credentials are NOT configured: call `search_remotive_jobs` for the title variants "
        "(you may skip `search_adzuna_jobs` or note its absence)."
    )

    system = SystemMessage(
        content=(
            "You are executing a job market search using the bound tools. "
            "Call the appropriate tool(s) to fetch up to the target posting count using the SearchPlan. "
            "Make 1 to 4 targeted tool calls (different title variants or page 1..2). "
            f"{preferred_tool_hint}"
        )
    )
    human = HumanMessage(
        content=(
            f"SearchPlan: {plan.model_dump_json()}\n"
            f"Work mode: {req.work_mode}\n"
            f"Search retry #: {state.get('search_retries', 0)}"
        )
    )

    tool_calls: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        ai_msg = invoke_with_tools(JOBS_TOOLS, [system, human], settings=cfg)
        tool_calls = list(ai_msg.tool_calls or [])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"LLM tool selection failed ({exc}); using deterministic tool fallback.")

    # Guard: if a free model omitted tool calls, invoke the primary jobs tool directly
    if not tool_calls:
        if cfg.has_adzuna_credentials:
            tool_calls = [
                {
                    "name": "search_adzuna_jobs",
                    "args": {
                        "what": title,
                        "country": plan.country_code,
                        "where": plan.location_query,
                        "page": 1,
                        "results_per_page": min(50, plan.target_postings),
                        "max_days_old": plan.date_range_days,
                    },
                }
                for title in plan.title_variants[:2]
            ]
        else:
            tool_calls = [
                {
                    "name": "search_remotive_jobs",
                    "args": {"search": title, "limit": min(50, plan.target_postings)},
                }
                for title in plan.title_variants[:2]
            ]

    new_postings, call_errors, call_sources = _execute_tool_calls(tool_calls)
    errors.extend(call_errors)

    # Automatic cross-source fallback if Adzuna failed/returned nothing
    if not new_postings and cfg.has_adzuna_credentials and all(
        c.get("name") == "search_adzuna_jobs" for c in tool_calls
    ):
        fb_calls = [
            {
                "name": "search_remotive_jobs",
                "args": {"search": plan.title_variants[0], "limit": 30},
            }
        ]
        fb_postings, fb_errors, fb_sources = _execute_tool_calls(fb_calls)
        new_postings.extend(fb_postings)
        errors.extend(fb_errors)
        for s in fb_sources:
            if s not in call_sources:
                call_sources.append(s)

    combined_raw = list(state.get("raw_postings", [])) + new_postings
    deduped = deduplicate_postings(combined_raw)
    existing_sources = list(state.get("data_sources_used", []))
    for src in call_sources:
        if src not in existing_sources:
            existing_sources.append(src)

    return {
        "raw_postings": new_postings,
        "deduped_postings": deduped,
        "api_errors": errors,
        "data_sources_used": existing_sources,
        "step_log": [
            f"fetch_postings: +{len(new_postings)} fetched ({len(deduped)} total deduplicated)"
        ],
    }


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3c: Broaden the SearchPlan on insufficient results (at most twice)."""
    cfg = get_settings()
    prev_plan = state["search_plan"]
    retries = state.get("search_retries", 0) + 1
    req = state["hiring_request"]

    system = SystemMessage(
        content=(
            "Too few relevant job postings were found. Broaden the SearchPlan for retry #"
            f"{retries} of {cfg.max_search_retries}.\n"
            "- Retry 1: Add broader/adjacent job title synonyms and extend `date_range_days` to 60.\n"
            "- Retry 2: Broaden `location_query` (e.g. from city to state or nationwide empty string) "
            "and extend `date_range_days` to 90.\n"
            "Explain the change in `broadening_notes`."
        )
    )
    human = HumanMessage(
        content=(
            f"Role: {req.role}, Location: {req.location}\n"
            f"Previous plan: {prev_plan.model_dump_json()}\n"
            f"Postings found so far: {len(state.get('deduped_postings', []))}"
        )
    )

    try:
        broadened = invoke_structured(SearchPlan, [system, human], settings=cfg)
    except Exception:  # noqa: BLE001
        broadened = prev_plan.model_copy(
            update={
                "date_range_days": 60 if retries == 1 else 90,
                "location_query": prev_plan.location_query if retries == 1 else "",
                "broadening_notes": f"Fallback broadening retry #{retries}",
            }
        )

    return {
        "search_plan": broadened,
        "search_retries": retries,
        "step_log": [
            f"broaden_search (#{retries}): titles={broadened.title_variants}, "
            f"location='{broadened.location_query}', days={broadened.date_range_days}"
        ],
    }


def dispatch_analysis_node(state: ScoutState) -> dict[str, Any]:
    """Passthrough coordination node before parallel Send() batch fan-out."""
    deduped = state.get("deduped_postings", [])
    return {
        "step_log": [f"dispatch_analysis: preparing {len(deduped)} postings for batch analysis"]
    }


def analyse_batch_node(state: BatchInputState) -> dict[str, Any]:
    """Step 4 worker (invoked in parallel via LangGraph Send): extract skills & relevance."""
    cfg = get_settings()
    postings = state["postings"]
    target_role = state["target_role"]
    target_location = state["target_location"]
    batch_idx = state["batch_index"]

    compact_rows = [
        {
            "posting_id": p["id"],
            "title": p["title"],
            "company": p["company"],
            "location": p["location"],
            "description": (p.get("description") or "")[:650],
        }
        for p in postings
    ]

    system = SystemMessage(
        content=(
            "You are analysing a batch of job postings for a Talent Market Scout brief.\n"
            "For EACH posting in the input:\n"
            "1. Return its exact `posting_id`.\n"
            "2. Set `relevant=True` if it aligns with the target role (even loosely), False only if clearly unrelated.\n"
            "3. Extract concrete technical/domain `skills` requested in the title/description.\n"
            "   - List each skill AT MOST ONCE per posting.\n"
            "   - Merge spelling variants into canonical names (e.g., 'PostgreSQL' not 'Postgres', "
            "'JavaScript' not 'JS', 'Kubernetes' not 'k8s', 'Power BI' not 'PowerBI').\n"
            "4. Also return 2-5 concise `qualitative_notes` about seniority/competition trends in this batch."
        )
    )
    human = HumanMessage(
        content=(
            f"Target role: {target_role}\n"
            f"Target location: {target_location}\n"
            f"Batch #{batch_idx} ({len(compact_rows)} postings):\n"
            f"{json.dumps(compact_rows)}"
        )
    )

    try:
        batch_out = invoke_structured(BatchAnalysisOutput, [system, human], settings=cfg)
    except Exception:  # noqa: BLE001
        # Deterministic keyword fallback so one batch never breaks fan-in
        fallback_items: list[PostingSkillsItem] = []
        for p in postings:
            text = f"{p.get('title', '')} {p.get('description', '')}"
            found = [
                kw for kw in _FALLBACK_SKILL_KEYWORDS
                if re.search(rf"\b{re.escape(kw)}\b", text, flags=re.IGNORECASE)
            ]
            fallback_items.append(
                PostingSkillsItem(posting_id=p["id"], relevant=True, skills=found)
            )
        batch_out = BatchAnalysisOutput(
            postings=fallback_items,
            qualitative_notes=[f"Batch #{batch_idx} used keyword fallback due to LLM error."],
        )

    return {
        "batch_analyses": [batch_out],
        "step_log": [f"analyse_batch #{batch_idx}: analysed {len(postings)} postings"],
    }


def merge_and_brief_node(state: ScoutState, store: BaseStore | None = None) -> dict[str, Any]:
    """Step 4b + Step 5: Compute deterministic stats and synthesize structured MarketBrief."""
    cfg = get_settings()
    req = state["hiring_request"]
    deduped = state.get("deduped_postings", [])
    raw_count = len(state.get("raw_postings", []))
    batches = state.get("batch_analyses", [])
    qa_items = state.get("clarifying_qa", [])
    retries = state.get("search_retries", 0)
    api_errors = state.get("api_errors", [])
    sources = state.get("data_sources_used", [])

    target_currency = (req.currency or _default_currency_for_country(
        state.get("search_plan").country_code if state.get("search_plan") else "us"
    )).upper()

    stats = compute_market_stats(
        total_fetched=raw_count,
        postings=deduped,
        batch_analyses=batches,
        target_currency=target_currency,
    )

    qualitative_notes = [note for b in batches for note in b.qualitative_notes]
    confidence_rule_text = (
        f"Confidence thresholds: High >= {HIGH_CONFIDENCE_MIN_POSTINGS} postings with consistent evidence; "
        f"Medium = {MEDIUM_CONFIDENCE_MIN_POSTINGS}-{HIGH_CONFIDENCE_MIN_POSTINGS - 1} postings (or mixed); "
        f"Low < {MEDIUM_CONFIDENCE_MIN_POSTINGS} postings (directional only)."
    )

    if stats.relevant_count == 0:
        narrative = BriefNarrative(
            summary=(
                f"No active relevant postings were returned for {req.role} in {req.location} "
                f"after {retries} broadening retries. The market cannot be quantified from live API data "
                "for this query right now."
            ),
            insights=[
                MarketInsight(
                    category="demand",
                    finding=f"0 relevant postings found across configured sources ({', '.join(sources) or 'none'}).",
                    confidence="Low",
                    supporting_postings=0,
                ),
                MarketInsight(
                    category="compensation",
                    finding="No salary data available because zero matching postings were returned.",
                    confidence="Low",
                    supporting_postings=0,
                ),
                MarketInsight(
                    category="skills",
                    finding="No skill frequencies could be extracted from live postings.",
                    confidence="Low",
                    supporting_postings=0,
                ),
            ],
            recommendations=Recommendations(
                suggested_job_title=req.role,
                salary_band=f"Insufficient data ({target_currency} annual)",
                top_skills_to_lead=["Role-specific core skills (verify against internal benchmarks)"],
                posting_strategy_note="Broaden geographic radius or enable Adzuna credentials for local coverage.",
            ),
            hiring_outlook=HiringOutlook(
                rating="Hard to fill",
                reason="Zero matching postings found; either highly niche market or upstream API coverage gap.",
            ),
            assumptions=["No live postings available; recommendations are directional placeholders."],
            limitations=api_errors or ["Zero postings returned even after search broadening."],
        )
    else:
        system = SystemMessage(
            content=(
                "You are an expert Talent Market Scout writing a brief for a Customer Success Manager to share "
                "with a hiring client.\n"
                "STRICT GROUNDING RULES:\n"
                "- Every number you cite MUST come directly from `MarketStats` below. Do NOT invent numbers.\n"
                "- `supporting_postings` on each insight MUST reflect the actual count behind that metric "
                "(e.g., `relevant_count` for demand, `salary_disclosed_count` for pay, skill `posting_count` for skills).\n"
                f"- Follow these exact confidence thresholds: {confidence_rule_text}\n"
                "- `hiring_outlook.rating` MUST be one of: 'Favourable', 'Competitive', 'Hard to fill'.\n"
                "- Note explicitly in `limitations` if fewer than "
                f"{cfg.min_postings_threshold} postings were found or if salaries were sparse/converted."
            )
        )
        human = HumanMessage(
            content=(
                f"Role: {req.role}\n"
                f"Location: {req.location}\n"
                f"Search retries used: {retries}\n"
                f"MarketStats (grounded):\n{stats.model_dump_json(indent=2)}\n\n"
                f"Qualitative notes from batches:\n{json.dumps(qualitative_notes[:15])}\n\n"
                f"API errors/warnings:\n{json.dumps(api_errors)}"
            )
        )

        try:
            narrative = invoke_structured(BriefNarrative, [system, human], settings=cfg)
            # Enforce exact confidence threshold alignment if model slightly drifted
            aligned_insights = []
            for ins in narrative.insights:
                expected_conf = confidence_for_count(ins.supporting_postings)
                aligned_insights.append(ins.model_copy(update={"confidence": expected_conf}))
            narrative = narrative.model_copy(update={"insights": aligned_insights})
        except Exception:  # noqa: BLE001
            # Deterministic grounded fallback brief if LLM fails final synthesis
            top_skill_names = [s.skill for s in stats.top_skills[:5]] or ["Core domain skills"]
            band = (
                f"{target_currency} {stats.salary_p25:,.0f} - {stats.salary_p75:,.0f} annual"
                if stats.salary_p25 and stats.salary_p75
                else f"Insufficient disclosed salary data ({target_currency})"
            )
            narrative = BriefNarrative(
                summary=(
                    f"Analysed {stats.relevant_count} relevant postings for {req.role} in {req.location}. "
                    f"Pay is disclosed in {stats.salary_disclosure_rate_pct:.1f}% of postings, with "
                    f"{top_skill_names[0]} leading skill demand."
                ),
                insights=[
                    MarketInsight(
                        category="demand",
                        finding=f"{stats.relevant_count} relevant active postings found; {stats.recency_summary}.",
                        confidence=confidence_for_count(stats.relevant_count),
                        supporting_postings=stats.relevant_count,
                    ),
                    MarketInsight(
                        category="compensation",
                        finding=(
                            f"Median annual pay is {target_currency} {stats.salary_median:,.0f} "
                            f"across {stats.salary_disclosed_count} postings disclosing pay."
                            if stats.salary_median
                            else "Salary disclosure was too sparse to compute a median."
                        ),
                        confidence=confidence_for_count(stats.salary_disclosed_count),
                        supporting_postings=stats.salary_disclosed_count,
                    ),
                    MarketInsight(
                        category="skills",
                        finding=f"Top requested skills: {', '.join(top_skill_names)}.",
                        confidence=confidence_for_count(
                            stats.top_skills[0].posting_count if stats.top_skills else 0
                        ),
                        supporting_postings=stats.top_skills[0].posting_count if stats.top_skills else 0,
                    ),
                ],
                recommendations=Recommendations(
                    suggested_job_title=req.role,
                    salary_band=band,
                    top_skills_to_lead=top_skill_names,
                    posting_strategy_note="Lead the job description with the top 3 skills and disclose pay band to lift apply rates.",
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive" if stats.relevant_count >= 10 else "Hard to fill",
                    reason=(
                        "Multiple active employers recruiting for overlapping skill profiles."
                        if stats.relevant_count >= 10
                        else "Limited posting volume suggests narrow local supply or niche requirements."
                    ),
                ),
                assumptions=[confidence_rule_text],
                limitations=api_errors,
            )

    assumptions = list(narrative.assumptions)
    if confidence_rule_text not in assumptions:
        assumptions.append(confidence_rule_text)

    limitations = list(narrative.limitations)
    if stats.relevant_count < cfg.min_postings_threshold:
        limitations.append(
            f"Only {stats.relevant_count} relevant postings found (below target threshold of "
            f"{cfg.min_postings_threshold}) even after {retries} search broadening retries."
        )
    for err in api_errors:
        if err not in limitations:
            limitations.append(err)

    brief = MarketBrief(
        role=req.role,
        location=req.location,
        summary=narrative.summary,
        insights=narrative.insights,
        recommendations=narrative.recommendations,
        hiring_outlook=narrative.hiring_outlook,
        run_notes=RunNotes(
            clarifying_qa=qa_items,
            postings_fetched=raw_count,
            postings_deduped=len(deduped),
            postings_analysed=stats.relevant_count,
            search_retries=retries,
            data_sources=sources,
            assumptions=assumptions,
            limitations=limitations,
        ),
        stats=stats,
    )

    if store is not None and req.currency:
        store.put(("users", req.user_id), "preferences", {"currency": req.currency})

    return {
        "market_stats": stats,
        "market_brief": brief,
        "brief_markdown": brief_to_markdown(brief),
        "brief_json": brief_to_json(brief),
        "step_log": [f"merge_and_brief: generated MarketBrief ({brief.hiring_outlook.rating})"],
    }
