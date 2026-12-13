# Talent Market Scout Agent — 1-Page Write-Up

## 1. Architecture
The agent is built as an explicit LangGraph `StateGraph` (`ScoutState`) backed by Pydantic v2 schemas and LangChain `@tool` bindings (`search_adzuna_jobs`, `search_remotive_jobs`):
1. **`intake`** parses the hiring request, reads user preferences (e.g., preferred currency) from LangGraph `InMemoryStore`, and assesses clarity via `ClarificationAssessment`.
2. **Conditional Edge 1 (`route_after_intake`)** routes clear requests directly to `plan_search`, and ambiguous requests to `clarify`.
3. **`clarify`** invokes `interrupt()` with 1–3 targeted questions and resumes on the same thread via `Command(resume=...)`.
4. **`plan_search`** drafts a structured `SearchPlan` (title variants, location, country code, date window) — with an optional second `interrupt()` for plan approval.
5. **`fetch_postings`** binds the Jobs API `@tool`s to the LLM, executes tool calls, and deduplicates postings across titles/pages.
6. **Conditional Edge 2 (`route_after_fetch`)** routes to `broaden_search` if deduplicated results fall below `MIN_POSTINGS_THRESHOLD` (capped at **2 retries**), otherwise to `dispatch_analysis`.
7. **`dispatch_analysis` + `analyse_batch` (`Send` API)** chunks postings into batches (`ANALYSIS_BATCH_SIZE = 35`) so even `> 200` postings run in parallel within context limits, extracting canonicalized skills per posting.
8. **`merge_and_brief`** computes deterministic grounded statistics in Python (exact counts, recency, top employers, normalized annual salary median/P25–P75, per-posting deduplicated skill counts) and synthesizes the final `MarketBrief` (JSON + Markdown).

**Why this structure?** Separating deterministic quantitative aggregation (Python) from semantic tasks (ambiguity detection, skill canonicalization, narrative synthesis) guarantees every number in the brief traces back to real fetched postings.

## 2. Human-in-the-Loop (HITL) Mechanics
Pause/resume is powered by LangGraph's `interrupt()` + `MemorySaver` checkpointer:
- When `clarify_node` executes `interrupt({"type": "clarify_request", "questions": ...})`, LangGraph checkpoints the exact node and `ScoutState` under the active `thread_id` and returns `__interrupt__` to the caller (CLI or Streamlit).
- The caller collects user answers and invokes `graph.invoke(Command(resume={"answers": ...}), config={"configurable": {"thread_id": ...}})`.
- LangGraph restores the checkpointed state and re-enters `clarify_node` seamlessly, pairing answers into `clarifying_qa`, updating `HiringRequest`, and persisting currency preference to the `Store`.

## 3. Honest Failure Modes
- **Free OpenRouter Model Churn & Tool-Calling Quotas**: Some `:free` models occasionally omit tool calls or fail strict JSON schema decoding. We mitigate this with `openrouter/free` + fallback models, dual structured-output modes (function calling + JSON schema prompt), and deterministic keyword/tool fallbacks, though heavy multi-batch runs can still hit free-tier daily rate limits.
- **Salary Skew & Missing Pay**: Many job boards omit pay or mix hourly rates with annual bands. Although we annualize hourly rates (`× 2080`) and report pay disclosure %, small sample sizes (`< 5` disclosed salaries) still produce wide or noisy bands—flagged via `Low`/`Medium` confidence tags.
- **Geo/Title Broadening Limits**: Very niche roles in small towns may remain sparse even after 2 broadening retries; the brief explicitly surfaces this limitation rather than fabricating estimates.

## 4. What's Next (With More Time)
- Swap `MemorySaver` for `SqliteSaver` / Postgres checkpointer so paused threads survive server restarts.
- Integrate live FX rates and Adzuna's `/histogram` & `/top_companies` endpoints for richer historical pay trends.
- Add automated evaluation tests (RAGAS/LLM-as-judge faithfulness checks) verifying every number in `brief_markdown` matches `MarketStats`.
