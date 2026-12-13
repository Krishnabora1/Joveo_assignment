# Talent Market Scout Agent

A human-in-the-loop (HITL) LangGraph + LangChain agent that turns a hiring request into an evidence-backed talent market brief (open role volume, normalized compensation, requested skills, and hiring outlook) for a Customer Success Manager to share with a client.

---

## Features & Architecture

```
START
  │
  ▼
[intake] ──(ambiguous)──▶ [clarify (interrupt)] ──▶ [plan_search]
  │                                                      ▲
  └──────────────────────(clear)─────────────────────────┘
                                                         │
                                                         ▼
[broaden_search (max 2 retries)] ◀──(too few)── [fetch_postings (@tool)]
  │                                                      │
  └───────────────────────▶────────────────────(enough or retries exhausted)
                                                         │
                                                         ▼
                                               [dispatch_analysis]
                                                         │
                                        ┌────────────────┴────────────────┐
                                  (Send batches)                    (0 postings)
                                        ▼                                 │
                                [analyse_batch] (parallel)                │
                                        │                                 │
                                        └────────────────┬────────────────┘
                                                         ▼
                                                [merge_and_brief]
                                                         │
                                                         ▼
                                                        END
```

### Key Design Choices
- **Explicit LangGraph `StateGraph` (`ScoutState`)**: Every field in `src/talent_scout/state.py` has a clear single purpose (`hiring_request`, `is_clear`, `clarifying_qa`, `search_plan`, `search_retries`, `raw_postings`, `deduped_postings`, `batch_analyses`, `market_stats`, `market_brief`).
- **Human-in-the-Loop (`interrupt()` + `Command(resume=...)`)**:
  - **Step 2 Clarification**: Pauses only when the request is ambiguous (e.g., `"Engineer, Texas"`), asks 1–3 targeted questions, and resumes on the same `MemorySaver` thread. Clear requests (e.g., `"Data Analyst, Bangalore"`) go straight through.
  - **Optional 2nd Pause**: Enable `--approve-plan` in CLI or the sidebar checkbox in Streamlit to review/edit the `SearchPlan` before querying Jobs APIs.
- **Grounded Numbers (Zero Math Hallucinations)**: Python computes exact posting counts, recency, top employers, normalized annual compensation (median, P25–P75, pay disclosure %), and per-posting deduplicated skill frequencies (`compute_market_stats`). The LLM focuses on ambiguity detection, tool call selection, skill extraction/canonicalization (e.g., `Postgres` → `PostgreSQL`), and executive synthesis.
- **Parallel Batch Analysis (`Send` API)**: When many postings are returned (including `> 200`), `dispatch_analysis` splits them into chunks (`ANALYSIS_BATCH_SIZE`, default 35) and processes them in parallel via `Send("analyse_batch", ...)`.
- **OpenRouter Free-Model Resilience**: Uses `openrouter/free` with automatic fallback models (`OPENROUTER_FALLBACK_MODELS`) and a two-tier structured output pipeline (`with_structured_output` + JSON Schema prompt fallback) so free models never crash the run.
- **Long-Term Memory (`Store`)**: Uses LangGraph `InMemoryStore` persisted locally to `.talent_scout_store.json` to remember user preferences (such as preferred currency) across runs.

---

## Setup

### 1. Prerequisites
- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- An **OpenRouter API key** (free tier works): <https://openrouter.ai/keys>
- *(Recommended)* Free **Adzuna API credentials** (`ADZUNA_APP_ID` + `ADZUNA_APP_KEY`): <https://developer.adzuna.com/>  
  *(If Adzuna keys are left empty, the agent automatically falls back to Remotive's public remote jobs API so you can still test end-to-end.)*

### 2. Install Dependencies
```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or with `pip`:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure `.env`
Copy `.env.example` to `.env` and add your keys:
```bash
cp .env.example .env
```
Minimum required in `.env`:
```env
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=openrouter/free
```
Recommended for full regional market coverage (e.g., Bangalore / Texas):
```env
ADZUNA_APP_ID=your_app_id
ADZUNA_APP_KEY=your_app_key
```

---

## How to Run

### Option A: Interactive CLI
```bash
# Clear request (skips clarification pause)
talent-scout "Data Analyst, Bangalore" --save samples/clear_run

# Ambiguous request (pauses with 1-3 clarifying questions)
talent-scout "Engineer, Texas" --save samples/ambiguous_run

# With optional 2nd HITL pause to edit/approve the search plan
talent-scout "Backend Engineer, London" --approve-plan
```
*(Or run via `python -m talent_scout.cli "Data Analyst, Bangalore"`.)*

### Option B: Minimal Web UI (Streamlit)
```bash
streamlit run app.py
```
Open the URL shown in your terminal (usually `http://localhost:8501`). The UI handles both HITL pauses interactively and provides Markdown, JSON, and Execution Trace tabs plus file downloads.

### Run Tests
```bash
pytest -v
```

---

## Confidence Tag Thresholds
| Tag | Criteria |
|---|---|
| **High** | `>= 15` supporting postings with consistent evidence |
| **Medium** | `5–14` supporting postings (or `>= 15` with high variance) |
| **Low** | `< 5` supporting postings (directional only) |

---

## Known Limitations
- **Free OpenRouter Rate Limits**: Unfunded OpenRouter accounts are rate-limited (~20 req/min, ~50 req/day) and occasional free endpoints omit tool calling or return malformed JSON. The fallback model chain mitigates this, but very large runs (`> 200` postings) may hit free-tier daily quotas.
- **Public Jobs API Coverage**: Without Adzuna credentials, Remotive covers remote tech roles only; non-tech or city-specific roles require Adzuna keys.
- **Pay Disclosure Bias**: Salary medians reflect only postings that disclose pay (often 20–50% of listings), and cross-currency conversions use static reference FX rates.
- **In-Memory Checkpointer**: `MemorySaver` preserves thread state while the process is running (CLI single-run or active Streamlit server); restarting the server clears active paused threads.
