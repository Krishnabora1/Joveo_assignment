"""Jobs API LangChain @tool implementations, normalization, deduplication, and stats."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from talent_scout.config import get_settings
from talent_scout.schemas import (
    BatchAnalysisOutput,
    EmployerCount,
    JobPosting,
    MarketStats,
    SkillCount,
)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"

SUPPORTED_ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}

COUNTRY_CURRENCY_MAP = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "es": "EUR",
    "it": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "br": "BRL",
    "mx": "MXN",
    "nz": "NZD",
    "pl": "PLN",
    "za": "ZAR",
}

# Approximate reference FX rates relative to USD for cross-source normalization.
USD_PER_UNIT = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
    "CHF": 1.13,
    "INR": 0.0118,
    "BRL": 0.17,
    "MXN": 0.05,
    "NZD": 0.59,
    "PLN": 0.25,
    "ZAR": 0.055,
}

# Common skill aliases merged deterministically on top of LLM normalization
SKILL_ALIAS_MAP = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python3": "Python",
    "python 3": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
}


class _RetryableAPIError(RuntimeError):
    """Transient HTTP error (429 / 5xx / timeout) eligible for retry."""


def _parse_age_days(created_str: str | None) -> int | None:
    """Compute posting age in days from an ISO-8601 timestamp."""
    if not created_str:
        return None
    try:
        cleaned = created_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - dt
        return max(0, delta.days)
    except ValueError:
        return None


def _normalize_salary_values(
    sal_min: float | None,
    sal_max: float | None,
    currency: str,
    period_hint: str = "unknown",
) -> tuple[float | None, float | None, str, float | None]:
    """Normalize salary into annual terms (handling hourly/monthly/daily outliers)."""
    if sal_min is None and sal_max is None:
        return None, None, "unknown", None

    lo = sal_min if sal_min is not None else sal_max
    hi = sal_max if sal_max is not None else sal_min
    assert lo is not None and hi is not None
    if lo > hi:
        lo, hi = hi, lo

    mid = (lo + hi) / 2.0
    period = period_hint

    # Heuristic guard for Adzuna/Remotive hourly or monthly figures mixed with annual data
    if period == "unknown":
        if mid <= 250:
            period = "hourly"
        elif mid <= 1500 and currency in {"USD", "GBP", "EUR", "CAD", "AUD"}:
            period = "daily"
        elif mid <= 15000 and currency in {"USD", "GBP", "EUR", "CAD", "AUD"}:
            period = "monthly"
        else:
            period = "annual"

    multiplier = {
        "hourly": 2080.0,  # 40 hrs/week * 52 weeks
        "daily": 260.0,    # 5 days/week * 52 weeks
        "monthly": 12.0,
        "annual": 1.0,
    }.get(period, 1.0)

    return lo, hi, period, round(mid * multiplier, 2)


def _parse_remotive_salary(salary_text: str) -> tuple[float | None, float | None, str, str]:
    """Parse free-text salary strings from Remotive (e.g. '$90,000 - $120,000', '$50/hr')."""
    if not salary_text or not salary_text.strip():
        return None, None, "USD", "unknown"

    text = salary_text.strip()
    lower = text.lower()

    currency = "USD"
    if "£" in text or "gbp" in lower:
        currency = "GBP"
    elif "€" in text or "eur" in lower:
        currency = "EUR"
    elif "₹" in text or "inr" in lower:
        currency = "INR"
    elif "cad" in lower:
        currency = "CAD"
    elif "aud" in lower:
        currency = "AUD"

    period = "unknown"
    if any(tok in lower for tok in ("/hr", "/ hr", "per hour", "hourly", "an hour")):
        period = "hourly"
    elif any(tok in lower for tok in ("/mo", "/ mo", "per month", "monthly")):
        period = "monthly"
    elif any(tok in lower for tok in ("/day", "/ day", "per day", "daily")):
        period = "daily"
    elif any(tok in lower for tok in ("/yr", "/ yr", "/year", "/ year", "per year", "annual", "annum", "yearly")):
        period = "annual"

    nums: list[float] = []
    for match in re.finditer(r"(\d+(?:[.,]\d+)?)\s*([kKmM]?)", text):
        raw_num = match.group(1).replace(",", "")
        suffix = match.group(2).lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if suffix == "k":
            val *= 1000.0
        elif suffix == "m":
            val *= 1_000_000.0
        if val > 0:
            nums.append(val)

    if not nums:
        return None, None, currency, "unknown"
    if len(nums) == 1:
        return nums[0], nums[0], currency, period
    return min(nums[0], nums[1]), max(nums[0], nums[1]), currency, period


def _make_dedupe_key(title: str, company: str, location: str) -> str:
    """Normalized key for detecting cross-page or cross-title duplicate postings."""
    clean = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    loc_city = clean(location).split(" ")[0] if clean(location) else ""
    return f"{clean(title)}|{clean(company)}|{loc_city}"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an annual salary between supported currencies using reference rates."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount
    if src not in USD_PER_UNIT or dst not in USD_PER_UNIT:
        return amount
    usd_val = amount * USD_PER_UNIT[src]
    return round(usd_val / USD_PER_UNIT[dst], 2)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type(_RetryableAPIError),
    reraise=True,
)
def _http_get_json(url: str, params: dict[str, Any], timeout: int) -> dict[str, Any]:
    """Execute HTTP GET with retries for rate limits (429), 5xx, and timeouts."""
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url, params=params, headers={"Accept": "application/json"})
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise _RetryableAPIError(f"Network/timeout error: {exc}") from exc

    if resp.status_code == 429 or resp.status_code >= 500:
        raise _RetryableAPIError(f"Upstream HTTP {resp.status_code}: {resp.text[:200]}")
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def _normalize_adzuna_item(raw: dict[str, Any], country: str) -> JobPosting:
    """Transform a raw Adzuna job JSON object into a canonical JobPosting."""
    currency = COUNTRY_CURRENCY_MAP.get(country, "USD")
    sal_min_raw = raw.get("salary_min")
    sal_max_raw = raw.get("salary_max")
    sal_min, sal_max, period, annual_mid = _normalize_salary_values(
        float(sal_min_raw) if sal_min_raw is not None else None,
        float(sal_max_raw) if sal_max_raw is not None else None,
        currency=currency,
    )
    title = str(raw.get("title") or "Untitled").strip()
    company = str((raw.get("company") or {}).get("display_name") or "Unknown").strip()
    location = str((raw.get("location") or {}).get("display_name") or country.upper()).strip()
    created = raw.get("created")
    desc = re.sub(r"<[^>]+>", " ", str(raw.get("description") or "")).strip()

    return JobPosting(
        id=f"adzuna:{raw.get('id', '')}",
        source="adzuna",
        title=title,
        company=company,
        location=location,
        created_at=created,
        age_days=_parse_age_days(created),
        salary_min=sal_min,
        salary_max=sal_max,
        salary_currency=currency,
        salary_period=period,  # type: ignore[arg-type]
        salary_is_predicted=bool(raw.get("salary_is_predicted") == "1"),
        annual_salary_mid=annual_mid,
        description=desc[:1200],
        url=str(raw.get("redirect_url") or ""),
        dedupe_key=_make_dedupe_key(title, company, location),
    )


def _normalize_remotive_item(raw: dict[str, Any]) -> JobPosting:
    """Transform a raw Remotive job JSON object into a canonical JobPosting."""
    s_min, s_max, currency, period_hint = _parse_remotive_salary(str(raw.get("salary") or ""))
    sal_min, sal_max, period, annual_mid = _normalize_salary_values(
        s_min, s_max, currency=currency, period_hint=period_hint
    )
    title = str(raw.get("title") or "Untitled").strip()
    company = str(raw.get("company_name") or "Unknown").strip()
    location = str(raw.get("candidate_required_location") or "Remote").strip()
    created = raw.get("publication_date")
    desc = re.sub(r"<[^>]+>", " ", str(raw.get("description") or "")).strip()

    return JobPosting(
        id=f"remotive:{raw.get('id', '')}",
        source="remotive",
        title=title,
        company=company,
        location=location,
        created_at=created,
        age_days=_parse_age_days(created),
        salary_min=sal_min,
        salary_max=sal_max,
        salary_currency=currency,
        salary_period=period,  # type: ignore[arg-type]
        salary_is_predicted=False,
        annual_salary_mid=annual_mid,
        description=desc[:1200],
        url=str(raw.get("url") or ""),
        dedupe_key=_make_dedupe_key(title, company, location),
    )


@tool
def search_adzuna_jobs(
    what: str,
    country: str = "us",
    where: str = "",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int = 30,
) -> str:
    """Search real job postings via the Adzuna Jobs API.

    Args:
        what: Job title or keywords to search for (e.g. "Data Analyst").
        country: Two-letter ISO country code (us, in, gb, ca, au, de, fr, sg, etc.).
        where: City, state, or region (e.g. "Bangalore" or "Austin, TX"). Leave empty for nationwide.
        page: 1-indexed page number.
        results_per_page: Postings per page (1..50).
        max_days_old: Maximum posting age in days (1..180).

    Returns:
        JSON string containing normalized `postings`, `count`, and optional `error`.
    """
    cfg = get_settings()
    if not cfg.has_adzuna_credentials:
        return json.dumps({
            "source": "adzuna",
            "postings": [],
            "total_available": 0,
            "error": (
                "Adzuna credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY) are not configured in .env. "
                "Use search_remotive_jobs for remote roles or add free Adzuna keys."
            ),
        })

    cc = country.lower().strip()
    if cc not in SUPPORTED_ADZUNA_COUNTRIES:
        cc = cfg.adzuna_default_country.lower()

    clamped_page = max(1, page)
    clamped_rpp = max(1, min(50, results_per_page))
    url = f"{ADZUNA_BASE_URL}/{cc}/search/{clamped_page}"
    params: dict[str, Any] = {
        "app_id": cfg.adzuna_app_id,
        "app_key": cfg.adzuna_app_key,
        "what": what.strip(),
        "results_per_page": clamped_rpp,
        "max_days_old": max(1, min(180, max_days_old)),
    }
    if where and where.strip().lower() not in {"remote", "anywhere", "all", "nationwide"}:
        params["where"] = where.strip()

    try:
        payload = _http_get_json(url, params=params, timeout=cfg.jobs_api_timeout_seconds)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({
            "source": "adzuna",
            "postings": [],
            "total_available": 0,
            "error": f"Adzuna API request failed: {exc}",
        })

    results = payload.get("results") or []
    postings = [_normalize_adzuna_item(item, country=cc).model_dump() for item in results]
    return json.dumps({
        "source": "adzuna",
        "country": cc,
        "total_available": payload.get("count", len(postings)),
        "postings": postings,
        "error": None,
    })


@tool
def search_remotive_jobs(search: str, limit: int = 50) -> str:
    """Search remote job postings via the public Remotive API (no API key required).

    Useful when searching for remote roles or as a fallback when Adzuna keys are unset
    or Adzuna returns errors/rate limits.

    Args:
        search: Role or keyword search query (e.g. "Data Analyst" or "Backend Engineer").
        limit: Maximum number of results to return (1..100).

    Returns:
        JSON string containing normalized `postings` and optional `error`.
    """
    cfg = get_settings()
    params = {"search": search.strip(), "limit": max(1, min(100, limit))}
    try:
        payload = _http_get_json(REMOTIVE_API_URL, params=params, timeout=cfg.jobs_api_timeout_seconds)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({
            "source": "remotive",
            "postings": [],
            "total_available": 0,
            "error": f"Remotive API request failed: {exc}",
        })

    jobs = payload.get("jobs") or []
    postings = [_normalize_remotive_item(item).model_dump() for item in jobs[:limit]]
    return json.dumps({
        "source": "remotive",
        "total_available": payload.get("job-count", len(postings)),
        "postings": postings,
        "error": None,
    })


JOBS_TOOLS = [search_adzuna_jobs, search_remotive_jobs]


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate postings by ID and normalized title+company+location key.

    When a duplicate is encountered, keep the record that has salary data (or longer description).
    """
    by_key: dict[str, JobPosting] = {}
    seen_ids: set[str] = set()

    for p in postings:
        if p.id and p.id in seen_ids:
            continue
        key = p.dedupe_key or _make_dedupe_key(p.title, p.company, p.location)
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = p
        else:
            existing_score = (1 if existing.annual_salary_mid else 0, len(existing.description))
            new_score = (1 if p.annual_salary_mid else 0, len(p.description))
            if new_score > existing_score:
                by_key[key] = p
        if p.id:
            seen_ids.add(p.id)

    return list(by_key.values())


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile for a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def canonicalize_skill(skill: str) -> str:
    """Normalize skill spelling variants (e.g. Postgres -> PostgreSQL)."""
    cleaned = skill.strip()
    if not cleaned:
        return ""
    return SKILL_ALIAS_MAP.get(cleaned.lower(), cleaned)


def compute_market_stats(
    total_fetched: int,
    postings: list[JobPosting],
    batch_analyses: list[BatchAnalysisOutput],
    target_currency: str,
) -> MarketStats:
    """Compute grounded quantitative market stats and merge per-posting skills."""
    relevance_map: dict[str, bool] = {}
    skills_by_posting: dict[str, set[str]] = {}

    for batch in batch_analyses:
        for item in batch.postings:
            relevance_map[item.posting_id] = item.relevant
            canon_set = {
                canonicalize_skill(s)
                for s in item.skills
                if canonicalize_skill(s)
            }
            if item.posting_id not in skills_by_posting:
                skills_by_posting[item.posting_id] = set()
            skills_by_posting[item.posting_id].update(canon_set)

    # Filter to relevant postings (default True if an ID wasn't returned by a batch)
    relevant_postings = [p for p in postings if relevance_map.get(p.id, True)]
    if not relevant_postings and postings:
        relevant_postings = postings

    relevant_count = len(relevant_postings)

    # Recency
    ages = [p.age_days for p in relevant_postings if p.age_days is not None]
    recent_7d = sum(1 for a in ages if a <= 7)
    recent_30d = sum(1 for a in ages if a <= 30)
    if ages:
        sorted_ages = sorted(ages)
        med_age = int(_percentile([float(a) for a in sorted_ages], 0.5))
        recency_summary = (
            f"Median posting age {med_age} days; "
            f"{recent_7d} posted in last 7 days, {recent_30d} in last 30 days"
        )
    else:
        recency_summary = "Posting timestamps unavailable from source"

    # Top hiring employers
    employer_counter = Counter(
        p.company for p in relevant_postings if p.company and p.company.lower() != "unknown"
    )
    top_employers = [
        EmployerCount(company=comp, posting_count=cnt)
        for comp, cnt in employer_counter.most_common(6)
    ]

    # Compensation in target_currency & annual period
    annual_salaries: list[float] = []
    for p in relevant_postings:
        if p.annual_salary_mid is not None and p.annual_salary_mid > 0:
            converted = convert_currency(p.annual_salary_mid, p.salary_currency, target_currency)
            annual_salaries.append(converted)

    disclosed_count = len(annual_salaries)
    disclosure_pct = round((disclosed_count / relevant_count) * 100.0, 1) if relevant_count else 0.0

    sal_median = sal_p25 = sal_p75 = sal_min = sal_max = None
    if annual_salaries:
        sorted_sal = sorted(annual_salaries)
        sal_min = round(sorted_sal[0], 0)
        sal_max = round(sorted_sal[-1], 0)
        sal_p25 = round(_percentile(sorted_sal, 0.25), 0)
        sal_median = round(_percentile(sorted_sal, 0.50), 0)
        sal_p75 = round(_percentile(sorted_sal, 0.75), 0)

    # Skills counted at most once per posting
    skill_counter: Counter[str] = Counter()
    for p in relevant_postings:
        for skill in skills_by_posting.get(p.id, set()):
            skill_counter[skill] += 1

    top_skills = [
        SkillCount(
            skill=sk,
            posting_count=cnt,
            share_pct=round((cnt / relevant_count) * 100.0, 1) if relevant_count else 0.0,
        )
        for sk, cnt in skill_counter.most_common(12)
    ]

    return MarketStats(
        total_fetched=total_fetched,
        total_deduped=len(postings),
        relevant_count=relevant_count,
        recency_summary=recency_summary,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        top_employers=top_employers,
        salary_disclosed_count=disclosed_count,
        salary_disclosure_rate_pct=disclosure_pct,
        salary_currency=target_currency.upper(),
        salary_period="annual",
        salary_median=sal_median,
        salary_p25=sal_p25,
        salary_p75=sal_p75,
        salary_min=sal_min,
        salary_max=sal_max,
        top_skills=top_skills,
    )
