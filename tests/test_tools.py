"""Unit tests for LangChain @tool Jobs API wrappers with mocked HTTP responses."""

from __future__ import annotations

import json

import httpx
import respx

from talent_scout.config import get_settings
from talent_scout.tools.jobs_api import ADZUNA_BASE_URL, REMOTIVE_API_URL, search_adzuna_jobs, search_remotive_jobs


def test_search_adzuna_missing_credentials_graceful(monkeypatch) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    get_settings.cache_clear()

    raw = search_adzuna_jobs.invoke({"what": "Data Analyst", "country": "in", "where": "Bangalore"})
    data = json.loads(raw)
    assert data["postings"] == []
    assert "not configured" in data["error"]
    get_settings.cache_clear()


@respx.mock
def test_search_adzuna_success_and_normalization(monkeypatch) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    get_settings.cache_clear()

    respx.get(f"{ADZUNA_BASE_URL}/in/search/1").mock(
        return_value=httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "12345",
                        "title": "Data Analyst",
                        "company": {"display_name": "Joveo Test"},
                        "location": {"display_name": "Bangalore, Karnataka"},
                        "created": "2026-12-10T10:00:00Z",
                        "salary_min": 900000,
                        "salary_max": 1300000,
                        "description": "<p>SQL, Python, PowerBI</p>",
                        "redirect_url": "https://example.com/job/12345",
                    }
                ],
            },
        )
    )

    raw = search_adzuna_jobs.invoke({"what": "Data Analyst", "country": "in", "where": "Bangalore"})
    data = json.loads(raw)
    assert data["error"] is None
    assert len(data["postings"]) == 1
    posting = data["postings"][0]
    assert posting["salary_currency"] == "INR"
    assert posting["annual_salary_mid"] == 1100000.0
    assert "<p>" not in posting["description"]
    get_settings.cache_clear()


@respx.mock
def test_search_remotive_handles_rate_limit_gracefully(monkeypatch) -> None:
    get_settings.cache_clear()
    respx.get(REMOTIVE_API_URL).mock(return_value=httpx.Response(429, text="Rate limited"))

    raw = search_remotive_jobs.invoke({"search": "Data Analyst", "limit": 10})
    data = json.loads(raw)
    assert data["postings"] == []
    assert "failed" in data["error"].lower()
