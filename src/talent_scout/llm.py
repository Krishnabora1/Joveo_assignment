"""OpenRouter LLM client factory with retry and fallback model support."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from talent_scout.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMInvocationError(RuntimeError):
    """Raised when all primary and fallback OpenRouter models fail."""


def build_chat_model(
    model_name: str | None = None,
    temperature: float = 0.1,
    settings: Settings | None = None,
) -> ChatOpenAI:
    """Create a ChatOpenAI instance pointed at OpenRouter's OpenAI-compatible API."""
    cfg = settings or get_settings()
    if not cfg.has_openrouter_key:
        raise LLMInvocationError(
            "OPENROUTER_API_KEY is missing or still set to the placeholder in .env. "
            "Add your key from https://openrouter.ai/keys."
        )

    return ChatOpenAI(
        model=model_name or cfg.openrouter_model,
        api_key=cfg.openrouter_api_key,
        base_url=cfg.openrouter_base_url,
        temperature=temperature,
        timeout=45,
        max_retries=1,
        default_headers={
            "HTTP-Referer": cfg.openrouter_site_url,
            "X-Title": cfg.openrouter_app_name,
        },
    )


def _strip_json_fences(raw_text: str) -> str:
    """Extract JSON object from markdown code fences or surrounding prose."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def invoke_structured(
    schema: type[T],
    messages: Sequence[BaseMessage],
    temperature: float = 0.1,
    settings: Settings | None = None,
) -> T:
    """Invoke OpenRouter and return a validated Pydantic model with retries + fallbacks.

    Strategy tailored for free OpenRouter models:
    1. Try `with_structured_output(schema, method="function_calling")` on candidate models.
    2. If a free model rejects tool-based structured output or returns malformed output,
       fall back to JSON-mode prompting + `model_validate_json` on the candidate models.
    """
    cfg = settings or get_settings()
    errors: list[str] = []

    for model_name in cfg.model_candidates:
        llm = build_chat_model(model_name=model_name, temperature=temperature, settings=cfg)

        # Attempt 1: Native function-calling structured output
        for attempt in range(cfg.llm_max_retries + 1):
            try:
                structured_llm = llm.with_structured_output(schema, method="function_calling")
                result = structured_llm.invoke(list(messages))
                if isinstance(result, schema):
                    return result
                if isinstance(result, dict):
                    return schema.model_validate(result)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{model_name} [fn_call #{attempt + 1}]: {exc}")

        # Attempt 2: Explicit JSON Schema prompting (for free models without strict tool-choice)
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        json_messages: list[BaseMessage] = [
            SystemMessage(
                content=(
                    "You MUST respond with ONLY a valid JSON object conforming to this JSON Schema. "
                    "Do not include markdown commentary outside the JSON.\n\n"
                    f"Schema:\n{schema_json}"
                )
            ),
            *[m for m in messages],
        ]
        for attempt in range(cfg.llm_max_retries + 1):
            try:
                response = llm.invoke(json_messages)
                content = response.content if isinstance(response.content, str) else str(response.content)
                cleaned = _strip_json_fences(content)
                return schema.model_validate_json(cleaned)
            except (ValidationError, Exception) as exc:  # noqa: BLE001
                errors.append(f"{model_name} [json_prompt #{attempt + 1}]: {exc}")

    raise LLMInvocationError(
        "All OpenRouter model attempts failed for structured output "
        f"({schema.__name__}): " + " | ".join(errors[-4:])
    )


def invoke_with_tools(
    tools: Sequence[Any],
    messages: Sequence[BaseMessage],
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> AIMessage:
    """Bind LangChain @tool functions to OpenRouter model with fallback across models."""
    cfg = settings or get_settings()
    errors: list[str] = []

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call(bound_llm: Any) -> AIMessage:
        resp = bound_llm.invoke(list(messages))
        if not isinstance(resp, AIMessage):
            return AIMessage(content=str(resp))
        return resp

    for model_name in cfg.model_candidates:
        try:
            llm = build_chat_model(model_name=model_name, temperature=temperature, settings=cfg)
            bound = llm.bind_tools(list(tools))
            msg = _call(bound)
            if msg.tool_calls or msg.content:
                return msg
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{model_name}: {exc}")

    raise LLMInvocationError(
        "All OpenRouter models failed during tool calling: " + " | ".join(errors[-4:])
    )
