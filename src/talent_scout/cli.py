"""Interactive CLI for the Talent Market Scout Agent (supports HITL interrupt/resume)."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from talent_scout.config import get_settings
from talent_scout.graph.builder import build_scout_graph
from talent_scout.store import PersistentMemoryStore

console = Console()


def _extract_interrupts(graph: Any, config: dict[str, Any], result: dict[str, Any]) -> list[Any]:
    """Return pending interrupt payloads from result or checkpointed state."""
    if "__interrupt__" in result and result["__interrupt__"]:
        return [intr.value for intr in result["__interrupt__"]]
    snap = graph.get_state(config)
    pending: list[Any] = []
    for task in getattr(snap, "tasks", []) or []:
        for intr in getattr(task, "interrupts", []) or []:
            pending.append(intr.value)
    return pending


def _handle_interrupt_cli(payload: dict[str, Any]) -> Any:
    """Prompt the user in the terminal for a clarify_request or approve_plan interrupt."""
    kind = payload.get("type")
    if kind == "clarify_request":
        console.print(
            Panel(
                f"[bold yellow]Clarification Needed[/bold yellow]\n{payload.get('reason', '')}",
                border_style="yellow",
            )
        )
        questions: list[str] = payload.get("questions") or []
        answers: list[str] = []
        for idx, q in enumerate(questions, start=1):
            ans = Prompt.ask(f"[bold cyan]Q{idx}. {q}[/bold cyan]")
            answers.append(ans)
        return {"answers": answers}

    if kind == "approve_plan":
        plan = payload.get("plan") or {}
        console.print(
            Panel(
                f"[bold cyan]Search Plan Approval[/bold cyan]\n"
                f"Titles: {plan.get('title_variants')}\n"
                f"Location: {plan.get('location_query')} (country: {plan.get('country_code')})\n"
                f"Date window: last {plan.get('date_range_days')} days",
                border_style="cyan",
            )
        )
        choice = Prompt.ask("Approve search plan? [yes / edit]", default="yes").strip().lower()
        if choice in {"y", "yes", ""}:
            return {"approved": True}
        new_titles = Prompt.ask(
            "Comma-separated title variants",
            default=", ".join(plan.get("title_variants", [])),
        )
        new_loc = Prompt.ask("Location query", default=str(plan.get("location_query", "")))
        return {
            "title_variants": [t.strip() for t in new_titles.split(",") if t.strip()],
            "location_query": new_loc.strip(),
        }

    return Prompt.ask(f"Input required ({payload})")


def run_cli(
    request_text: str,
    user_id: str = "default",
    approve_plan: bool = False,
    save_dir: str | None = None,
) -> None:
    """Execute one full Talent Market Scout run in the terminal."""
    cfg = get_settings()
    if not cfg.has_openrouter_key:
        console.print(
            "[bold red]Error:[/bold red] OPENROUTER_API_KEY is not set in `.env`. "
            "Paste your key from https://openrouter.ai/keys and re-run."
        )
        raise SystemExit(1)

    mem_store = PersistentMemoryStore()
    graph = build_scout_graph(checkpointer=MemorySaver(), store=mem_store.store)
    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4()}"}}

    console.print(Panel(f"[bold green]Talent Market Scout[/bold green]\nRequest: {request_text}"))
    result = graph.invoke(
        {
            "raw_request": request_text,
            "user_id": user_id,
            "require_plan_approval": approve_plan,
        },
        config=config,
    )

    while True:
        interrupts = _extract_interrupts(graph, config, result)
        if not interrupts:
            break
        resume_val = _handle_interrupt_cli(interrupts[0])
        result = graph.invoke(Command(resume=resume_val), config=config)

    brief_md = result.get("brief_markdown", "")
    brief_json = result.get("brief_json", "")
    brief = result.get("market_brief")

    if brief is not None:
        mem_store.update_preferences(user_id, {"currency": brief.stats.salary_currency})

    console.print("\n[bold green]=== Final Market Brief ===[/bold green]\n")
    console.print(Markdown(brief_md))

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.md").write_text(brief_md, encoding="utf-8")
        (out / "brief.json").write_text(brief_json, encoding="utf-8")
        if brief is not None:
            qa = [item.model_dump() for item in brief.run_notes.clarifying_qa]
            (out / "clarifying_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        console.print(f"\n[bold cyan]Saved outputs to:[/bold cyan] {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Talent Market Scout Agent.")
    parser.add_argument(
        "request",
        nargs="?",
        help="Hiring request (e.g. 'Data Analyst, Bangalore' or 'Engineer, Texas')",
    )
    parser.add_argument("--user-id", default="default", help="User ID for preference memory")
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Enable optional 2nd HITL pause to review/edit the search plan",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Directory to save brief.md, brief.json, and clarifying_qa.json",
    )
    args = parser.parse_args()

    req = args.request or Prompt.ask("[bold]Enter hiring request[/bold]")
    run_cli(
        request_text=req,
        user_id=args.user_id,
        approve_plan=args.approve_plan,
        save_dir=args.save,
    )


if __name__ == "__main__":
    main()
