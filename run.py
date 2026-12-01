import difflib
import json
import os
import shlex
import shutil
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import click
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import messages_to_dict
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from agent import run_agent
from eval_tasks import TASKS, ShopState, read_shop_state
from memory import Memory
from shop_seed import seed
from shop_tools import ShopTools
from shopctl import EXPORT_NAME

ROOT = Path(__file__).resolve().parent
MODES = ("dc-cu", "baseline")
DEMO = (
    "Выгрузи в CSV все заказы за декабрь 2025 года клиента a@example.test.",
    "Выгрузи в CSV все заказы за декабрь 2025 года клиента b@example.test.",
    "Отправь два заказа с самыми большими ID среди декабрьских заказов Customer A за 2025 год.",
)


def configure_model():
    load_dotenv(ROOT / ".env")
    name = os.getenv("LLM_MODEL") or os.getenv("MODEL_STRONG")
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not name or not key:
        raise click.ClickException("Set LLM_MODEL (or MODEL_STRONG) and LLM_API_KEY in .env.")
    provider = os.getenv("LLM_PROVIDER", "openai_compat")
    if provider == "google_genai":
        return init_chat_model(name, model_provider="google_genai", api_key=key, timeout=60)
    if provider != "openai_compat":
        raise click.ClickException(f"Unknown LLM_PROVIDER: {provider}")
    kwargs = {}
    if url := os.getenv("LLM_BASE_URL"):
        kwargs["base_url"] = url
    if effort := os.getenv("LLM_REASONING_EFFORT"):
        kwargs["reasoning_effort"] = effort
    return init_chat_model(name, model_provider="openai", api_key=key, timeout=60, **kwargs)


def configured_langfuse():
    return get_client() if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY") else None


def notes_diff(before, after):
    if before is None or after is None:
        return ""
    return "".join(difflib.unified_diff(before.text.splitlines(keepends=True), after.text.splitlines(keepends=True),
                                        fromfile=before.version or "empty", tofile=after.version or "empty"))


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def execute(model, prompt: str, *, artifacts: Path, memory: Memory | None = None,
            confirm: Callable[[tuple[str, ...]], bool] | None = None,
            check: Callable[[Path, ShopState], bool] | None = None, langfuse=None):
    mode = "dc-cu" if memory is not None else "baseline"
    trace = (langfuse.start_as_current_observation(name="fieldnotes-task", input=prompt, metadata={"mode": mode})
             if langfuse is not None else nullcontext())
    with trace as span, TemporaryDirectory(prefix="fieldnotes-") as path:
        workdir = Path(path)
        seed(workdir)
        initial_state = read_shop_state(workdir) if check is not None else None
        shop = ShopTools(workdir, confirm=confirm)
        config = {"callbacks": [CallbackHandler()]} if langfuse is not None else None
        result = run_agent(model, shop.tools(), prompt, memory=memory, config=config)
        summary = {
            "mode": mode,
            "answer": result.answer,
            "success": check(workdir, initial_state) if check is not None and initial_state is not None else None,
            "cli_calls": shop.calls,
            "agent_tokens": result.agent_tokens,
            "curator_tokens": result.curator_tokens,
            "curator_error": result.curator_error,
            "memory_before": result.before.version if result.before else None,
            "memory_after": result.after.version if result.after else None,
        }
        if span is not None:
            summary["langfuse_trace_id"] = span.trace_id
        diff = notes_diff(result.before, result.after)
        artifacts.mkdir(parents=True, exist_ok=False)
        write_json(artifacts / "trace.json", {
            "prompt": prompt, **summary, "messages": messages_to_dict(result.messages),
            "field_notes": result.after.text if result.after else None,
        })
        if result.after:
            (artifacts / "memory.diff").write_text(diff, encoding="utf-8")
        if (workdir / EXPORT_NAME).is_file():
            shutil.copyfile(workdir / EXPORT_NAME, artifacts / EXPORT_NAME)
        if span is not None:
            span.update(output=summary, metadata={"mode": mode, "memory_diff": diff,
                                                   "field_notes": result.after.text if result.after else None})
        return summary


def terminal_confirm(args: tuple[str, ...]) -> bool:
    return click.confirm(f"Выполнить {shlex.join(('shopctl', *args))}?", default=False, err=True)


@click.command()
@click.argument("prompt", required=False)
@click.option("--demo", is_flag=True, help="Run three tasks on fresh shop databases.")
@click.option("--demo-stock", is_flag=True, help="Run and verify the single stock-one task.")
@click.option("--mode", type=click.Choice(MODES), default="dc-cu", show_default=True)
@click.option("--memory-dir", type=click.Path(path_type=Path), default=Path(".fieldnotes/memory"), show_default=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("runs"), show_default=True)
def main(prompt, demo, demo_stock, mode, memory_dir, output_dir):
    """Run Fieldnotes on a synthetic shop task."""
    if sum((bool(prompt), demo, demo_stock)) != 1:
        raise click.UsageError("Pass one PROMPT, --demo, or --demo-stock.")
    stock_task = next(task for task in TASKS if task.name == "stock-one") if demo_stock else None
    prompts = DEMO if demo else (stock_task.prompt if stock_task else prompt,)
    model = configure_model()
    langfuse = configured_langfuse()
    directory = output_dir / uuid4().hex[:12]
    memory = Memory(directory / "memory" if demo or demo_stock else memory_dir) if mode == "dc-cu" else None
    try:
        for index, task in enumerate(prompts, 1):
            artifacts = directory / f"task-{index:02}"
            summary = execute(model, task, memory=memory, artifacts=artifacts,
                              confirm=terminal_confirm, check=stock_task.check if stock_task else None, langfuse=langfuse)
            click.echo(summary["answer"])
            click.echo(f"CLI: {summary['cli_calls']} · Артефакты: {artifacts}")
            if trace_id := summary.get("langfuse_trace_id"):
                click.echo(f"Langfuse trace ID: {trace_id}")
            if stock_task:
                click.echo(f"Проверка SQLite: {'PASS' if summary['success'] else 'FAIL'}")
            if summary["curator_error"]:
                click.echo(f"Шпаргалка не обновлена: {summary['curator_error']}", err=True)
            if memory is not None:
                diff = (artifacts / "memory.diff").read_text(encoding="utf-8")
                if diff:
                    click.echo(diff, nl=False)
            if stock_task and not summary["success"]:
                raise click.exceptions.Exit(1)
    finally:
        if langfuse is not None:
            langfuse.flush()


if __name__ == "__main__":
    main()
