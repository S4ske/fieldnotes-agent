import json
from uuid import uuid4

import click
import httpx

import run
from eval_tasks import TASKS
from evaluate import aggregate
from memory import Memory

MODEL = "deepseek/deepseek-v4.1-flash"
MAX_REQUESTS = 36
MAX_PAYLOAD_BYTES = 130_000
MAX_OUTPUT = 320
PILOT_TASKS = TASKS[2:4]


class BudgetExceeded(RuntimeError):
    pass


@click.command()
@click.option("--limit", type=click.IntRange(1, len(PILOT_TASKS)), default=len(PILOT_TASKS), show_default=True)
@click.option("--require-langfuse", is_flag=True, help="Check Langfuse credentials before making paid requests.")
def main(limit, require_langfuse):
    """Run the budget-limited midterm pilot. Use evaluate.py for all ten tasks."""
    root = run.ROOT / "runs" / f"midterm-{uuid4().hex[:12]}"
    root.mkdir(parents=True)
    path = root / "report.json"
    click.echo(f"Отчёт: {path}")
    report = {"model": MODEL, "requested_pairs": limit, "requests": 0, "request_bytes": 0,
              "usage": [], "tasks": {"dc-cu": [], "baseline": []}}

    def guard(request):
        body = json.loads(request.content)
        if request.url.scheme != "https" or request.url.host not in {"polza.ai", "api.polza.ai"}:
            raise RuntimeError("Expected Polza.ai HTTPS endpoint")
        if body.get("model", "").split("@", 1)[0] != MODEL:
            raise RuntimeError(f"Expected {MODEL}")
        output = body.get("max_completion_tokens", body.get("max_tokens"))
        size = len(request.content)
        if (not isinstance(output, int) or not 0 < output <= MAX_OUTPUT
                or report["requests"] >= MAX_REQUESTS or report["request_bytes"] + size > MAX_PAYLOAD_BYTES):
            raise BudgetExceeded("Budget reached before sending the next request")
        report["requests"] += 1
        report["request_bytes"] += size

    def record(response):
        if response.is_success:
            response.read()
            report["usage"].append(response.json().get("usage"))

    factory = run.init_chat_model
    memory = Memory(root / "memory")
    current = None
    langfuse = None
    try:
        with httpx.Client(timeout=20, event_hooks={"request": [guard], "response": [record]}) as client:
            def capped_model(*args, **kwargs):
                if kwargs.get("model_provider") != "openai":
                    raise RuntimeError("Expected the OpenAI-compatible Polza.ai configuration")
                return factory(*args, **(kwargs | {
                    "timeout": 20, "max_retries": 0, "max_tokens": MAX_OUTPUT, "http_client": client,
                }))

            run.init_chat_model = capped_model
            model = run.configure_model()
            langfuse = run.configured_langfuse()
            if require_langfuse and (langfuse is None or not langfuse.auth_check()):
                raise click.ClickException("Configure valid LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env.")
            for task in PILOT_TASKS[:limit]:
                for mode, rows in report["tasks"].items():
                    current = {"task": task.name, "mode": mode}
                    sent_before = report["requests"]
                    row = run.execute(model, task.prompt, artifacts=root / mode / task.name,
                                      memory=memory if mode == "dc-cu" else None,
                                      confirm=lambda _: True, check=task.check, langfuse=langfuse)
                    rows.append({"task": task.name, **row, "requests": report["requests"] - sent_before})
                    click.echo(f"{task.name} {mode}: {'PASS' if row['success'] else 'FAIL'}; CLI={row['cli_calls']}")
                    if row["curator_error"]:
                        click.echo(f"  Шпаргалка не обновлена: {row['curator_error']}", err=True)
                    run.write_json(path, report)
    except Exception as error:
        cause = error
        while cause.__cause__ is not None:
            cause = cause.__cause__
        report["interruption"] = {**(current or {}), "type": type(cause).__name__,
                                  "http_status": getattr(error, "status_code", None)}
        reason = error.format_message() if isinstance(error, click.ClickException) else type(cause).__name__
        click.echo(f"Прогон остановлен: {reason}", err=True)
    finally:
        run.init_chat_model = factory
        paired = min(map(len, report["tasks"].values()))
        report["completed_pairs"] = paired
        report["curator_failures"] = sum(row["curator_error"] is not None for row in report["tasks"]["dc-cu"])
        report["metrics"] = {mode: aggregate(rows[:paired]) for mode, rows in report["tasks"].items()} if paired else {}
        if paired:
            rates = report["metrics"]
            report["success_delta_pp"] = round(100 * (rates["dc-cu"]["success_rate"] - rates["baseline"]["success_rate"]), 2)
        costs = [(usage or {}).get("cost_rub") for usage in report["usage"]]
        report["cost_rub"] = sum(costs) if len(costs) == report["requests"] and None not in costs else None
        run.write_json(path, report)
        if langfuse is not None:
            langfuse.flush()
        click.echo(f"Завершено пар: {paired}/{limit}")
    if "interruption" in report:
        raise click.exceptions.Exit(1)


if __name__ == "__main__":
    main()
