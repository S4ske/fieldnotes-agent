from pathlib import Path
from statistics import mean
from uuid import uuid4

import click

from eval_tasks import TASKS
from memory import Memory
from run import configured_langfuse, configure_model, execute, write_json


def aggregate(rows):
    def average(field):
        values = [row[field] for row in rows]
        return mean(values) if all(value is not None for value in values) else None

    return {
        "success_rate": average("success"),
        "cli_calls_mean": average("cli_calls"),
        "agent_tokens_mean": average("agent_tokens"),
        "curator_tokens_mean": average("curator_tokens"),
    }


@click.command()
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("runs"), show_default=True)
@click.option("--limit", type=click.IntRange(1, len(TASKS)), default=len(TASKS), show_default=True)
def main(output_dir, limit):
    """Compare DC-Cu to baseline on identical, isolated synthetic shop tasks."""
    model = configure_model()
    langfuse = configured_langfuse()
    directory = output_dir / f"eval-{uuid4().hex[:12]}"
    memory = Memory(directory / "memory")
    results = {"dc-cu": [], "baseline": []}
    try:
        for task in TASKS[:limit]:
            for mode in results:
                summary = execute(model, task.prompt, artifacts=directory / mode / task.name,
                                  memory=memory if mode == "dc-cu" else None,
                                  confirm=lambda _: True, check=task.check, langfuse=langfuse)
                results[mode].append({"task": task.name, **summary})
                status = "PASS" if summary["success"] else "FAIL"
                click.echo(f"{task.name:16} {mode:8} {status}  CLI: {summary['cli_calls']}")
                if summary["curator_error"]:
                    click.echo(f"  Шпаргалка не обновлена: {summary['curator_error']}", err=True)
    finally:
        if langfuse is not None:
            langfuse.flush()
    metrics = {mode: aggregate(rows) for mode, rows in results.items()}
    delta = metrics["dc-cu"]["success_rate"] - metrics["baseline"]["success_rate"]
    curator_failures = sum(row["curator_error"] is not None for row in results["dc-cu"])
    report = {"metrics": metrics, "success_delta_pp": round(delta * 100, 2),
              "curator_failures": curator_failures, "tasks": results}
    write_json(directory / "report.json", report)
    for mode, metric in metrics.items():
        click.echo(f"{mode:8} success={metric['success_rate']:.0%}  CLI mean={metric['cli_calls_mean']:.1f}"
                   f"  agent tokens={metric['agent_tokens_mean']}  curator tokens={metric['curator_tokens_mean']}")
    if curator_failures:
        click.echo(f"Сбоев курации DC-Cu: {curator_failures}. Сравнение включает эти задачи.", err=True)
    click.echo(f"DC-Cu − baseline: {report['success_delta_pp']:+.1f} п.п. · {directory / 'report.json'}")


if __name__ == "__main__":
    main()
