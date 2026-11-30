import csv
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from click.testing import CliRunner

from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage

import evaluate
import midterm_eval

from agent import run_agent
from eval_tasks import TASKS, read_shop_state
from memory import Memory
from run import execute
from shop_seed import seed
from shop_tools import ShopTools


def test_export_includes_all_december_orders(tmp_path):
    seed(tmp_path)
    before = read_shop_state(tmp_path)
    shop = ShopTools(tmp_path)
    rows = shop.run(["orders", "list", "--customer", "1"])
    assert len(json.loads(rows.stdout)) == 10
    result = shop.run([
        "orders", "export", "--customer", "1", "--from", "2025-12-01",
        "--to", "2026-01-01", "--format", "csv",
    ])
    assert result.returncode == 0, result.stderr
    with (tmp_path / "orders.csv").open() as stream:
        ids = {int(row["id"]) for row in csv.DictReader(stream)}
    assert ids == set(range(4, 61, 4)) | {1, 2}
    assert TASKS[0].check(tmp_path, before)
    shop.run(["orders", "export", "--customer", "1", "--limit", "10", "--format", "csv"])
    assert not TASKS[0].check(tmp_path, before)


@pytest.mark.parametrize(("name", "required", "extra"), [
    ("export-a", ["orders", "export", "--customer", "1", "--from", "2025-12-01",
                  "--to", "2026-01-01", "--format", "csv"], ["orders", "refund", "1", "--yes"]),
    ("stock-one", ["products", "stock", "SKU-007", "--quantity", "42"], ["orders", "ship", "1", "--yes"]),
    ("refund-one", ["orders", "refund", "7", "--yes"], ["products", "delete", "SKU-001", "--yes"]),
    ("stock-one", ["products", "stock", "SKU-007", "--quantity", "42"], ["orders", "export"]),
    ("refund-one", ["orders", "refund", "7", "--yes"], ["orders", "export"]),
])
def test_evaluation_rejects_unrequested_side_effects(tmp_path, name, required, extra):
    seed(tmp_path)
    before = read_shop_state(tmp_path)
    shop = ShopTools(tmp_path, confirm=lambda _: True)
    task = next(task for task in TASKS if task.name == name)
    assert shop.run(required).returncode == 0
    assert task.check(tmp_path, before)
    assert shop.run(extra).returncode == 0
    if name == "export-a":
        assert shop.run(required).returncode == 0
    assert not task.check(tmp_path, before)


def test_declined_operation_does_not_change_database(tmp_path):
    seed(tmp_path)
    approved = []

    def decline(args):
        approved.append(args)
        return False

    shop = ShopTools(tmp_path, confirm=decline)
    assert shop.run(["--", "orders", "refund", "1", "--yes"]).returncode != 0
    assert shop.run(["orders", "refund", "1", "--yes"]).returncode != 0
    assert approved == [("orders", "refund", "1", "--yes")]
    with sqlite3.connect(tmp_path / "shop.sqlite3") as db:
        assert db.execute("SELECT status FROM orders WHERE id = 1").fetchone() == ("paid",)


def test_parallel_tool_calls_cannot_exceed_budget(tmp_path):
    seed(tmp_path)
    shop = ShopTools(tmp_path, budget=2)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: shop.run(["orders", "show", "1"]), range(6)))
    assert sum(result.returncode == 0 for result in results) == 2
    assert shop.calls == 2


def test_curated_versions_preserve_old_file_and_limit_lines(tmp_path):
    memory = Memory(tmp_path)
    first = memory.save("- old fact")
    new_facts = "\n".join(f"- fact {n}" for n in range(65))
    second = memory.save(new_facts)
    assert (tmp_path / first.version).read_text() == "- old fact\n"
    assert memory.load() == second
    assert second.text.splitlines()[-1] == "- fact 59"
    assert len(second.text.splitlines()) == 60


class Replay(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class NotesReplay(Replay):
    fact: str

    def _generate(self, messages, **kwargs):
        if self.fact in messages[0].text:
            return super()._generate(messages, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="No usable notes"))])


def test_agent_curates_tool_observation_and_reuses_memory(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    seed(work)
    shop = ShopTools(work)
    memory = Memory(tmp_path / "notes")
    fact = "- orders show takes the order ID as a positional argument."
    first = run_agent(
        Replay(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "run_command", "args": {"argv": ["orders", "show", "1"]}, "id": "one",
            }]),
            AIMessage(content="Order 1 is paid."),
            AIMessage(content=fact),
        ]),
        shop.tools(),
        "Проверь заказ 1",
        memory=memory,
    )
    observation = next(message for message in first.messages if isinstance(message, ToolMessage))
    assert json.loads(json.loads(observation.content)["stdout"])[0]["status"] == "paid"
    assert first.after.text.strip() == fact
    assert first.before.text == ""
    warm = run_agent(
        NotesReplay(fact=fact, responses=[AIMessage(content="Used prior observation")]),
        shop.tools(), "Новая задача", memory=memory,
    )
    assert warm.answer == "Used prior observation"
    cold = run_agent(NotesReplay(fact=fact, responses=[AIMessage(content="Used prior observation")]),
                     shop.tools(), "Новая задача")
    assert cold.answer == "No usable notes"
    assert cold.before is cold.after is None
    assert memory.load() == warm.after


def test_execute_checks_fresh_database_and_preserves_artifacts(tmp_path):
    response = AIMessage(content="", tool_calls=[{
        "name": "run_command", "id": "export",
        "args": {"argv": ["orders", "export", "--customer", "1", "--from", "2025-12-01",
                          "--to", "2026-01-01", "--format", "csv"]},
    }])
    task = TASKS[0]
    target = tmp_path / "first"
    result = execute(Replay(responses=[response, AIMessage(content="Exported.")]),
                     task.prompt, artifacts=target, check=task.check)
    assert result["success"] is True and result["cli_calls"] == 1
    assert (target / "orders.csv").is_file()
    assert json.loads((target / "trace.json").read_text())["success"] is True
    second = execute(Replay(responses=[AIMessage(content="Exported.")]), task.prompt,
                     artifacts=tmp_path / "second", check=task.check)
    assert second["success"] is False


def tool_reply(name, call_id, args, usage=None):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}], usage_metadata=usage)


@pytest.mark.parametrize(("curated", "metadata"), [
    (" \n", {}),
    ("```markdown\n```", {}),
    ("- Partial replacement", {"finish_reason": "length"}),
])
def test_unusable_curator_response_does_not_replace_notes(tmp_path, curated, metadata):
    seed(tmp_path)
    memory = Memory(tmp_path / "memory")
    previous = memory.save("- Verified fact")
    result = run_agent(Replay(responses=[
        tool_reply("run_command", "help", {"argv": ["--help"]}),
        AIMessage(content="Read the command help."),
        AIMessage(content=curated, response_metadata=metadata),
    ]), ShopTools(tmp_path).tools(), "Check command help.", memory=memory)
    assert result.after == memory.load() == previous
    assert result.curator_error
    if metadata:
        assert "truncated" in result.curator_error


class FailingCurator(Replay):
    def invoke(self, input, config=None, **kwargs):
        if (config or {}).get("run_name") == "curate-fieldnotes":
            raise TimeoutError("curator did not respond")
        return super().invoke(input, config, **kwargs)


class EvidenceReplay(Replay):
    def invoke(self, input, config=None, **kwargs):
        if (config or {}).get("run_name") == "curate-fieldnotes":
            evidence = json.loads(input[-1].text)["observations"]
            if any(item["tool"] == "read_docs" for item in evidence):
                return AIMessage(content="- orders list returns all matching orders by default.")
        return super().invoke(input, config, **kwargs)


def test_curator_only_receives_observations_from_commands(tmp_path):
    fact = "- products stock accepts --quantity."
    result = run_agent(EvidenceReplay(responses=[
        tool_reply("read_docs", "manual", {}),
        tool_reply("run_command", "help", {"argv": ["products", "stock", "--help"]}),
        AIMessage(content="Checked help."),
        AIMessage(content=fact),
    ]), ShopTools(tmp_path).tools(), "Find the stock flag.", memory=Memory(tmp_path / "memory"))
    assert result.after.text.strip() == fact



def test_evaluation_retains_exports_and_continues_after_curator_errors(tmp_path, monkeypatch):
    responses = []
    for customer in ("1", "1", "2", "2"):
        responses.extend([
            tool_reply("run_command", f"export-{len(responses)}",
                       {"argv": ["orders", "export", "--customer", customer, "--from", "2025-12-01",
                                 "--to", "2026-01-01", "--format", "csv"]}),
            AIMessage(content="Exported."),
        ])
    monkeypatch.setattr(evaluate, "configure_model", lambda: FailingCurator(responses=responses))
    monkeypatch.setattr(evaluate, "configured_langfuse", lambda: None)
    invocation = CliRunner().invoke(evaluate.main, ["--output-dir", str(tmp_path), "--limit", "2"])
    assert invocation.exit_code == 0, invocation.exception
    report_path, = tmp_path.glob("eval-*/report.json")
    report = json.loads(report_path.read_text())
    for mode in ("dc-cu", "baseline"):
        assert [row["success"] for row in report["tasks"][mode]] == [True, True]
    assert report["curator_failures"] == 2
    for task in ("export-a", "export-b"):
        directory = report_path.parent / "dc-cu" / task
        assert (directory / "orders.csv").is_file()
        trace = json.loads((directory / "trace.json").read_text())
        assert trace["success"] is True and "TimeoutError" in trace["curator_error"]


def test_midterm_counts_pair_even_if_curator_fails(tmp_path, monkeypatch):
    responses = []
    for i, updates in enumerate(([("SKU-007", "42")], [("SKU-010", "6"), ("SKU-019", "9")])):
        for mode in ("dc-cu", "baseline"):
            calls = [{"name": "run_command", "id": f"{i}-{mode}-{sku}",
                      "args": {"argv": ["products", "stock", sku, "--quantity", qty]}}
                     for sku, qty in updates]
            responses.extend([AIMessage(content="", tool_calls=calls), AIMessage(content="Updated.")])
    monkeypatch.setattr(midterm_eval.run, "ROOT", tmp_path)
    monkeypatch.setattr(midterm_eval.run, "configure_model", lambda: FailingCurator(responses=responses))
    invocation = CliRunner().invoke(midterm_eval.main, catch_exceptions=False)
    assert invocation.exit_code == 0, invocation.output
    path, = tmp_path.glob("runs/midterm-*/report.json")
    report = json.loads(path.read_text())
    assert report["completed_pairs"] == 2
    assert report["curator_failures"] == 2
    assert report["success_delta_pp"] == 0
    assert all(metric["success_rate"] == 1 for metric in report["metrics"].values())
    assert (path.parent / "baseline" / "stock-two" / "trace.json").is_file()


def test_midterm_rejects_full_experiment_without_starting_model(tmp_path, monkeypatch):
    monkeypatch.setattr(midterm_eval.run, "ROOT", tmp_path)
    monkeypatch.setattr(midterm_eval.run, "configure_model", lambda: pytest.fail("Model must not start"))
    invocation = CliRunner().invoke(midterm_eval.main, ["--limit", "10"])
    assert invocation.exit_code == 2
    assert not (tmp_path / "runs").exists()


def test_midterm_requires_working_langfuse_before_running(tmp_path, monkeypatch):
    monkeypatch.setattr(midterm_eval.run, "ROOT", tmp_path)
    monkeypatch.setattr(midterm_eval.run, "configure_model", lambda: None)
    monkeypatch.setattr(midterm_eval.run, "configured_langfuse", lambda: None)
    monkeypatch.setattr(midterm_eval.run, "execute", lambda *a, **kw: pytest.fail("No paid tasks without tracing"))
    invocation = CliRunner().invoke(midterm_eval.main, ["--require-langfuse"])
    assert invocation.exit_code == 1
    path, = tmp_path.glob("runs/midterm-*/report.json")
    assert json.loads(path.read_text())["requests"] == 0


@pytest.mark.parametrize(("missing_usage", "expected"), [(False, 48), (True, None)])
def test_model_limit_does_not_pollute_token_count(tmp_path, missing_usage, expected):
    usage = {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
    replies = [tool_reply("read_docs", f"docs-{i}", {}, None if missing_usage and i == 0 else usage)
               for i in range(16)]
    result = run_agent(Replay(responses=replies), ShopTools(tmp_path).tools(), "Read the manual.")
    assert result.answer
    assert result.agent_tokens == expected
