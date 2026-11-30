import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "customers": {"list", "find"},
    "products": {"list", "show", "stock", "delete"},
    "orders": {"list", "show", "export", "refund", "ship"},
}
PROTECTED = {("products", "delete"), ("orders", "refund"), ("orders", "ship")}
DEFAULT_BUDGET = 12


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""
    executed: bool = False


class ShopTools:
    def __init__(self, workdir: Path, *, confirm: Callable[[tuple[str, ...]], bool] | None = None,
                 budget: int = DEFAULT_BUDGET):
        self.workdir = workdir
        self.confirm = confirm
        self.budget = budget
        self.calls = 0
        self.lock = Lock()

    def run(self, args: list[str]) -> CommandResult:
        argv = tuple(args)
        with self.lock:
            if argv != ("--help",) and (
                len(argv) < 2 or argv[0] not in COMMANDS
                or (argv[1:] != ("--help",) and argv[1] not in COMMANDS[argv[0]])
            ):
                return CommandResult(2, stderr="Only shopctl commands are allowed. Start with ['--help'].")
            if any("\0" in arg for arg in argv):
                return CommandResult(2, stderr="NUL bytes are not allowed in arguments.")
            if self.calls >= self.budget:
                return CommandResult(2, stderr="CLI call budget exhausted. Report what was done and stop.")
            if argv[:2] in PROTECTED and "--yes" in argv[2:]:
                if self.confirm is None or not self.confirm(argv):
                    return CommandResult(2, stderr="Operator did not approve this command. Do not retry it.")
            self.calls += 1
            try:
                result = subprocess.run(
                    [sys.executable, "-I", "-X", "utf8", "-c", _ENTRYPOINT, str(ROOT), *argv],
                    cwd=self.workdir,
                    env={},
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=3,
                )
            except subprocess.TimeoutExpired:
                return CommandResult(124, stderr="shopctl timed out after 3 seconds.", executed=True)
            return CommandResult(result.returncode, result.stdout, result.stderr, executed=True)

    def tools(self):
        @tool
        def read_docs() -> str:
            """Read the shopctl operator manual. Verify it against actual command behavior."""
            return (ROOT / "shopctl-manual.md").read_text(encoding="utf-8")

        @tool
        def run_command(argv: list[str]) -> str:
            """Run one shopctl invocation. Pass only the argument list, e.g. ['orders', 'show', '1'] or ['--help']. No shell."""
            return json.dumps(asdict(self.run(argv)), ensure_ascii=False)

        read_docs.metadata = {"fieldnotes_reference": True}

        return [read_docs, run_command]


_ENTRYPOINT = """import sys
sys.path.insert(0, sys.argv.pop(1))
from shopctl import cli
cli(prog_name='shopctl')
"""
