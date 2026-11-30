import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_LINES = 60
VERSION = re.compile(r"\d{6,}\.md")


@dataclass(frozen=True)
class Snapshot:
    version: str | None = None
    text: str = ""


class Memory:
    def __init__(self, directory: Path):
        self.directory = directory

    def load(self) -> Snapshot:
        if not self.directory.exists():
            return Snapshot()
        versions = (path for path in self.directory.iterdir() if VERSION.fullmatch(path.name))
        latest = max(versions, key=lambda path: int(path.stem), default=None)
        return Snapshot(latest.name, latest.read_text(encoding="utf-8")) if latest else Snapshot()

    def save(self, text: str, *, previous: Snapshot | None = None) -> Snapshot:
        current = self.load()
        if previous is not None and previous != current:
            raise RuntimeError("The cheatsheet changed during this task. Use a separate --memory-dir for parallel runs.")
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("```")]
        if not lines:
            return current
        notes = "\n".join(lines[:MAX_LINES]) + "\n"
        number = int(Path(current.version).stem) + 1 if current.version else 1
        version = f"{number:06}.md"
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=self.directory, encoding="utf-8", delete=False) as stream:
            pending = Path(stream.name)
            try:
                stream.write(notes)
                stream.close()
                os.link(pending, self.directory / version)
            finally:
                pending.unlink()
        return Snapshot(version, notes)
