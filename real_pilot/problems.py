"""Problem / Benchmark dataclasses and I/O helpers.

A Problem carries:
    pid          unique id
    domain       "math" | "code"
    statement    natural-language task
    answer       ground-truth answer (string / parseable expression)
    metadata     {"source": "gsm8k" | "synthetic",
                  "generator_family": "F_A" | ...,
                  "difficulty": float | None}

Benchmark is just a list of Problems with a name + metadata.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Problem:
    pid: str
    domain: str                       # "math" | "code"
    statement: str
    answer: str                       # canonical gold answer
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class Benchmark:
    name: str
    problems: List[Problem]
    generator_family: Optional[str] = None
    gatekeeper_family: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.problems)

    def to_jsonl(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.write(json.dumps({
                "__meta__": True,
                "name": self.name,
                "generator_family": self.generator_family,
                "gatekeeper_family": self.gatekeeper_family,
                "metadata": self.metadata,
                "n": len(self.problems),
            }, ensure_ascii=False) + "\n")
            for p in self.problems:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def from_jsonl(cls, path: Path) -> "Benchmark":
        path = Path(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        meta = json.loads(lines[0])
        probs = [Problem(**json.loads(l)) for l in lines[1:] if l.strip()]
        return cls(
            name=meta["name"],
            problems=probs,
            generator_family=meta.get("generator_family"),
            gatekeeper_family=meta.get("gatekeeper_family"),
            metadata=meta.get("metadata", {}),
        )
