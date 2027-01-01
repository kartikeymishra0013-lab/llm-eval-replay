import hashlib
import json
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

from .models import Case, Trace

T = TypeVar("T", bound=BaseModel)


def load(path: Path, model: type[T]) -> list[T]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        rows = yaml.safe_load(raw)
    elif path.suffix == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    elif path.suffix == ".json":
        rows = json.loads(raw)
    else:
        raise ValueError(f"Unsupported dataset format: {path.suffix}")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset must be a non-empty list")
    return [model.model_validate(row) for row in rows]


def signature(cases: list[Case]) -> str:
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("IDs must be unique")
    payload = [case.model_dump(mode="json") for case in sorted(cases, key=lambda c: c.id)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def trace_case(trace: Trace) -> Case:
    return Case(
        id=trace.trace_id,
        input=trace.prompt,
        context=trace.context,
        expected_answer=trace.expected_answer or trace.response,
        tags=trace.tags,
        expect_refusal=trace.expect_refusal,
        json_schema=trace.json_schema,
    )
