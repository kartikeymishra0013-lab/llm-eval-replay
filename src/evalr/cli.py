from pathlib import Path
from typing import Annotated

import typer

from .datasets import load
from .models import CalibrationCase, Case, Run, Trace
from .providers import Router, make_client, make_embedder
from .report import render
from .runner import DEFAULT_PROMPT, execute, gate
from .runner import replay as replay_traces
from .storage import Store

app = typer.Typer(no_args_is_help=True, help="Evaluate and replay LLM turns.")
DB = Path("reports/evals.sqlite")
CAL = Path("demo/calibration.jsonl")


def _print(run: Run, check: bool) -> None:
    typer.echo(run.metrics.model_dump_json(indent=2))
    typer.echo(f"Run: {run.id} | Baseline: {run.baseline_id or 'none'}")
    if check:
        reasons = gate(run)
        if reasons:
            typer.echo("; ".join(reasons), err=True)
            raise typer.Exit(1)


def _router(model: str, fallback: str | None) -> Router:
    return Router([make_client(spec) for spec in [model, fallback] if spec])


@app.command()
def run(
    dataset: Path = Path("demo/golden.yaml"),
    model: str = "demo:demo-good",
    judge: str = "demo:fixture-judge",
    embedding: str = "hash",
    fallback: str | None = None,
    prompt_file: Path | None = None,
    calibration: Path | None = CAL,
    db: Path = DB,
    baseline: Annotated[bool, typer.Option(help="Promote this run as baseline.")] = False,
    check: Annotated[
        bool, typer.Option(help="Fail on regressions against existing baseline.")
    ] = False,
) -> None:
    if baseline and check:
        raise typer.BadParameter("Do not promote and check in the same run")
    result = execute(
        load(dataset, Case),
        _router(model, fallback),
        _router(judge, None),
        make_embedder(embedding),
        Store(db),
        prompt=prompt_file.read_text() if prompt_file else DEFAULT_PROMPT,
        calibration=load(calibration, CalibrationCase) if calibration else None,
        promote=baseline,
    )
    _print(result, check)


@app.command()
def replay(
    traces: Path = Path("demo/traces.jsonl"),
    model: str = "demo:demo-good",
    judge: str = "demo:fixture-judge",
    embedding: str = "hash",
    fallback: str | None = None,
    prompt_file: Path | None = None,
    calibration: Path | None = CAL,
    db: Path = DB,
    baseline: bool = False,
    check: bool = False,
) -> None:
    if baseline and check:
        raise typer.BadParameter("Do not promote and check in the same run")
    result = replay_traces(
        load(traces, Trace),
        _router(model, fallback),
        _router(judge, None),
        make_embedder(embedding),
        Store(db),
        prompt_file.read_text() if prompt_file else DEFAULT_PROMPT,
        load(calibration, CalibrationCase) if calibration else None,
        baseline,
    )
    _print(result, check)


@app.command()
def report(db: Path = DB, output: Path = Path("reports/index.html")) -> None:
    render(Store(db), output)
    typer.echo(f"Report: {output}")


@app.command()
def baseline(db: Path = DB) -> None:
    """Promote the most recent saved run; use only following a successful gate."""
    store = Store(db)
    history = store.history()
    if not history:
        raise typer.BadParameter("No runs in database")
    selected = history[-1]
    store.promote(selected)
    typer.echo(f"Promoted: {selected.id}")
