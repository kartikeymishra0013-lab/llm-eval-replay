from importlib.resources import files
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape

from .storage import Store


def render(store: Store, output: Path) -> None:
    runs = store.history()
    if not runs:
        raise ValueError("No runs to report")
    latest = runs[-1]
    comparable = [run for run in runs if run.suite == latest.suite]
    trend = [
        {
            "label": r.created_at.strftime("%m-%d %H:%M") + " " + r.id[:6],
            "grounded": round(r.metrics.groundedness * 100, 2),
            "guardrail": round(r.metrics.guardrail_pass_rate * 100, 2),
            "semantic": round(r.metrics.semantic_mean * 100, 2),
            "p50": r.metrics.latency_p50_ms,
            "p95": r.metrics.latency_p95_ms,
            "regressions": r.metrics.regressions,
        }
        for r in comparable
    ]
    env = Environment(loader=PackageLoader("evalr"), autoescape=select_autoescape(["html"]))
    chart_js = files("evalr").joinpath("static/chart.umd.js").read_text(encoding="utf-8")
    html = env.get_template("report.html").render(
        runs=runs, latest=latest, trend=trend, chart_js=chart_js
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
