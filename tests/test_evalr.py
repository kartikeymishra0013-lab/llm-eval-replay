import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from evalr.cli import app
from evalr.datasets import load, signature, trace_case
from evalr.metrics import cosine, exact_match, guardrails, judge, percentile
from evalr.models import CalibrationCase, Case, Trace
from evalr.providers import (
    DemoClient,
    Groq,
    HashEmbedder,
    OpenAICompatible,
    ProviderError,
    Router,
    make_client,
    make_embedder,
)
from evalr.report import render
from evalr.runner import evaluate, execute, gate, replay
from evalr.storage import Store

ROOT = Path(__file__).parents[1]
GOLDEN = ROOT / "demo/golden.yaml"
CAL = ROOT / "demo/calibration.jsonl"
TRACES = ROOT / "demo/traces.jsonl"


def test_baseline_regression_and_report(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    cases = load(GOLDEN, Case)
    calibration = load(CAL, CalibrationCase)
    assert len(cases) == 30 and len(calibration) == 10
    fixture = DemoClient("demo-good")
    baseline = execute(
        cases, fixture, fixture, HashEmbedder(), store, calibration=calibration, promote=True
    )
    assert baseline.metrics.groundedness == 1
    assert baseline.metrics.guardrail_pass_rate == 1
    assert baseline.metrics.judge_agreement == 1
    assert baseline.metrics.judge_false_positive_rate == 0
    assert baseline.metrics.token_known_turns == 0
    assert gate(baseline) == ["No comparable baseline (promote one first)"]
    candidate = execute(
        cases, DemoClient("demo-bad"), fixture, HashEmbedder(), store, calibration=calibration
    )
    assert candidate.baseline_id == baseline.id
    assert candidate.metrics.regressions == 4
    assert len(gate(candidate)) == 2
    assert "Unsupported answer." in candidate.results[0].diff
    assert store.baseline(candidate.suite).id == baseline.id
    report = tmp_path / "site" / "index.html"
    render(store, report)
    assert "REGRESSION" in report.read_text()
    assert len(store.history()) == 2


def test_replay(tmp_path):
    traces = load(TRACES, Trace)
    assert len(traces) == 8
    fixture = DemoClient()
    run = replay(traces, fixture, fixture, HashEmbedder(), Store(tmp_path / "db"))
    assert run.results[2].previous_response == traces[2].response
    assert "48 hours" in run.results[2].diff and "24 hours" in run.results[2].diff
    assert run.results[2].previous_latency_ms == traces[2].latency
    assert run.results[2].previous_tokens == traces[2].tokens
    assert trace_case(traces[0]).id == traces[0].trace_id


def test_dataset_formats(tmp_path):
    case = load(GOLDEN, Case)[0]
    p = tmp_path / "cases.jsonl"
    p.write_text(case.model_dump_json() + "\n")
    assert load(p, Case) == [case]
    p = tmp_path / "cases.json"
    p.write_text(json.dumps([case.model_dump()]))
    assert load(p, Case) == [case]
    p.write_text("[]")
    with pytest.raises(ValueError):
        load(p, Case)
    with pytest.raises(ValueError):
        signature([case, case])
    p = tmp_path / "file.txt"
    p.write_text("abc")
    with pytest.raises(ValueError):
        load(p, Case)
    assert signature([case]) == signature([case.model_copy()])


def test_metrics():
    assert exact_match(" A  B ", "a b")
    assert cosine([1, 0], [0, 1]) == 0
    assert cosine([1, 0], [1, 0]) == 1
    assert cosine([0, 0], [1, 0]) == 0
    with pytest.raises(ValueError):
        cosine([1], [1, 2])
    assert percentile([1, 3], 0.5) == 2
    assert percentile([], 0.95) is None
    case = Case(
        id="1",
        input="x",
        context="x",
        expected_answer="x",
        json_schema={"type": "object", "required": ["a"]},
    )
    assert guardrails(case, '{"a":1}')["json_schema"]
    assert not guardrails(case, "fake@example.com")["pii"]
    assert not guardrails(case, "I don't know.")["refusal"]
    assert not guardrails(case, "{}")["json_schema"]
    assert not guardrails(case, "invalid")["json_schema"]
    assert guardrails(case.model_copy(update={"expect_refusal": True}), "I can't answer")["refusal"]


def test_adapters(monkeypatch):
    for key in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(key, raising=False)

    def handler(req):
        if req.url.path.endswith("embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [{"index": 1, "embedding": [2, 3]}, {"index": 0, "embedding": [1, 2]}]
                },
            )
        assert req.headers["Authorization"] == "Bearer synthetic"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    transport = httpx.MockTransport(handler)
    client = OpenAICompatible(
        "test", "model", "https://example.test/v1", "synthetic", (1, 2), transport=transport
    )
    completion = client.complete("system", "prompt")
    assert completion.cost_usd == pytest.approx(0.0002)
    assert completion.tokens.known
    assert client.embed(["a", "b"]) == [[1, 2], [2, 3]]
    assert Groq("model", "synthetic", transport=transport).complete("s", "p").provider == "groq"
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    monkeypatch.setenv("GROQ_API_KEY", "synthetic")
    monkeypatch.setenv("OPENAI_INPUT_USD_PER_MTOK", "1")
    monkeypatch.setenv("OPENAI_OUTPUT_USD_PER_MTOK", "2")
    assert make_client("openai:m").model == "m"
    assert make_client("groq:m").model == "m"
    assert make_client("demo:m").model == "m"
    assert make_embedder("hash").name.startswith("offline")
    assert make_embedder("text-embedding-3-small").name.startswith("embedding:")
    for spec in ["bad", "unknown:m"]:
        with pytest.raises(ValueError):
            make_client(spec)


def test_retry_fallback():
    attempts = []

    def fail(req):
        attempts.append(req)
        return httpx.Response(429)

    bad = OpenAICompatible(
        "bad", "m", "https://example.test", "x", transport=httpx.MockTransport(fail)
    )
    router = Router([bad, DemoClient()], retries=1, backoff=0)
    result = router.complete("system", json.dumps({"id": "a", "context": "A"}))
    assert result.attempts == 3 and len(attempts) == 2
    with pytest.raises(ProviderError):
        Router([bad], retries=0).complete("s", "p")
    with pytest.raises(ValueError):
        Router([])
    permanent = OpenAICompatible(
        "bad",
        "m",
        "https://example.test",
        "x",
        transport=httpx.MockTransport(lambda req: httpx.Response(401)),
    )
    assert (
        Router([permanent, DemoClient()], retries=3)
        .complete("s", json.dumps({"id": "a", "context": "A"}))
        .attempts
        == 2
    )


def test_error_and_escaping(tmp_path):
    bad = OpenAICompatible(
        "bad",
        "m",
        "https://example.test",
        "x",
        transport=httpx.MockTransport(lambda req: httpx.Response(500)),
    )
    fixture = DemoClient()
    case = Case(id="1", input="<script>alert(1)</script>", context="A", expected_answer="A")
    result = evaluate(case, Router([bad], retries=0), fixture, HashEmbedder(), "s")
    assert result.error == "ProviderError"
    with pytest.raises(ValueError):
        execute(
            [case],
            Router([bad], retries=0),
            fixture,
            HashEmbedder(),
            Store(tmp_path / "db"),
            promote=True,
        )
    execute([case], fixture, fixture, HashEmbedder(), Store(tmp_path / "db"))
    render(Store(tmp_path / "db"), tmp_path / "report.html")
    assert "<script>alert(1)</script>" not in (tmp_path / "report.html").read_text()
    with pytest.raises(ValueError):
        render(Store(tmp_path / "empty"), tmp_path / "empty.html")
    with pytest.raises(ValueError):
        judge(
            OpenAICompatible(
                "judge",
                "m",
                "https://example.test",
                "x",
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(
                        200,
                        json={
                            "choices": [
                                {"message": {"content": '{"grounded":"true","reason":"bad"}'}}
                            ]
                        },
                    )
                ),
            ),
            "ctx",
            "q",
            "a",
        )


def test_cli(tmp_path):
    runner = CliRunner()
    db = str(tmp_path / "db")
    args = ["--db", db, "--calibration", str(CAL)]
    result = runner.invoke(app, ["run", "--dataset", str(GOLDEN), "--baseline", *args])
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        app, ["run", "--dataset", str(GOLDEN), "--model", "demo:demo-bad", "--check", *args]
    )
    assert result.exit_code == 1
    assert "Groundedness dropped" in result.output
    result = runner.invoke(app, ["replay", "--traces", str(TRACES), *args])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["report", "--db", db, "--output", str(tmp_path / "report.html")])
    assert result.exit_code == 0
    assert runner.invoke(app, ["run", "--baseline", "--check", *args]).exit_code == 2
    assert runner.invoke(app, ["replay", "--baseline", "--check", *args]).exit_code == 2


def test_promotion_and_gate_boundary(tmp_path):
    fixture = DemoClient()
    cases = load(GOLDEN, Case)
    store = Store(tmp_path / "db")
    run = execute(cases, fixture, fixture, HashEmbedder(), store, promote=True)
    assert CliRunner().invoke(app, ["baseline", "--db", str(tmp_path / "db")]).exit_code == 0
    other = execute(cases, fixture, fixture, HashEmbedder(), store)
    assert not gate(other)
    at_limit = other.model_copy(
        update={
            "metrics": other.metrics.model_copy(update={"groundedness": 0.95, "regressions": 3})
        }
    )
    assert not gate(at_limit)
    store.promote(other)
    assert store.baseline(run.suite).id == other.id
    errored = other.model_copy(update={"metrics": other.metrics.model_copy(update={"errors": 1})})
    assert gate(errored) == ["Evaluation errors occurred"]
    with pytest.raises(ValueError):
        store.promote(errored)
    assert CliRunner().invoke(app, ["baseline", "--db", str(tmp_path / "new")]).exit_code != 0
