# llm-eval-replay

A small, production-style Python harness for golden-set evaluation, trace replay,
LLM-as-judge calibration and regression gates. **Only fictional travel FAQ data
is included.** It is not a claim of production deployment or model performance.

## Problem

LLM apps can regress when prompts, model vendors or routing rules change. A
passing safety guardrail alone does not establish factual accuracy. This project
keeps a repeatable reference suite, replays recorded turns against a candidate,
stores individual verdicts and compares quality, latency and cost against a
deliberately promoted baseline.

## Quickstart (four commands, Python 3.11)

From the repository root:

```bash
python -m pip install -e '.[dev]'
evalr run --baseline
evalr run --model demo:demo-bad
evalr report
```

Open `reports/index.html`. The included offline fixture deliberately changes
four answers to make regressions visible. It requires no API key, internet
access or paid inference. Running the third command with `--check` exits 1:
that is the expected negative control, not a broken installation.

![Actual rendered synthetic evaluation report](docs/report.png)

**GitHub Pages preview:** [expected project URL](https://kartikeymishra0013-lab.github.io/llm-eval-replay/).
Deployment is pending repository creation and Pages configuration; the local
HTML is fully usable. Do not interpret fixture results as live-model results.

## Architecture

```mermaid
flowchart LR
    A[Golden YAML / JSONL] --> C[Typer CLI]
    B[Recorded trace JSONL] --> C
    C --> D[Runner / replay]
    D --> E[Retry + fallback router]
    E --> F[OpenAI-compatible]
    E --> G[Groq]
    E --> H[Offline fixture]
    D --> I[Exact / embedding cosine]
    D --> J[Groundedness judge]
    K[10 labelled calibration cases] --> J
    D --> L[PII / refusal / JSON schema]
    I --> M[(SQLite runs & baselines)]
    J --> M
    L --> M
    E --> M
    M --> N[Jinja2 + Chart.js report]
    M --> O[CI regression gate]
    N --> P[GitHub Pages on main]
```

## Real API providers

Set secrets in your environment (never commit them). Examples:

```bash
# Set OPENAI_API_KEY securely in your shell first.
evalr run --model openai:gpt-4o-mini --judge openai:gpt-4o-mini \
  --embedding text-embedding-3-small --baseline
evalr run --model openai:gpt-4o-mini --judge openai:gpt-4o-mini \
  --embedding text-embedding-3-small --prompt-file demo/system_prompt.txt --check
evalr report
```

To route through Groq and fall back to OpenAI-compatible:

```bash
# Set GROQ_API_KEY and OPENAI_API_KEY; use a model ID available in your account.
evalr run --model groq:YOUR_GROQ_MODEL --fallback openai:gpt-4o-mini \
  --judge openai:gpt-4o-mini --embedding text-embedding-3-small
```

The OpenAI-compatible adapter accepts `OPENAI_BASE_URL` (default
`https://api.openai.com/v1`). The Groq adapter uses its OpenAI-compatible API.
Embeddings use the OpenAI-compatible embedding endpoint independently of the chat
provider. Define a separate judge spec where practical. A new judge or embedding
model starts a new comparison cohort; first establish a baseline.

Prices are deliberately not hard-coded. Configure the actual model's published
per-million-token prices via `OPENAI_INPUT_USD_PER_MTOK`,
`OPENAI_OUTPUT_USD_PER_MTOK`, `GROQ_INPUT_USD_PER_MTOK` and
`GROQ_OUTPUT_USD_PER_MTOK`. If a provider or price is unknown the cost metric is
unknown, not zero. Ensure prices correspond to the model actual used; the
single price pair per provider is a v0.1 limitation. No actual API calls have
been made by the offline demo.

## Golden sets and replay

A YAML or JSON(L) case has:

```yaml
- id: faq-example
  input: "When does check-in close?"
  context: "Fictional policy: check-in closes 60 minutes before departure."
  expected_answer: "Check-in closes 60 minutes before departure."
  tags: [check-in]
  expect_refusal: false
```

`json_schema` is optional; `expect_refusal` defaults to false. The 30-case golden
set includes answerable, unsupported, privacy and structured-response prompts.
Trace replay consumes JSONL with the same input/context intent and observed
output/telemetry:

```json
{"trace_id":"trace-example","prompt":"When does check-in close?","response":"At 60 minutes.","context":"Closes 60 minutes before departure.","expected_answer":"60 minutes.","latency":350,"tokens":{"input":80,"output":6},"tags":["check-in"]}
```

```bash
evalr replay --traces demo/traces.jsonl --baseline
evalr replay --traces demo/traces.jsonl --prompt-file demo/system_prompt.txt
evalr report
```

Latency is in milliseconds. Traces' recorded response, latency and token
counts remain visible alongside the candidate. If no trusted expected answer
is provided, the previous response serves as a similarity reference only;
it is not assumed correct, and groundedness is still judged against context.
The harness replays the text prompt/context, not tool calls, side effects,
stream events or provider-specific conversational state.

## Metrics and gates

| Signal | Definition |
|---|---|
| Exact | Case-folded and whitespace-normalized string comparison |
| Semantic | Cosine of candidate/reference embedding vectors (mean per run) |
| Groundedness | Binary LLM judge using context, question, answer and stored rationale |
| Guardrails | PII regex, expected refusal, optional JSON-schema validity; all required |
| Latency | End-to-end candidate router latency incl. retries/fallback; p50/p95 |
| Usage | Actual provider input/output tokens when returned; coverage count shown |
| Cost | Candidate successful completions × configured rates; unknown if incomplete |
| Regression | Previously passing case becomes failing against last promoted baseline |
| Calibration | Agreement and false-positive rate on ten manually authored synthetic labels |

A case passes when the judge and guards pass, no evaluation error occurs, and
exact match or cosine ≥ 0.85. An error cannot count as a pass. A regression is
not merely a changed answer. Baselines are append-only runs and an explicit
SQLite pointer scoped to the same suite identity (case IDs/content, mode,
judge name/model, embedding and rubric version). A changed dataset/scorer cannot
silently compare to an unrelated baseline. Generation prompt/model may vary.

`evalr run --check` or `evalr replay --check` returns 1 if groundedness decreases
by **more than 5% relative** to baseline or more than three regressions occur,
or there are evaluation errors or no comparable baseline. `--baseline`
promotes a newly recorded reference; `evalr baseline` promotes the latest
saved run explicitly, intended after a successful gate. Do not promote an
unreviewed failing candidate.

Calibration labels consist of five supported and five unsupported answers
authored for this synthetic domain. Positive means “grounded”; FPR is the
proportion of labelled unsupported answers incorrectly judged grounded.
The ten labels are a smoke calibration, not independent expert validation.
Fixture judge uses a substring rule; live judge uses the rubric and stores
verdicts with reason/model. Inspect disagreements before trusting a judge.

## CI / GitHub Pages

1. Enable Actions. Under Settings → Pages choose **GitHub Actions** as the source
   ([GitHub's instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)).
2. Optionally set repository secret `OPENAI_API_KEY` and repository variables
   `EVAL_MODEL`, `JUDGE_MODEL`, and input/output price rates. Defaults use
   `gpt-4o-mini` as a configurable inexpensive candidate/judge. Without the
   key (including fork PRs) the job explicitly runs the offline fixture.
3. Push main and wait for the workflow. PRs run lint, static typing, coverage,
   evaluation and gates and upload a report artifact. Successful main runs
   retain a baseline DB artifact; the next run restores it. If there is no
   prior baseline on a PR, the base revision is evaluated first, not the
   candidate. Dataset or scorer changes require a reviewed new baseline.
4. Only successful main builds deploy the synthetic HTML report to Pages.
   Fork PRs never receive repository secrets. Never use the public workflow
   for actual customer traces.

For PRs, the workflow uses the base SHA to bootstrap when no compatible
history exists; changed schemas, datasets or scorer identities require explicit
migration/review rather than bypassing the gate. Artifact retention is 90 days.
Live model results are inherently stochastic; no fixed production SLA is
suggested by these thresholds.

## Test and run in a container

```bash
make check
docker build -t llm-eval-replay .
docker run --rm llm-eval-replay run
```

Coverage is enforced at ≥80%. The provider tests mock HTTP response bodies,
including rate-limit retry, fallback, usage and embedding order. The CLI tests
exercise baseline selection, failing regression gates, replay and HTML escaping.
The packaged report includes Chart.js 4.4.9 under its MIT license, so the
generated HTML works offline without CDN access.

## Design decisions and trade-offs

- **SQLite + Pydantic:** portable local database and explicit schema, not a
  multi-tenant evaluation service. Sequential synchronous execution is easy to
  inspect and reproduce; parallel jobs and distributed traces are future work.
- **Configurable providers:** no proprietary SDK dependency. Retry only transient
  HTTP/transport failures and fall back after bounded attempts; no retries for
  ordinary permanent 4xx. Errors are typed, not provider payloads. Fallback
  cost tracks the successful completion only; failed billable attempts, judge
  and embedding calls are not included. Budget them separately.
- **Transparent metric limits:** lexical hashes are deterministic *not semantic
  language embeddings*. Use a real embedding endpoint for meaning-based
  similarity. Cosine is not proof of correctness. Judge errors fail closed;
  the rubric isn't a factual oracle. Judge calibration needs a larger
  independently labelled set, inter-rater agreement and periodically refreshed
  adversarial cases for real deployment.
- **Privacy:** the regex guardrail is a heuristic, not comprehensive PII
  protection. It checks outputs, not all data flows. Reports and the SQLite
  history store inputs and outputs verbatim; only synthetic cases are shipped.
  Redact and obtain permission for any private traces *before* loading them.
  Reports autoescape untrusted text; no live production access or customer data.
- **Baseline discipline:** cohort fingerprint prevents apples-to-oranges
  comparisons. Model temperature is set to zero where supported but vendor
  nondeterminism persists. Persist run IDs, time, candidate/provider/model,
  prompt, judge, embeddings, per-case verdict, latency and token counts; for
  audit-grade usage additionally pin exact model snapshots, config and datasets,
  and record Git SHA/dependency lock.
- **Offline-first:** bundled demo and static reports allow review without an
  API key. Live provider and Pages functionality require credentials and repo
  configuration, and must be separately verified.

## License

MIT. See LICENSE; bundled Chart.js carries its own MIT license.
