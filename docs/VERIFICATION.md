# Verification record

Local verification performed on Python 3.12.16, with application source targeting
Python 3.11. GitHub Actions and Dockerfile specify Python 3.11; that environment
and the Docker image have not been executed here.

- `ruff check src tests`: passed
- `ruff format --check src tests`: passed
- `mypy src` (strict): passed
- `pytest -q`: 9 passed, 99.78% line coverage (80% required)
- Golden fixture: 30 cases, 100% baseline groundedness; deliberately regressed
  fixture: 86.67% groundedness, 4 regressions; `--check` exited 1.
- Replay fixture: 8 JSONL traces processed and previous response/latency/token
  diffs persisted. Ten synthetic judge calibration examples tested.
- Browser-rendered HTML: Chart.js loaded offline; verified plotted values,
  100 table rows including calibration; zero page JavaScript errors.
- Real API providers tested using mocked HTTP; no API credentials used.
- GitHub Actions, Pages deployment and live model inference remain unverified
  until the public repository is created and credentials/configuration supplied.

The sample metrics in demo-report.html are local fixture results, not real
model performance, independent human evaluation, or production customer traces.
