# epftoolbox2

Electricity price forecasting library (a rewrite of Lago et al.'s epftoolbox): download market data, build features, run rolling-window forecasts, evaluate. It is used for research, so a methodological error (look-ahead, DST misalignment, models compared on different samples) is worse than a crash: it produces wrong numbers that look fine.

## Research invariants
- A forecast issued on day D may use only information available at issue time. Training targets end at D-1 for a model with the default `newest_target="d-1"`; one with `newest_target="published"` trains on the newest targets its rule calls known by the issue time, up to the first that isn't, and never on a row dated D or later. Don't move either boundary, or the default, unless asked.
- Local calendar days, not 24-hour offsets, define "same hour yesterday" (DST days have 23 or 25 hours).
- Compare models only on identical forecast keys, and report how many forecasts each model produced.
- Same data and config must give the same numbers. `tests/test_golden_metrics.py` pins them; update the golden file only for an intended change and explain it.
- Known methodology issues are pinned by `xfail(strict=True)` tests in `tests/test_known_issues.py`. Don't fix them as a side effect of other work; fix them as their own change.

## Checking your work
The whole fast suite is about 8,500 tests and takes well over 5 minutes on 12 cores. Work with the tests near your change and run the whole suite once, before the work is handed over or merged.

| When | Command |
|---|---|
| While working | `uv run pytest <files> -q`; `python3 .claude/hooks/affected_tests.py [changed files]` lists the test files nearest a change. Leave out `-n` for one or two files: a worker takes 10 s to start |
| Before handing over | `uv run pytest -m "not integration" -n auto --dist worksteal -q`, in the background |
| Lint and format | `uv run ruff check .`, `uv run ruff format .` (line length 120) |
| Docs | `uv run pytest tests/test_docs_code.py -q` checks every python block in README.md and `docs/` against the real signatures: fix a failing block, `nocheck` is for blocks that aren't runnable Python. `uv run python .claude/skills/docs-sync/scripts/check_docs.py` finds missing pages and parameters |
| Numbers on real data | the `experiment-check` skill |

- A bug fix comes with a test that fails without it. Report what you ran and what you didn't, with counts.
- Integration and example tests (`-m integration`, `-m examples`) hit live APIs and need `ENTSOE_API_KEY`. Run them only when asked, with the key on the command line, never in a file.
- `.python-version` pins free-threaded 3.14t; CI runs 3.11 to 3.15, so use no syntax newer than 3.11 in the package. CI runs only on pull requests into `main`. Its 3.15 and `newest-dependencies` jobs install the newest releases instead of `uv.lock`, so an upstream release can break them alone.
- Dependencies live only in `pyproject.toml`; run `uv lock` after changing them.

Hooks: an edited `.py` file is formatted and linted; when a turn changed Python files, ruff and the tests nearest the change run before it ends (`EPF_SKIP_STOP_CHECKS=1` turns that off); `git commit` is blocked when the changes hold something that looks like an API key.

## Map
`DataPipeline` (sources → transformers → validators, UTC in, cached per source) produces one DataFrame. `ModelPipeline` fits one model per (period of day, horizon, run day) in a process pool and stores the results (resumable); evaluators and exporters run over an `EvaluationReport`. `Workflow` runs both from YAML.

Read the docs page of an area before its code: several modules have thousands of lines (`information_set.py`, `models/base.py`, `pipelines/model_pipeline.py`), so search them for the symbol instead of reading them whole. The rules in `.claude/rules/` load when you open a file of their area and hold what must not change there.

| Area | Code (`epftoolbox2/`) | Docs (`docs/src/content/docs/`) |
|---|---|---|
| Sources, transformers, validators, caching | `data/`, `pipelines/data_pipeline.py` | `data-sources/`, `transformers/`, `validators/`, `data-pipeline/` |
| What is known when (look-ahead checks) | `information_set.py`, `results/availability.py`, `verification.py` | `model-pipeline/information-set.mdx`, `verification.mdx` |
| A run: tasks, windows, refits, workers | `models/base.py`, `_worker.py`, `_calendar.py`, `_units.py` | `model-pipeline/forecasting.mdx`, `time-and-calendars.mdx`, `training-windows.mdx` |
| Predictor lists and functions | `models/context.py` | `model-pipeline/predictor-functions.mdx` |
| Linear models and their shared-sums engine | `models/ols.py`, `lasso.py`, `ridge.py`, `lear.py`, `_engine*.py`, `_lars*.py` | `models/lear.mdx`, `model-pipeline/engine.mdx` |
| Trees, networks, foundation and in-context models | `models/gbm.py`, `hgb.py`, `torch_model.py`, `mlp.py`, `foundation.py`, `_in_context.py`, `_cards.py` | `models/overview.mdx` (families, extras, licences) |
| Models built on others: residual, shape, pooled zones, chained runs | `models/residual.py`, `shape.py`, `pooled.py`, `_chained.py`, `data/sources/forecast.py` | `models/residual.mdx`, `shape.md`, `pooled.md`, `model-pipeline/chaining.mdx`, `zones.mdx` |
| Stored results, resume, manifests | `results/store.py`, `parquet_store.py`, `manifest.py` | `model-pipeline/caching.mdx`, `results.md` |
| Metrics, tests, ensembles, exporters | `evaluators/`, `results/report.py`, `ensembles/`, `exporters/` | `evaluators/`, `model-pipeline/comparing-models.md`, `ensembles.mdx` |
| Search | `tune/` | `model-pipeline/hyperparameter-search.mdx` |
| Live operation | `pipelines/_live.py`, `results/live.py`, `monitor.py`, `data/archive.py`, `clock.py` | `operations/` |

Facts that cut across areas:
- Column suffixes are relative to the row's local date D: `x_d-k` is x on D-k, `x_d+h` is x on D+h as known on D, targets are `{target}_d+{h}`.
- A live forecast is the backtest's record of the same pipeline over the same frame, to the bit (`tests/test_simulated_week.py`).
- The engine is on by default and gives a model the same bits alone, in any group and at any process count, within a small tolerance of `engine="off"`.
- `import epftoolbox2` and the core models import no optional package. Each heavy family is an extra, imported at its first fit; weights come only from `epf weights fetch`, never during a run.
- Every clock read and sleep goes through `epftoolbox2.clock`.
- A component class must be in `COMPONENT_REGISTRY` (`pipelines/data_pipeline.py`, `pipelines/model_pipeline.py`) to load from YAML.

## Changing the public API
- New source, transformer, validator, model, evaluator or exporter: use the `add-component` skill; it touches about eight places.
- A change to public classes, parameters, defaults or behaviour reaches README.md, `docs/` and the Unreleased section of `reference/release-notes.md`, and the examples when the typical workflow changes. `llms.txt` is an index of `docs/`: one bullet per page and a few essential rules. The `docs-sync` agent does this.
- Changes under `models/`, `data/transformers/`, `evaluators/`, `results/` or `information_set.py`: have the `forecast-methodology-reviewer` agent review the diff.

## Git
- One branch per change (`feat/…`, `fix/…`, `chore/…`, `docs/…`), conventional commit prefixes, no AI attribution in commits, pull requests, code or docs. Never push without being asked.
- Several worktrees of this repository are often in use at once. They share one stash, so don't use `git stash`, and work in another worktree only when the task names it.
- The version is set in `pyproject.toml` and `epftoolbox2/__init__.py`; the `release` skill bumps both.
