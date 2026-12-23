---
title: API Reference
description: Complete API reference for epftoolbox2
---

## DataPipeline

```python
class DataPipeline:
    def __init__(
        self,
        sources: Optional[List[DataSource]] = None,
        transformers: Optional[List[Transformer]] = None,
        validators: Optional[List[Validator]] = None,
        source_validators: Optional[List[Validator]] = None,
        timezone: Optional[str] = None,  # the single place the market zone needs to be written; see Data Sources
        on_invalid: str = "warn",  # "warn" or "raise"
    ): ...

    def add_source(self, source: DataSource) -> "DataPipeline": ...
    def add_transformer(self, transformer: Transformer) -> "DataPipeline": ...
    def add_validator(self, validator: Validator) -> "DataPipeline": ...

    def run(
        self,
        start: Union[str, pd.Timestamp],  # Start date
        end: Union[str, pd.Timestamp],    # End date
        cache: Union[bool, str] = False,  # Caching option
        *,
        budget: Optional[float] = None,   # Seconds the sources may take, from now on the clock
        deadline: Union[None, str, pd.Timestamp] = None,  # An instant (naive: in `timezone`), or "HH:MM" today
        timeout: Optional[float] = None,  # Seconds per HTTP request, in place of each source's own
        retries: Optional[int] = None,    # Retries per HTTP request, in place of each source's own
        on_failure: str = "raise",        # "raise", or "cache" (with cache=True): an unreachable source's cached rows
        cache_writes: bool = True,        # False: read the caches, write nothing to them (a dry run's refresh)
    ) -> pd.DataFrame: ...                # last_refresh then holds a RefreshRecord of the run

    def save(
        self,
        path: Union[str, Path],
        include_secrets: bool = False,  # False writes api_key as a ${ENV_VAR} reference
    ) -> None: ...                      # Save to YAML

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DataPipeline": ...  # Load from YAML
```

`pipeline.last_refresh` says what the last `run` did, source by source (see
[Refresh with a budget](/epftoolbox2/data-pipeline/caching/#refresh-with-a-budget)):

```python
from epftoolbox2.data.refresh import RefreshError, RefreshRecord, SourceRefresh, SourceTimeout

class RefreshRecord:                        # DataPipeline.last_refresh
    start: pd.Timestamp                     # The run's range [start, end), UTC
    end: pd.Timestamp
    started: pd.Timestamp                   # The clock's now when the run began
    deadline: Optional[pd.Timestamp]        # The earlier of `deadline` and started + `budget`
    budget: Optional[float]                 # The run's arguments, as given (None: not given)
    timeout: Optional[float]
    retries: Optional[int]
    on_failure: str
    cache: str                              # "none", "sources" (cache=True) or "file" (a path)
    seconds: float                          # The refresh's time on the clock
    sources: Tuple[SourceRefresh, ...]      # In the pipeline's order; with "raise", up to the source that raised
    ok: bool                                # Every source ok
    failed: Tuple[str, ...]                 # The names of those that aren't
    last_valid: Dict[str, Optional[pd.Timestamp]]  # Of every column the sources gave
    def __getitem__(self, name: str) -> SourceRefresh: ...  # record["EntsoeSource #1"]
    def to_dict(self) -> Dict[str, Any]: ...  # JSON-safe

class SourceRefresh:
    name: str                               # "<class> #<position>"
    status: str                             # "ok", "failed", "timeout" or "skipped"
    seconds: float                          # Its turn's time on the clock
    requests: int                           # HTTP requests sent
    retries: int                            # How many of them asked again
    error: Optional[str]                    # "<class>: <message>", every key of the pipeline's sources as ***
    rows: Optional[int]                     # Rows given in [start, end) (None: a single-file cache hit)
    last_valid: Optional[Dict[str, Optional[pd.Timestamp]]]  # Per column, the last timestamp with a value
    def to_dict(self) -> Dict[str, Any]: ...

class SourceTimeout(RuntimeError): ...      # A source ran out of the refresh's time; `deadline` is the instant
class RefreshError(RuntimeError): ...       # on_failure="cache" and no source gave a row
```

---

## ModelPipeline

```python
class ModelPipeline:
    def __init__(
        self,
        information_set: Optional[InformationSet] = None,  # When inputs become known and forecasts are issued
        issue_time: Optional[str] = None,                  # Shortcut for InformationSet(issue_time, issue_timezone)
        issue_timezone: str = "Europe/Brussels",           # Zone of issue_time
        availability: Optional[str] = None,                # "none", "warn" or "raise"; default "warn" with an issue time, else "none"
        engine: Optional[str] = None,                      # None: "on", but a model whose results were written on the model path resumes there; "off": each model on its own; "check": "on" and a sample on the model path too
        checks: Optional[ForecastChecks] = None,           # Checks before export of each model's target days; backtests too when set
    ): ...

    def add_model(self, model: Union[BaseModel, PooledModel]) -> "ModelPipeline": ...
    def add_ensemble(self, ensemble: Ensemble) -> "ModelPipeline": ...  # Members are resolved when the pipeline runs
    def add_evaluator(self, *evaluators: Evaluator) -> "ModelPipeline": ...  # One or several; chainable
    def add_exporter(self, exporter: Exporter) -> "ModelPipeline": ...

    def run(
        self,
        data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],  # Input DataFrame, or {zone: frame}: a run over zones
        test_start: str = None,           # Test period start
        test_end: str = None,             # Test period end
        target: str = "price",            # Target column
        horizon: Optional[int] = None,    # Every horizon from 1 to it; 7 if neither it nor horizons is given
        freq: str = "1h",                 # "1h", "15min" or "1D" (one row per date at one time of day); must match the data
        save_dir: Optional[str] = None,   # Result cache directory (one JSONL file, or Parquet directory, per model)
        forecast_only: bool = False,      # Skip evaluators/exporters; dates default to today (the issue zone's)
        allow_manifest_mismatch: bool = False,  # Overwrite a disagreeing manifest and resume anyway
        require_manifest: bool = False,   # Refuse results in save_dir that have no manifest
        validation: Union[Tuple[Any, Any], str, None] = None,  # (start, end) or "previous_year"; alone, only those days
        test: Optional[Tuple[Any, Any]] = None,  # (start, end), the same as test_start and test_end
        horizons: Optional[Sequence[int]] = None,  # Only these horizons, e.g. [1, 3, 7] or range(3, 10); not with horizon
        issue_days: Optional[Sequence[str]] = None,  # Only these weekdays, e.g. ["friday"]; any case, all seven = every day
        save_format: str = "jsonl",       # "jsonl" or "parquet": <name>.jsonl or the directory <name>.parquet in save_dir
        save_coefficients: bool = True,   # False writes coefficients as []; recorded in the manifest, compared on resume
        validation_every: int = 1,        # k: every k-th day of a fixed validation window alone, from its first; recorded, compared on resume
        save_weights: bool = False,       # True: each network fit's weights in <save_dir>/<name>.weights/ (load_fit)
    ) -> EvaluationReport: ...            # A PanelReport for a run over zones

    def report(                           # Report from the results a run wrote to save_dir, JSONL or Parquet
        self,
        save_dir: Union[str, Path],
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        horizon: Optional[int] = None,         # As in run; neither: what the manifests record (7 without one)
        freq: Optional[str] = None,            # As in run; None: what the manifests (else the records) record, "1h" if none
        forecast_only: bool = False,
        data: Optional[pd.DataFrame] = None,   # only for exporters that join source columns; {zone: frame} for zone folders
        allow_missing: bool = False,           # else FileNotFoundError when a model has no results
        validation: Union[Tuple[Any, Any], str, None] = None,  # What run was told; each must be what the manifests record
        test: Optional[Tuple[Any, Any]] = None,  # None of the windows: every window the manifests record
        horizons: Optional[Sequence[int]] = None,  # As in run; only records of these horizons are read
        issue_days: Optional[Sequence[str]] = None,  # As in run; None reads them from the manifests
    ) -> EvaluationReport: ...            # A PanelReport for the save_dir of a run over zones (zone_run.json)

    def verify(                           # Leakage probe and positive control on sampled issue days
        self,
        data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],  # The models' input frame, source data with rebuild, or {zone: frame}
        test_start: str,                  # First issue day to sample from
        test_end: str,                    # Last issue day to sample from
        target: str = "price",            # Target column
        horizon: Optional[int] = None,    # Every horizon from 1 to it; 1 if neither it nor horizons is given
        freq: str = "1h",                 # "1h", "15min" or "1D"; must match the data
        days: int = 5,                    # Issue days per model
        seed: int = 0,                    # Picks the days and the noise
        models: Optional[Sequence[str]] = None,  # Names of the models to verify; None verifies all
        positive_control: bool = True,    # False: `ok` only says that no forecast moved
        rebuild: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,  # Builds the input from source data
        horizons: Optional[Sequence[int]] = None,  # The horizons a run lists, in place of horizon
        issue_days: Optional[Sequence[str]] = None,  # The weekdays a run lists: only those are sampled
        device: Optional[str] = None,     # Set on every model with an attribute named device, e.g. "cpu"
        co_batch: Optional[bool] = None,  # Probe over runs holding the other items of a call; None: models that predict together, name them or have a card
        rerun: Optional[bool] = None,     # Run each day twice first, from other seeds; any difference is inconclusive. None: as co_batch
        through: str = "run",             # "serve": the probes' forecasts through forecast()'s serve path (inline fits)
    ) -> VerifyReport: ...

    def explain(                          # What one forecast's predictors hold and when each is known; no side effects
        self,
        data: pd.DataFrame,               # The frame the models run on
        model: str,                       # The model's name
        test: Optional[Tuple[Any, Any]] = None,  # (first, last) issue day; required for a predictor function of ctx
        horizon: Optional[int] = None,    # Days ahead of the issue day of the forecast shown; 1 if not given
        hour: Optional[int] = None,       # Its period of the target day: 0-23, 0-95 for 15-minute data, 0 for "1D". None: 12, or 0 at "1D"
        target: str = "price",            # Target column
        freq: str = "1h",                 # "1h", "15min" or "1D"; must match the data
        echo: bool = True,                # Print the tables
        horizons: Optional[Sequence[int]] = None,  # The horizons a run lists, in place of horizon: shown at the largest
    ) -> Dict[str, pd.DataFrame]: ...     # "predictors", "grouped"; "lists" for a predictor function of ctx;
                                          # "newest_target" for newest_target="published"

    def mark_delivered(                   # A live directory's revision delivered: the receipt's sha256 and path in delivered.jsonl
        self,
        save_dir: Union[str, Path],       # The live directory (live.json)
        issue: Any,                       # The issue day: a date or "2026-10-21"
        revision: int,                    # A committed revision of it; else ValueError
        receipt: Union[str, Path],        # The platform's answer, saved as a file
        dry_run: bool = False,            # Check everything, write nothing
    ) -> Dict[str, Any]: ...              # The delivered line; LiveBusyError while another call holds live.lock

    def monitor(                          # How a live directory's forecasts did, skill first: a MonitorReport; writes nothing
        self,
        data: pd.DataFrame,               # The frame the actuals come from
        save_dir: Union[str, Path],       # The live directory (live.json)
        *,
        windows: Sequence[int] = (7, 30, 90),  # Numbers of issue days, each ending at the newest due one
        benchmarks: Optional[Sequence[str]] = None,  # Members the skill is against; None: the pipeline's NaiveModels
        policy: str = "latest",           # Which committed revision of an issue day a key is read from: "latest", "first", "delivered"
        cutoff: Any = "deadline",         # Revisions committed by this are seen: "deadline", "HH:MM", an instant, a mapping or a function
        backtest: Any = None,             # An EvaluationReport (or member -> forecasts frame) of the same pipeline, for live/backtest skill
        alerts: Any = None,               # A list of rules, or a YAML file of one
        target: str = "price",            # The column the actuals are read from
        issue_days: Optional[Sequence[str]] = None,  # Weekdays the pipeline issues on, as for run; None: live.json's, else every day
    ) -> MonitorReport: ...               # LiveDirectoryError for a directory that isn't live

    def forecast(                         # One live call of an issue day into a live directory (Live Forecasts page)
        self,
        data: Any,                        # A DataPipeline (refreshed here) or a DataFrame (used as given)
        issue: Any = "today",             # "today" in the issue zone on the clock, or a date
        save_dir: Optional[Union[str, Path]] = None,  # The live directory; None writes nothing, inline fits only
        *,
        wait_for: Any = None,             # {column: "HH:MM"} give-up times, or "rules"; needs a DataPipeline
        deadline: Any = None,             # "HH:MM" of the issue day, or an aware instant: no commit after it (late, 30)
        ensure: bool = False,             # A no-op when an ok/fallback revision was committed by the deadline
        refresh: str = "auto",            # "never": the sources' caches only, no request
        budget: Any = None,               # Seconds (or "120s") each refresh may take
        timeout: Any = None,              # Seconds each HTTP request may take
        retries: Optional[int] = None,    # Retries of a failed request
        on_failure: str = "raise",        # "cache": a failed source gives its cached settled rows
        cache: Any = True,                # The data pipeline's cache (True: per source)
        poll: Any = "5min",               # Sleep between polls of wait_for, on the clock
        grace: Any = "30min",             # wait_for="rules": past each rule's publication time
        fit_missing: str = "previous",    # A refit model without its anchor's stored fit: "previous" (fits inline without save_dir), "fit" or "skip"
        deliver: Optional[str] = None,    # The model or ensemble that decides the status; the last ensemble by default
        dry_run: bool = False,            # Everything but writing: the status and exit code the call would give
        target: str = "price",
        horizon: Optional[int] = None,
        horizons: Optional[Sequence[int]] = None,
        freq: str = "1h",
        issue_days: Optional[Sequence[str]] = None,
        save_format: str = "jsonl",
        span: Optional[Tuple[Any, Any]] = None,  # (start, end) of the data pipeline's run; computed from the models if None
    ) -> ForecastResult: ...              # status ok/fallback/skipped/late/busy, exit_code 0/10/20/30/75, revision, unchanged, noop

    def frozen(self, save_dir: Union[str, Path]) -> "ModelPipeline": ...  # Each top= ensemble as a plain average of its newest segment's choice

    availability: str                     # The level in force; assign None to go back to the default
    frozen_choices: Dict[str, Dict[str, Any]]  # What frozen() froze, by ensemble; empty otherwise, never saved to YAML
    engine: str                           # "off", "on" or "check" ("on" when none was given); saved to YAML only when given

    def save(self, path: Union[str, Path]) -> None: ...       # Save to YAML

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ModelPipeline": ...  # Load from YAML
```

---

## MonitorReport

Returned by `ModelPipeline.monitor()`, see [Monitoring](/epftoolbox2/operations/monitoring/).

```python
class MonitorReport:
    windows: Tuple[int, ...]              # The windows asked for, in issue days
    policy: str                           # The revision policy
    cutoff: Any                           # The cut-off
    benchmarks: Tuple[str, ...]           # The members skill is measured against
    members: Tuple[str, ...]              # The members with results in the directory
    missing: Tuple[str, ...]              # The pipeline's members without results there
    through: Optional[str]                # The newest due issue day
    now: pd.Timestamp                     # The clock's instant the report was made at
    alerts: List[Alert]                   # The rules that fired; empty when none did

    def tables(self) -> pd.DataFrame: ...                  # One row per (window, member), skill first, every count beside its number
    def by_window(self) -> Dict[int, pd.DataFrame]: ...    # tables() cut by window
    def daily(self) -> pd.DataFrame: ...                   # One row per (member, issue day, horizon) curve: forecasts, mae, rmse, bias, skill_<b>
    def rungs(self) -> pd.DataFrame: ...                   # Each FallbackEnsemble's rungs (and skipped days) per policy and window: days, forecasts, share, mae
    def quality(self) -> pd.DataFrame: ...                 # One row per issue day: the missing and imputed cells and failed sources of its quality.json


class Alert:                              # A rule of monitor(alerts=...) that fired
    rule: str                             # "skill_above", "participation_below", "delivered_below", "rung_at_least" or "stale_input"
    message: str                          # One line saying what happened
    member: Optional[str]                 # The member it concerns, if any
    benchmark: Optional[str]              # The benchmark of a skill alert
    value: Optional[float]                # What was observed
    threshold: Optional[float]            # The rule's number
    through: Optional[str]                # The last issue day it looked at

    def to_dict(self) -> Dict[str, Any]: ...
```

---

## VerifyReport

Returned by `ModelPipeline.verify()`, see [Verifying a Pipeline](/epftoolbox2/model-pipeline/verification/).

```python
class VerifyReport:
    issue_days: List[str]                 # The sampled issue days
    checks: List[IssueDayCheck]           # One model's probe and control on one issue day

    @property
    def ok(self) -> bool: ...             # Every model's status is "ok"
    @property
    def models(self) -> List[str]: ...
    @property
    def devices(self) -> Dict[str, str]: ...    # Model -> the device verify(device=) ran it on

    def status(self, model: str) -> str: ...    # "ok", "leak" or "inconclusive"
    def table(self) -> pd.DataFrame: ...        # model, days, forecasts, changed, max change, control moved, rerun, co_batch, status
    def problems(self) -> List[str]: ...        # One line for each thing that keeps a model from "ok"
    def assert_ok(self) -> None: ...            # Raises AssertionError naming them
```

---

## ForecastResult

Returned by `ModelPipeline.forecast()`, see [Live Forecasts](/epftoolbox2/operations/live/).

```python
from epftoolbox2.results import ForecastResult

class ForecastResult:
    issue: str                            # The issue day (ISO date) in the issue zone
    status: str                           # "ok", "fallback", "skipped", "late" or "busy"
    exit_code: int                        # 0, 10, 20, 30 or 75
    revision: Optional[int]               # Committed (or stood for by unchanged/noop; a dry run's would-be number)
    unchanged: bool                       # Equal to the latest committed revision: none written
    noop: bool                            # ensure=True found the issue done
    dry_run: bool
    delivered: Optional[str]              # The model or ensemble whose forecasts decide the status
    records: Dict[str, List[Dict]]        # Each model's and ensemble's records of the issue, skips included
    models: Dict[str, Dict]               # How each model's forecasts were made: source, fits (age, identity), notes, counts
    refresh: Any                          # The data pipeline's RefreshRecord, None for a frame used as given
    waits: List[Dict]                     # Every poll of wait_for
    checks: Optional[Dict]                # checks.json of the issue, None without checks
    snapshot: Optional[str]               # The sha256 of the issue's inputs, in every record of the revision
    planned: Optional[int]                # Keys of the delivered model; missing: those without a forecast
    rungs: Dict[str, int]                 # A FallbackEnsemble delivered: each target day's rung
    planned_keys: Optional[List[Tuple[int, int]]]  # (period, horizon) of every planned key: each is exported
    notes: List[str]                      # What the status doesn't say, each warned of too: models no stored fit serves, products not planned

    def frame(self, model: Optional[str] = None) -> pd.DataFrame: ...  # One row per key of the delivered model (or model);
                                                                       # ValueError for a busy or late result
    def table(self, grid: str = "products", model: Optional[str] = None) -> pd.DataFrame: ...  # What export writes
    def export(self, path, format: str = "csv", grid: str = "products", model: Optional[str] = None) -> Path: ...
    # grid "products": one row per market product (UTC start, slot, occurrence: the repeated autumn hour twice); "periods"
```

---

## Workflow

```python
class Workflow:
    def __init__(
        self,
        data_start: Optional[str],                            # Data fetch start date (None only with live)
        data_end: Optional[str],                              # Data fetch end date (None only with live)
        model_test_start: Optional[str] = None,               # Test period start
        model_test_end: Optional[str] = None,                 # Test period end
        data_pipeline: Optional[Union[str, Path]] = None,    # Path to data_pipeline.yaml
        model_pipeline: Optional[Union[str, Path]] = None,   # Path to model_pipeline.yaml
        data_cache: Union[bool, str] = False,                 # Data caching option
        model_target: str = "price",                          # Target column
        model_horizon: Optional[int] = None,                  # Every horizon from 1 to it; 7 if neither is given
        model_freq: str = "1h",                               # "1h", "15min" or "1D"
        model_forecast_only: bool = False,                    # Skip evaluators/exporters
        max_processes: Optional[int] = None,                  # Worker process count
        threads_per_process: Optional[int] = None,            # Threads per process
        cache_path: Optional[str] = None,                     # Cache directory (overrides data_cache)
        model_index: Optional[Union[int, str]] = None,        # Array task: models[model_index], or its block with models_per_task; all models if None. "$VAR" reads the variable
        model_save_dir: Optional[str] = None,                 # One JSONL per model, required with model_index
        model_allow_manifest_mismatch: bool = False,          # Overwrite a disagreeing manifest and resume
        model_require_manifest: bool = False,                 # Refuse results that have no manifest
        model_validation: Any = None,                         # [start, end] or "previous_year"
        model_test: Optional[Sequence[Any]] = None,           # [start, end], the same as model_test_start and _end
        models_per_task: Optional[int] = None,                # With model_index: task i runs models [i*k, (i+1)*k)
        model_horizons: Optional[Sequence[int]] = None,       # Only these horizons, e.g. [1, 3, 7]; not with model_horizon
        model_issue_days: Optional[Sequence[str]] = None,     # Only these weekdays, e.g. ["friday"]
        model_save_format: str = "jsonl",                     # "parquet": one Parquet directory per model (YAML: save_format)
        model_save_coefficients: bool = True,                 # False writes coefficients as [] (YAML: save_coefficients)
        live: Optional[dict] = None,                        # The live: section of the live commands (YAML: top-level live:)
        model_save_weights: bool = False,                     # Each network fit's weights (YAML: save_weights)
    ): ...

    def run(self) -> EvaluationReport: ...
    def report(self, allow_missing: bool = False) -> EvaluationReport: ...  # Merge save_dir, run evaluators/exporters
    def array_size(self) -> int: ...                          # How many array tasks cover the models: 0 .. size - 1

    # The live commands' calls (the live: section; see Workflow)
    def forecast(self, issue: Any = "today", *, ensure: bool = False, refresh: str = "auto", dry_run: bool = False, **options: Any): ...  # ModelPipeline.forecast into live.save_dir; options: the live keys (deadline=, wait_for=, ...)
    def export_result(self, result: Any) -> Optional[Path]: ...  # Write live.export for a ForecastResult
    def refit(self, issue: Any = "today", *, if_due: bool = True, refresh: str = "auto"): ...  # ModelPipeline.refit into live.save_dir; "never": caches only
    def mark_delivered(self, issue: Any, revision: int, receipt: Union[str, Path], dry_run: bool = False) -> dict: ...
    def status(self, issue: Any = "today") -> dict: ...       # Calls, committed revisions, deliveries of one issue day
    def monitor(self, windows: Sequence[int] = (7, 30, 90), alerts: Any = None, policy: str = "latest"): ...  # MonitorReport

    def save(self, path: Union[str, Path]) -> None: ...

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Workflow": ...
```

`model_pipeline.engine: on` (or `off`, `check`) in a workflow YAML overrides the engine of the pipeline it loads, as `availability` does; without it the pipeline's own, the default when its file has none.

`Workflow.run()` always sets `OMP_NUM_THREADS=1` in the environment before starting workers, and `PYTHON_GIL=0` on a free-threaded build (a standard one of 3.13+ doesn't start with it). The GIL setting reaches only workers that start as new interpreters (Windows); to run the main process and its forked workers with the GIL off, start a free-threaded Python with `PYTHON_GIL=0` set.
Every relative path in the YAML (pipeline files, `save_dir`, a cache path, inline sources' and exporters' files) is resolved from the workflow YAML's directory. `$VAR` and `~` in paths are expanded at runtime.
`Workflow.load`, `DataPipeline.load` and `ModelPipeline.load` raise `ValueError` on a key they don't read, naming the closest one, and on an empty file; a null section is an empty one.

---

## EvaluationReport

```python
class EvaluationReport:
    window: str                                     # "test" or "validation": what this report is on
    validation: EvaluationReport                    # The validation window; ValueError on a run with none
    windows: Optional[RunWindows]                   # The windows and segments of the run; None for a plain run
    export_errors: List[Tuple[str, Exception]]      # (exporter, exception) of each exporter of the pipeline that failed on it

    def summary(self) -> pd.DataFrame: ...          # model, forecasts, one column per evaluator
    def forecast_counts(self) -> pd.DataFrame: ...  # model, planned, produced, missing, skip reasons; attrs: passed_over (a fallback's members without results)
    def availability(self) -> pd.DataFrame: ...     # model, predictor, role, status, list, periods, horizons, rule, known, issued, note
    def vintages(self) -> pd.DataFrame: ...         # model, predictor, series, class, ctx
    def provenance(self) -> pd.DataFrame: ...       # model, family, licence, licence_url, commercial_use, revenue_cap, attribution, weights, sha256, runtime, corpus, corpus_end, released, validation_verdict, test_verdict
    def training_days(self) -> pd.DataFrame: ...    # model, list, predictors, forecasts, periods, horizons, smallest_days, median_days, largest_days, thin_forecasts
    def choices(self) -> pd.DataFrame: ...          # ensemble, kind, segment, chosen, k, validation_mae, validation_forecasts, validation_share, validation_start, validation_end, test_start, test_end, candidates, test_mae, gap; a row per model a search chose; attrs: member_mae, k_mae, limited_by, search
    def rungs(self, name: str) -> pd.DataFrame: ... # A FallbackEnsemble's rungs: rung, member, days, forecasts, mae_forecasts, mae, common_forecasts, common_mae, rung0_mae, member_forecasts, member_mae; attrs: missing, absent
    def by_hour(self) -> pd.DataFrame: ...
    def by_horizon(self) -> pd.DataFrame: ...
    def by_hour_horizon(self) -> pd.DataFrame: ...
    def by_year(self) -> pd.DataFrame: ...
    def by_year_horizon(self) -> pd.DataFrame: ...
    def by_quarter(self) -> pd.DataFrame: ...       # model, year, quarter, forecasts, metrics
    def by_day(self) -> pd.DataFrame: ...           # model, target_date, forecasts, metrics
    def by_price_level(
        self, spike: Optional[float] = None        # Price from which a period is a spike; default min(300, 99th percentile of the actuals)
    ) -> pd.DataFrame: ...                          # model, price_level (negative / normal / spike), forecasts, metrics; attrs: spike_threshold, spike_rule, spike_quantile
    def by_column(
        self,
        column: str,                               # A column of source_data, joined at each forecast's target date and period
        bins: Optional[Sequence[float]] = None,    # Increasing edges, intervals closed on the left; None: the values themselves
    ) -> pd.DataFrame: ...                          # model, <column>, forecasts, metrics; attrs: by_column, bins, no_value
    def aggregate(
        self,
        freq: str = "1D",                          # "1D": daily series; "1h": hourly ones from 15-minute results
        agg: str = "max",                          # "max", "min", "mean", "spread" (max - min); at 1D also "peak", "offpeak"
        peak_hours: Tuple[int, int] = (8, 20),     # Local hours of the peak block, the end left out (08:00-19:59)
    ) -> EvaluationReport: ...                      # Whole days (hours) only; dropped ones in its forecast_counts() as incomplete_day (incomplete_hour)
    def error_split(self, period: str = "1h") -> pd.DataFrame: ...  # model, days, forecasts, mse, level, hour, quarter (15-minute results)
    def join(self, other: EvaluationReport) -> EvaluationReport: ...  # Models of both; refs kept, evaluators of this report

    def tests(
        self,
        benchmark: Optional[str] = None,   # Default: the benchmark of the report's DMEvaluator
        horizon: Union[int, str, None] = None,  # None: per horizon; a number; "all": daily losses averaged per run date
        variance: str = "hac",             # "hac" (Newey-West) or "plain" (epftoolbox)
        lag: Optional[int] = None,         # Newey-West lag; None: from the number of days, pooled horizons by target day too
        correction: Optional[str] = "holm",  # Over the m models of a horizon; None for none
        by: Optional[str] = None,          # "hour": per-hour rows, descriptive, no p_holm or verdict
        interval: Optional[float] = 0.95,  # Coverage of the bootstrap interval of the ratio; None skips it
        block: Optional[int] = None,       # Bootstrap block length in issue days; None: 7, pooled horizons by target day too
        reps: int = 4000,
        seed: int = 0,
    ) -> pd.DataFrame: ...  # model, benchmark, horizon, n_days, n_forecasts, mae, mae_benchmark, ratio, ci_low, ci_high, statistic, p_value, p_holm, m, mde, verdict

    def mcs(
        self,
        alpha: float = 0.10,
        statistic: str = "R",              # "R" (T_R) or "max" (T_max)
        block: Optional[int] = None,       # Mean block length of the stationary bootstrap, in issue days; None: as in tests()
        reps: int = 1000,
        seed: int = 0,
        models: Optional[Sequence[str]] = None,  # Default: all; fewer than 3 gives NaN with a warning
        horizon: Union[int, str, None] = None,   # None or "all": daily losses averaged per run date; a number
    ) -> pd.DataFrame: ...  # model, n_days, n_forecasts, mae, ratio_to_best, p_value, in_90, in_75; attrs: n_days, n_forecasts, limited_by, clones

    def ranks(
        self,
        block: Optional[int] = None,       # As in tests()
        reps: int = 4000,
        seed: int = 0,
        level: float = 0.90,               # Coverage of the rank interval
        horizon: Union[int, str, None] = None,
        models: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame: ...  # model, n_days, n_forecasts, mae, rank, p_best, rank_low, rank_high; attrs: n_days, n_forecasts, limited_by, clones

    def compare(
        self, a: str, b: str, horizon: Union[int, str, None] = None
    ) -> pd.DataFrame: ...  # One row; ratio = mae_a / mae_b: a, b, horizon, n_days, n_forecasts, mae_a, mae_b, ratio, ci_low, ci_high, statistic, p_plain, p_hac, hours_a_better, hours_b_better, hours_tested, mde

    def leaderboard(
        self, benchmark: Optional[str] = None, horizon: Union[int, str, None] = None
    ) -> pd.DataFrame: ...  # By MAE: model, n_forecasts, MAE, n_days, and with a benchmark n_common, ratio, ci_low, ci_high, p_value, p_holm
```

See [Comparing Models](/epftoolbox2/model-pipeline/comparing-models/). Every method keeps to the report's window, see [Validation and Test](/epftoolbox2/model-pipeline/validation-and-test/).

### PanelReport

```python
class PanelReport:                          # What run(data={zone: frame}) returns: one EvaluationReport per zone
    def __init__(self, zones: Mapping[str, EvaluationReport], target: Optional[str] = None): ...

    zones: Dict[str, EvaluationReport]      # zone -> its report
    reports: Dict[Tuple[str, Optional[str]], EvaluationReport]  # (zone, target) -> its report
    targets: List[Optional[str]]

    @classmethod
    def concat(cls, panels: Iterable["PanelReport"]) -> "PanelReport": ...  # several targets in one panel

    def summary(self) -> pd.DataFrame: ...           # one row per (zone, model)
    def forecast_counts(self) -> pd.DataFrame: ...   # one row per (zone, model)
    def choices(self) -> pd.DataFrame: ...           # each zone's choices(), `zone` first
    def availability(self) -> pd.DataFrame: ...      # each zone's availability(), `zone` first
    def log_gain(self, benchmark: str, by: Sequence[str] = ("zone", "target", "horizon"),
                 models: Optional[Sequence[str]] = None, cells: bool = False,
                 common: bool = True) -> pd.DataFrame: ...   # common: every model on the same keys and cells
    def cells_lost(self, benchmark: str, by: Sequence[str] = ("zone", "target", "horizon"),
                   models: Optional[Sequence[str]] = None, common: bool = True) -> pd.DataFrame: ...
```

### Windows

```python
from epftoolbox2.results import RunWindows, Segment, read_windows

class RunWindows:
    validation: Optional[Tuple[str, str]]   # (first, last) issue day tagged "validation"
    test: Optional[Tuple[str, str]]         # (first, last) issue day tagged "test"
    mode: str                               # "fixed" or "previous_year"
    segments: Tuple[Segment, ...]           # Each test period and what serves it
    validation_every: int                   # k: every k-th validation day is an issue day (run(validation_every=k)); 1 otherwise

class Segment:
    validation: Tuple[str, str]
    test: Tuple[str, str]
    def serves(self, run_date: str, target_date: str) -> bool: ...  # In its validation period, target before its test

def read_windows(path: Union[str, Path]) -> Optional[RunWindows]: ...  # From a results JSONL or its manifest; None for a plain run
```

---

## Ensembles

```python
from epftoolbox2.ensembles import AverageEnsemble, Ensemble, FallbackEnsemble

class AverageEnsemble(Ensemble):
    def __init__(
        self,
        members: Sequence[str],             # Names of models or ensembles, resolved when the pipeline runs
        top: Union[int, str, None] = None,  # None: all of them; k: the best k on validation; "validation": chooses k as well
        by: str = "validation",             # Where top chooses, the only value
        name: str = "avg",                  # Unique across models and ensembles
        *,
        chosen_through: Optional[str] = None,  # A frozen average: no forecast issued on or before it (chosen_in_sample)
    ): ...

class FallbackEnsemble(Ensemble):
    def __init__(
        self,
        members: Sequence[str],             # The ladder, best first: names of models or ensembles
        *,
        per: str = "day",                   # "day": a target day whole from one member; "key": each key from the first that has it
        name: str,                          # Unique across models and ensembles
    ): ...
```

See [Ensembles](/epftoolbox2/model-pipeline/ensembles/) and [Fallbacks](/epftoolbox2/model-pipeline/fallback/).

---

## Checks Before Export

```python
from epftoolbox2.results import ForecastChecks

class ForecastChecks:                     # ModelPipeline(checks=...): each model's forecasts of a target day
    def __init__(
        self,
        *,
        periods: bool = True,             # Every period the clock gives the day has a forecast
        finite: bool = True,              # No NaN, infinite or missing prediction
        range: Optional[Sequence[Optional[float]]] = None,  # (low, high), both included; either may be None
        not_constant: bool = True,        # Not one value all day (a day of two or more periods)
        max_step: Optional[float] = None, # No step between neighbouring periods above it
    ): ...
```

A day that fails has `check_failed` skip records in place of its forecasts. See
[Checks Before Export](/epftoolbox2/model-pipeline/checks/).

---

## Data Sources

```python
class EntsoeSource(DataSource):
    def __init__(self, country_code: str, api_key: str, type: List[str],
                 prefer_15min: bool = False,
                 neighbours: Optional[Union[List[str], str]] = None,
                 prefix: str = "",
                 price_exaa: bool = False): ...  # True: adds price_exaa (EXAA auction), AT and DE_LU only
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end), UTC

class OpenMeteoSource(DataSource):
    def __init__(self, latitude: Optional[float] = None, longitude: Optional[float] = None,
                 # locations: mutually exclusive with latitude/longitude, several locations combined into one
                 # source, weighted average and/or per-location columns; see Data Sources > OpenMeteoSource
                 locations: Optional[Union[str, Dict[str, Any]]] = None,
                 agg: Optional[Union[str, List[str]]] = None,  # aggregate several locations; see Data Sources
                 keep_locations: bool = False,
                 columns: Optional[List[str]] = None,
                 horizon: Optional[int] = None,  # None: the largest horizon without look-ahead (6 for the default model)
                 model: str = "jma_seamless",
                 temporal_resolution: Optional[str] = None,
                 api: str = "previous_runs",  # "previous_runs" | "single_runs"
                 run: str = "00",  # UTC hour "HH": the cutoff is D at run:00 UTC
                 timezone: Optional[str] = None,  # inherits DataPipeline.timezone; fetching w/o either raises
                 prefix: str = "", strict: bool = False, proxy_url: Optional[str] = None): ...
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

class CalendarSource(DataSource):
    def __init__(self, country: str, timezone: str = None,
                 holidays: Union[str, bool] = "binary",
                 weekday: Union[str, bool] = "number",
                 hour: Union[str, bool] = False,
                 month: Union[str, bool] = False,
                 daylight: bool = False, lat: float = None, lon: float = None,
                 prefix: str = "", freq: str = "1h", region: str = None,
                 categories: Union[str, List[str]] = None,
                 bridge_days: bool = False, christmas_period: bool = False,
                 holiday_distance: int = 0, dst_switch: bool = False,
                 regimes: Union[bool, List[str], Dict[str, Any]] = False,
                 school_holidays: Union[bool, str] = False): ...
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end)

class CsvSource(DataSource):
    def __init__(self, file_path: str, datetime_column: str = "datetime",
                 columns: List[str] = None, prefix: str = "",
                 datetime_format: str = None, separator: str = ",",
                 timezone: str = "UTC"): ...
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end)

class EnergyChartsSource(DataSource):
    def __init__(self, country: str = "de",
                 type: Optional[List[str]] = None,  # "forecast" | "power" | "price" | "cbet" | "cbpf"; None: forecast, power, price
                 bzn: Optional[str] = None,  # price zone; None: the country's single zone
                 forecast_types: Optional[List[str]] = None,  # "day-ahead" | "intraday" | "current"; None: ["day-ahead"]
                 production_types: Optional[List[str]] = None,  # "solar" | "wind_onshore" | "wind_offshore" | "load"; None: all
                 power: Optional[Union[List[str], str]] = None,  # series of /public_power to keep; None: all
                 allow_restricted_prices: bool = False,  # zones outside CC BY 4.0 are for private use only
                 prefix: str = "ec", cache_dir: Optional[str] = None, use_cache: bool = True): ...
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end), UTC, no key

class EcmwfForecastSource(DataSource):
    def __init__(self, latitude: float, longitude: float,
                 horizon: int = 7,  # d+1..d+horizon, up to 43; leads from extended_from on are S2S daily means
                 columns: Optional[List[str]] = None,
                 run: str = "00",  # "00" | "12": UTC run of D for the hourly leads
                 extended_from: int = 15,
                 backend: str = "auto",  # "auto" | "tigge" | "opendata"
                 neighbourhood: int = 1,  # 0.25 deg points averaged on each side (1 = 3x3)
                 timezone: Optional[str] = None,  # inherits DataPipeline.timezone
                 prefix: str = "", api_key: Optional[str] = None,  # None: ECMWF_DATASTORES_KEY
                 store_dir: str = ".cache/ecmwf", strict: bool = False): ...
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end)

class EpftoolboxBenchmarkSource(DataSource):
    def __init__(self, dataset: str, cache_dir: Optional[str] = None, prefix: str = ""): ...
    index_timezone: str   # property: fixed-offset zone of the index
    test_period: tuple    # property: the paper's test period (delivery days)
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

class PseSource(DataSource):
    def __init__(
        self,
        datasets: Optional[List[str]] = None,  # None = ["kse-load", "csdac-pln"]
        columns: Optional[List[str]] = None,  # None = every column of the datasets
        prefix: str = "pse",
        pdgsz_cutoff: str = "19:00",  # "HH:MM" Warsaw on D-1
    ): ...
    def output_columns(self) -> List[str]: ...
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end), 15-minute grid

class FuelSource(DataSource):
    def __init__(
        self,
        series: Union[str, List[str]],  # ids of series_catalogue()
        issue_time: str = "11:45",  # "HH:MM" in the market zone
        timezone: Optional[str] = None,  # None = DataPipeline.timezone
        freq: str = "1h",
        prefix: str = "fuel",
        age: bool = True,  # also {prefix}_{series}_age
        max_age: Union[None, int, Dict[str, int]] = None,  # None = each series' default
        release: Optional[Dict[str, Dict[str, Any]]] = None,  # per-series override of the release model
    ): ...
    def output_columns(self) -> List[str]: ...
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end), as known at issue_time on D

def series_catalogue() -> pd.DataFrame: ...  # from epftoolbox2.data.sources.fuel

class ForecastSource(DataSource):
    def __init__(self, path: Any, model: str, column: str,
                 horizon: int = 1,  # the upstream horizon read: days from issue day to target day
                 available: Optional[str] = None,  # "HH:MM" in the upstream issue zone, not before its issue time
                 agg: Optional[str] = None): ...  # "min" | "max" | "mean" | "peak": emits {column}_day_{agg}
    output_column: str  # column, or {column}_day_{agg}
    def availability(self, upstream: Optional[Upstream] = None) -> Availability: ...  # the rule with_source_rules gives
    def content_digest(self) -> Optional[str]: ...  # the upstream's manifest digest and results identity
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end), UTC, at target instants

class ArchiveSource(DataSource):
    def __init__(self, path: Any, source: str,  # a SnapshotArchive's directory and one of its source keys (or class name)
                 known_at: str = "11:45",  # "HH:MM" in timezone: each delivery day as fetched by then...
                 days_before: int = 1,  # ...on the day this many days before it (0 the day itself, -1 the day after)
                 timezone: str = "Europe/Brussels",  # the zone of the delivery days and of known_at
                 columns: Optional[List[str]] = None,  # archived names to emit; None: every column of the fetches
                 prefix: str = "archive"): ...  # emitted as {prefix}_{column}; "" keeps the archived names
    def column_names(self) -> List[str]: ...  # prefix included; without columns, read from the archive's catalog
    def availability(self) -> Availability: ...  # published(known_at, days_before, timezone, vintage="snapshot")
    def known_instant(self, day: Any) -> pd.Timestamp: ...  # the instant delivery day `day` is read at, UTC
    def content_digest(self) -> Optional[str]: ...  # the sha256 of the archive's catalog
    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # [start, end), UTC, each day on its own
```

### Snapshot archives

What every source of a data pipeline returned, and when, recorded by a job you schedule; see
[Snapshot Archives](/epftoolbox2/operations/snapshots/).

```python
from epftoolbox2.data.archive import EXIT_WARNING, RecordResult, SnapshotArchive, archive_key, record_snapshot

class SnapshotArchive:  # LOCK_TIMEOUT = 600.0: seconds record waits for catalog.lock, then ArchiveLockedError
    def __init__(self, path: Union[str, os.PathLike]): ...
    def record(self, data_pipeline: DataPipeline, days_back: int = 3, days_ahead: int = 2, *,
               budget: Optional[float] = None,  # these four as DataPipeline.run's; only whole answers are stored
               deadline: Union[None, str, datetime, pd.Timestamp] = None,
               timeout: Optional[float] = None, retries: Optional[int] = None) -> RecordResult: ...
    def catalog(self, source: Optional[str] = None) -> pd.DataFrame: ...  # one row per fetch, in the order written
    def keys(self) -> List[str]: ...  # the source keys it holds
    def resolve(self, source: str) -> str: ...  # a key, or a class name with one key -> the key
    def fetches(self, source: str) -> List[Fetch]: ...  # the ok fetches, by fetched_at
    def read(self, fetch: Fetch, columns: Optional[List[str]] = None) -> pd.DataFrame: ...  # as stored, sha256 checked
    def observations(self, column: str, source: Optional[str] = None) -> pd.DataFrame: ...  # instant, fetched_at, value
    def first_seen(self, column: str, source: Optional[str] = None) -> pd.DataFrame: ...  # by instant: fetched_at, value
    def rewrites(self, column: str, source: Optional[str] = None) -> pd.DataFrame: ...  # before/after, their fetched_at
    def content_digest(self) -> Optional[str]: ...  # the sha256 of the catalog

class RecordResult:  # lines (one per source; status "ok", "failed", "timeout", "skipped", or "local": nothing to download)
    # ok, failed (every source without a frame), skipped (those that got no time), local, warned
    # exit_code: 1 with any in failed, EXIT_WARNING = 4 with any warned, else 0
    def summary(self) -> str: ...

def record_snapshot(config: Any, archive: Union[str, os.PathLike], *, days_back: int = 3,  # a DataPipeline or Workflow YAML
                    days_ahead: int = 2, budget: Optional[float] = None,
                    deadline: Union[None, str, datetime, pd.Timestamp] = None, timeout: Optional[float] = None,
                    retries: Optional[int] = None) -> RecordResult: ...  # for a scheduled job
def archive_key(source: DataSource) -> Optional[str]: ...  # "<ClassName>-<hash of class and cache config>"
```

---

## Transformers

Every transformer has `lookback_days() -> Optional[int]`: how many local days before a row its output reads (a lag's, a rolling
window's; 0 for the row's own day), None when that can't be told (`LambdaTransformer`, `ImputeTransformer` without a `limit`). A
transformer of your own should override it: `ModelPipeline.forecast()` widens a refresh's range by the longest, and warns for
None.

```python
class ResampleTransformer(Transformer):
    def __init__(
        self,
        freq: str = "1h",
        agg: Union[str, Dict[str, str]] = "mean",  # dict: {column: agg}, "default" key for the rest
        fill: Union[str, None, Dict[str, Optional[str]]] = "ffill",  # "ffill" | None
    ): ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class LagTransformer(Transformer):
    def __init__(
        self,
        columns: Union[str, List[str], None] = None,  # None = all columns
        lags: Union[int, List[int], range] = 1,  # range and lists both accepted; lag 0 is skipped
        freq: str = "1h",  # "day"/"1D" = local calendar days; hours and minutes = elapsed time
    ): ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class TimezoneTransformer(Transformer):
    def __init__(
        self,
        target_tz: Optional[str] = None,  # None = DataPipeline.timezone
        daily_columns: Optional[List[str]] = None,  # None = ["load_forecast_daily_min", "load_forecast_daily_max"]
        daily_anchor: Optional[str] = None,  # None = the resolved target_tz
    ): ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class DSTNormalizeTransformer(Transformer):
    def __init__(self, freq: str = "1h", tz: Optional[str] = None): ...  # naive wall clock, 24/96 slots a day
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class DailyProfileTransformer(Transformer):
    def __init__(self, columns: Union[str, List[str]], freq: str = "1h"): ...  # {column}_h00 .. _h23
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class FuelCostTransformer(Transformer):
    def __init__(
        self,
        gas: Optional[str] = None,  # gas price column
        gas_unit: str = "EUR/MWh",  # "EUR/MWh" | "USD/MMBtu"
        coal: Optional[str] = None,  # coal price column
        coal_unit: str = "USD/t",  # "USD/t" | "EUR/t"
        carbon: Optional[str] = None,  # EUR/tCO2 column
        usd_rate: Optional[str] = None,  # US dollars per euro; required for a USD price
        gas_efficiency: float = 0.50,
        coal_efficiency: float = 0.38,
        gas_emission_factor: float = 0.202,  # tCO2 per MWh of heat
        coal_emission_factor: float = 0.341,
        coal_energy: float = 6.978,  # MWh of heat per tonne
        prefix: str = "fuel",
    ): ...
    def derived_columns(self) -> Dict[str, List[str]]: ...  # output column -> its input columns
    def output_columns(self) -> List[str]: ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class DailyStatsTransformer(Transformer):
    def __init__(self, columns: Union[str, List[str]],
                 stats: List[str] = ["min", "max", "mean", "last"],  # or "peak": the mean over peak_hours
                 freq: str = "1h",
                 peak_hours: Tuple[int, int] = (8, 20)): ...  # local hours, the end left out
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class PeriodStatsTransformer(Transformer):
    def __init__(self, columns: Union[str, List[str]],
                 period: str = "1h",  # names {column}_hour_mean, {column}_hour_dev
                 stats: List[str] = ["mean", "dev"],
                 freq: str = "15min"): ...  # must divide the period
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class SolarGeometryTransformer(Transformer):
    def __init__(self, locations,  # (lat, lon) or a list of them; a weighted mean when several
                 weights=None, freq: str = "1h",  # values at the row's instant plus half of freq
                 prefix: str = "", night_below: float = -0.05,
                 algorithm: str = "meeus"): ...  # "meeus" | "spencer"
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...  # sun_elevation, sun_sin_elevation, clear_sky_ghi, is_night

class RollingStatsTransformer(Transformer):
    def __init__(self, column: str, window_days: int = 365,
                 stat: str = "max",  # "min" | "max" | "mean"
                 lag_days: int = 1,
                 min_days: Optional[int] = None,  # None = window_days: every day of the window complete
                 freq: str = "1h"): ...  # {column}_roll{W}{stat}_d-{lag}
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class ImputeTransformer(Transformer):
    def __init__(self, columns: Union[str, List[str], None] = None,  # at least one column is required
                 method: str = "ffill",  # "ffill" | "previous_day" | "previous_week"
                 limit: Union[int, str, None] = None, flag: bool = True, suffix: str = ""): ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

class LambdaTransformer(Transformer):
    def __init__(self, func: Union[Callable, str, None] = None,  # exactly one of func/columns
                 columns: Optional[dict] = None): ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...
```

---

## Validators

```python
# Every validator: validate(df: pd.DataFrame) -> ValidationResult

class DSTStructureValidator(Validator):
    def __init__(self, tz: Optional[str] = None, freq: Optional[str] = None,
                 allow_partial_edges: bool = True): ...

class CoverageValidator(Validator):
    def __init__(self, columns: Union[str, List[str]] = None, start: Optional[str] = None,
                 end: Optional[str] = None, freq: Optional[str] = None,
                 min_coverage: float = 1.0, max_gap: Optional[str] = None): ...

class PlausibilityValidator(Validator):
    def __init__(self, ranges: Optional[Dict[str, List[Optional[float]]]] = None,
                 max_constant_run: Optional[int] = 24,
                 constant_columns: Optional[List[str]] = None): ...

class EdaValidator(Validator):
    def __init__(self, columns: List[str] = None, verbose: bool = True): ...

@dataclass
class ValidationResult:
    is_valid: bool = True
    errors: List[str]
    warnings: List[str]
    info: Dict[str, Any]
    stats: pd.DataFrame
    validator: str = ""
    def add_error(self, message: str) -> None: ...
    def to_frame(self) -> pd.DataFrame: ...

def results_to_frame(results) -> pd.DataFrame: ...  # list, (name, result) pairs or dict
```

---

## Models

```python
class OLSModel(BaseModel):
    def __init__(self, predictors: Union[List, Callable], training_window: int = 365, *,
                 fit_intercept: bool = False, name: str = "Model", scaler: ScalerSpec = "standard",
                 newest_target: str = "d-1", refit: Optional[str] = None,
                 binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class LassoCVModel(BaseModel):
    def __init__(self, predictors: Union[List, Callable], training_window: int = 365,
                 cv: int = 5, max_iter: int = 10000, *, fit_intercept: bool = True,
                 name: str = "Model", scaler: ScalerSpec = "standard", newest_target: str = "d-1",
                 refit: Optional[str] = None, binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class RidgeModel(BaseModel):                # penalty chosen by leave-one-out (RidgeCV, cv=None)
    def __init__(self, predictors: Union[List, Callable], training_window: int = 365,
                 alphas: Optional[Sequence[float]] = None, *, fit_intercept: bool = True,
                 name: str = "Model", scaler: ScalerSpec = "standard", newest_target: str = "d-1",
                 refit: Optional[str] = None, binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class LEARModel(BaseModel):                 # Lasso, penalty by AIC/BIC on the LARS path + Lago's refit, or blocked CV
    def __init__(self, predictors: Union[List, Callable], training_window=(56, 84, 728, "expanding"),
                 criterion: str = "bic", solver: str = "lars", *, scaler: ScalerSpec = "asinh",
                 name: str = "LEAR", newest_target: str = "d-1", refit: Optional[str] = None,
                 binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

    @classmethod
    def lago(cls, exogenous: Sequence[str], *, price: str = "price", calendar_prefix: str = "",
             name: str = "LEAR") -> "LEARModel": ...   # Lago et al. (2021): AIC, "cd", Invariant, [49, 77, 1085, 1449]

class NaiveModel(BaseModel):                # one column's value on the issue row, no fit
    def __init__(self, predictors: Union[List, Callable], name: str = "Naive", *,
                 known_only: bool = True, bounds=None): ...

class PooledModel:                          # one fit over the zones of run(data={zone: frame})
    def __init__(self, model: BaseModel, *, over: Union[str, Sequence[str]] = ("zone",),
                 zone_feature: Optional[str] = "onehot", missing: str = "raise",
                 name: Optional[str] = None): ...

class HistGBModel(BaseModel):               # scikit-learn's HistGradientBoostingRegressor, pooled over periods by default
    def __init__(self, predictors: List[str], training_window: Union[int, str] = "expanding",
                 refit: Optional[str] = "7D", periods: str = "pooled", loss: str = "l1", max_iter: int = 500,
                 learning_rate: float = 0.05, max_leaf_nodes: int = 31, min_samples_leaf: int = 20,
                 l2_regularization: float = 1.0, max_features: float = 0.5, random_state: int = 0,
                 name: str = "hgb", *, scaler: Any = INVARIANT_TARGET, target_transform: str = "per_period",
                 newest_target: str = "d-1", binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class LightGBMModel(BaseModel):             # LightGBM's LGBMRegressor, pooled over periods by default ([lightgbm])
    def __init__(self, predictors: List[str], training_window: Union[int, str] = "expanding",
                 refit: Optional[str] = "7D", periods: str = "pooled", objective: str = "l1", n_estimators: int = 500,
                 learning_rate: float = 0.05, num_leaves: int = 31, min_child_samples: int = 20,
                 subsample: float = 0.8, subsample_freq: int = 1, colsample_bytree: float = 0.5,
                 reg_lambda: float = 1.0, random_state: int = 0, threads: int = 1, name: str = "lgbm", *,
                 scaler: Any = INVARIANT_TARGET, target_transform: str = "per_period", newest_target: str = "d-1",
                 binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class XGBoostModel(BaseModel):              # XGBoost's XGBRegressor (tree_method="hist") ([xgboost])
    def __init__(self, predictors: List[str], training_window: Union[int, str] = "expanding",
                 refit: Optional[str] = "7D", periods: str = "pooled", objective: str = "l1", n_estimators: int = 500,
                 learning_rate: float = 0.05, max_depth: int = 6, subsample: float = 0.8,
                 colsample_bytree: float = 0.5, min_child_weight: float = 5.0, reg_lambda: float = 1.0,
                 random_state: int = 0, threads: int = 1, device: str = "cpu", name: str = "xgb", *,
                 scaler: Any = INVARIANT_TARGET, target_transform: str = "per_period", newest_target: str = "d-1",
                 binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class CatBoostModel(BaseModel):             # CatBoost's CatBoostRegressor ([catboost])
    def __init__(self, predictors: List[str], training_window: Union[int, str] = "expanding",
                 refit: Optional[str] = "7D", periods: str = "pooled", objective: str = "l1", iterations: int = 1000,
                 learning_rate: float = 0.05, depth: int = 8, l2_leaf_reg: float = 5.0, random_state: int = 0,
                 threads: int = 1, name: str = "catboost", *, scaler: Any = INVARIANT_TARGET,
                 target_transform: str = "per_period", newest_target: str = "d-1",
                 binary_mask: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class ResidualModel(BaseModel):             # a base's out-of-sample forecasts + a learner fitted on their residuals
    def __init__(self, base: Union[BaseModel, str], learner: BaseModel,
                 training_window: Union[int, str] = "expanding", refit: Optional[str] = "7D",
                 warmup: Optional[int] = None, name: str = "residual",
                 refit_from: Union[str, datetime.date, None] = None): ...

class ShapeModel(BaseModel):                # a chained hourly forecast + a learner of each quarter-hour's deviation (15min)
    def __init__(self, base: str, learner: BaseModel, *, period: str = "1h",
                 native: Union[str, datetime.date] = "distinct", min_native_days: Optional[int] = None,
                 train_ramps: str = "forecast", name: str = "Shape"): ...

class TorchModel(BaseModel):                # a torch.nn.Module class of your own on the library's trainer ([torch])
    def __init__(self, module: Union[str, type], predictors: Union[List, Callable, None] = None,
                 inputs: Optional[Dict[str, List[str]]] = None, module_params: Optional[Dict[str, Any]] = None,
                 output: str = "day", training_window=728, refit: Optional[str] = "7D", seeds: int = 4,
                 loss: str = "l1", lr: float = 3e-4, max_epochs: int = 300, patience: int = 20, batch_size: int = 64,
                 early_stopping: float = 0.2, weight_decay: float = 0.0, stack: str = "auto",
                 pad_to: Optional[int] = None, device: str = "auto", tf32: bool = False, random_state: int = 0,
                 newest_target: str = "d-1", binary_mask: Optional[str] = None, scaler: ScalerSpec = "standard",
                 name: str = "torch", module_hash: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class MLPHourlyModel(TorchModel):           # nets.MLP, output="period": one network per (period, horizon, refit day)
    def __init__(self, predictors: Union[List, Callable], hidden: Sequence[int] = (64,), dropout: float = 0.0,
                 activation: str = "relu", training_window=728, refit: Optional[str] = "7D", seeds: int = 3,
                 loss: str = "l1", lr: float = 3e-4, max_epochs: int = 300, patience: int = 20, batch_size: int = 64,
                 early_stopping: float = 0.2, weight_decay: float = 0.0, stack: str = "auto",
                 pad_to: Optional[int] = None, device: str = "auto", tf32: bool = False, random_state: int = 0,
                 newest_target: str = "d-1", binary_mask: Optional[str] = None, scaler="standard",
                 name: str = "mlp_hourly", module_hash: Optional[str] = None, normalise_by: Optional[str] = None,
                 bounds: Optional[Tuple[Optional[float], Optional[float]]] = None, zero_when: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class MLPDailyModel(TorchModel):            # nets.MLP, output="day": one network per (horizon, refit day), P outputs
    def __init__(self, predictors: Union[List, Callable], hidden: Sequence[int] = (256, 128), dropout: float = 0.1,
                 activation: str = "relu", training_window=728, refit: Optional[str] = "7D", seeds: int = 4,
                 loss: str = "l1", lr: float = 3e-4, max_epochs: int = 300, patience: int = 20, batch_size: int = 64,
                 early_stopping: float = 0.2, weight_decay: float = 0.0, stack: str = "auto",
                 pad_to: Optional[int] = None, device: str = "auto", tf32: bool = False, random_state: int = 0,
                 newest_target: str = "d-1", binary_mask: Optional[str] = None,
                 scaler={"name": "asinh", "params": {"standardise": False}},  # Lago's Invariant (INVARIANT_INPUTS); "standard" up to 2.3
                 name: str = "mlp_daily", module_hash: Optional[str] = None,
                 refit_from: Union[str, datetime.date, None] = None): ...

class FoundationModel(BaseModel):           # the base of the pretrained sequence models (a family defines its backend)
    def __init__(self, context: int = 364, known_ahead: Sequence[str] = (), past: Sequence[str] = (),
                 batch_size: int = 64, device: str = "auto", weights: Optional[str] = None,
                 fine_tune_every: Optional[str] = None, fine_tune: Optional[Dict[str, Any]] = None, seeds: int = 1,
                 random_state: int = 0, newest_target: str = "d-1", name: Optional[str] = None): ...

class T0Model(FoundationModel):             # t0-alpha, zero-shot or fine-tuned yearly from the base weights ([t0])
    def __init__(self, context: int = 364, known_ahead: Sequence[str] = (), past: Sequence[str] = (),
                 fine_tune_every: Optional[str] = "12MS", seeds: int = 3, fine_tune: Optional[Dict[str, Any]] = None,
                 batch_size: int = 64, device: str = "auto", weights: Optional[str] = None, random_state: int = 0,
                 newest_target: str = "d-1", name: str = "t0"): ...

class ChronosModel(FoundationModel):        # Chronos-2, zero-shot ([chronos])
    def __init__(self, context: int = 364, known_ahead: Sequence[str] = (), past: Sequence[str] = (),
                 batch_size: int = 64, device: str = "auto", weights: Optional[str] = None,
                 newest_target: str = "d-1", name: str = "chronos2"): ...
```

`FoundationModel`, `T0Model` and `ChronosModel` are in [Foundation Models](/epftoolbox2/models/foundation-models/): a forecast
reads `context` local days of the target and its `known_ahead` and `past` base columns through the information set, `weights`
come from `epf weights fetch`, and a fine-tune (`fine_tune_every`) is stored in `<save_dir>/<name>.fits/` and reused on resume
(`epftoolbox2.models.foundation.prune_fine_tunes` removes the ones no current run uses, and raises `ResultsLockedError` while
a run of the model writes there). On a GPU the backend runs in a spawned process of its own, so later worker pools still fork; a script that runs one
needs an `if __name__ == "__main__":` block.

`LightGBMModel`, `XGBoostModel` and `CatBoostModel` are in [Gradient-Boosted Trees](/epftoolbox2/models/trees/): they build, save and load without their package (one extra each), a fit's `threads`, the package's version and XGBoost's `device` are compared on resume, and `threads > 1` is refused where workers fork (Linux, macOS). `HistGBModel` and `ResidualModel` are in [Residual Model](/epftoolbox2/models/residual/): `INVARIANT_TARGET` is
`{"name": "asinh", "params": {"apply_to": "target", "standardise": False}}` (`epftoolbox2.models.hgb`), the predictors as they are
and the target as epftoolbox's Invariant; `base` is a model or the name of one added to the pipeline before the `ResidualModel`.
`ShapeModel` is in [Shape Model](/epftoolbox2/models/shape/): a 15-minute run's chained hourly forecast (`base`, a column read on the
issue row) plus its learner's forecast of each quarter-hour's deviation from its hour's actual mean, trained on native target
dates (`native`), a fit with fewer than `min_native_days` of them (its window's length by default) skipped as
`too_few_native_days`; `train_ramps="actual"` trains on the actual hourly ramps instead of the base's forecast ones.

`TorchModel`, `MLPHourlyModel` and `MLPDailyModel` build, save and load without torch, and need the `[torch]` extra to fit (the
pre-flight names it). Their seeds are a hash of `random_state` and the fit alone and a forecast is their mean in target units; a
seed that diverged makes every forecast of its fit a `fit_error`. `module` is saved by its import path and `module_hash` (for a class
in a module file, a hash of that file and its package's version; for one from a notebook, `exec`, `__main__` or a function,
`session-` and a token of the class object, so a run of it resumes only within its session), compared with a warning on load and
in the manifest on resume; `save()` raises for a class from `__main__` or a function. See [Neural Networks](/epftoolbox2/models/neural-networks/).

`run(save_dir=..., save_weights=True)` writes each fit of theirs that trained to `<save_dir>/<name>.weights/`, one file
per fit (see [Trained weights](/epftoolbox2/models/neural-networks/#trained-weights)); it changes no forecast, record or
manifest. A subclass with a fit or a prediction of its own raises:

```python
from epftoolbox2.models import SavedFit, load_fit, saved_fits

def saved_fits(directory, model: Optional[str] = None) -> pd.DataFrame: ...  # path, anchor, horizon, period, window, list_hash
def load_fit(path, module: Optional[type] = None, check: bool = True) -> SavedFit: ...
# module: the class, for one without an import path; check=False: don't compare the rebuilt networks with the trained ones

class SavedFit:                             # one fit: its seeds, training rows and transforms
    model: str; output: str; period: Optional[int]; horizon: int; anchor: datetime.date; refit: Optional[str]
    refit_from: Optional[str]; newest_target: str; window: Union[int, str]; member: int; list_hash: Optional[str]
    predictors: List[str]; inputs: Optional[Dict]; train_dates: pd.DatetimeIndex; train_x: np.ndarray; train_y: np.ndarray
    freq: str; periods: int; timezone: Optional[str]
    target_mask: Optional[np.ndarray]; scaler: ScalerSpec; normalise_by: Optional[str]; zero_when: Optional[str]; bounds: Optional[Tuple]
    module: str; module_params: Dict; module_hash: str; best_epoch: List[int]; epochs: List[int]; training: Dict; runtime: Dict
    members: List[torch.nn.Module]          # one per seed, weights restored, in eval mode
    def predict(self, x, device: str = "cpu") -> np.ndarray: ...  # EUR/MWh: (rows, periods) day fit, (rows,) period fit
    def scale(self, x) -> np.ndarray: ...   # the networks' inputs: the fit's scaler refitted on its training rows
    def predict_members(self, x, device: str = "cpu") -> np.ndarray: ...  # (seeds, rows, outputs), scaled target space
```

With `ModelPipeline()` (the default engine, `"on"`) these four run in engine groups (`BaseModel._engine_capable()`) and `NaiveModel` on its own: OLS, Ridge, LassoCV and LEAR with `scaler="standard"` or a variance-stabilising scaler (LEAR with `solver="lars"`; LassoCV and LEAR `"cv"` from the KFold blocks of their rows) fitted from shared exact sums, within 1e-8 (OLS, LassoCV, LEAR) and 1e-9 (Ridge) of `engine="off"`; an issue row far outside its training values (more than 30 training standard deviations along the eigenvectors of the fit's Gram for OLS and 10 for LEAR and LassoCV; for OLS, refined by one step of iterative refinement, also where the error estimated to remain in the forecast is above 5e-9 EUR/MWh; for Ridge, which has no distance bound, where scikit-learn's own rounding at the row exceeds its budget; with a variance-stabilising scaler also a forecast where its inverse is more than three times as steep as the median of its slopes at the training targets), a LEAR whose chosen columns' Gram has a condition number above 1e6, a LassoCV or LEAR with two near-copy inputs (1 − |correlation| at most 1e-5) and every other fit the sums can't give to those digits fitted as with `"off"` (worst gaps measured within the bounds: 4.8e-9 OLS, 4.6e-9 LassoCV, 6.1e-10 Ridge, 1.1e-9 LEAR), LEAR's `solver="cd"` with the same numbers; `engine="check"` also fits a sample of one fit in about 50 as `"off"` does and records the gaps in the manifest (`engine_check`, with gaps that aren't finite and fits `"off"` can't fit counted), warning about a model over its class's tolerance (see [The Engine](/epftoolbox2/model-pipeline/engine/)). `training_window` of `OLSModel`, `LassoCVModel`, `RidgeModel` and `LEARModel` is days from 1 (an int, default `365`; `LEARModel`'s `[56, 84, 728, "expanding"]`), `"expanding"`, or a list of them such as `[56, 84, 728, "expanding"]` whose windows are fitted separately and averaged inside the model; anything else raises (see [Training Windows](/epftoolbox2/model-pipeline/training-windows/)). `ScalerSpec` is a scaler name (`"standard"`, `"asinh"`, `"npit"`), a `{"name": ..., "params": {...}}` dict or a scaler instance. `fit_intercept` is keyword-only and scikit-learn's; a set value is saved and compared on resume, the default isn't written, so results and files made before it keep their manifests. `RidgeModel`'s `alphas` is the grid of penalties (`None`: `np.logspace(-3, 4, 36)`); its manifest holds the resolved grid, its YAML writes `alphas` only when set, a penalty below 1e-6 raises, and a fit needs at least 3 training rows. `LEARModel`'s `criterion` is `"bic"`, `"aic"` or `"cv"` (old `LassoLarsCV`, five blocked folds, the path's coefficients with no refit) and its `solver` `"lars"` (the exact Lasso at the chosen penalty) or `"cd"` (Lago's coordinate descent, at most 2500 sweeps), `"cv"` with `"lars"` only; both are always written to YAML and the manifest, which also records the kernels' backend as provenance (`kernels`); `LEARModel.lago(exogenous)` takes the exogenous series in the order of the dataset's file (see [LEARModel](/epftoolbox2/models/lear/)). `NaiveModel` takes a list of one name (or a function of `ctx` returning one), forecasts its value on the row of the issue day and has no coefficients; with `known_only` and an information set a value its rule puts after the issue time is no forecast, counted as `not_published` (see [Week-ahead forecasting](/epftoolbox2/model-pipeline/week-ahead/)). It has no `training_window`, `scaler`, `newest_target`, `refit` or `binary_mask`: setting `training_window`, `newest_target`, `refit` or `binary_mask` raises. `refit_from` (every model that takes `refit`; a local date, `"YYYY-MM-DD"` or a `datetime.date`) counts the refit calendar from that date instead of Monday 1970-01-05 (a `"kMS"` rule needs the first of a month), and `refit="once"`, which needs it, fits each unit once on that date, on the rows a forecast issued then trains on, for every forecast issued on it or later; a forecast issued before it raises `ValueError` before anything is written. It is `None` by default, written to YAML only when set, and recorded as the manifest's `training_cut.refit_epoch`, so a resume with another value refuses (see [Time and Calendars](/epftoolbox2/model-pipeline/time-and-calendars/#refit_from-and-refitonce)). `binary_mask` of the other four says which training rows decide the binary 0/1 columns a scaler leaves unscaled: `None` (the default) and `"fit"` each fit's own rows (each unit's with `refit`), so that no forecast depends on `test_start`; `"first_day"`, the default up to 2.3, the window's first day (it raises with `refit`). The `"fit"` rule without `refit` is recorded in the manifest's `training_cut`, so results written up to 2.3 resume only with `binary_mask="first_day"`, and YAML writes `binary_mask` only when set (see [Time and Calendars](/epftoolbox2/model-pipeline/time-and-calendars/#binary-columns-and-test_start)). `normalise_by`,
`bounds` and `zero_when` are a per-row target, `None` by default and written to YAML and the manifest's `model_params` only when
set (compared on resume): `normalise_by` divides each training row's target by its value of that column and multiplies the
forecast by the issue row's, `bounds=(low, high)` clips the forecast after that (in multiples of the scale with `normalise_by`,
either side `None`), `zero_when` makes a forecast 0 with no fit where the issue row's value is 1, with `detail: "zero_when"` in its
record; `{horizon}` may stand in either name. The columns are inputs (checked, hashed, perturbed by `verify`), not regressors, and a
model with any of them set never runs in an engine group. An issue row whose scale is missing is `missing_test_predictors` and one not
positive `non_positive_scale`; a `zero_when` value other than 0, 1 or missing on an issue row raises. `NaiveModel` takes `bounds`
alone; `MLPDailyModel`, a `TorchModel` with `output="day"` and a model that reads history refuse them, and they aren't supported on
a `ResidualModel`, a `ShapeModel` (or its learner) or the model a `PooledModel` pools (see [Common Parameters](/epftoolbox2/models/common-parameters/#generation-targets)).

### Predictor functions

`predictors` may be a function with one parameter named `ctx`, see [Predictor Functions](/epftoolbox2/model-pipeline/predictor-functions/).

```python
class PredictorContext:                     # What the function gets for one planned forecast
    horizon: int                            # Days ahead of the issue day, from 1
    period: int                             # 0-23, 0-95 for 15-minute data, 0 for a daily frame
    hour: int                               # The same number as period
    issue_day: datetime.date                # The local calendar date D
    target_day: datetime.date               # D + horizon
    target_weekday: int                     # Weekday of target_day, 0 = Monday
    zone: Optional[str]                     # The data's time zone name
    freq: str                               # "1h", "15min" or "1D"

    def published(self, columns: Union[str, Iterable[str]]) -> bool: ...  # Known at the issue time and not NaN
    def value(self, column: str) -> Any: ...  # The cell of the forecast's row; raises if known only later

class Use:                                  # What the function may return instead of a plain list
    def __init__(self, predictors: Sequence[str], train_on: str = "all"): ...  # "matching": only the past days given this list
```

`PredictorPlan` is what `ModelPipeline` builds before any fit (the distinct lists and which forecast uses which) and passes to `BaseModel.run(plan=...)`. `ModelResultRef.predictor_lists` describes those lists after a run, `ModelResultRef.availability_listing` holds the rows behind `report.availability()`, `ModelResultRef.vintages` those behind `report.vintages()` (None when no input has a class), and `ModelResultRef.matching_lists` the hash and number of predictors of each `train_on="matching"` list, which `report.training_days()` reads the records for. `ModelResultRef.zone` is the data's time zone, which says what periods a date has on the clock (see [Time and Calendars](/epftoolbox2/model-pipeline/time-and-calendars/#what-is-planned)). `ModelResultRef.horizon` is the largest horizon of a run and `ModelResultRef.horizons` the ones it lists, None for every one from 1 to `horizon`; only records of those horizons are read (see [Horizons](/epftoolbox2/model-pipeline/time-and-calendars/#some-horizons-only)). `ModelResultRef.issue_days` is the weekdays a run issued on, as `date.weekday()` numbers (Monday is 0), None for every day; only records issued on them (their `run_weekday`) are read (see [Weekdays](/epftoolbox2/model-pipeline/time-and-calendars/#some-weekdays-only)). `ModelResultRef.policy` (`"latest"`, the default in a live directory, `"first"` or `"delivered"`) and `ModelResultRef.cutoff` (`"deadline"` by default) say which committed revisions of a live directory's results are read; a policy on a backtest's results raises (see [Live records](/epftoolbox2/model-pipeline/caching/#live-records)).

### Model cards

A family that needs an extra or pretrained weights declares a card as its `_card` (see
[Licences and Weights](/epftoolbox2/models/licences-and-weights/)); `model.card` reads it, None for a core model.

```python
from epftoolbox2.models import ModelCard, WeightsRef

class WeightsRef:                           # frozen dataclass
    def __init__(self, repo: str, revision: str, files: Mapping[str, Optional[str]],  # file -> sha256, None: recorded at the first fetch
                 bytes: Optional[int] = None): ...

class ModelCard:                            # frozen dataclass
    def __init__(self, family: str, extra: Optional[str], licence: str, licence_url: str, commercial_use: bool,
                 revenue_cap: Optional[str], attribution: Optional[str], weights: Optional[WeightsRef],
                 runtime: Tuple[str, ...],          # "pkg==1.2.3", "pkg>=1,<2", "pkg@<commit>" or a bare name
                 corpus: str, corpus_end: Optional[date], released: Optional[date],
                 stated_verdict: Optional[str] = None,  # overrides the verdict by dates, with its reason
                 local_builds: Tuple[str, ...] = ()): ...  # runtime distributions a local build records by its files
```

The pre-flight raises `MissingExtraError` (`epftoolbox2._extras`) when an extra is missing, else `MissingWeightsError`
(`epftoolbox2.models._weights`) when weights are among its problems, else `MissingExtraError`; both are `ImportError`s.
`BaseModel.run()` raises it too, before it reads the data, when the model's extra is missing. `ModelResultRef.provenance` holds a carded model's `card`,
`runtime` and `weights`, which `report.provenance()` shows, and any model's `version_history` where its results mix epftoolbox2
releases.

`BaseModel.run()` takes `availability` too, and without a pipeline it defaults to `"raise"`. It also takes `windows`, a `RunWindows`, which is what `ModelPipeline.run(validation=..., test=...)` passes; the returned ref then has a ref per window in `by_window`. And `frame_hashes`, what one `ModelPipeline.run` call shares between its models so that it hashes each column once. And `cut_rules`, an information set a model with `newest_target="published"` reads its newest targets from when `information_set` isn't given, without checking anything with it: the leakage probe runs models so. And `horizons`, `issue_days` and `save_coefficients`, as in `ModelPipeline.run`; its `horizon` defaults to 7 too, and its `save_to` names the format, `<name>.jsonl` or `<name>.parquet`. And `checked`, what `ModelPipeline` found when it checked the model's inputs before any model ran: a run it was found for uses it instead of checking again, and any other run checks its inputs itself. `leakage_probe` and `positive_control` take `horizon` (default 1) or `horizons` the same way. Their `freq`, and `BaseModel.run()`'s, takes `"1D"` as `ModelPipeline.run()`'s does, see [Daily frames](/epftoolbox2/model-pipeline/time-and-calendars/#daily-frames).

### Scalers

```python
from epftoolbox2.scalers import StandardScaler, AsinhScaler, MirrorLogScaler, PolyScaler, NPITScaler, make_scaler, scaler_spec

class StandardScaler(BaseScaler):
    def __init__(self, *, scale_binary: bool = False): ...   # True scales binary 0/1 columns too

class AsinhScaler(BaseScaler):
    def __init__(self, apply_to: Union[str, List[str]] = "all", *, standardise: bool = True): ...  # False: Lago's Invariant

class MirrorLogScaler(BaseScaler):  # "mlog": sgn(u) (log(|u| + 1/c) + log c) on the median/MAD-normalised u
    def __init__(self, apply_to: Union[str, List[str]] = "all", *, c: float = 1 / 3, standardise: bool = True): ...

class PolyScaler(BaseScaler):  # "poly": sgn(u) ((|u| + (c/lam)^(1/(lam-1)))^lam - (c/lam)^(lam/(lam-1)))
    def __init__(
        self, apply_to: Union[str, List[str]] = "all", *, lam: float = 0.125, c: float = 0.05, standardise: bool = True
    ): ...

class NPITScaler(BaseScaler):
    def __init__(self, apply_to: Union[str, List[str]] = "all", *, standardise: bool = True): ...

def make_scaler(spec: ScalerSpec = "standard") -> BaseScaler: ...          # fresh instance
def scaler_spec(spec: ScalerSpec = "standard") -> Union[str, dict]: ...    # validated, YAML-safe form
```

See [Scalers and VSTs](/epftoolbox2/models/scalers/).

---

## Presets

`epftoolbox2.presets`: predictor lists as plain data, see [Predictor Presets](/epftoolbox2/model-pipeline/presets/).

```python
def profile_columns(column: str, freq: str = "1h") -> list[str]: ...
def exaa_profile(freq: str = "1h", prefix: str = "") -> list[str]: ...
def lear_predictors(exogenous: Sequence[str], price: str = "price", freq: str = "1h", calendar_prefix: str = "", order: str = "library") -> list[str]: ...
def tree_predictors(exogenous: Sequence[str], price: str = "price", freq: str = "1h", calendar_prefix: str = "") -> list[str]: ...
def expert_predictors(exogenous: Sequence[str] = ("load_forecast",), price: str = "price", weekdays: Sequence[str] = WEEKDAYS, calendar_prefix: str = "") -> list[str]: ...
def week_ahead_predictors(which: str = "regional_nwp", stat: Optional[str] = None, study: bool = False) -> list[str]: ...  # which: "calendar_x" | "regional_nwp" | "expert"; study=True: the study's 266 names
def live_defaults(zone: str, exaa: bool = False) -> dict[str, Any]: ...  # issue_time, issue_timezone, deadline, wait_for; what forecast() takes
```

## Hyper-parameter search

```python
from epftoolbox2.tune import BayesSearch, SearchResult, Subset   # the [tune] extra (Optuna), imported when a search runs

class BayesSearch:
    def __init__(
        self,
        make: Callable[[Dict[str, Any]], BaseModel],   # Settings -> one model; its name names the search
        space: Mapping[str, Any],                    # name -> [choices], (low, high), (low, high, "log") or Subset(items)
        sampler: str = "tpe",                        # "tpe" or "random"
        n_trials: int = 100,                         # Settings tried at the first rung
        seed: int = 0,                               # Trial i's sampler is seeded from (seed, i): one worker, the same table twice
        rungs: Optional[Sequence[Mapping[str, Any]]] = None,  # [{"every_nth_day": k, "seeds": s}, ...]; None: every day, as built
        keep: float = 1 / 3,                         # Share of a rung's trials that goes on (at least one)
        warm_start: Union[str, Path, SearchResult, None] = None,  # An earlier result: its finalists are the first trials
        storage: Union[str, Path, None] = None,      # A journal file shared by workers and resumed by a rerun; None: in memory
    ): ...

    def run(
        self,
        data: pd.DataFrame,
        target: str = "price",
        horizon: Optional[int] = None,               # As in ModelPipeline.run (7 if neither is given)
        validation: Optional[Tuple[Any, Any]] = None,  # (start, end), required; the frame is cut after its end
        *,
        horizons: Optional[Sequence[int]] = None,
        freq: str = "1h",
        information_set: Any = None,                 # The trial pipeline's, as ModelPipeline(...) takes them
        issue_time: Optional[str] = None,
        issue_timezone: str = "Europe/Brussels",
        availability: Optional[str] = None,
        engine: Optional[str] = None,                # None: "on", or the engine a resumed journal recorded
        test: Any = None,                            # Refused: a search never reads the test period
    ) -> SearchResult: ...

class SearchResult:
    name: Optional[str]                              # "{model name}_bayes"
    path: Optional[Path]                             # Where it was saved or loaded from
    candidates: int                                  # Its trials
    record: Dict[str, Any]                           # What save() writes
    def table(self) -> pd.DataFrame: ...             # trial, each setting, warm_start, rung, validation_mae, mae_r<r>, forecasts_r<r>, error
    def ranking(self) -> List[int]: ...              # Trial numbers: highest rung first, then validation MAE
    def finalists(self) -> List[int]: ...            # The ranked trials of the highest rung reached
    def params(self, number: int) -> Dict[str, Any]: ...
    def best(
        self, k: int = 1, seeds: Optional[int] = None, make: Optional[Callable] = None
    ) -> List[BaseModel]: ...                        # {name}_bayes_00, ...: ordinary models, their provenance in the manifest
    def save(self, path: Union[str, Path]) -> None: ...
    @classmethod
    def load(cls, path: Union[str, Path], make: Optional[Callable] = None) -> SearchResult: ...

class Subset:
    def __init__(self, items: Sequence[Any], min_size: int = 0): ...  # Each item in or out; make gets the list of those in
```

See [Hyper-parameter Search](/epftoolbox2/model-pipeline/hyperparameter-search/).

---

## Evaluators

```python
class Evaluator(ABC):
    name: str
    def compute(self, df: pd.DataFrame, **kwargs) -> float: ...  # A float, or a dict for several columns
    def compute_group(self, model_dfs: Mapping[str, pd.DataFrame]) -> dict: ...  # Called per table group; loops compute by default
    def column_name(self, key: str) -> str: ...  # Column of a dict result: "{name} {key}"

class MAEEvaluator(Evaluator):
    name = "MAE"

class RMSEEvaluator(Evaluator):
    name = "RMSE"

class rMAEEvaluator(Evaluator):
    name = "rMAE"
    def __init__(self, base_model: str): ...  # Name of the benchmark model

class BiasEvaluator(Evaluator):
    name = "Bias"

class ShapeMAEEvaluator(Evaluator):
    name = "ShapeMAE"  # Mean |(p - hour mean of p) - (y - hour mean of y)| on whole hours; NaN unless 15-minute results
    def __init__(self, period: str = "1h"): ...  # The only period so far

class NMAEEvaluator(Evaluator):
    name = "nMAE"  # MAE / mean actual, both on the forecasts with a finite prediction and actual

class ScaledMAEEvaluator(Evaluator):
    name = "MAE/{column}"  # Columns "MAE/{column}" (mean |e| / c) and "MAE/{column} left out"
    def __init__(self, column: str): ...  # Source-data column c, joined at each forecast's target date and period

class DMEvaluator(Evaluator):
    name = "DM"  # Columns "DM ratio", "DM ci_low", "DM ci_high", "DM p", "DM p_holm", "DM verdict", "DM n_days", "DM n_forecasts"
    def __init__(
        self,
        benchmark: str,                    # Name of the model the others are compared with
        variance: str = "hac",             # "hac" (Newey-West) or "plain" (epftoolbox)
        lag: Optional[int] = None,         # Newey-West lag; None: from the number of days, pooled horizons by target day too
        correction: Optional[str] = "holm",  # Over the models of a group; None for none
        alpha: float = 0.05,               # Size behind "DM verdict"
        interval: Optional[float] = 0.95,  # Coverage of the bootstrap interval of the ratio; None skips it
        block: Optional[int] = None,       # Bootstrap block length in issue days; None: 7, pooled horizons by target day too
        reps: int = 4000,
        seed: int = 0,
    ): ...

class MCSEvaluator(Evaluator):
    name = "MCS"  # Columns "MCS p", "in MCS", "MCS n_days", "MCS n_forecasts"
    def __init__(
        self,
        alpha: float = 0.10,               # Size of the set
        statistic: str = "R",              # "R" (T_R) or "max" (T_max)
        block: Optional[int] = None,       # Mean block length of the stationary bootstrap, in issue days; None: as in tests()
        reps: int = 1000,
        seed: int = 0,
    ): ...

class EconomicEvaluator(Evaluator):
    name = "profit"  # Columns "profit", "profit % of perfect", "profit days"
    def __init__(self, strategy: Optional[BatteryArbitrage] = None): ...  # None: BatteryArbitrage()

class BatteryArbitrage:
    def __init__(
        self,
        power_mw: float = 1,               # Charge and discharge power
        energy_mwh: float = 2,             # Energy bought per cycle
        efficiency: float = 0.9,           # Round-trip efficiency
    ): ...
    def profit(self, forecast: np.ndarray, actual: np.ndarray, periods_per_hour: int = 1) -> np.ndarray: ...  # Days x periods in, EUR per day out
```

`epftoolbox2.evaluators.stats` holds the kernels behind them, for aligned loss series: `dm_test`, `ratio_interval`, `holm`, `model_confidence_set`, `rank_bootstrap`, `minimum_detectable_effect`, `newey_west_variance`, `default_lag`, `block_bootstrap_indices`.

---

## Exporters

```python
class TerminalExporter(Exporter):
    def __init__(self, show: List[str] = None): ...
    def export(self, report: EvaluationReport) -> None: ...

class ExcelExporter(Exporter):
    def __init__(self, path: str, sheets: List[str] = None): ...
    def export(self, report: EvaluationReport) -> None: ...

class CsvExporter(Exporter):
    def __init__(self, path: str, extra_columns: List[str] = None, summary_path: str = None): ...
    def export(self, report: EvaluationReport) -> None: ...
```

---

## Clock

Every time of day the library reads (`"today"`, `"now_d-7"`, a refresh's budget, manifest timestamps), every interval it
times and every wait it makes for itself (a retry's backoff, a Retry-After) go through one clock: `SYSTEM`, the machine's,
unless code runs inside `use_clock(clock)` (a context variable, read in the calling thread). What settles data (the cache's
unsettled boundary, Energy-Charts' response cache, Open-Meteo's cut between final and provisional rows) reads the earlier of
the clock's now and the machine's. Real time, whatever the clock: waits on other processes, a Retry-After given as an HTTP date
(an instant on the server's clock) and Energy-Charts' rate limit (the server counts real seconds). Pool workers never read the
clock.

```python
from epftoolbox2.clock import Clock, FakeClock, SYSTEM, current_clock, use_clock

class Clock:                                # SYSTEM = Clock(), the machine's; subclass it for another clock
    def now(self) -> pd.Timestamp: ...      # The current instant, UTC
    def sleep(self, seconds: float) -> None: ...
    def monotonic(self) -> float: ...       # Seconds for intervals, never going back

class FakeClock(Clock):                     # Stands still until advanced: sleep() returns at once and advances it
    def __init__(self, start: Any, *, tick: float = 0.0): ...  # A naive start is UTC; tick: seconds every read advances it
    def advance(self, seconds: float) -> None: ...  # Forward only; a sleep is also counted in `sleeps`

def use_clock(clock: Clock) -> ContextManager[Clock]: ...  # Every clock read inside the block reads `clock`
def current_clock() -> Clock: ...           # The innermost use_clock's clock, else SYSTEM
```

See [Forecast-Only Mode](/epftoolbox2/model-pipeline/forecasting/#the-clock).
