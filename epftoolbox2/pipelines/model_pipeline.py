from contextlib import contextmanager
from dataclasses import replace
from typing import Callable, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union, Dict, Any
from pathlib import Path
import copy
import datetime
import importlib
import inspect
import json
import os
import re
import warnings
import pandas as pd

from .._clock import current_clock, one_now
from .._date_utils import resolve_date, resolve_span
from .._files import atomic_write
from .._imputed import without_filled_tail
from ..information_set import DATA_ZONE, InformationSet, InformationSetError, check_level
from ..models._contract import day_not_in_data
from ..models._calendar import (
    DAILY,
    IssueCalendar,
    check_issue_days_in,
    horizon_arguments,
    issue_day_names,
    resolve_horizons,
    resolve_issue_days,
)
from ..models.base import BaseModel, _RunChecks, today_zone
from ..models._worker import pool_native_threads
from ..models._engine import (
    ENGINE_CHECK,
    ENGINE_OFF,
    ENGINE_ON,
    check_engine,
    engine_from_yaml,
    engine_groups,
    run_arguments,
    run_group,
)
from ..models._nested import nested_models
from ..models._torch.groups import check_settings as check_stack_settings
from ..models._torch.groups import run_stack_group, stack_groups
from ..models.context import PredictorPlan, importable_path, load_function
from ..models.explain import explain_model, grouped_table, issue_row_table
from ..models.pooled import PooledModel, check_pooled_model
from ..models.residual import BASE_SUFFIX, ResidualModel
from ..models.shape import ShapeModel
from ..models._pooled import (
    check_horizon_lists,
    check_resumes,
    member_of,
    needed_columns,
    run_pooled,
    shared_fit_checks,
    verify_pooled,
    with_missing_columns,
)
from .._progress import one_bar
from ..models._cards import preflight, read_provenance
from ..ensembles._compute import MemberReads, compute
from ..ensembles.average import AverageEnsemble
from ..ensembles.base import Ensemble
from ..ensembles.fallback import FallbackEnsemble
from ..evaluators.base import Evaluator
from ..evaluators.dm import DMEvaluator
from ..evaluators.economic import EconomicEvaluator
from ..exporters.base import Exporter
from ..results._manifest_file import read_manifest
from ..results.availability import read_listing, warn_about
from ..results.checks import ForecastChecks
from ..results.manifest import (
    FrameHashes,
    ManifestMismatchError,
    horizons_of,
    is_ensemble_manifest,
    manifest_path,
    read_freq,
    read_horizons,
    read_issue_days,
    read_matching_lists,
    read_skipped,
    read_windows,
    read_zone,
    rows_unverified,
)
from ..results.live import LiveStore, refuse_live_directory
from ..results.monitor import MonitorMember, MonitorReport, data_in_results_zone
from ..results.monitor import monitor as run_monitor
from ..results.forecast_result import ForecastResult
from ..models._fits import RefitResult, Served, refit_models, serve
from ..models._engine_worker import fit_path_of
from ..results.matching import rows_of_refs, warn_about_thin
from ..results.panel import PanelReport
from ..results.report import EvaluationReport
from ..results.ref import ModelResultRef, issued_mae, split_by_window, warn_off_the_clock
from ..results.store import (
    DEFAULT_SAVE_FORMAT,
    LIVE_FILE,
    SAVE_FORMATS,
    LiveDirectoryError,
    ResultsFormatError,
    check_no_other_format,
    check_save_format,
    outside_stacklevel,
    read_records,
)
from ..results.windows import SKIP_TARGET_IN_TEST, TEST, RunWindows, check_validation_every, period_ends, to_period
from ..results.vintages import read_vintages
from ..verification import VerifyReport, sample_issue_days, verify_model
from ..logging import get_logger
from ._frozen import model_differences
from ._yaml import check_keys, class_path, dump_yaml, read_mapping, read_paths, to_yaml_value, written_paths

logger = get_logger(__name__)

# A zone of `run(data={zone: frame})` names a folder of `save_dir`.
_ZONE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
# The zone index a run over zones writes into its save_dir: the zones in the order first run. It alone makes a save_dir one of
# zones for `report`; no folder layout does.
ZONE_INDEX = "zone_run.json"


def read_zone_index(save_dir: Union[str, Path]) -> Optional[List[str]]:
    """The zones a run over zones recorded in `save_dir`, in order, or None if it holds no zone index."""
    path = Path(save_dir) / ZONE_INDEX
    if not path.is_file():
        return None
    try:
        zones = json.loads(path.read_text()).get("zones")
    except (OSError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path} is no zone index of a run over zones: {exc}") from exc
    if not isinstance(zones, list) or not all(isinstance(zone, str) and _ZONE_NAME.fullmatch(zone) for zone in zones):
        raise ValueError(f"{path} is no zone index of a run over zones: its 'zones' must be a list of zone names")
    return zones


def check_zone_case(save_dir: Union[str, Path], zones: Sequence[str]) -> None:
    """A ValueError if a zone differs only in letter case from one `save_dir`'s zone index holds: on a file system that folds
    case (macOS, Windows) both are one folder, and the index would count it twice."""
    indexed = read_zone_index(save_dir) or []
    folded = {zone.lower(): zone for zone in indexed}
    clashes = [(zone, folded[zone.lower()]) for zone in zones if zone not in indexed and zone.lower() in folded]
    if clashes:
        shown = ", ".join(f"{zone!r} (the index has {other!r})" for zone, other in clashes)
        raise ValueError(
            f"{Path(save_dir)} holds a run over zones whose names differ from these only in case: {shown}. A folder on a file "
            "system that folds case is one for both: use the name the index has."
        )


def _names_a_file(name: str) -> bool:
    """Whether `<name>.jsonl` is one file of a save_dir: no path separator (of any platform: a save_dir may move), and not `..`,
    `.`, nothing or, on Windows, a drive, whose results or stored fits would land outside the folder meant for them."""
    stem = name.lower().replace(" ", "_")
    return not re.search(r"[/\\]", stem) and stem not in ("", ".", "..") and Path(stem).name == stem


def write_zone_index(save_dir: Union[str, Path], zones: Sequence[str]) -> None:
    """Record `zones` in `save_dir`'s zone index, after those it holds: a later run over fewer keeps the others. A zone that
    differs from an indexed one only in case raises (`check_zone_case`)."""
    root = Path(save_dir)
    check_zone_case(root, zones)
    root.mkdir(parents=True, exist_ok=True)
    merged = list(dict.fromkeys([*(read_zone_index(root) or []), *zones]))
    text = {
        "zones": merged,
        "about": "epftoolbox2: a run over zones, one folder per zone (ModelPipeline.run(data={zone: frame}))",
    }
    atomic_write(root / ZONE_INDEX, lambda tmp: tmp.write_text(json.dumps(text, indent=1) + "\n"))


@contextmanager
def _zone_errors(zone: str) -> Iterator[None]:
    """A ValueError, TypeError or RuntimeError (a model that made no forecast) raised for one zone of a run over several, with
    the zone named first ("zone 'FI': ..."), of the same type where it can be built from a message alone."""
    try:
        yield
    except (ValueError, TypeError, RuntimeError) as exc:
        if f"zone {zone!r}" in str(exc):
            raise
        try:
            named = type(exc)(f"zone {zone!r}: {exc}")
        except Exception:
            raise exc from None
        raise named from exc


def _check_days_in_frame(
    frame: pd.DataFrame, windows: Optional[RunWindows], test_start: Optional[str], test_end: Optional[str]
) -> None:
    """A ValueError unless every first and last day the run names (each window's, or the test's) is a local date of `frame`, as
    `BaseModel._resolve_day` requires: checked for every zone before any zone's files are written."""
    named = [(f"{name} start", start) for name, (start, _) in windows.periods] if windows is not None else []
    named += [(f"{name} end", end) for name, (_, end) in windows.periods] if windows is not None else []
    if windows is None:
        named = [("test_start", test_start), ("test_end", test_end)]
    if not len(frame.index):
        raise ValueError("the frame has no rows")
    local = frame.index.tz_localize(None) if frame.index.tz is not None else frame.index
    dates = set(local.normalize().date)
    for label, day in named:
        if day is not None and datetime.date.fromisoformat(str(day)) not in dates:
            raise ValueError(day_not_in_data(label, str(day), local.min().date(), local.max().date()))


COMPONENT_REGISTRY = {
    "models": {
        "OLSModel": "epftoolbox2.models.ols",
        "LassoCVModel": "epftoolbox2.models.lasso",
        "RidgeModel": "epftoolbox2.models.ridge",
        "LEARModel": "epftoolbox2.models.lear",
        "NaiveModel": "epftoolbox2.models.naive",
        "PooledModel": "epftoolbox2.models.pooled",
        "TorchModel": "epftoolbox2.models.torch_model",
        "MLPHourlyModel": "epftoolbox2.models.mlp",
        "MLPDailyModel": "epftoolbox2.models.mlp",
        "HistGBModel": "epftoolbox2.models.hgb",
        "LightGBMModel": "epftoolbox2.models.gbm",
        "XGBoostModel": "epftoolbox2.models.gbm",
        "CatBoostModel": "epftoolbox2.models.gbm",
        "ResidualModel": "epftoolbox2.models.residual",
        "ShapeModel": "epftoolbox2.models.shape",
        "T0Model": "epftoolbox2.models.foundation",
        "ChronosModel": "epftoolbox2.models.foundation",
        # 6j's foundation families
        "PatchTSTFMModel": "epftoolbox2.models.patchtst_fm",
        "TimestralModel": "epftoolbox2.models.timestral",
        "TimesFMModel": "epftoolbox2.models.timesfm",
        # The in-context families.
        "TabPFNModel": "epftoolbox2.models.tabpfn",
        "TabICLModel": "epftoolbox2.models.tabicl",
    },
    "ensembles": {
        "AverageEnsemble": "epftoolbox2.ensembles.average",
        "FallbackEnsemble": "epftoolbox2.ensembles.fallback",
    },
    "evaluators": {
        "MAEEvaluator": "epftoolbox2.evaluators.mae",
        "RMSEEvaluator": "epftoolbox2.evaluators.rmse",
        "rMAEEvaluator": "epftoolbox2.evaluators.rmae",
        "BiasEvaluator": "epftoolbox2.evaluators.bias",
        "DMEvaluator": "epftoolbox2.evaluators.dm",
        "MCSEvaluator": "epftoolbox2.evaluators.mcs",
        "EconomicEvaluator": "epftoolbox2.evaluators.economic",
        "ShapeMAEEvaluator": "epftoolbox2.evaluators.shape",
        "NMAEEvaluator": "epftoolbox2.evaluators.normalised",
        "ScaledMAEEvaluator": "epftoolbox2.evaluators.normalised",
    },
    # Step 8f: `ModelPipeline(checks=...)`, saved as `checks: {class: ForecastChecks, params: ...}`.
    "checks": {
        "ForecastChecks": "epftoolbox2.results.checks",
    },
    # What `EconomicEvaluator(strategy=...)` runs; saved inside the evaluator as `{class: ..., params: ...}`.
    "strategies": {
        "BatteryArbitrage": "epftoolbox2.evaluators.economic",
    },
    "exporters": {
        "CsvExporter": "epftoolbox2.exporters.csv",
        "ExcelExporter": "epftoolbox2.exporters.excel",
        "TerminalExporter": "epftoolbox2.exporters.terminal",
    },
}


# The keys of a pipeline file, which a workflow's `model_pipeline` section takes inline too.
PIPELINE_KEYS = (
    "models",
    "ensembles",
    "evaluators",
    "exporters",
    "information_set",
    "availability",
    "engine",
    "checks",
)


def _home(save_dir: Union[str, Path, None]) -> Union[str, Path, None]:
    """`save_dir` with a leading `~` as the home directory; anything else, None included, as it is."""
    return type(save_dir)(os.path.expanduser(save_dir)) if isinstance(save_dir, (str, Path)) else save_dir


def refuse_searched_on_test(models: Sequence[Any], test_start: Optional[str]) -> None:
    """A ValueError, before any fit, for a model a search chose (`tune.SearchResult.best`) on data through a day on or after
    the first test issue day: its test forecasts would be scored on days its settings were chosen on, as `RunWindows.fixed`
    refuses a validation period that doesn't end before the test starts. Every model a model holds counts, however deep
    (`models._nested.nested_models`: a `PooledModel`'s model, a `ResidualModel`'s base and learner, a `ShapeModel`'s learner):
    a forecast made with a chosen base or learner is scored on the same days."""
    if not test_start:
        return
    first = str(resolve_date(test_start))[:10]
    for model in models:
        for path, held in [("", model), *nested_models(model)]:
            search = getattr(held, "_search", None)
            through = search.get("data_through") if isinstance(search, dict) else None  # None: no search chose it
            if through is None or str(through) < first:
                continue
            what = "it" if not path else f"its {path.replace('.', ' ')} {held.name!r}"
            raise ValueError(_chosen_on_test(model.name, search, what, first))


def refuse_chained_on_test(checks: Iterable[Tuple[str, Any]], test_start: Optional[str]) -> None:
    """`refuse_searched_on_test` for the models whose stored forecasts a model reads as a column (`ForecastSource`), through any
    ensemble, nesting or further chain (`_Checked.searched`, what the model's input check read of its upstreams' manifests): a
    ValueError, before any fit, where a search chose one on data through a day on or after the first test issue day. An
    upstream run refuses its own test days, but its validation forecasts are on file too, and a test on them would read
    forecasts whose settings were chosen on the days it scores. `checks`: (model name, its check)."""
    if not test_start:
        return
    first = str(resolve_date(test_start))[:10]
    for name, check in checks:
        for path, search in (getattr(check, "searched", None) or {}).items():
            through = search.get("data_through")
            if through is not None and str(through) >= first:
                raise ValueError(
                    _chosen_on_test(name, search, f"the model behind {path!r}, whose stored forecasts it reads,", first)
                )


def _chosen_on_test(name: str, search: Mapping[str, Any], what: str, first: str) -> str:
    """The refusal of a test starting on `first` for the model `name`: a search chose `what` on data through a day of it."""
    return (
        f"{name}: the search {search.get('search')!r} chose {what} on data through {search.get('data_through')} (its validation "
        f"period {tuple(search.get('validation') or ())}), and this run's test period starts on {first}: a test forecast must "
        "not be scored on days its settings were chosen on. Start the test after the validation end, or search on an earlier "
        "validation period."
    )


def _forecasts_of(ref: ModelResultRef, made: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """What a model's run forecast: target, horizons, freq and issue days, from the manifest of its results (what a report
    reads), else `made` (what `run` was told); None if neither says."""
    path = None if ref.path is None else manifest_path(ref.path)
    if path is not None and path.exists():
        stored = read_manifest(path)
        horizon = stored.get("horizon")
        return {
            "target": stored.get("target"),
            "horizons": list(stored.get("horizons") or range(1, int(horizon or 0) + 1)),
            "freq": stored.get("freq"),
            "issue_days": stored.get("issue_days"),
        }
    return None if made is None else dict(made)


def _own_forecasts(ref: ModelResultRef, path: str) -> Optional[ModelResultRef]:
    """A ref of the forecasts of the model at `path` inside the model of `ref` (`models._nested.nested_models`), where it makes
    any of its own: a `ResidualModel`'s base, a plain run into `<name>.base.jsonl` (`ResidualModel.base_path`) when the run
    saved its results. None otherwise: a learner forecasts the base's residuals, not what a search scored it on."""
    if path != "base" or ref.path is None:
        return None
    base = ResidualModel.base_path(ref.path)
    if not base.exists():
        return None
    return replace(ref, name=ref.name + BASE_SUFFIX, path=base, _results=None, windows=None, provenance=None)


def search_choices(
    refs: Mapping[str, ModelResultRef], test: Optional[Tuple[str, str]], made: Optional[Mapping[str, Any]] = None
) -> Dict[str, List[Dict]]:
    """The rows of `report.choices()` of the models a search chose (`tune.SearchResult.best`, whose ref's provenance holds
    `search`), keyed `{search}:{model}`: the search's validation numbers, and the model's MAE on the `test` period of the run,
    from every forecast it has there (every horizon it made), so a report of any part of the run shows the same. A warning
    names a model whose run forecasts another target, horizons, freq or issue days than its search scored (`made`, or its
    manifest): its gap would compare two kinds of forecast.

    A model a search chose inside another (provenance `nested_search`: a `ResidualModel`'s base or learner), or whose stored
    forecasts it reads (`chained.{column}`), has a row of its own, `{model}.{path}` (`residual.base`, `residual.learner`): a
    base's test MAE is of its own forecasts (`<name>.base.jsonl`, `_own_forecasts`), compared with what its search scored as a
    model's are; any other's is empty, as it makes no forecast of its own in this run (and so is a base's of a run that saved
    nothing)."""
    out: Dict[str, List[Dict]] = {}
    for name, ref in refs.items():
        provenance = getattr(ref, "provenance", None)  # a stand-in ref may have none
        if not isinstance(provenance, dict):
            continue
        chosen: List[Tuple[str, Dict[str, Any], Optional[ModelResultRef], Optional[Mapping[str, Any]]]] = []
        if isinstance(provenance.get("search"), dict) and provenance["search"]:
            chosen.append((name, provenance["search"], ref, made))
        for path, search in (provenance.get("nested_search") or {}).items():
            if isinstance(search, dict) and search:
                chosen.append((f"{name}.{path}", search, _own_forecasts(ref, path), None))
        for row_name, search, own, own_made in chosen:
            out[f"{search.get('search')}:{row_name}"] = [_search_row(row_name, search, own, test, own_made)]
    return out


def _search_row(
    name: str,
    search: Dict[str, Any],
    ref: Optional[ModelResultRef],
    test: Optional[Tuple[str, str]],
    made: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """One row of `search_choices`: of the model `name` a search chose, whose forecasts `ref` reads (None: it makes none of its
    own, and its row has no test MAE)."""
    forecasts = None if ref is None else _forecasts_of(ref, made)
    if forecasts is not None and "target" in search:
        searched = {key: search.get(key) for key in ("target", "horizons", "freq", "issue_days")}
        differ = [key for key, value in searched.items() if json.dumps(value) != json.dumps(forecasts[key])]
        if differ:
            warnings.warn(
                f"{name}: the search {search.get('search')!r} scored it on "
                f"{', '.join(f'{key} {searched[key]}' for key in differ)}, and this run forecasts "
                f"{', '.join(f'{key} {forecasts[key]}' for key in differ)}: its gap in report.choices() compares two kinds of "
                "forecast.",
                UserWarning,
                stacklevel=4,
            )
    test_mae = None
    if test and ref is not None:
        whole = replace(
            ref,
            test_start=test[0],
            test_end=test[1],
            window=TEST if ref.windows is not None else None,
            target_before=None,
            by_window=None,
            horizons=None,
            issue_days=None,
        )
        test_mae = issued_mae(whole.iter_records(cols=["run_date", "prediction", "actual"]), test)
    # A model from below the finalists was scored on a cheaper rung: its validation numbers are of another fidelity, and its
    # row shows none rather than a gap between two kinds of score.
    finalist = search.get("rung") == search.get("top_rung", search.get("rung"))
    return {
        "chooser": search.get("search"),
        "segment": 0,
        "chosen": [name],
        "k": 1,
        "validation_mae": search.get("validation_mae") if finalist else None,
        "validation_forecasts": search.get("validation_forecasts") if finalist else None,
        "validation_share": search.get("validation_share") if finalist else None,
        "validation": tuple(search.get("validation") or (None, None)),
        "test": None if not test else tuple(test),
        "candidates": search.get("candidates"),
        "test_mae": test_mae,
        "search": dict(search),
    }


def _carded(models: Sequence[Any]) -> List[Any]:
    """The models `models._cards.preflight` checks: a `PooledModel`'s wrapped model in its place."""
    return [model.model if isinstance(model, PooledModel) else model for model in models]


def _export(exporters: List[Exporter], report: EvaluationReport) -> None:
    """Run every exporter on `report`. One that fails (its workbook is open in Excel, the disk is full, an evaluator refuses the
    table it asks for) stops neither the others nor the caller, whose forecasts may be in memory alone: it goes into
    `report.export_errors`, and one warning names them all."""
    errors: List[Tuple[str, Exception]] = []
    for exporter in exporters:
        try:
            exporter.export(report)
        except Exception as exc:
            path = getattr(exporter, "path", None)
            name = type(exporter).__name__ if path is None else f"{type(exporter).__name__}({str(path)!r})"
            errors.append((name, exc))
    if errors:
        report.export_errors.extend(errors)
        failed = "; ".join(f"{name}: {type(exc).__name__}: {exc}" for name, exc in errors)
        warnings.warn(
            f"{len(errors)} of {len(exporters)} exporter(s) failed: {failed}. A file already at such a path is an "
            "earlier run's, or incomplete. The forecasts are made, the other exporters ran, and the report is returned: once the cause "
            "is gone, export again with exporter.export(report).",
            UserWarning,
            stacklevel=outside_stacklevel(),
        )


class ModelPipeline:
    """Runs models over a test period, computes ensembles of them, then runs evaluators and exporters.

    Args:
        information_set: When each input becomes known and when forecasts are issued
            (see epftoolbox2.information_set). None means no issue time and no checks.
        issue_time: Shortcut for `information_set=InformationSet(issue_time, issue_timezone)` with the
            built-in availability rules, e.g. "11:45".
        issue_timezone: Zone of `issue_time`.
        availability: What a run does with a predictor (or the newest training target) that its rule puts after the
            issue time. "warn", the default with an issue time, goes on and lists it, and any column without a rule, in
            `report.availability()`, a warning, the terminal exporter and the manifest. "raise" refuses it before any
            fit, and `unknown` of the information set decides about columns without a rule. "none", the default
            without an issue time, checks and lists nothing; a predictor function still gets its answers from the
            information set. "warn" and "raise" need an issue time. The level doesn't change a forecast, unless a
            predictor function catches the error a late `ctx.value()` raises at "raise" and chooses another list, which it
            must not do. Changing the level alone resumes a run.
        engine: "on" runs the models that can be fitted from shared statistics (OLS, Ridge, LassoCV and LEAR,
            `BaseModel._engine_capable`) in engine groups: the models of one refit rule share one read of the data and one pool of processes, which cuts the fixed cost of each
            model in a study of thousands. NaiveModel, a `train_on="matching"` list, a subclass that fits without its own
            `_fit_stats` and a `forecast_only` run go through their own run as with "off". The fits of OLS, Ridge, LassoCV
            and LEAR (`solver="lars"`) with `StandardScaler` or a VST come from exact sums shared in the group: the same bits
            in any group, within the engine's tolerances of "off" (see the docs page on forecasting). "check" is "on" with
            one fit in about 50 also run as "off" runs it, its gaps in the manifest (`engine_check`) and a warning about a
            model over its class's tolerance. "off" runs each model on its own, one after another, as every run did up to
            2.3. None, the default, is "on", except that a model whose results in `save_dir` were written on the model path
            (a manifest without `fit_path`: engine off, or written up to 2.3) resumes on the model path, with a log line, so
            those folders keep resuming; an explicit `engine` applies to every model, and a resume whose `fit_path` differs
            refuses. `ENGINE_MAX_MODELS` (20,000) and `ENGINE_MAX_COLUMNS` (4,096) bound how many models and columns a group
            reads at once. `verify` runs each model through the engine as well.
        checks: Checks before export (`epftoolbox2.results.checks.ForecastChecks`), applied to every model's forecasts of each
            (issue day, horizon) in every run, backtests included: a day failing one has none, each key a `check_failed` skip
            record with the failing checks in `detail`, counted in `forecast_counts()`, so a `FallbackEnsemble` serves that day
            from its next rung and an average counts it as `member_missing`. They read predictions and the clock alone. The
            manifests record them, and a resume with others raises. None, the default, checks nothing. Saved to YAML. See the
            docs page Checks Before Export.

    Whatever `engine`, the torch models of a run (`TorchModel`, the MLP presets) whose fits are vmap stacks on their device
    (`stack="vmap"`, or "auto" on a GPU) and that share a stack key (the module and its parameters but `dropout`, output,
    training window, refit, loss, batch size, epochs, patience, early stopping, weight decay, device, `tf32`, `pad_to`) are
    trained together, in stacks of `pad_to` members on one device: speed only, each forecast is its model's alone to the bit
    (`models/_torch/groups.py`, the docs page on neural networks). On a CPU only `nets.MLP` models (the MLP presets) with the
    "l1" or "mse" loss stack. The environment variable `TORCH_STACKS=off` runs each on its own, and `TORCH_STACKS=check` also
    trains a sample of the stacked calls alone and records the comparison (`stack_check` in the manifest).
    """

    def __init__(
        self,
        information_set: Optional[InformationSet] = None,
        issue_time: Optional[str] = None,
        issue_timezone: str = "Europe/Brussels",
        availability: Optional[str] = None,
        engine: Optional[str] = None,
        checks: Optional[ForecastChecks] = None,
    ):
        if issue_time is not None:
            if information_set is not None:
                raise ValueError("Pass either issue_time/issue_timezone or information_set, not both")
            information_set = InformationSet(issue_time, issue_timezone)
        self.models: List[BaseModel] = []
        self.ensembles: List[Ensemble] = []
        self.evaluators: List[Evaluator] = []
        self.exporters: List[Exporter] = []
        self.information_set: Optional[InformationSet] = information_set
        self.availability = availability
        self.engine = engine
        self.checks = checks
        # What `frozen()` froze, by ensemble name; empty for any other pipeline, and never saved to YAML.
        self.frozen_choices: Dict[str, Dict[str, Any]] = {}

    @property
    def engine(self) -> str:
        """ "off", "on" or "check": whether engine-capable models run in engine groups (see the class docstring). "on" when
        none was given, where a model whose results were written on the model path still resumes there
        (`_resumes_on_the_model_path`)."""
        return ENGINE_ON if self._engine is None else self._engine

    @engine.setter
    def engine(self, engine: Optional[str]) -> None:
        self._engine = None if engine is None else check_engine(engine)

    def _resumes_on_the_model_path(self, model: BaseModel, save_dir: Optional[Union[str, Path]]) -> bool:
        """Whether `model` runs on the model path although the engine is on: `engine` was left unset and its results in
        `save_dir` have a manifest without `fit_path`, written on the model path (engine off, or up to 2.3). Such a folder
        keeps resuming as it was written; an explicit `engine="on"` refuses it on `fit_path` instead. False, and no log line,
        for a model whose fits the engine wouldn't take from shared statistics (`fit_path_of` None, a scaler it can't share):
        its group runs the model path's fits, the same bits either way."""
        if self._engine is not None or not save_dir or fit_path_of(model) is None:
            return False
        path = manifest_path(self.results_path(save_dir, model))
        try:
            recorded = read_manifest(path)
        except (OSError, ValueError):
            return False  # no manifest, or one the resume itself will report
        if not isinstance(recorded, dict) or recorded.get("fit_path") is not None:
            return False
        logger.info(
            f"{model.name}: its results in {path.parent} were written on the model path (no fit_path in {path.name}), so it "
            "resumes there; pass engine='on' to refuse them, or use a new save_dir to run it in the engine"
        )
        return True

    @property
    def checks(self) -> Optional[ForecastChecks]:
        """The checks before export every run applies (see the class docstring), or None."""
        return self._checks

    @checks.setter
    def checks(self, checks: Optional[ForecastChecks]) -> None:
        if checks is not None and not isinstance(checks, ForecastChecks):
            raise TypeError(f"checks must be a ForecastChecks or None, got {type(checks).__name__}")
        self._checks = checks

    @property
    def availability(self) -> str:
        """The level in force: the one asked for, else "warn" with an information set and "none" without one."""
        if self._availability is not None:
            return self._availability
        return "warn" if self.information_set is not None else "none"

    @availability.setter
    def availability(self, level: Optional[str]) -> None:
        self._availability = None if level is None else check_level(level)
        self._check_availability()

    def _check_availability(self) -> None:
        """`information_set` can be set after the level, as `Workflow` and `epf model` do, so `run` asks again."""
        if self.availability != "none" and self.information_set is None:
            raise ValueError(
                f"availability={self.availability!r} checks predictors against the time a forecast is issued: pass "
                "issue_time or information_set too, or leave availability out."
            )

    def add_model(self, model: Union[BaseModel, PooledModel]) -> "ModelPipeline":
        """Add a model, or a `PooledModel` (one fit over the zones of `run(data={zone: frame})`)."""
        self.models.append(model)
        return self

    def add_ensemble(self, ensemble: Ensemble) -> "ModelPipeline":
        """Add an ensemble of models or other ensembles of this pipeline, named by `ensemble.members`.

        The members are resolved when the pipeline runs, so the order of `add_model` and `add_ensemble` doesn't matter. See
        `epftoolbox2.ensembles.AverageEnsemble` and the docs page on ensembles.
        """
        if not isinstance(ensemble, Ensemble):
            raise TypeError(f"add_ensemble takes an ensemble such as AverageEnsemble, got {type(ensemble).__name__}")
        ensemble._check()
        self.ensembles.append(ensemble)
        return self

    def add_evaluator(self, *evaluators: Evaluator) -> "ModelPipeline":
        self.evaluators.extend(evaluators)
        return self

    def add_exporter(self, exporter: Exporter) -> "ModelPipeline":
        self.exporters.append(exporter)
        return self

    def run(
        self,
        data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],
        test_start: str = None,
        test_end: str = None,
        target: str = "price",
        horizon: Optional[int] = None,
        freq: str = "1h",
        save_dir: Optional[str] = None,
        forecast_only: bool = False,
        allow_manifest_mismatch: bool = False,
        require_manifest: bool = False,
        validation: Union[Tuple[Any, Any], str, None] = None,
        test: Optional[Tuple[Any, Any]] = None,
        horizons: Optional[Sequence[int]] = None,
        issue_days: Optional[Sequence[str]] = None,
        save_format: str = DEFAULT_SAVE_FORMAT,
        save_coefficients: bool = True,
        validation_every: int = 1,
        save_weights: bool = False,
    ) -> EvaluationReport:
        """Run every model, compute the ensembles from what they stored, then (unless `forecast_only`) run the evaluators
        and exporters. An exporter that fails doesn't stop the run: the others still export, one warning names each that failed
        and why, and the report is returned, with the failures in `report.export_errors`.

        `horizon=H` forecasts every horizon from 1 to H (7 if neither is given), `horizons` only the ones it lists, such as
        `[1, 3, 7]` or `range(3, 10)`; passing both raises. Each forecast is what a run with `horizon=max(horizons)` gives it, and
        the results record the list (see the docs page Time and Calendars).

        `issue_days` issues forecasts on the weekdays it names only, such as `["friday"]` for a week-ahead study (names in any
        case; all seven are every day). Training is untouched, so each forecast is what a run of every day gives it, its
        `day_in_test` still counts calendar days, and the other days are neither planned nor missing. A window without one of
        these weekdays raises. The results record them.

        `freq` is the resolution of the data and of the forecasts: one model per hour ("1h"), per quarter-hour ("15min"), or
        one per day ("1D") on a frame with one row per local date, every row at the time of day it stands for, such as
        `hourly.at_time("12:00")`: the stamp says what `x_h-1` is (11:00 here) and when a value is known, so stamp it at the
        time a forecast is made, not at midnight (see the docs page Time and Calendars). A daily run's records have `hour` 0 and `freq` "1D". `EconomicEvaluator` can't score it and raises before any fit.

        With `save_dir`, each model's results are resumable JSONL with a manifest recording the
        configuration that produced them (epftoolbox2.results.manifest). Resuming into results made with
        a different configuration raises `ManifestMismatchError`; `allow_manifest_mismatch` overwrites the
        manifest and resumes anyway, and `require_manifest` refuses results that predate the manifest
        feature instead of accepting them with a warning.

        `save_format="parquet"` writes each model's results as a directory of Parquet parts, `<name>.parquet/`, in place of
        `<name>.jsonl`: the same records, read by the same rules, for studies of thousands of models (see the docs page on
        caching). A model with results in the other format in `save_dir` raises before any fit; `epf results convert` turns
        one into the other exactly. `save_coefficients=False` writes each record's `coefficients` as `[]` and no other key
        differs; the manifest records it, and a resume with the other setting raises `ManifestMismatchError`.

        `save_weights=True` (with `save_dir`) writes each fit of a neural network (`TorchModel`, `MLPHourlyModel`,
        `MLPDailyModel`) that trained to `<save_dir>/<name>.weights/`: every seed's weights, the fit's training rows,
        scaler and target transform, one file per fit, which `epftoolbox2.models.load_fit` reads back and forecasts
        from. The other models write nothing, and nothing a run stores changes (forecasts, records, manifests); a
        pipeline without a network raises. A resumed run writes the files of the fits it makes (see the docs page Neural
        Networks).

        `test=(start, end)` is the test period, the same as `test_start` and `test_end` (passing both raises). With
        `validation`, each model forecasts the days of both windows in one run, into one results file, and nothing between
        them. Test and validation records are what a plain run over that window alone gives, apart from a `window` tag: each
        window reads its binary-column masks from its own first day. `validation=(start, end)` must end before the test
        starts. `validation="previous_year"` cuts the test period into 12-month segments, each served by the 12 months
        before it (`report.windows.segments`), and adds one year at the start, tagged "validation". `validation` alone
        forecasts only those days, and nothing of the test period is computed.

        `validation_every=k` issues on every k-th day of a fixed validation window alone, counted from its first day, which
        is always one: each forecast on such a day is the one a run of every day gives it, the other days are neither
        forecast nor planned, and the report scores the kept days. It makes a search's first looks cheap (`epftoolbox2.tune`,
        the rungs' `every_nth_day`). The test window is never thinned. It needs `validation=(start, end)`, not with
        `"previous_year"` or `issue_days`. The manifest records it, and a resume with another value raises
        `ManifestMismatchError`. The default, 1, is every day.

        The report is on the test window, and `report.validation` on the validation window, without forecasts for the first
        test issue day or later (see `EvaluationReport.validation`). Without a test window the validation report itself
        is returned. See the docs page on validation and test.

        Ensembles are computed after every model has run, from what the models stored. An ensemble that chooses (`top`) needs a
        validation window in this run, and a problem with one that shows before any fit raises before any fit. See the docs
        page on ensembles.

        `data` can be a dict of frames, `{"PL": df_pl, "CZ": df_cz, ...}`: a run over several zones. Every model then runs once
        per zone on that zone's frame, in its own data zone, into `save_dir/<zone>/` (one store and manifest per zone and
        model), and is exactly that model run on the zone's frame alone. A `PooledModel` is fitted once per unit over every zone
        and writes each zone's forecasts into that zone's store. Ensembles are computed per zone. The run returns a
        `PanelReport`, one `EvaluationReport` per zone. With `issue_timezone="data"` each zone issues at the issue time on its
        own clock. Exporters export one report, so a run over zones refuses them: export `report.zones[zone]`. See the docs page
        Several Zones.
        """
        check_stack_settings()  # TORCH_STACKS and TORCH_STACK_MEMBERS, before any model writes
        save_dir = _home(save_dir)
        if forecast_only and save_dir:
            # Decision 12 of step 8: a rerun into the same save_dir resumed the earlier forecast and returned it as today's.
            raise ValueError(
                "run(forecast_only=True) with save_dir resumes what the directory holds, so a rerun returns the earlier forecast "
                "as if it were new. Issue live forecasts with forecast() into a live directory (revisions, stored fits, "
                "deadlines), run forecast_only=True without save_dir, or run a backtest (no forecast_only) into save_dir."
            )
        refuse_live_directory(save_dir, "run()")  # a live directory's revisions are written by the live calls
        # The frame every plan, check, hash, run and report below is of: no target filled after its last real value.
        data = without_filled_tail(data, target)
        if isinstance(data, Mapping):
            return self._run_zones(
                data,
                test_start=test_start,
                test_end=test_end,
                target=target,
                horizon=horizon,
                freq=freq,
                save_dir=save_dir,
                forecast_only=forecast_only,
                allow_manifest_mismatch=allow_manifest_mismatch,
                require_manifest=require_manifest,
                validation=validation,
                test=test,
                horizons=horizons,
                issue_days=issue_days,
                save_format=save_format,
                save_coefficients=save_coefficients,
                validation_every=validation_every,
                save_weights=save_weights,
            )
        if not self.models:
            raise ValueError("At least one model is required")
        self._check_save_weights(save_weights, save_dir)
        self._refuse_pooled("run")
        if save_dir and read_zone_index(save_dir) is not None:
            raise ValueError(
                f"{save_dir} holds a run over zones ({Path(save_dir) / ZONE_INDEX}); a run of one frame there would leave a "
                "report not knowing which to read. Use another save_dir, or run the frame as a zone, data={zone: frame}."
            )
        horizon, horizons = resolve_horizons(horizon, horizons, 7)
        weekdays = resolve_issue_days(issue_days)
        self._check_model_names(save_dir)
        # Every model's extra, runtime packages and weights before anything else, so a missing one fails in seconds and names
        # every other problem with it (`models._cards.preflight`); a core model costs a lookup.
        preflight(self.models)
        self._check_availability()
        self._check_evaluators_for(freq)
        if not forecast_only:
            self._check_benchmarks()
            self._check_source_columns(data)
        zone = today_zone(self.information_set, data.index) if forecast_only else None  # "today" is the issue zone's
        windows, test_start, test_end = self._resolve_windows(
            validation, test, test_start, test_end, forecast_only, validation_every=validation_every, zone=zone
        )
        self._refuse_thinned_weekdays(windows, weekdays)
        if not forecast_only:
            refuse_searched_on_test(
                self.models, windows.test[0] if windows is not None and windows.test else test_start
            )
        self._check_ensembles(save_dir)
        self._refuse_top_without_validation(self.ensembles, windows)
        check_save_format(save_format)
        if save_dir:
            self._check_save_format(save_dir, save_format)
        if windows is not None:
            check_start, check_end = windows.first_day, windows.last_day
        elif forecast_only:
            # Read once and given to every model, so a clock passing midnight between two models' runs issues both on one day.
            check_start, check_end = resolve_span(test_start, test_end, zone)
            test_start, test_end = check_start, check_end
        else:
            check_start, check_end = test_start, test_end
        for name, (start, end) in windows.periods if windows is not None else [("test", (check_start, check_end))]:
            check_issue_days_in(start, end, weekdays, name)
        days_argument = {} if weekdays is None else {"issue_days": issue_day_names(weekdays)}
        level = self.availability
        # Check every model's inputs before running any, so a bad predictor in the last model fails in seconds. A
        # predictor function is planned here, once, and the run uses that plan; each run uses its check, too. The frame
        # contract is checked once for the models that read the same days (`_RunChecks`, of this call alone).
        info = self._information_set_for(data)
        shared = _RunChecks(data)
        plans: Dict[str, PredictorPlan] = {}
        checks: Dict[str, Any] = {}
        listings: Dict[str, List[Dict]] = {}
        for model in self.models:
            plan = model._plan_predictors(
                data,
                target,
                horizon,
                freq,
                info,
                check_start,
                check_end,
                availability=level,
                windows=windows,
                horizons=horizons,
                weekdays=weekdays,
                shared=shared,
            )
            checks[model.name] = model._checked_inputs(
                data,
                target,
                horizon,
                freq,
                info,
                check_start,
                check_end,
                plan=plan,
                availability=level,
                windows=windows,
                horizons=horizons,
                weekdays=weekdays,
                shared=shared,
            )
            listings[model.name] = checks[model.name].listing
            if plan is not None:
                plans[model.name] = plan
        if not forecast_only:
            refuse_chained_on_test(
                checks.items(), windows.test[0] if windows is not None and windows.test else test_start
            )
        warn_about(listings, stacklevel=3)  # once, for every model, and before the hours a run can take
        shared = None

        # Of this call alone: a frame changed before the next one must be hashed again.
        frame_hashes = FrameHashes(data) if save_dir else None
        if frame_hashes is not None:
            frame_hashes.provenance()  # the package version and git SHA every manifest of the run records, read before any model

        def arguments(model: BaseModel) -> Dict[str, Any]:
            """What the model's run is called with."""
            save_to = str(self.results_path(save_dir, model, save_format)) if save_dir else None
            planned = {"plan": plans[model.name]} if model.name in plans else {}
            return dict(
                data=data,
                test_start=test_start,
                test_end=test_end,
                target=target,
                freq=freq,
                save_to=save_to,
                forecast_only=forecast_only,
                information_set=info,
                allow_manifest_mismatch=allow_manifest_mismatch,
                require_manifest=require_manifest,
                availability=level,
                warn_listing=False,
                windows=windows,
                frame_hashes=frame_hashes,
                **horizon_arguments(horizon, horizons),
                **days_argument,
                **planned,
                checked=checks.pop(model.name),  # held no longer than the model's run
                **({} if save_coefficients else {"save_coefficients": False}),
                **({} if self.checks is None else {"checks": self.checks}),  # step 8f
                **({"save_weights": True} if save_weights and model._saves_weights else {}),
            )

        ran: Dict[str, ModelResultRef] = {}
        refs: dict[str, ModelResultRef] = {}
        # One hold of this process's OpenBLAS thread count for all the run's pools: putting it back restarts its threads.
        with pool_native_threads():
            if self.engine != ENGINE_OFF:
                # The engine groups first, each in one go (models/_engine.py), then the rest in list order, as with "off".
                capable = [
                    model
                    for model in self.models
                    if model._engine_capable(plans.get(model.name), forecast_only)
                    and not self._resumes_on_the_model_path(model, save_dir)
                ]
                for group in engine_groups(capable):
                    columns = {model.name: checks[model.name].used_predictors for model in group}
                    # `run_group` takes each model's arguments (its check with them) out of this dict when its chunk starts.
                    ran.update(
                        run_group(
                            group,
                            {model.name: run_arguments(**arguments(model)) for model in group},
                            columns,
                            check=self.engine == ENGINE_CHECK,
                        )
                    )
            # Torch stacks (models/_torch/groups.py): the torch models of one stack key train together, each forecast that
            # of its model alone, to the bit; then the rest in list order.
            for group in stack_groups([model for model in self.models if model.name not in ran], forecast_only):
                columns = {model.name: checks[model.name].used_predictors for model in group}
                ran.update(
                    run_stack_group(group, {model.name: run_arguments(**arguments(model)) for model in group}, columns)
                )
            for model in self.models:
                refs[model.name] = ran[model.name] if model.name in ran else model.run(**arguments(model))

        choices: Dict[str, List[Dict]] = {}
        if self.ensembles:
            paths = {model.name: self.results_path(save_dir, model) for model in self.models} if save_dir else {}
            on_file = self._stored_windows(paths)
            computed, choices = self._compute_ensembles(
                self._ordered_ensembles(),
                refs,
                on_file or windows,
                save_dir,
                provenance=None if frame_hashes is None else frame_hashes.provenance,
            )
            refs.update(computed)
        if not forecast_only:
            made = {"target": target, "horizons": list(horizons), "freq": freq, "issue_days": issue_day_names(weekdays)}
            choices.update(search_choices(refs, windows.test if windows is not None else (test_start, test_end), made))

        evaluators = [] if forecast_only else self.evaluators
        report = EvaluationReport(refs, evaluators, source_data=data, choices=choices)

        if not forecast_only:
            _export(self.exporters, report)

        return report

    def _information_set_for(self, data: pd.DataFrame) -> Optional[InformationSet]:
        """The pipeline's information set for a frame (`InformationSet.for_frame`): with `issue_timezone="data"` issued in the
        frame's zone, and told the periods its values came from where a `ResampleTransformer` spread them; else itself."""
        return None if self.information_set is None else self.information_set.for_frame(data)

    def _check_save_weights(self, save_weights: bool, save_dir: Optional[str]) -> None:
        """`save_weights=True` needs `save_dir` (the files go next to the results), a model with trained weights to
        write (`BaseModel._saves_weights`), and every such model one whose fits can be written (`_check_saves_weights`):
        a ValueError before anything runs."""
        if not save_weights:
            return
        if not save_dir:
            raise ValueError("save_weights=True writes each network's fits next to its results: give save_dir")
        networks = [model for model in self.models if getattr(model, "_saves_weights", False)]
        if not networks:
            raise ValueError(
                "save_weights=True writes a neural network's trained weights, and none of the models "
                f"{[model.name for model in self.models]} is one (TorchModel, MLPHourlyModel, MLPDailyModel)"
            )
        for model in networks:
            model._check_saves_weights()

    def _refuse_pooled(self, action: str) -> None:
        """A `PooledModel` is fitted over the zones of `run(data={zone: frame})`: on one frame it raises before anything runs."""
        pooled = [model.name for model in self.models if isinstance(model, PooledModel)]
        if pooled:
            raise ValueError(
                f"{action}() of one frame: {pooled} pool zones, and fit over the frames of run(data={{zone: frame, ...}}). Run "
                "the zones as a dict (one zone is the model itself), or add the inner model in place of the PooledModel."
            )

    @staticmethod
    def _check_zones(frames: Mapping[str, Any]) -> List[str]:
        """The zones of a run over several, in their order: names that make a folder of `save_dir` (letters, digits, `_` and `-`,
        unique whatever their case), each a DataFrame."""
        zones = list(frames)
        if not zones:
            raise ValueError("run(data={...}) needs at least one zone's frame")
        bad = [zone for zone in zones if not isinstance(zone, str) or not _ZONE_NAME.fullmatch(zone)]
        if bad:
            raise ValueError(
                f"Zone names name the folders of save_dir, so they are letters, digits, '_' and '-', starting with a letter or "
                f"digit: {bad} aren't."
            )
        folded = [zone.lower() for zone in zones]
        if len(set(folded)) != len(folded):
            raise ValueError(f"Zone names must be unique whatever their case (they name folders): {zones}")
        frames_not = [zone for zone in zones if not isinstance(frames[zone], pd.DataFrame)]
        if frames_not:
            raise TypeError(f"run(data={{zone: frame}}) takes a DataFrame per zone; {frames_not} aren't")
        return zones

    def _run_zones(
        self,
        frames: Mapping[str, pd.DataFrame],
        test_start: Optional[str],
        test_end: Optional[str],
        target: str,
        horizon: Optional[int],
        freq: str,
        save_dir: Optional[str],
        forecast_only: bool,
        allow_manifest_mismatch: bool,
        require_manifest: bool,
        validation: Union[Tuple[Any, Any], str, None],
        test: Optional[Tuple[Any, Any]],
        horizons: Optional[Sequence[int]],
        issue_days: Optional[Sequence[str]],
        save_format: str,
        save_coefficients: bool,
        validation_every: int = 1,
        save_weights: bool = False,
    ) -> PanelReport:
        """`run` over several zones (see `run`): each zone's frame checked and run as `run` checks and runs one frame, every
        model's and zone's check before any fit, then each plain model per zone, each `PooledModel` over all of them
        (`models._pooled.run_pooled`), the ensembles per zone, and one report per zone."""
        if not self.models:
            raise ValueError("At least one model is required")
        self._check_save_weights(save_weights, save_dir)
        zones = self._check_zones(frames)
        horizon, horizons = resolve_horizons(horizon, horizons, 7)
        weekdays = resolve_issue_days(issue_days)
        self._check_model_names(save_dir)
        preflight(_carded(self.models))  # as in a run of one frame: every model's extra and weights first
        self._check_availability()
        self._check_evaluators_for(freq)
        if self.exporters and not forecast_only:
            raise ValueError(
                f"A run over zones returns one report per zone, and an exporter exports one report: remove the exporters "
                f"{[type(e).__name__ for e in self.exporters]} and export each `report.zones[zone]` yourself."
            )
        if not forecast_only:
            self._check_benchmarks()
            for zone in zones:
                self._check_source_columns(frames[zone])
        if forecast_only and validation is None and test is not None and test_start is None and test_end is None:
            # Its keywords are each zone's, as test_start's and test_end's are: its shape checked here, its order in each zone
            # below (on the host's date a period valid in every zone could read as reversed).
            test_start, test_end = period_ends(test, TEST)
            test = None
        windows, test_start, test_end = self._resolve_windows(
            validation, test, test_start, test_end, forecast_only, validation_every=validation_every
        )
        self._refuse_thinned_weekdays(windows, weekdays)
        if not forecast_only:
            refuse_searched_on_test(
                self.models, windows.test[0] if windows is not None and windows.test else test_start
            )
        pooled = [model for model in self.models if isinstance(model, PooledModel)]
        plain = [model for model in self.models if not isinstance(model, PooledModel)]
        if pooled and windows is not None:
            raise ValueError(
                f"{[model.name for model in pooled]}: a PooledModel runs a test window alone; run validation and "
                "test as two runs into two save_dirs."
            )
        dirs = {zone: None if not save_dir else Path(save_dir) / zone for zone in zones}
        for zone in zones:
            self._check_ensembles(dirs[zone])
        self._refuse_top_without_validation(self.ensembles, windows)
        check_save_format(save_format)
        if save_dir:
            check_zone_case(save_dir, zones)
            beside = [model.name for model in self.models if self.results_path(save_dir, model).exists()]
            if beside:
                raise ValueError(
                    f"{save_dir} holds the results of {beside} run on one frame; a run over zones writes into a folder per "
                    "zone, and a report couldn't tell which to read. Use another save_dir."
                )
            for zone in zones:
                self._check_save_format(dirs[zone], save_format)
        # Each zone's days to check, and what its runs are given.
        if windows is not None:
            spans = {zone: (windows.first_day, windows.last_day) for zone in zones}
            given = {zone: (test_start, test_end) for zone in zones}
        elif forecast_only:
            # "Today" is each zone's issue zone's date at one instant, as a run of the zone's frame alone and a report of its
            # folder read it, and is given to each zone's runs. A pooled model fits over every zone on one issue day.
            instant = current_clock().now()
            spans = {
                zone: tuple(
                    resolve_span(
                        test_start,
                        test_end,
                        today_zone(self.information_set, frames[zone].index),
                        at=instant,
                        where=f"Zone {zone!r}: ",
                    )
                )
                for zone in zones
            }
            if pooled and len(set(spans.values())) > 1:
                raise ValueError(
                    f"{[model.name for model in pooled]}: a PooledModel issues every zone's forecasts on one day, and these "
                    f"zones' issue zones are on different days now ({', '.join(f'{z} {s[0]}' for z, s in spans.items())}): "
                    "pass test_start and test_end."
                )
            given = spans
        else:
            spans = given = {zone: (test_start, test_end) for zone in zones}
        check_start, check_end = spans[zones[0]]  # the pooled models' (every zone's, as checked above)
        if windows is not None:
            for name, (start, end) in windows.periods:
                check_issue_days_in(start, end, weekdays, name)
        else:
            for start, end in dict.fromkeys(spans.values()):
                check_issue_days_in(start, end, weekdays, "test")
        days_argument = {} if weekdays is None else {"issue_days": issue_day_names(weekdays)}
        level = self.availability
        infos = {zone: self._information_set_for(frames[zone]) for zone in zones}

        # Every model's and zone's inputs, before any fit (as `run` checks one frame's).
        common = dict(availability=level, windows=windows, horizons=horizons, weekdays=weekdays)
        plans: Dict[Tuple[str, str], PredictorPlan] = {}
        checks: Dict[Tuple[str, str], Any] = {}
        for zone in zones:
            frame, info = frames[zone], infos[zone]
            with _zone_errors(zone):
                # What `_prepare_run` would refuse after an earlier zone's files were written: every day the run names
                # must be a local date of each zone's frame.
                first, last = spans[zone]
                _check_days_in_frame(frame, windows, first, last)
                shared = _RunChecks(frame)
                for model in plain:
                    plan = model._plan_predictors(
                        frame, target, horizon, freq, info, first, last, shared=shared, **common
                    )
                    checks[(zone, model.name)] = model._checked_inputs(
                        frame, target, horizon, freq, info, first, last, plan=plan, shared=shared, **common
                    )
                    if plan is not None:
                        plans[(zone, model.name)] = plan
        members: Dict[str, Dict[str, BaseModel]] = {}
        member_frames: Dict[str, Dict[str, pd.DataFrame]] = {}
        for model in pooled:
            check_pooled_model(model.model)
            members[model.name], member_frames[model.name] = {}, {}
            by_zone = {}
            for zone in zones:
                member = member_of(model, model.identity(zones))
                check_horizon_lists(model, member, freq, horizons)
                with _zone_errors(zone):
                    frame = with_missing_columns(model, zone, frames[zone], needed_columns(member, freq, horizons))
                    shared = _RunChecks(frame)
                    member._plan_predictors(
                        frame, target, horizon, freq, infos[zone], check_start, check_end, shared=shared, **common
                    )
                    by_zone[zone] = member._checked_inputs(
                        frame, target, horizon, freq, infos[zone], check_start, check_end, shared=shared, **common
                    )
                members[model.name][zone], member_frames[model.name][zone] = member, frame
            by_zone = shared_fit_checks(
                model,
                members[model.name],
                member_frames[model.name],
                by_zone,
                infos,
                target,
                freq,
                check_start,
                check_end,
                weekdays,
                level,
            )
            checks.update({(zone, model.name): check for zone, check in by_zone.items()})
        if not forecast_only:
            refuse_chained_on_test(
                ((f"{name} ({zone})", check) for (zone, name), check in checks.items()),
                windows.test[0] if windows is not None and windows.test else test_start,
            )
        # Once for every model and zone, before the hours a run can take.
        warn_about({f"{name} ({zone})": check.listing for (zone, name), check in checks.items()}, stacklevel=4)

        # Of this call alone, one per frame: a frame changed before the next call must be hashed again.
        hashes: Dict[int, FrameHashes] = {}

        def hashes_of(frame: pd.DataFrame) -> Optional[FrameHashes]:
            if not save_dir:
                return None
            if id(frame) not in hashes:
                hashes[id(frame)] = FrameHashes(frame)
                hashes[id(frame)].provenance()  # read before any model, as `run` reads it
            return hashes[id(frame)]

        if save_dir:
            for model in pooled:
                # Each zone's manifest records the other zones' data: another zone's frame moves this zone's forecasts.
                data_of = {
                    zone: hashes_of(member_frames[model.name][zone]).of_columns(
                        check_end, [target, *checks[(zone, model.name)].used_predictors]
                    )
                    for zone in zones
                }
                for zone, member in members[model.name].items():
                    member._pooled = {
                        **model.identity(zones),
                        "data": {other: data_of[other] for other in zones if other != zone},
                    }

        def arguments(zone: str, model: BaseModel, frame: pd.DataFrame, keep: bool = False) -> Dict[str, Any]:
            """What the model's (or a pooled model's member's) run in `zone` is called with; its check is let go of unless
            `keep`."""
            key = (zone, model.name)
            save_to = str(self.results_path(dirs[zone], model, save_format)) if save_dir else None
            return dict(
                data=frame,
                test_start=given[zone][0],
                test_end=given[zone][1],
                target=target,
                freq=freq,
                save_to=save_to,
                forecast_only=forecast_only,
                information_set=infos[zone],
                allow_manifest_mismatch=allow_manifest_mismatch,
                require_manifest=require_manifest,
                availability=level,
                warn_listing=False,
                windows=windows,
                frame_hashes=hashes_of(frame),
                **horizon_arguments(horizon, horizons),
                **days_argument,
                **({"plan": plans[key]} if key in plans else {}),
                checked=checks[key] if keep else checks.pop(key),  # held no longer than the model's run
                **({} if save_coefficients else {"save_coefficients": False}),
                **({} if self.checks is None else {"checks": self.checks}),  # step 8f
                **({"save_weights": True} if save_weights and model._saves_weights else {}),
            )

        refs: Dict[str, Dict[str, ModelResultRef]] = {zone: {} for zone in zones}

        def run_plain(zone: str) -> None:
            frame = frames[zone]
            with _zone_errors(zone):
                if self.engine != ENGINE_OFF:
                    capable = [
                        m
                        for m in plain
                        if m._engine_capable(plans.get((zone, m.name)), forecast_only)
                        and not self._resumes_on_the_model_path(m, dirs[zone] if save_dir else None)
                    ]
                    for group in engine_groups(capable):
                        columns = {model.name: checks[(zone, model.name)].used_predictors for model in group}
                        group_arguments = {
                            model.name: run_arguments(**arguments(zone, model, frame)) for model in group
                        }
                        refs[zone].update(run_group(group, group_arguments, columns, check=self.engine == ENGINE_CHECK))
                for group in stack_groups([m for m in plain if m.name not in refs[zone]], forecast_only):
                    columns = {model.name: checks[(zone, model.name)].used_predictors for model in group}
                    group_arguments = {model.name: run_arguments(**arguments(zone, model, frame)) for model in group}
                    refs[zone].update(run_stack_group(group, group_arguments, columns))
                for model in plain:
                    if model.name not in refs[zone]:
                        refs[zone][model.name] = model.run(**arguments(zone, model, frame))

        # What a resume can refuse comes from the zones whose folders hold results already: their pooled models' resumes
        # are checked, and their plain models run, before the zone index or any file of a zone new to the save_dir is written,
        # so a refused run leaves the save_dir as it was.
        # One hold of this process's OpenBLAS thread count for every zone's pools and the pooled models' (as in `run`).
        with pool_native_threads():
            on_file = [zone for zone in zones if save_dir and any(dirs[zone].glob("*.manifest.json"))]
            for model in pooled:
                check_resumes(
                    {
                        zone: (
                            members[model.name][zone],
                            arguments(zone, members[model.name][zone], member_frames[model.name][zone], keep=True),
                        )
                        for zone in on_file
                    }
                )
            for zone in on_file:
                run_plain(zone)
            if save_dir:
                write_zone_index(save_dir, zones)  # what tells a report this save_dir's folders are zones
            for zone in zones:
                if zone not in on_file:
                    run_plain(zone)
            for model in pooled:
                ran = run_pooled(
                    model,
                    {
                        zone: (member, arguments(zone, member, member_frames[model.name][zone]))
                        for zone, member in members[model.name].items()
                    },
                )
                for zone in zones:
                    refs[zone][model.name] = ran[zone]

        reports: Dict[str, EvaluationReport] = {}
        evaluators = [] if forecast_only else self.evaluators
        for zone in zones:
            zone_refs = {model.name: refs[zone][model.name] for model in self.models}
            choices: Dict[str, List[Dict]] = {}
            if self.ensembles:
                paths = {model.name: self.results_path(dirs[zone], model) for model in self.models} if save_dir else {}
                on_file = self._stored_windows(paths)
                first = hashes_of(frames[zone])
                computed, choices = self._compute_ensembles(
                    self._ordered_ensembles(),
                    zone_refs,
                    on_file or windows,
                    dirs[zone],
                    provenance=None if first is None else first.provenance,
                )
                zone_refs.update(computed)
            if not forecast_only:
                made = {
                    "target": target,
                    "horizons": list(horizons),
                    "freq": freq,
                    "issue_days": issue_day_names(weekdays),
                }
                choices.update(
                    search_choices(zone_refs, windows.test if windows is not None else (test_start, test_end), made)
                )
            reports[zone] = EvaluationReport(zone_refs, evaluators, source_data=frames[zone], choices=choices)
        return PanelReport(reports, target=target)

    @staticmethod
    def _resolve_windows(
        validation,
        test,
        test_start,
        test_end,
        forecast_only: bool,
        required: bool = True,
        validation_every: int = 1,
        zone: Optional[str] = None,
    ):
        """(the windows of a run with validation or None, first test day, last test day), from `run`'s arguments. `zone` is
        the zone a `forecast_only` run's `test=("today", ...)` keywords are dates of (`today_zone`).

        A `ValueError` if they are given twice, make no sense, or (with `required`) name no window at all, and for a
        `validation_every` other than 1 without a fixed validation window.
        """
        if check_validation_every(validation_every) != 1 and validation is None:
            raise ValueError(
                f"validation_every={validation_every} thins the validation window, and this run has none: pass "
                "validation=(start, end)"
            )
        if test is not None and (test_start is not None or test_end is not None):
            raise ValueError("Pass the test period once: test=(start, end) or test_start and test_end, not both")
        if forecast_only and validation is not None:
            raise ValueError("validation= is for backtests: forecast_only has no actuals to validate on")
        if test is None and forecast_only:
            return None, test_start, test_end  # today, unless they say otherwise
        if test is None and (test_start is not None or test_end is not None):
            if test_start is None or test_end is None:
                raise ValueError("test_start and test_end are required unless forecast_only=True")
            test = (test_start, test_end)
        if validation is not None:
            windows = RunWindows.resolve(validation, test, validation_every)
            return windows, *(windows.test or (None, None))
        if test is None:
            if not required:
                return None, None, None
            raise ValueError(
                "No window to forecast: pass test=(start, end), validation=(start, end) or both (test_start and test_end "
                "are required unless forecast_only=True)"
            )
        test_start, test_end = to_period(test, TEST, zone if forecast_only else None)
        return None, test_start, test_end

    @staticmethod
    def _refuse_thinned_weekdays(windows: Optional[RunWindows], weekdays: Optional[Sequence[int]]) -> None:
        """`validation_every` and `issue_days` both choose issue days, and a run takes one of them."""
        if windows is not None and windows.validation_every != 1 and weekdays is not None:
            raise ValueError(
                f"validation_every={windows.validation_every} and issue_days={issue_day_names(weekdays)} both choose the "
                "days a run issues on: pass one of them"
            )

    @staticmethod
    def _stored_horizons(save_dir: Union[str, Path], paths: Dict[str, Path]) -> Optional[Tuple[int, ...]]:
        """The horizons every model's manifest records, or None if none does; models run with different ones raise."""
        found = {name: read_horizons(manifest_path(path)) for name, path in paths.items()}
        found = {name: horizons for name, horizons in found.items() if horizons is not None}
        distinct = set(found.values())
        if len(distinct) > 1:
            shared = sorted(set.intersection(*(set(horizons) for horizons in distinct)))
            shown = ", ".join(f"{name}: {list(horizons)}" for name, horizons in found.items())
            hint = f" such as horizons={shared}, the ones they share," if shared else ""
            raise ValueError(
                f"The models in {save_dir} were run with different horizons ({shown}), so a report that took them from the "
                f"manifests would plan different forecasts for each. Pass horizons={hint} or horizon= to say which to report."
            )
        return next(iter(distinct), None)

    def _stored_windows(self, paths: Dict[str, Path]) -> Optional[RunWindows]:
        """The windows every shard's manifest records, or None for plain runs; shards that disagree raise."""
        found = {name: read_windows(path) for name, path in paths.items()}
        distinct = {windows for windows in found.values()}
        if len(distinct) > 1:
            shown = "; ".join(f"{name}: {windows}" for name, windows in found.items())
            raise ValueError(
                f"These results were made with different windows, so their models can't be reported together ({shown}). "
                "Run every model with the same validation= and test=."
            )
        return next(iter(distinct), None)

    @staticmethod
    def _stored_issue_days(save_dir: Union[str, Path], paths: Dict[str, Path]) -> Optional[Tuple[int, ...]]:
        """The weekdays every model's manifest records it was run on, None for every day; models run on different ones raise.
        Results with no manifest say nothing and don't count."""
        found = {
            name: read_issue_days(manifest_path(path)) for name, path in paths.items() if manifest_path(path).exists()
        }
        if len(set(found.values())) > 1:
            shown = "; ".join(f"{name}: {issue_day_names(days) or 'every day'}" for name, days in found.items())
            raise ValueError(
                f"The models in {save_dir} were run on different weekdays ({shown}), so a report that took them from the "
                "manifests would plan different forecasts for each. Pass issue_days= to say which to report."
            )
        return next(iter(found.values()), None)

    @staticmethod
    def _record_freq(name: str, path: Path) -> Optional[str]:
        """The freq the records of results with no manifest carry, or None if they carry none; records of several raise."""
        if not path.exists():
            return None
        freqs = {r.get("freq") for r in read_records(path, statuses=None)} - {None}  # a half-written last line warns
        if len(freqs) > 1:
            raise ValueError(
                f"The results of {name!r} in {path} hold records of several frequencies ({sorted(freqs)}): their periods are "
                "different times of day, so they can't be one model's. Write each run into its own save_dir."
            )
        return next(iter(freqs), None)

    @staticmethod
    def _stored_freq(save_dir: Union[str, Path], paths: Dict[str, Path], told: Optional[str]) -> Optional[str]:
        """The freq every model's manifest records, or None if none does. Models run at different ones raise, and so does a
        `told` freq the manifests contradict: the report would plan another number of periods a day than the runs did, and count
        records as missing, or a gap as none. Results with no manifest say what freq their records carry."""
        found = {
            name: read_freq(manifest_path(path)) or ModelPipeline._record_freq(name, path)
            for name, path in paths.items()
        }
        found = {name: freq for name, freq in found.items() if freq is not None}
        shown = ", ".join(f"{name}: {freq!r}" for name, freq in found.items())
        if len(set(found.values())) > 1:
            raise ValueError(
                f"The models in {save_dir} were run at different frequencies ({shown}): their periods are different times of "
                "day, so one report can't plan them. Report each frequency from its own pipeline."
            )
        stored = next(iter(found.values()), None)
        if told is not None and stored is not None and told != stored:
            raise ValueError(
                f"report(freq={told!r}), but the results in {save_dir} were run at freq={stored!r} ({shown}). Leave freq out "
                "to report what the manifests record."
            )
        return stored

    def report(
        self,
        save_dir: Union[str, Path],
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        horizon: Optional[int] = None,
        freq: Optional[str] = None,
        forecast_only: bool = False,
        data: Optional[pd.DataFrame] = None,
        allow_missing: bool = False,
        validation: Union[Tuple[Any, Any], str, None] = None,
        test: Optional[Tuple[Any, Any]] = None,
        horizons: Optional[Sequence[int]] = None,
        issue_days: Optional[Sequence[str]] = None,
    ) -> EvaluationReport:
        """Build one report from the per-model JSONL files in `save_dir`, then run evaluators and exporters (a failing exporter
        is a warning and an entry of `report.export_errors`, as in `run`).

        This is the merge step after runs that each wrote some models' results (e.g. a SLURM array with
        `Workflow(model_index=...)`). The test period and horizon (or `horizons`, as in `run`) must be those of the runs;
        with the time zone each manifest records they give each model's planned forecast count (`IssueCalendar`). Given neither
        `horizon` nor `horizons`, the report plans what the manifests record (7 without one), and models run with different
        horizons raise. Only records
        of the horizons planned are read, so `horizon=3` of a horizon-7 run is horizons 1 to 3 alone. Raises FileNotFoundError if a
        model has no results file, unless `allow_missing` is set. `data` is only needed by exporters that join source columns
        (`CsvExporter(extra_columns=)`) and evaluators that read them (`ScaledMAEEvaluator`), which raise without it.

        `issue_days` are the weekdays to report, as in `run`; if not given, the manifests say which the models were run on, and
        models run on different ones raise `ValueError`, as they would be compared on different forecasts. Only records issued on
        them are read and planned, so a report of the Fridays of a run of every day plans Fridays alone.

        `freq` is read from the manifests when not given (without one from the records, which raise if they carry several; "1h"
        if they carry none); models run at different frequencies raise
        `ValueError`, and so does a `freq` the manifests contradict, which would plan another number of periods a day than the runs
        did. `EconomicEvaluator` raises for daily results, as in `run`.

        Ensembles are computed here from the stored results of their members, every time, so they can't go stale, and written
        next to them. `allow_missing` leaves out an ensemble with a missing member, with a warning: it is never averaged over
        the members that happen to be there.

        Results that may hold records written before training rows were chosen by date (no manifest, one older than
        `training_cut`, or one that accepted such results, see `epftoolbox2.results.manifest`) are warned about by name, every
        time. With the zone their manifest records, a record of a slot the clock doesn't have is left out, with a warning.

        What the runs listed about inputs known after the issue time comes from the manifests, whatever this pipeline's
        `availability` is: `report.availability()`, one warning and the terminal exporter show it.

        `forecast_counts()` has the skip reasons the runs recorded in their manifests, of a window as a whole: a report on part of
        a plain run's days has `missing` and no reasons. A task that crashed recorded none, so what `missing` holds beyond them is
        that. `produced` counts the records inside the period, whatever else the file holds.

        Forecasts of a `train_on="matching"` list on no more days than the list has predictors are warned about again, from the
        stored records: an array task's warning went to that task's log.

        After runs with validation, `validation` and `test` say what `run` was told, and each must be what the manifests
        record. Without any window the report is on every window they record. Results whose manifests record different
        windows raise `ValueError`, as they would be compared on different forecasts. The report is what `run` returns: on
        the test window, with `report.validation`, or the validation report if there is no test window.

        A `save_dir` of a run over zones (`run(data={zone: frame})`) holds a folder per zone and the run's zone index,
        `zone_run.json`, which alone makes it one: the report is then a `PanelReport`, each zone's folder reported as above
        (`data` a dict of the zones' frames, if a zone's evaluators need it), in the run's order. A zone the index or a pooled
        model's manifest names whose folder holds none of the pipeline's results raises `FileNotFoundError` (`allow_missing`
        leaves it out with a warning). Exporters export one report, so they raise there. Any other layout reads as before:
        sub-folders of a `save_dir` are never zones by their names alone.

        A live directory (`live.json`) raises `LiveDirectoryError`: its records are revisions, read by policy
        (`ModelResultRef(..., policy=...)`).
        """
        save_dir = _home(save_dir)
        refuse_live_directory(save_dir, "report()")
        if not self.models:
            raise ValueError("At least one model is required")
        zones = read_zone_index(save_dir)
        if zones is not None:
            return self._report_zones(
                save_dir,
                zones,
                test_start=test_start,
                test_end=test_end,
                horizon=horizon,
                freq=freq,
                forecast_only=forecast_only,
                data=data,
                allow_missing=allow_missing,
                validation=validation,
                test=test,
                horizons=horizons,
                issue_days=issue_days,
            )
        if isinstance(data, Mapping):
            raise ValueError(f"report(data={{zone: frame}}) is for a save_dir of zone folders, and {save_dir} has none")
        told_weekdays = resolve_issue_days(issue_days)
        self._check_model_names(save_dir)
        if not forecast_only:
            self._check_benchmarks()
        self._check_ensembles(save_dir)
        paths = {model.name: self.results_path(save_dir, model) for model in self.models}
        for name, path in paths.items():
            if is_ensemble_manifest(manifest_path(path)):
                raise ManifestMismatchError(
                    f"Model {name!r}: {path} is an ensemble's results, which go stale as soon as their members move unless "
                    "they are computed again. Add it to this pipeline with add_ensemble, or rename the model."
                )
        freq = self._stored_freq(save_dir, paths, freq) or freq or "1h"
        self._check_evaluators_for(freq)
        if data is not None:  # the rows a run's report has, whose target is the results'
            data = without_filled_tail(data, self._stored_target(Path(save_dir)))
        if not forecast_only:
            self._check_source_columns(data, required=True)
        if horizon is None and horizons is None:
            horizons = self._stored_horizons(save_dir, paths)
        horizon, horizons = resolve_horizons(horizon, horizons, 7)
        stored = self._stored_windows({name: path for name, path in paths.items() if path.exists()})
        weekdays = told_weekdays if issue_days is not None else self._stored_issue_days(save_dir, paths)
        zone = None
        if forecast_only:
            # "Today" in the issue zone, as the runs had it; issue_timezone="data" without a frame: the runs' data zone.
            zone = today_zone(self.information_set, None if data is None else data.index)
            if zone is None and self.information_set is not None:
                zone = next(filter(None, (read_zone(manifest_path(path)) for path in paths.values())), None)
        windows, test_start, test_end = self._resolve_windows(
            validation, test, test_start, test_end, forecast_only, required=stored is None or forecast_only, zone=zone
        )
        if stored is not None and not forecast_only:
            windows = self._windows_to_report(windows, test_start, test_end, stored)
        elif windows is not None:
            raise ValueError(
                f"The results in {save_dir} were made without validation: their manifests record no windows, so there is "
                "no validation window to report. Run with validation=... first."
            )
        if windows is not None:
            test_start, test_end = windows.first_day, windows.last_day
        else:
            if forecast_only:
                test_start, test_end = resolve_span(test_start, test_end, zone)
            test_start, test_end = resolve_date(test_start), resolve_date(test_end)

        refs: Dict[str, ModelResultRef] = {}
        calendars: Dict[str, IssueCalendar] = {}
        missing = []
        for model in self.models:
            path = self.results_path(save_dir, model)
            if not path.exists():
                missing.append(f"{model.name} ({path})")
                continue
            zone = read_zone(manifest_path(path))
            for name, (start, end) in windows.periods if windows is not None else [("test", (test_start, test_end))]:
                check_issue_days_in(start, end, weekdays, name)
            calendars[model.name] = IssueCalendar(freq, zone, horizons, weekdays)
            ref = ModelResultRef(
                name=model.name,
                path=path,
                count=0 if windows is not None else calendars[model.name].count(test_start, test_end),
                test_start=test_start,
                test_end=test_end,
                horizon=horizon,
                freq=freq,
                skipped=(
                    {}
                    if windows is not None
                    else read_skipped(
                        manifest_path(path), period=(test_start, test_end), horizons=horizons, issue_days=weekdays
                    )
                ),
                availability_listing=read_listing(manifest_path(path)),
                vintages=read_vintages(manifest_path(path)),
                provenance=read_provenance(manifest_path(path)),
                windows=windows,
                matching_lists=read_matching_lists(manifest_path(path)),
                zone=zone,
                # Only the horizons and weekdays planned: a record of another is compared with nothing (`horizon=3` of a
                # horizon-7 run, the Fridays of a run of every day).
                horizons=horizons,
                issue_days=weekdays,
            )
            # Through the ref: the file can hold more than this period, and a line outside it is no forecast of it.
            ref.produced = ref.count_records()
            refs[model.name] = ref
        if missing and not allow_missing:
            raise FileNotFoundError(f"No results for model(s): {', '.join(missing)}. Run them first.")
        for name in missing:
            logger.warning(f"Report: no results for {name}; it is left out")
        old = [name for name, ref in refs.items() if rows_unverified(manifest_path(ref.path))]
        if old:
            warnings.warn(
                f"Report: the results of {old} may hold records written before training rows were chosen by date (their "
                "manifest is older, was accepted over that with allow_manifest_mismatch=True, or is missing), so the days after "
                "an autumn switch may hold a look-ahead. Run them again into a new save_dir.",
                stacklevel=2,
            )
        warn_off_the_clock(refs, stacklevel=2)

        parts = dict(refs)
        if windows is not None:
            parts = {}
            for name, ref in refs.items():
                ref.by_window = split_by_window(
                    ref,
                    windows,
                    calendars[name],
                    skipped={
                        w: read_skipped(manifest_path(ref.path), w, horizons=ref.horizons, issue_days=ref.issue_days)
                        for w, _ in windows.periods
                    },
                    listings={w: read_listing(manifest_path(ref.path), w) for w, _ in windows.periods},
                    target_before=stored.target_before,
                )
                parts.update({f"{name} in the {window} window": part for window, part in ref.by_window.items()})

        choices: Dict[str, List[Dict]] = {}
        reported = self._ensembles_with_their_members(set(refs))
        if reported:
            self._refuse_top_without_validation(reported, stored)
            # A forecast-only report covers some days of what is on file: the file on disk holds all of it.
            computed, choices = self._compute_ensembles(reported, refs, stored, None if forecast_only else save_dir)
            refs.update(computed)
            for name, ref in computed.items():
                if ref.by_window is None:
                    parts[name] = ref
                else:
                    parts.update({f"{name} in the {window} window": part for window, part in ref.by_window.items()})

        shortfall = {
            name: ref
            for name, ref in parts.items()
            if ref.produced is not None and ref.produced + ref.skipped.get(SKIP_TARGET_IN_TEST, 0) < ref.count
        }
        if shortfall:
            details = "; ".join(
                f"{name} ({ref.produced} of {ref.count}, {ref.count - ref.produced} missing"
                f"{''.join(f', {reason} {n}' for reason, n in sorted(ref.skipped.items()))})"
                for name, ref in shortfall.items()
            )
            warnings.warn(
                f"Report: model(s) with missing forecasts: {details}. Metrics are then computed on different "
                "forecast sets for these models; compare with care.",
                stacklevel=2,
            )
        warn_about({name: ref.availability_listing for name, ref in refs.items()}, stacklevel=3)

        if not forecast_only:
            # The test period on file, whichever part of it this report names, as the ensembles' rows have it.
            test_period = stored.test if stored is not None else (test_start, test_end)
            choices.update(
                search_choices(
                    {model.name: refs[model.name] for model in self.models if model.name in refs}, test_period
                )
            )
        report = EvaluationReport(refs, [] if forecast_only else self.evaluators, source_data=data, choices=choices)
        warn_about_thin(rows_of_refs(refs), stacklevel=2)  # on the whole file: a report holds one window
        if not forecast_only:
            _export(self.exporters, report)
        return report

    def _report_zones(self, save_dir: Union[str, Path], zones: List[str], data: Any = None, **told: Any) -> PanelReport:
        """`report` of the save_dir of a run over zones (its zone index, `ZONE_INDEX`): one report per zone (`data[zone]`, if
        given), in the run's order, in a `PanelReport`. A zone the index or a pooled model's manifest names whose folder holds
        none of the pipeline's results raises, unless `allow_missing`, which leaves it out with a warning: a panel without it
        would score every other zone as the whole run."""
        if self.exporters and not told.get("forecast_only"):
            raise ValueError(
                "A report of a run over zones is one report per zone, and an exporter exports one: remove the exporters and "
                "export each `report.zones[zone]` yourself."
            )
        if data is not None and not isinstance(data, Mapping):
            raise ValueError(
                f"{save_dir} holds a run over the zones {zones}: pass data as a dict of their frames, {{zone: frame}}"
            )
        root = Path(save_dir)
        named = [*self.models, *self.ensembles]
        expected = list(dict.fromkeys([*zones, *self._pooled_zones(root, zones)]))

        def has_results(zone: str) -> bool:
            folder = root / zone
            return folder.is_dir() and any(
                self.results_path(folder, model, fmt).exists() for model in named for fmt in SAVE_FORMATS
            )

        missing = [zone for zone in expected if not has_results(zone)]
        if missing and not told.get("allow_missing"):
            raise FileNotFoundError(
                f"{root} is a run over the zones {expected}, and {missing} hold none of this pipeline's results (a folder lost, "
                "or a run stopped before them): a panel without them would score the others as the whole run. Run them "
                "again, or pass allow_missing=True to leave them out."
            )
        if missing:
            warnings.warn(f"Report: zone(s) {missing} of {root} have no results; they are left out", stacklevel=3)
        reports = {}
        target = None
        with one_now():  # every zone's "today" at one instant, as `_run_zones` resolves them
            for zone in expected:
                if zone in missing:
                    continue
                folder = root / zone
                reports[zone] = self.report(folder, data=None if data is None else data.get(zone), **told)
                target = target or self._stored_target(folder)
        if not reports:
            raise FileNotFoundError(
                f"{root} is a run over the zones {expected}, and none holds this pipeline's results"
            )
        return PanelReport(reports, target=target)

    def _pooled_zones(self, root: Path, zones: Sequence[str]) -> List[str]:
        """Every zone a pooled model's manifest in these zones' folders records (`pooled["zones"]`), each once, in order."""
        found: List[str] = []
        for zone in zones:
            for model in self.models:
                if not isinstance(model, PooledModel):
                    continue
                path = manifest_path(self.results_path(root / zone, model))
                if path.exists():
                    try:
                        found += (read_manifest(path).get("pooled") or {}).get("zones") or []
                    except (OSError, ValueError, AttributeError):
                        continue
        return list(dict.fromkeys(found))

    def _stored_target(self, folder: Path) -> Optional[str]:
        """The target a model's manifest in `folder` records, or None if none does."""
        for model in self.models:
            path = manifest_path(self.results_path(folder, model))
            if path.exists():
                try:
                    return read_manifest(path).get("target")
                except (OSError, ValueError):
                    continue
        return None

    def _ordered_ensembles(self) -> List[Ensemble]:
        """The ensembles, each after the ensembles it is made of; `ValueError` for an unknown member or a cycle."""
        by_name = {ensemble.name: ensemble for ensemble in self.ensembles}
        models = {model.name for model in self.models}
        ordered: Dict[str, Ensemble] = {}

        def visit(ensemble: Ensemble, path: Tuple[str, ...]) -> None:
            if ensemble.name in ordered:
                return
            if ensemble.name in path:
                raise ValueError(f"These ensembles are members of each other: {' -> '.join([*path, ensemble.name])}")
            for member in ensemble.members:
                if member in by_name:
                    visit(by_name[member], (*path, ensemble.name))
                elif member not in models:
                    raise ValueError(
                        f"Ensemble {ensemble.name!r}: unknown member {member!r}. The pipeline has the models "
                        f"{sorted(models)} and the ensembles {sorted(by_name)}."
                    )
            ordered[ensemble.name] = ensemble

        for ensemble in self.ensembles:
            visit(ensemble, ())
        return list(ordered.values())

    def _check_before_any_fit(
        self,
        save_dir: Union[str, Path, None],
        validation: Union[Tuple[Any, Any], str, None],
        test: Optional[Tuple[Any, Any]],
        test_start: Optional[str],
        test_end: Optional[str],
        forecast_only: bool,
    ) -> None:
        """What `run` would refuse about the ensembles, for an array task, which runs some models and leaves them to the report."""
        self._check_model_names(save_dir)
        windows, _, _ = self._resolve_windows(validation, test, test_start, test_end, forecast_only)
        self._check_ensembles(save_dir)
        self._refuse_top_without_validation(self.ensembles, windows)

    def _check_ensembles(self, save_dir: Union[str, Path, None]) -> None:
        """What can be known about the ensembles before any fit, whatever the windows."""
        names = {ensemble.name for ensemble in self.ensembles}
        for ensemble in self._ordered_ensembles():
            ensemble._check()
            nested = [member for member in ensemble.members if member in names]
            if ensemble.needs_validation and nested:
                raise ValueError(
                    f"Ensemble {ensemble.name!r} chooses on validation, so it can't have the ensembles {nested} as members: "
                    "their forecasts are already chosen or averaged on those days. A plain average of ensembles is fine."
                )
            if save_dir:
                path = self.results_path(save_dir, ensemble, "jsonl")
                if (path.exists() or manifest_path(path).exists()) and not is_ensemble_manifest(manifest_path(path)):
                    raise ManifestMismatchError(
                        f"Ensemble {ensemble.name!r} would overwrite {path}, which is not an ensemble's. Rename it, or use a "
                        "different save_dir."
                    )

    @staticmethod
    def _refuse_top_without_validation(ensembles: Sequence[Ensemble], windows: Optional[RunWindows]) -> None:
        if windows is not None and windows.validation is not None:
            return
        for ensemble in ensembles:
            if ensemble.needs_validation:
                raise ValueError(
                    f"Ensemble {ensemble.name!r} chooses its members on validation, and there is no validation window to "
                    "choose on: run with validation=(start, end) or validation='previous_year'."
                )

    def _ensembles_with_their_members(self, available: set) -> List[Ensemble]:
        """The ensembles whose members all have results, in their order; the others are left out with a warning, but a
        `FallbackEnsemble` with some of its members, which passes over the others with a warning."""
        reported = []
        known = set(available)
        for ensemble in self._ordered_ensembles():
            lacking = [member for member in ensemble.members if member not in known]
            if lacking and isinstance(ensemble, FallbackEnsemble) and len(lacking) < len(ensemble.members):
                # A ladder's rung without results serves nothing, and the rungs below it serve its days.
                warnings.warn(
                    f"Report: fallback {ensemble.name!r} passes over its member(s) {lacking}, which have no results: they "
                    "serve nothing, and the rungs below them serve their days. report.rungs() shows them as serving none.",
                    stacklevel=3,
                )
                reported.append(ensemble)
                known.add(ensemble.name)
            elif lacking:
                warnings.warn(
                    f"Report: ensemble {ensemble.name!r} is left out: no results for its member(s) {lacking}. It is never "
                    "averaged over the members that happen to be there.",
                    stacklevel=3,
                )
            else:
                reported.append(ensemble)
                known.add(ensemble.name)
        return reported

    def _compute_ensembles(
        self,
        ensembles: Sequence[Ensemble],
        refs: Dict[str, ModelResultRef],
        stored: Optional[RunWindows],
        save_dir: Union[str, Path, None],
        provenance: Optional[Callable[[], Tuple[str, Optional[str]]]] = None,
    ) -> Tuple[Dict[str, ModelResultRef], Dict[str, List[Dict]]]:
        """`({name: ref} of what a report shows, {name: rows of report.choices()})`, in the order they were added. `provenance`
        is a run's (`FrameHashes.provenance`), which its ensembles' manifests record as its models' do."""
        like = next(iter(refs.values()))
        held = dict(refs)
        reads = (
            MemberReads()
        )  # each member's records are read once for the report, not once per ensemble that averages it
        leaves: Dict[str, List[str]] = {}
        test_only_names: set = set()
        through: Dict[str, str] = {}  # each ensemble's latest `chosen_through`, its own or a member's
        computed: Dict[str, ModelResultRef] = {}
        choices: Dict[str, List[Dict]] = {}
        for ensemble in ensembles:
            test_only = ensemble.needs_validation or not test_only_names.isdisjoint(ensemble.members)
            if test_only:
                test_only_names.add(ensemble.name)
            path = self.results_path(save_dir, ensemble, "jsonl") if save_dir else None
            leaves[ensemble.name] = list(
                dict.fromkeys(
                    # A fallback's member without results (`allow_missing`) has no leaves to read.
                    leaf
                    for member in ensemble.members
                    if member in held
                    for leaf in leaves.get(member, [member])
                )
            )
            # A frozen choice's in-sample days stay in sample for every ensemble made of it, nested too.
            bounds = [through[member] for member in ensemble.members if member in through]
            bounds += [ensemble.chosen_through] if getattr(ensemble, "chosen_through", None) is not None else []
            if bounds:
                through[ensemble.name] = max(bounds)
            result = compute(
                ensemble,
                held,
                stored,
                like,
                path,
                test_only,
                leaves[ensemble.name],
                provenance,
                through.get(ensemble.name),
                reads,
            )
            held[ensemble.name] = result.ref
            # A ref with no window to show, as a `top` ensemble has in a validation report, is not a row of its tables.
            if result.ref.by_window is None or result.ref.by_window:
                computed[ensemble.name] = result.ref
            if result.choices:
                choices[ensemble.name] = result.choices
        order = [ensemble.name for ensemble in self.ensembles]
        if choices and stored is not None:
            # What the rows of `choices()` count in, whichever part of what is on file this run or report names.
            for ref in [*refs.values(), *computed.values()]:
                for part in [ref, *(ref.by_window or {}).values()]:
                    if part.windows is not None:
                        part.windows = replace(part.windows, mode=stored.mode, segments=stored.segments)
        return {name: computed[name] for name in order if name in computed}, {
            name: choices[name] for name in order if name in choices
        }

    @staticmethod
    def _windows_to_report(
        asked: Optional[RunWindows], test_start: Optional[str], test_end: Optional[str], stored: RunWindows
    ) -> RunWindows:
        """What a report covers after runs with windows: what `report` was told, which must be what the manifests record,
        or all of it if it was told nothing."""
        if asked is None:
            if test_start is None:
                return stored
            asked = RunWindows.fixed(None, (test_start, test_end))
        different = [
            f"{name} {period} (the manifests record {getattr(stored, name)})"
            for name, period in asked.periods
            if period != getattr(stored, name)
        ]
        if different:
            raise ValueError(
                f"These windows are not what the results were made with: {'; '.join(different)}. Pass the windows of the "
                "run, or none to report what the manifests record."
            )
        if asked.validation is not None and asked.test is not None:
            return stored
        # A window of the run alone: the validation window keeps the days it was issued on (`validation_every`).
        return asked if asked.validation is None else replace(asked, validation_every=stored.validation_every)

    def frozen(self, save_dir: Union[str, Path]) -> "ModelPipeline":
        """This pipeline for live use, with every `top=` ensemble replaced by a plain `AverageEnsemble` of the members it chose
        for the newest segment of the study in `save_dir`, under the same name and in the same place. Everything else is kept.

        The choices are made again from the members' stored results, as `report(save_dir)` makes them, so a stale ensemble file
        can't decide them: on validation forecasts alone (`AverageEnsemble(top=..., by="validation")`), each segment on the
        validation period before its test period. That is a report of the `top` ensembles and their members, which writes those
        ensembles' files again as every report does, runs no evaluator or exporter, and raises as a report would: a member
        without results, results made without validation. A `ResidualModel` member keeps the base it names (resolved on this
        pipeline's list), whose results aren't read. The newest segment is the last of `report.windows.segments` (with
        `validation="previous_year"`, the latest 12 months of test), or the one validation period of a study without a test.

        Before choosing, each member's manifest is compared with this pipeline's model of that name (`pipelines._frozen`: class,
        predictors, training window, parameters, unit kind and target transform, and what of `training_cut` the model sets:
        `refit`, `binary_mask`, `newest_target`), and a difference raises `ManifestMismatchError`: a choice made on another
        model's results is no choice of this one. A field a manifest lacks can't be compared, and warns; so does a predictor
        function's fingerprint that differs (its source or the information set it reads), which a comment edit changes too.

        The frozen average has `chosen_through`, the last day whose actual the choice read (the newest segment's validation end
        plus the largest horizon on file, at most the day before its test period): it makes no forecast issued on or before that
        day, which would be scored on days its members were chosen on, and counts those keys as `chosen_in_sample`. It is
        saved to YAML, so a frozen pipeline reloaded and run over the study's days is out of sample, and its forecasts equal the
        `top` ensemble's on the newest segment's test period, bit for bit.

        What was frozen is in the returned pipeline's `frozen_choices`, by ensemble name: `members` and `top` of the original,
        `chosen`, `chosen_through`, `segment`, `validation` and `test` (its periods), `validation_mae`, `validation_forecasts`
        and `save_dir`; it is not saved to YAML. A `save_dir` of a run over zones raises: each zone chose on its own, so freeze
        each zone's folder.
        """
        save_dir = _home(save_dir)
        frozen = copy.copy(self)
        frozen.models, frozen.ensembles = list(self.models), list(self.ensembles)
        frozen.evaluators, frozen.exporters = list(self.evaluators), list(self.exporters)
        frozen.frozen_choices = {}
        tops = [ensemble for ensemble in self.ensembles if ensemble.needs_validation]
        others = [ensemble.name for ensemble in tops if not isinstance(ensemble, AverageEnsemble)]
        if others:
            raise TypeError(f"frozen() replaces `top` averages by plain ones, and {others} choose otherwise")
        if not tops:
            return frozen
        if read_zone_index(save_dir) is not None:
            raise ValueError(
                f"{save_dir} holds a run over zones, and each zone chose its members on its own: call frozen() on each zone's "
                "folder."
            )
        self._check_ensembles(None)
        self._check_model_names(save_dir)  # every base="name" resolved on the whole list, as a run resolves it
        members = {member for ensemble in tops for member in ensemble.members}
        chosen_from = [model for model in self.models if model.name in members]
        manifests = self._refuse_other_models(chosen_from, save_dir)
        chooser = copy.copy(self)
        chooser.models = chosen_from
        # A ResidualModel's base stays bound without being reported, as in an array task's slice: its records aren't read.
        chooser._bases_from_the_whole_list = True
        chooser.ensembles, chooser.evaluators, chooser.exporters = tops, [], []
        chosen = chooser.report(save_dir)
        table = chosen.choices()
        for position, ensemble in enumerate(self.ensembles):
            if not ensemble.needs_validation:
                continue
            rows = table[(table["ensemble"] == ensemble.name) & (table["kind"] == "ensemble")]
            newest = rows.loc[rows["segment"].idxmax()]
            test = None if pd.isna(newest["test_start"]) else [newest["test_start"], newest["test_end"]]
            # The largest horizon on file: a choice pools every horizon its members hold.
            largest = max(
                [max(horizons_of(manifests[name]) or (1,)) for name in ensemble.members if name in manifests]
                + [chosen.refs[name].horizon for name in ensemble.members if name in chosen.refs]
            )
            through = datetime.date.fromisoformat(newest["validation_end"]) + datetime.timedelta(days=largest)
            if test is not None:
                through = min(through, datetime.date.fromisoformat(test[0]) - datetime.timedelta(days=1))
            frozen.ensembles[position] = AverageEnsemble(
                list(newest["chosen"]), name=ensemble.name, chosen_through=through.isoformat()
            )
            frozen.frozen_choices[ensemble.name] = {
                "members": list(ensemble.members),
                "top": ensemble.top,
                "chosen": list(newest["chosen"]),
                "chosen_through": through.isoformat(),
                "segment": int(newest["segment"]),
                "validation": [newest["validation_start"], newest["validation_end"]],
                "test": test,
                "validation_mae": float(newest["validation_mae"]),
                "validation_forecasts": int(newest["validation_forecasts"]),
                "save_dir": str(save_dir),
            }
        return frozen

    def _refuse_other_models(
        self, models: Sequence[BaseModel], save_dir: Union[str, Path]
    ) -> Dict[str, Dict[str, Any]]:
        """{model: its manifest in `save_dir`} of `models`, after `ManifestMismatchError` for one whose manifest records another
        model than this pipeline's of its name (`pipelines._frozen.model_differences`), and a warning naming what can't be
        compared and what only may differ (a predictor function's fingerprint). A model with no manifest is left to the report,
        which says so."""
        manifests: Dict[str, Dict[str, Any]] = {}
        differences: Dict[str, List[str]] = {}
        lacking: Dict[str, List[str]] = {}
        notes: List[str] = []
        for model in models:
            path = manifest_path(self.results_path(save_dir, model))
            if not path.exists():
                continue
            manifests[model.name] = read_manifest(path)
            compared = model_differences(model, manifests[model.name], self.information_set)
            if compared.differences:
                differences[model.name] = compared.differences
            if compared.lacking:
                lacking[model.name] = compared.lacking
            notes += [f"{model.name}: {note}" for note in compared.notes]
        if differences:
            shown = "; ".join(f"{name}: {', '.join(found)}" for name, found in differences.items())
            raise ManifestMismatchError(
                f"frozen(): the results in {save_dir} are of other models than this pipeline's of the same names ({shown}). A "
                "choice made on them is no choice of these models: freeze the pipeline that ran them, or run these first."
            )
        if lacking:
            warnings.warn(
                f"frozen(): the manifests in {save_dir} don't record {lacking}, so those can't be compared with this pipeline's "
                "models.",
                stacklevel=3,
            )
        for note in notes:
            warnings.warn(
                f"frozen(): {note}. If the function now returns other lists, the choice was made on another model's results.",
                stacklevel=3,
            )
        return manifests

    def verify(
        self,
        data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],
        test_start: str,
        test_end: str,
        target: str = "price",
        horizon: Optional[int] = None,
        freq: str = "1h",
        days: int = 5,
        seed: int = 0,
        models: Optional[Sequence[str]] = None,
        positive_control: bool = True,
        rebuild: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
        horizons: Optional[Sequence[int]] = None,
        issue_days: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
        co_batch: Optional[bool] = None,
        rerun: Optional[bool] = None,
        through: str = "run",
    ) -> VerifyReport:
        """Check on a sample of issue days that no forecast depends on anything unknown when it is issued.

        For each model, `days` issue days are sampled with `seed` from [test_start, test_end] (the same days for every
        model, whichever ones and in whatever order). On each of them:

        - the leakage probe perturbs every value not known at the issue time, and what the model trains on from the
          issue day on (for a model with `newest_target="published"`, whose boundary is its target's rule, what that rule
          calls unknown). Forecasts must not move; if they do, the status is `leak`.
        - the positive control perturbs the freshest known values: those delivered or first known on the day before the
          issue day or later (see `epftoolbox2.information_set.perturb_recent`). Every forecast must move on some
          sampled day, and on every day some forecast of each horizon; if not, the probe isn't reaching the model and
          the status is `inconclusive`, which doesn't pass either. So is a model with an input that has no availability
          rule, which the probe can't perturb, and a predictor function with an input that no sampled day reads.

        A predictor function of `ctx` is planned on each frame the probe tests, so a list chosen by a value it can't know
        moves with it. A cell it read that holds another value in the perturbed frame is a `leak` too, whether or not the
        noise changed its list.

        `rebuild` treats `data` as source data, before feature engineering: the perturbation goes into the raw columns
        and `rebuild(frame) -> features` reproduces the transformers. Without it a transformer that writes a future
        value into a legally named column can't be seen, since the check only has the column's name to go by. An input
        with a non-static rule that `rebuild` doesn't build from its argument is `inconclusive` too. A `CalendarSource`'s
        holidays count as static on days that reach no one-off holiday before its announcement.

        Only copies of the models run, in memory, so a later `run()` is unaffected. Each issue day costs four one-day
        runs per model (two for the probe, two for the control), six with `rebuild` or a target among the predictors; the
        rerun adds two, and the co-batch check as many as the probe and control take again, over the issue day's block and
        the other days of its call. A model that isn't deterministic shows up as a leak, or with `rerun` as `inconclusive`
        where a move is within `verification.NOISE_MARGIN` times the day's rerun difference. With `engine="on"` each run
        of a model the engine takes goes through it, as a group of one: its forecasts are those of any group, so the check
        covers the engine's way in too.

        `verify` probes the period you give it, not the windows of a run: to check a validation period as well as a test
        period, call it on each.

        The boundary is the same at every `availability` level: a late predictor is a `leak` also where `run` only lists
        it. With "warn" or "none" a predictor function that reads a late `ctx.value()` is a `leak` too; with "raise" that
        read raises `InformationSetError`. A predictor function is planned on the whole test period, so what it uses late
        on any issue day is a `leak`, sampled or not.

        Args:
            data: The frame the models run on, or the source data with `rebuild`.
            test_start: First issue day to sample from.
            test_end: Last issue day to sample from.
            target: Target column.
            horizon: Max horizon: every horizon from 1 to it, 1 if neither it nor `horizons` is given. Leave no horizon you
                run out: a leak in another one can't be seen (`run` defaults to 7).
            freq: "1h", "15min" or "1D"; must match the data.
            days: Issue days per model (all of the period if it has fewer).
            seed: Picks the issue days and the noise.
            models: Names of the models to verify. None verifies them all.
            positive_control: False skips the control, so `ok` only says that no forecast moved.
            rebuild: Builds the model's input from `data` (see above).
            horizons: The horizons to verify, as `run(horizons=...)` lists them, in place of `horizon`; passing both raises.
            issue_days: The weekdays a run issues on (`run(issue_days=["friday"])`): only days of these are sampled, and a
                predictor function is planned on them alone, so what it would read late on another weekday is no leak of
                this run's. None (or all seven) samples every day.
            device: Set on every copy of a model with an attribute named `device` ("cpu" to verify a GPU model on the
                CPU); `report.devices` names them, and a warning says so when no model has one.
            co_batch: The probe once more over runs widened to the other items of the issue day's call
                (`information_set.co_batch_probe`). None: for models that predict together, name their items or have a
                card (`verification.checked_by_default`).
            rerun: Run the issue day twice first, from other seeds of the global generators; any difference makes the model
                `inconclusive`. None: as `co_batch`.
            through: "run" (the default) makes the probes' forecasts by each model's run, as a backtest makes them; "serve"
                by the live serve path of `forecast()` (each issue day planned and fitted inline as a live call fits it without
                a stored fit), so the check covers what a live call runs. A model whose fits aren't stored runs through its run
                either way, as `forecast()` runs it. Not for a run over zones.

        Raises:
            InformationSetError: The pipeline has no information set, or a checked column has no rule and the
                information set's `unknown` is "raise".
            MissingExtraError, MissingWeightsError: A model verified lacks its extra, a runtime package within its card's
                pins or its weights (the pre-flight of `run`, before any probe; `models._cards.preflight`).
        """
        horizon, horizons = resolve_horizons(horizon, horizons, 1)
        weekdays = resolve_issue_days(issue_days)
        if self.information_set is None:
            raise InformationSetError(
                "verify() needs to know when forecasts are issued: pass issue_time or information_set to ModelPipeline"
            )
        if not self.models:
            raise ValueError("At least one model is required")
        self._check_model_names()
        chosen = self._select_models(models)
        preflight(_carded(chosen))  # the extras, runtime packages and weights of the models verified, first
        if rebuild is None:  # with it, `verify_model` takes the target's filled tail out of each frame it builds
            data = without_filled_tail(data, target)
        if isinstance(data, Mapping):
            if through != "run":
                raise ValueError("verify(through='serve') checks the live path of one frame: forecast() takes one")
            return self._verify_zones(
                data,
                chosen,
                test_start,
                test_end,
                target,
                horizon,
                horizons,
                freq,
                days,
                seed,
                positive_control,
                rebuild,
                weekdays,
            )
        self._refuse_pooled("verify")
        # With `rebuild` the frame the models read is the rebuilt one, whose zone is the market's (a source can be in UTC);
        # `verify_model` reads the periods its values came from there.
        info = self.information_set
        if info.issue_timezone == DATA_ZONE:
            info = info.in_data_zone((data if rebuild is None else rebuild(data.copy())).index)
        check_issue_days_in(resolve_date(test_start), resolve_date(test_end), weekdays)
        run_days = sample_issue_days(data.index, test_start, test_end, days, seed, issue_days=weekdays)
        report = VerifyReport(issue_days=run_days)
        bar = one_bar("[cyan]verify", len(chosen) * len(run_days))
        with bar, pool_native_threads():  # one hold for every probe's pool, as in `run`
            for model in chosen:
                report.checks.extend(
                    verify_model(
                        model,
                        data,
                        run_days,
                        info,
                        target=target,
                        freq=freq,
                        seed=seed,
                        control=positive_control,
                        rebuild=rebuild,
                        test_period=(test_start, test_end),
                        availability=self.availability,
                        **horizon_arguments(horizon, horizons),
                        **({} if weekdays is None else {"issue_days": issue_day_names(weekdays)}),
                        **({} if self.engine == ENGINE_OFF else {"engine": self.engine}),
                        device=device,
                        co_batch=co_batch,
                        rerun=rerun,
                        **({} if through == "run" else {"through": through}),
                    )
                )
        if device is not None and not report.devices:
            warnings.warn(
                f"verify(device={device!r}): no model verified has a `device`, so it changed nothing", stacklevel=2
            )
        return report

    def _verify_zones(
        self,
        frames: Mapping[str, pd.DataFrame],
        chosen: List[Any],
        test_start: str,
        test_end: str,
        target: str,
        horizon: Optional[int],
        horizons: Optional[Sequence[int]],
        freq: str,
        days: int,
        seed: int,
        positive_control: bool,
        rebuild: Optional[Callable[[pd.DataFrame], pd.DataFrame]],
        weekdays: Optional[Tuple[int, ...]],
    ) -> VerifyReport:
        """`verify` of a run over zones: each plain model on each zone's frame (`verify_model`), each `PooledModel` over all
        of them at once (`models._pooled.verify_pooled`); every check named "<model> (<zone>)". The issue days are sampled from
        the first zone's frame, the same for every model and zone."""
        if rebuild is not None:
            raise ValueError(
                "verify() over zones takes the frames the models read: rebuild= is for one frame's source data"
            )
        zones = self._check_zones(frames)
        infos = {zone: self.information_set.for_frame(frames[zone]) for zone in zones}
        check_issue_days_in(resolve_date(test_start), resolve_date(test_end), weekdays)
        run_days = sample_issue_days(frames[zones[0]].index, test_start, test_end, days, seed, issue_days=weekdays)
        report = VerifyReport(issue_days=run_days)
        horizon_args = horizon_arguments(horizon, horizons)  # resolved by `verify`
        planned = tuple(range(1, horizon + 1)) if horizons is None else tuple(horizons)
        bar = one_bar("[cyan]verify", len(chosen) * len(zones) * len(run_days))
        with bar, pool_native_threads():  # one hold for every probe's pool, as in `run`
            for model in chosen:
                if isinstance(model, PooledModel):
                    if weekdays is not None:
                        raise ValueError(
                            f"verify() of PooledModel {model.name!r} probes every day of a refit block; issue_days= is for "
                            "plain models"
                        )
                    check_pooled_model(model.model)
                    member = member_of(model, None)
                    needed = needed_columns(member, freq, planned)
                    zone_frames = {zone: with_missing_columns(model, zone, frames[zone], needed) for zone in zones}
                    # What the probe perturbs in each zone: every column with a rule, and those the model reads, but not a column
                    # of zeros `missing="zero"` added, which holds nothing a forecast could know late.
                    columns = {
                        zone: [
                            name
                            for name in frames[zone].columns
                            if name in {target, *needed}
                            or (isinstance(name, str) and infos[zone].resolve(name).rule is not None)
                        ]
                        for zone in zones
                    }
                    report.checks.extend(
                        verify_pooled(
                            model,
                            zone_frames,
                            infos,
                            run_days,
                            target,
                            freq,
                            horizon_args,
                            columns,
                            seed,
                            positive_control,
                        )
                    )
                    continue
                for zone in zones:
                    checks = verify_model(
                        model,
                        frames[zone],
                        run_days,
                        infos[zone],
                        target=target,
                        freq=freq,
                        seed=seed,
                        control=positive_control,
                        test_period=(test_start, test_end),
                        availability=self.availability,
                        **horizon_args,
                        **({} if weekdays is None else {"issue_days": issue_day_names(weekdays)}),
                        **({} if self.engine == ENGINE_OFF else {"engine": self.engine}),
                    )
                    report.checks.extend(replace(check, model=f"{check.model} ({zone})") for check in checks)
        return report

    def explain(
        self,
        data: pd.DataFrame,
        model: str,
        test: Optional[Tuple[Any, Any]] = None,
        horizon: Optional[int] = None,
        hour: Optional[int] = None,
        target: str = "price",
        freq: str = "1h",
        echo: bool = True,
        horizons: Optional[Sequence[int]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Show what a model's predictors mean for one forecast: an optional view, with no effect on a later run.

        The result has `predictors`, one row per predictor of the forecast of period `hour` at `horizon`: `predictor`,
        `target-relative` (when its value was delivered, relative to the target day T = D + horizon, so at horizon 2
        `price_d-1` at hour 12 is `T-3 12:00`), `rule`, `known` (relative to the issue day D, on the issue day it is
        latest), and `status` (`ok`, `late`, `late on 3 of 10 days`, `no rule`, `no issue time`, `not in data`). `grouped`
        is the same with runs of slots folded into one row (`price_h00 … price_h23_d-1 (24)`, `T-2 00:00 … 23:00`).

        For a predictor function of `ctx`, `test` is required and `lists` has one row per horizon up to `horizon` (or per
        horizon `horizons` lists) and list that horizon uses: how many forecasts and issue days use it, its first and last
        issue day, its periods, and what it `adds` to and `drops` from the most used list of that horizon. `predictors` then
        shows the list used most at (`horizon`, `hour`), judged on the days it is used. A late `ctx.value()` doesn't stop the view; see
        `report.availability()` for what a function read.

        With `train_on="matching"` lists `lists` also has `smallest days`, `median days` and `largest days`: how many days the
        forecasts of such a list would train on, as a run counts them, without fitting anything; a dash for any other list.

        Args:
            data: The frame the models run on.
            model: The model's name.
            test: (first, last) issue day. None takes every day of `data`, for fixed lists only.
            horizon: Days ahead of the issue day of the forecast shown, 1 if neither it nor `horizons` is given.
            hour: Its period of the target day: 0-23, 0-95 for 15-minute data, 0 for a daily frame. None is 12 (noon at 1h),
                or 0 at "1D".
            target: Target column.
            freq: "1h", "15min" or "1D"; must match the data.
            echo: Print the tables.
            horizons: The horizons a run lists (`run(horizons=...)`), in place of `horizon`: the forecast shown is at the
                largest, and `lists` has these alone. Passing both raises.
        """
        horizon, horizons = resolve_horizons(horizon, horizons, 1)
        if hour is None:
            hour = 0 if freq == DAILY else 12
        chosen = self._select_models([model])[0]
        if isinstance(chosen, PooledModel):
            chosen = chosen.model  # its predictors and rules in one zone's frame: what each zone's member reads
        if isinstance(chosen, ResidualModel):
            self._resolve_bases()  # a base="name" before the copy: the copy keeps what it names
        chosen = copy.deepcopy(chosen)  # planning leaves state on a model; this is only a look
        data = without_filled_tail(data, target)  # as a run reads it
        if test is not None:
            test = (resolve_date(test[0]), resolve_date(test[1]))
        info = self._information_set_for(data)
        if isinstance(chosen, ResidualModel):
            return self._explain_residual(chosen, data, info, test, horizon, hour, target, freq, echo, horizons)
        if isinstance(chosen, ShapeModel):
            return self._explain_shape(chosen, data, info, test, horizon, hour, target, freq, echo, horizons)
        return explain_model(chosen, data, info, test, horizon, hour, target, freq, echo, horizons=horizons)

    def _explain_shape(self, model, data, info, test, horizon, hour, target, freq, echo, horizons):
        """`explain` of a `ShapeModel`: its learner's predictors as for any model, and its base (`base`, the forecast's offset)
        judged on the issue row alone, as the run judges it: no training row reads it."""
        from ..models._row_target import expand

        out = explain_model(model, data, info, test, horizon, hour, target, freq, False, horizons=horizons)
        out["base"] = issue_row_table([expand(model.base, horizon)], "base", data, info, test, horizon, hour, freq)
        if echo:
            print(f"{model.name}: horizon {horizon}, period {hour}; the learner's inputs (the shape)")
            print(out["grouped"].to_string(index=False))
            print(f"{model.name}: the base its forecast adds the learner's to, read on the issue row")
            print(out["base"].to_string(index=False))
        return out

    def _explain_residual(self, model, data, info, test, horizon, hour, target, freq, echo, horizons):
        """`explain` of a `ResidualModel`: its learner's predictors, the base's forecasts among them shown as such (known at the
        issue time by construction, never the frame's), and the base's own predictors (`base_predictors`, `base_grouped`)."""
        from ..models.residual import is_base_name

        out = explain_model(model, data, info, test, horizon, hour, target, freq, False, horizons=horizons)
        table = out["predictors"].copy()
        on = table["predictor"].map(is_base_name)
        table.loc[on, ["rule", "known", "status"]] = ["the base's forecast, issued on D", "D", "base forecast"]
        out["predictors"], out["grouped"] = table, grouped_table(table)
        base = model._base_model()
        found = explain_model(base, data, info, test, horizon, hour, target, freq, False, horizons=horizons)
        out["base_predictors"], out["base_grouped"] = found["predictors"], found["grouped"]
        if echo:
            print(
                f"{model.name}: horizon {horizon}, period {hour}; the learner's inputs (base_fc_* are its base's forecasts)"
            )
            print(out["grouped"].to_string(index=False))
            print(f"{base.name}: the base's inputs")
            print(out["base_grouped"].to_string(index=False))
        return out

    # --- live directories ------------------------------------------------------------------------------------------

    def mark_delivered(
        self,
        save_dir: Union[str, Path],
        issue: Any,
        revision: int,
        receipt: Union[str, Path],
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Record that `revision` of issue day `issue` of the live directory `save_dir` was delivered: a line in its
        `delivered.jsonl` with the sha256 and path of the `receipt` file (what the platform answered, which delivering is the
        user's own). Readers with `policy="delivered"` read it. An unknown or uncommitted revision raises ValueError, a missing
        receipt FileNotFoundError, a directory that isn't live `LiveDirectoryError`, and another call holding `live.lock`
        `LiveBusyError`. `dry_run` checks all of it and writes nothing anywhere. Returns the delivered line."""
        store = LiveStore(save_dir)
        if not store.is_live():
            raise LiveDirectoryError(
                f"{save_dir} is no live directory (no {LIVE_FILE}): nothing there can be delivered"
            )
        with store.hold(create=not dry_run):
            return store.mark_delivered(issue, revision, receipt, dry_run=dry_run)

    def monitor(
        self,
        data: pd.DataFrame,
        save_dir: Union[str, Path],
        *,
        windows: Sequence[int] = (7, 30, 90),
        benchmarks: Optional[Sequence[str]] = None,
        policy: str = "latest",
        cutoff: Any = "deadline",
        backtest: Any = None,
        alerts: Any = None,
        target: str = "price",
        issue_days: Optional[Sequence[str]] = None,
    ) -> MonitorReport:
        """How the forecasts of the live directory `save_dir` did against what happened, with skill first: a `MonitorReport`
        (`tables()`, `by_window()`, `daily()`, `rungs()`, `quality()`, `alerts`; see the docs page Monitoring).

        Every model and ensemble of the pipeline with results there is a member. Each key is read from the revision `policy`
        names of the revisions committed by `cutoff` (`"latest"`, `"first"` or `"delivered"`; see `ModelResultRef`), its actual
        is the `target` of `data` once the target's rule says it is known by now on the clock, and every metric is scored
        through `LossPanel`. `windows` are numbers of issue days ending at the newest due one. `benchmarks` name members the skill
        is measured against (the pipeline's `NaiveModel`s by default); `backtest` is an `EvaluationReport` (or a mapping of
        member -> frame of forecasts) of the same pipeline over the same days, for the live/backtest skill ratio; `alerts` a
        list of rules (or a YAML file of one). `issue_days` are the weekdays the pipeline issues on, as for `run` (`live.json`'s
        if it records them, else every day): only those are due, so participation isn't judged on the others. Needs the pipeline's information set (`issue_time=`) for the target's rule."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"monitor takes the data as a DataFrame, got {type(data).__name__}")
        store = LiveStore(save_dir)
        if not store.is_live():
            raise LiveDirectoryError(f"{save_dir} is no live directory (no {LIVE_FILE}): nothing there to monitor")
        self._check_model_names(save_dir)
        found, missing = [], []
        for part in [*self.models, *self.ensembles]:
            stem = part.name.lower().replace(" ", "_")
            paths = [store.save_dir / f"{stem}{SAVE_FORMATS[kind]}" for kind in ("jsonl", "parquet")]
            path = next((p for p in paths if p.exists()), None)
            if path is None:
                missing.append(part.name)
                continue
            ladder = None
            if isinstance(part, FallbackEnsemble):
                ladder = tuple([part.members] if isinstance(part.members, str) else part.members)
            found.append(MonitorMember(part.name, path, ladder))
        if benchmarks is None:
            from ..models.naive import NaiveModel

            present = {member.name for member in found}
            benchmarks = [m.name for m in self.models if isinstance(m, NaiveModel) and m.name in present]
        elif isinstance(benchmarks, str):
            benchmarks = [benchmarks]
        data = data_in_results_zone(found, data)
        return run_monitor(
            found,
            list(benchmarks),
            store,
            data,
            self._information_set_for(data),
            windows=windows,
            policy=policy,
            cutoff=cutoff,
            backtest=backtest,
            alerts=alerts,
            target=target,
            missing=missing,
            issue_days=issue_days,
        )

    # -- live forecasts (step 8e, `pipelines._live`) --------------------------------------------------------------------------

    def forecast(
        self,
        data: Any,
        issue: Any = "today",
        save_dir: Optional[Union[str, Path]] = None,
        *,
        wait_for: Any = None,
        deadline: Any = None,
        ensure: bool = False,
        refresh: str = "auto",
        budget: Any = None,
        timeout: Any = None,
        retries: Optional[int] = None,
        on_failure: str = "raise",
        cache: Any = True,
        poll: Any = "5min",
        grace: Any = "30min",
        fit_missing: str = "previous",
        deliver: Optional[str] = None,
        dry_run: bool = False,
        target: str = "price",
        horizon: Optional[int] = None,
        horizons: Optional[Sequence[int]] = None,
        freq: str = "1h",
        issue_days: Optional[Sequence[str]] = None,
        save_format: str = DEFAULT_SAVE_FORMAT,
        span: Optional[Tuple[Any, Any]] = None,
    ) -> "ForecastResult":
        """Issue the forecasts of one day live: refresh the data, wait for late inputs, serve every model from its stored fits
        (or fit it inline), check, compute the ensembles and commit a revision into the live directory `save_dir` (see the docs
        page Live Forecasts, and `pipelines._live` for the call flow). Returns a `ForecastResult` (`status`, `exit_code`,
        `revision`, `unchanged`, `noop`, `frame()`, `export(path, format, grid)`).

        A forecast served is the backtest's record of the same pipeline over the same frame, to the bit (but its `day_in_test`
        and the live keys): the same rows, cut, lists, masks and fits, through the backtest's own lines. Only which fit (stored
        or inline) and which frame differ.

        Args:
            data: A `DataPipeline`, refreshed here (over `span`, by default from the oldest row a fit of the issue day reads to
                its last target day), or a DataFrame, used as given.
            issue: The issue day: "today" in the issue zone on the clock (`epftoolbox2.clock`), or a date.
            save_dir: The live directory (made on the first call; a backtest's is refused). None writes nothing and serves
                from inline fits alone.
            wait_for: {column: "HH:MM"}: before planning, poll while the column lacks a value on a row of the issue day,
                giving up at that time of the issue day. The columns are those the models read on the issue rows:
                `load_forecast_d+1` is tomorrow's load forecast there, while `load_forecast` is today's, out since yesterday; a
                column no model reads (no fixed list, no list or `ctx` question of a predictor function) warns, naming the
                shifted column the models read; `"rules"` waits for every column a model may read until its rule's
                publication time plus `grace`. Needs a DataPipeline.
            deadline: "HH:MM" of the issue day in the issue zone, or an aware instant: no revision is committed after it (status
                `late`, exit 30). A "HH:MM" one is recorded in `live.json` for the readers' cut-off.
            ensure: A no-op when the issue already has a committed revision with status ok or fallback by the deadline.
            refresh: "auto", or "never": the data pipeline's caches only, no request.
            budget, timeout, retries, on_failure, cache: Each refresh's limits (`DataPipeline.run`); `budget` and `timeout` as
                seconds or text ("120s").
            poll, grace: How long to sleep between polls, and past a rule's publication time to wait ("5min", "30min").
            fit_missing: A refit model without a stored fit of its anchor: "previous" serves the newest older one (its age
                recorded); without one either, the first call into a directory `refit()` never ran on, its forecasts are
                `no_stored_fit` skips, with a warning and a note naming the models. "fit" fits it inline, "skip" leaves its
                forecasts as those skips. Without a `save_dir` nothing is stored, and "previous" fits inline as "fit" does.
            deliver: The model or ensemble whose forecasts decide the status, `frame()` and `export()`: the last ensemble by
                default, else the last model.
            dry_run: Do everything and write nothing anywhere: the status and exit code the call would give.
            target, horizon, horizons, freq, issue_days, save_format: As for `run`.
            span: (start, end) of the data pipeline's run, in place of the one computed from the models (needed for an
                "expanding" training window).

        The statuses: `ok` (0), `fallback` (10: complete, a target day from a lower rung of a `FallbackEnsemble`), `skipped`
        (20: a planned key of the delivered model has no forecast), `late` (30), `busy` (75: another call holds `live.lock`;
        nothing written). A call whose forecasts equal the latest committed revision's writes no revision (`unchanged`, that
        revision's status). Issued on a spring switch day, the time the clock skips that day is planned for no target day, so
        those products have no forecast at status `ok` too: a warning and `notes` name them. An exception writes an `error` call
        line and is raised. `top=` ensembles must be frozen first
        (`frozen()`)."""
        from ._live import forecast as live_forecast

        return live_forecast(
            self,
            data,
            issue,
            save_dir,
            wait_for=wait_for,
            deadline=deadline,
            ensure=ensure,
            refresh=refresh,
            budget=budget,
            timeout=timeout,
            retries=retries,
            on_failure=on_failure,
            cache=cache,
            poll=poll,
            grace=grace,
            fit_missing=fit_missing,
            deliver=deliver,
            dry_run=dry_run,
            target=target,
            horizon=horizon,
            horizons=horizons,
            freq=freq,
            issue_days=issue_days,
            save_format=save_format,
            span=span,
        )

    # -- stored fits (step 8d, `models._fits`) -----------------------------------------------------------------------------

    def refit(
        self,
        data: pd.DataFrame,
        save_dir: Union[str, Path],
        *,
        issue: Any = "today",
        if_due: bool = True,
        models: Optional[Sequence[str]] = None,
        target: str = "price",
        horizon: Optional[int] = None,
        horizons: Optional[Sequence[int]] = None,
        freq: str = "1h",
        issue_days: Optional[Sequence[str]] = None,
    ) -> RefitResult:
        """Fit every unit (period, horizon, window member) of each model's anchor for the issue day `issue` and store it in the
        live directory `save_dir`, as `fits/<model>/<anchor>/units.npz` and `fit.json` (see the docs page Stored Fits).

        The rows and cut are the backtest's for that day: a unit of a model with `refit` is fitted on the rows of a forecast
        issued on its anchor, a `refit=None` model's on its issue day's (so a fit for tomorrow can be made tonight), by the
        backtest's own functions, so a forecast served from it is the backtest's record to the bit. With `engine="on"` a unit
        keeps its fit from shared statistics too. `issue` is "today" in the issue zone on the clock, or a date. `models` names the
        models (all by default); `target`, `horizon`/`horizons`, `freq` and `issue_days` are the run's, as for `run`.

        `if_due=True` fits an anchor only where no stored fit of it with the current configuration digest holds every unit the
        day needs: a second call is a no-op, a changed configuration refits. False refits it anyway. A fit is refused
        (`FitTooEarlyError`) while a training target it reads is not yet known by the target's rule at the clock's now, which
        the message names; nothing is written then. A model whose fits aren't stored (a family that brings no format yet, a
        model that fits nothing) is listed in `RefitResult.not_stored` and fits at serve time. Holds the live directory's
        `live.lock` (`LiveBusyError` when another call holds it) and makes `save_dir` a live directory if it isn't one; a
        backtest's directory is refused."""
        if isinstance(data, Mapping):
            raise ValueError("refit takes one frame: stored fits of a run over zones aren't supported")
        self._refuse_pooled("refit")
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"refit takes the data as a DataFrame, got {type(data).__name__}")
        data = without_filled_tail(data, target)  # as the forecast served from these fits reads it
        selected = self._select_models(models)
        self._check_model_names(save_dir)
        self._check_availability()
        _, horizons = resolve_horizons(horizon, horizons, 7)
        info = self._information_set_for(data)
        day = self._issue_day(issue, info, data)
        store = LiveStore(save_dir)
        zone = today_zone(info, data.index)
        with store.hold():
            with pool_native_threads():
                return refit_models(
                    selected,
                    data,
                    store.save_dir,
                    day,
                    if_due=if_due,
                    target=target,
                    horizons=horizons,
                    freq=freq,
                    information_set=info,
                    availability=self.availability,
                    issue_days=issue_days,
                    engine=self.engine != ENGINE_OFF,
                    # After every check passed, before the first fit is written: a refused call leaves no live.json behind.
                    before_write=lambda: store.init(**({} if zone is None else {"issue_timezone": zone})),
                )

    def _serve_stored(
        self,
        data: pd.DataFrame,
        save_dir: Optional[Union[str, Path]],
        *,
        issue: Any = "today",
        fit_missing: str = "previous",
        models: Optional[Sequence[str]] = None,
        target: str = "price",
        horizon: Optional[int] = None,
        horizons: Optional[Sequence[int]] = None,
        freq: str = "1h",
        issue_days: Optional[Sequence[str]] = None,
    ) -> Dict[str, Served]:
        """Each model's forecasts of `issue` served from its stored fits in `save_dir` (`models._fits.serve`), by name: the serve
        path `forecast()` builds on. `fit_missing` is "previous", "fit" or "skip" (`models._fits.serve`). A model whose
        fits aren't stored comes back with `status` "not_stored" and no records, for `forecast()` to run through its own run."""
        _, horizons = resolve_horizons(horizon, horizons, 7)
        info = self._information_set_for(data)
        day = self._issue_day(issue, info, data)
        out = {}
        with pool_native_threads():
            for model in self._select_models(models):
                out[model.name] = serve(
                    model,
                    data,
                    day,
                    save_dir,
                    target=target,
                    horizons=horizons,
                    freq=freq,
                    information_set=info,
                    availability=self.availability,
                    issue_days=issue_days,
                    engine=self.engine != ENGINE_OFF,
                    fit_missing=fit_missing,
                )
        return out

    @staticmethod
    def _issue_day(issue: Any, info: Optional[InformationSet], data: pd.DataFrame) -> datetime.date:
        """`issue` as a date: "today" (or a `today_d±k` keyword) in the issue zone on the clock, a date or its ISO text."""
        if isinstance(issue, datetime.datetime):
            raise TypeError(f"issue is a day, a date or 'today', got the instant {issue!r}")
        if isinstance(issue, datetime.date):
            return issue
        resolved = resolve_date(issue, today_zone(info, data.index))
        try:
            return datetime.date.fromisoformat(str(resolved)[:10])
        except ValueError:
            raise ValueError(f"issue must be a date or 'today', got {issue!r}") from None

    def _select_models(self, names: Optional[Sequence[str]]) -> List[BaseModel]:
        if names is None:
            return self.models
        names = [names] if isinstance(names, str) else list(names)
        by_name = {model.name: model for model in self.models}
        unknown = [name for name in names if name not in by_name]
        if unknown:
            raise ValueError(f"Unknown model(s) {unknown}. The pipeline has: {list(by_name)}")
        return [by_name[name] for name in dict.fromkeys(names)]

    @staticmethod
    def results_path(save_dir: Union[str, Path], model: BaseModel, save_format: Optional[str] = None) -> Path:
        """Where a model's results live inside `save_dir`: `<name>.jsonl`, or the directory `<name>.parquet` (`save_format`).
        Without `save_format`, the one that exists, JSONL if neither does; both raise `ResultsFormatError`, as a model's
        results are in one format (a convert that stopped midway leaves both, and `epf results convert` again finishes it).
        An ensemble's are always JSONL."""
        name = model.name.lower().replace(" ", "_")
        if not _names_a_file(name):
            # `_check_model_names` refuses it, except where save_dir is a live call's scratch folder: it must stay inside.
            name = "%" + name.replace("/", "%2f").replace("\\", "%5c").replace(":", "%3a")
        stem = Path(save_dir) / name
        if save_format is not None:
            return stem.with_name(stem.name + SAVE_FORMATS[check_save_format(save_format)])
        jsonl, parquet = (
            stem.with_name(stem.name + suffix) for suffix in (SAVE_FORMATS["jsonl"], SAVE_FORMATS["parquet"])
        )
        if jsonl.exists() and parquet.is_dir():
            raise ResultsFormatError(
                f"{model.name}: results in both formats, {jsonl} and {parquet}. A model's results are in one: run "
                f"`epf results convert {Path(save_dir)} --to <format>` again to finish a conversion, or remove the one no run "
                "wrote."
            )
        return parquet if parquet.is_dir() else jsonl

    def _check_save_format(self, save_dir: Union[str, Path], save_format: str) -> None:
        """Before any fit: no model may have results in the other format than this run writes (`check_no_other_format`), and a
        `ResidualModel`'s records, which hold `base_prediction`, are JSONL."""
        for model in self.models:
            if isinstance(model, ResidualModel) and save_format != "jsonl":
                raise ValueError(
                    f"{model.name}: a ResidualModel's records hold `base_prediction`, which the {save_format} results schema "
                    "has no column for: run with save_format='jsonl'"
                )
            check_no_other_format(self.results_path(save_dir, model, save_format))

    def _resolve_bases(self) -> None:
        """Give each `ResidualModel` with `base="name"` the model of that name added before it (`bind_base`; it runs a copy). A
        name added after it, or of no model of the list, raises; so does a ResidualModel bound in another pipeline. The one
        exception is a `Workflow` array task's slice (`_bases_from_the_whole_list`, set by the Workflow), whose models were
        resolved on the whole list before it was sliced: there a bound base whose model is in another task's slice stays."""
        for place, model in enumerate(self.models):
            if not isinstance(model, ResidualModel) or not isinstance(model.base, str):
                continue
            earlier = {other.name: other for other in self.models[:place]}
            if model.base in earlier:
                model.bind_base(earlier[model.base])
            elif not (getattr(self, "_bases_from_the_whole_list", False) and model._named_base is not None):
                later = [other.name for other in self.models[place + 1 :]]
                raise ValueError(
                    f"{model.name}: base={model.base!r} "
                    + ("is added after it" if model.base in later else "names no model of this pipeline")
                    + ": a ResidualModel's base is a model added before it, or a model itself. Models: "
                    + str([m.name for m in self.models])
                )

    def _check_residual_models(self, save_format: str, save_dir: Union[str, Path, None] = None) -> None:
        """What a run refuses of its `ResidualModel`s before anything else, the data pipeline of a `Workflow` included: each
        `base="name"` (`_check_model_names`, which resolves them) and results in another format than JSONL, whose schema has no
        column for `base_prediction`. For every model of the list, so a Workflow array task refuses even where its own slice
        holds the base alone. The names are checked for the files of `save_dir`, if given."""
        self._check_model_names(save_dir)
        residual = [m.name for m in self.models if isinstance(m, ResidualModel)]
        if residual and save_format != "jsonl":
            raise ValueError(
                f"{', '.join(residual)}: a ResidualModel's records hold `base_prediction`, which the {save_format} results "
                "schema has no column for: run with save_format='jsonl' (model_pipeline.save_format in a Workflow)"
            )

    def _check_model_names(self, save_dir: Union[str, Path, None] = None) -> None:
        """Every model's and ensemble's name, and the file of each `ResidualModel`'s base, once; and each `base="name"` resolved
        (`_resolve_bases`). With a `save_dir` the names also name files of it, so one that is a path (`"../x"`) raises; without
        one any name goes, and so it does in a live call's scratch folder (`_scratch_save_dir`), which the user never named."""
        named = [*self.models, *self.ensembles]
        names = [m.name for m in named]
        if save_dir and not getattr(self, "_scratch_save_dir", False):
            bad = [name for name in names if not _names_a_file(name)]
            if bad:
                raise ValueError(
                    "Model and ensemble names name the results files of save_dir, so they hold no '/' or '\\' and are no '.' or "
                    f"'..': {bad} would be written outside it or in a folder of their own. Rename them, or run without save_dir."
                )
        stems = [self.results_path("", m, "jsonl").name for m in named]
        stems += [
            ResidualModel.base_path(self.results_path("", m, "jsonl")).name
            for m in self.models
            if isinstance(m, ResidualModel)
        ]
        if len(set(names)) != len(names) or len(set(stems)) != len(stems):
            what = "Model and ensemble names" if self.ensembles else "Model names"
            raise ValueError(
                f"{what} must be unique (also after lower-casing and replacing spaces, since they name the "
                f"result files, and a ResidualModel's base writes <name>.base): {names}"
            )
        self._resolve_bases()

    def _check_evaluators_for(self, freq: str) -> None:
        """An evaluator that can't score results at `freq` raises before any fit: `EconomicEvaluator` schedules a strategy over
        the periods of a day, and a daily run has one."""
        if freq == DAILY and any(isinstance(evaluator, EconomicEvaluator) for evaluator in self.evaluators):
            raise ValueError(
                "EconomicEvaluator schedules a trading strategy over the periods of a day, and with freq='1D' a day has "
                "one forecast. Remove it from this pipeline, or score an hourly run of the same models."
            )

    def _check_source_columns(self, data: Optional[pd.DataFrame], required: bool = False) -> None:
        """An evaluator that reads columns of the data (`ScaledMAEEvaluator`) would only fail at the first table, after every
        fit: a column the data lacks raises here, and so does no data at all where it is `required` (a report from files)."""
        readers = [e for e in self.evaluators if getattr(e, "source_columns", ())]
        if not readers:
            return
        columns = list(dict.fromkeys(c for e in readers for c in e.source_columns))
        names = [f"{type(e).__name__}({', '.join(map(repr, e.source_columns))})" for e in readers]
        if data is None:
            if required:
                raise ValueError(
                    f"{', '.join(names)} read {columns} from the data the models ran on: pass data=... to report() (the "
                    "frame of the run; a Workflow passes its data pipeline's)."
                )
            return
        missing = [c for c in columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"{', '.join(names)} read the column(s) {missing}, which the data doesn't have (it has {len(data.columns)} "
                "columns). Fix the column name or add it to the data; nothing was fitted."
            )

    def _check_benchmarks(self) -> None:
        """A mistyped benchmark would only show as empty columns, after every model has run."""
        names = [m.name for m in [*self.models, *self.ensembles]]
        for evaluator in self.evaluators:
            if isinstance(evaluator, DMEvaluator) and evaluator.benchmark not in names:
                raise ValueError(f"DMEvaluator: unknown benchmark {evaluator.benchmark!r}; models: {names}")

    @staticmethod
    def _check_predictors_can_be_saved(component: Any) -> None:
        """A model built with callable predictors keeps ``predictors == []`` and the function privately, so a plain
        dump would write an empty list: the reloaded pipeline would be a different study."""
        predictors = getattr(component, "predictors", None)
        if getattr(component, "_predictors_fn", None) is not None or callable(predictors):
            what = "its predictors are a function"
        elif isinstance(predictors, (list, tuple)) and any(callable(p) for p in predictors):
            what = "its predictors contain a function"
        else:
            return
        raise TypeError(
            f"Cannot save model {getattr(component, 'name', type(component).__name__)!r} "
            f"({type(component).__name__}): {what}, and callable predictors can't be saved to YAML yet. "
            "List the predictors explicitly instead: strings, with '{horizon}' where a column depends on the horizon. "
            "A function of `ctx` at the top level of a module can be saved, by its import path."
        )

    def _serialize_component(self, component: Any, omit: Sequence[str] = ()) -> Dict[str, Any]:
        """A component as `{class, params}`: its public attributes (but `omit`), each through `_serialize_param`."""
        class_name = type(component).__name__
        self._check_predictors_can_be_saved(component)
        label = f"{class_name}({component.name!r})" if isinstance(component, BaseModel) else class_name
        params = {
            key: self._serialize_param(component, key, value, f"{label}.{key}")
            for key, value in getattr(component, "__dict__", {}).items()
            if not key.startswith("_") and key not in omit
        }
        if getattr(component, "_ctx_fn", None) is not None:
            params["predictors"] = {"function": importable_path(component._ctx_fn, label)}
        if isinstance(component, BaseModel):
            for key, default in component._WRITTEN_WHEN_SET.items():
                if key in params and params[key] == default:
                    del params[key]  # written only when set, so files saved before it existed don't move
        if isinstance(component, Ensemble):  # `AverageEnsemble.chosen_through` alike
            for key, default in getattr(type(component), "_WRITTEN_WHEN_SET", {}).items():
                if key in params and params[key] == default:
                    del params[key]
        out = {"class": class_name, "params": params}
        search = getattr(component, "_search", None)
        if isinstance(component, BaseModel) and isinstance(search, dict):
            # Where a search chose the model (`tune.SearchResult.best`): no setting of it, but what a run reads to refuse a test
            # on the days it was chosen on and to show its row in `report.choices()`, so a Workflow or an array task rebuilding
            # the model from YAML has it too. Written only for such a model.
            out["search"] = json.loads(json.dumps(search))
        return out

    def _serialize_param(self, owner: Any, key: str, value: Any, where: str) -> Any:
        """One parameter `key` of the component `owner` as YAML, the one place a parameter's kind is decided: a model inside it as
        `{class, params}` where its class lists `key` in `_NESTED_MODELS` (`ResidualModel`'s base and learner,
        `PooledModel`'s model; what `_load_component` rebuilds), less what its `_NESTED_OMIT` leaves out of that model; a
        strategy inside an evaluator the same; a class under a key its class lists in `_CLASS_PARAMS` (`TorchModel`'s
        `module`) by its import path (`class_path`, which raises for one defined in `__main__` or a function, which a load
        couldn't import; the component takes the path back); anything else a plain value (`to_yaml_value`, which raises for
        what YAML can't hold, a class among it). A model under a key the class doesn't list raises: a load couldn't rebuild
        it."""
        if inspect.isclass(value) and key in getattr(type(owner), "_CLASS_PARAMS", ()):
            return class_path(value, where)
        if isinstance(value, (BaseModel, PooledModel)):
            if key not in getattr(type(owner), "_NESTED_MODELS", ()):
                raise TypeError(
                    f"Cannot save {where}: it is a model ({type(value).__name__}), and {type(owner).__name__} doesn't list "
                    f"{key!r} in its _NESTED_MODELS, so a load couldn't rebuild it"
                )
            return self._serialize_component(value, omit=getattr(type(owner), "_NESTED_OMIT", {}).get(key, ()))
        if type(value).__name__ in COMPONENT_REGISTRY["strategies"]:
            return self._serialize_component(value)
        return to_yaml_value(value, where)

    def _serialize_exporter(self, exporter: Exporter, base_dir: Optional[Path]) -> Dict[str, Any]:
        """An exporter as `{class, params}`, its file paths as `load` reads them from a file in `base_dir`."""
        out = self._serialize_component(exporter)
        out["params"] = written_paths(out["params"], getattr(exporter, "_yaml_refs", {}), base_dir)
        return out

    def to_dict(self, base_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """The pipeline's configuration as plain Python values (see `save`); an exporter's relative path is written relative to
        `base_dir`, the directory of the file it goes to, or as it is without one."""
        base = Path(base_dir) if base_dir is not None else None
        out = {
            "models": [self._serialize_component(m) for m in self.models],
            **({"ensembles": [self._serialize_component(e) for e in self.ensembles]} if self.ensembles else {}),
            "evaluators": [self._serialize_component(e) for e in self.evaluators],
            "exporters": [self._serialize_exporter(e, base) for e in self.exporters],
        }
        if self.information_set is not None:
            out["information_set"] = self.information_set.to_dict()
        if self._availability is not None:  # what was asked for; left out, a load takes the default again
            out["availability"] = self._availability
        # Written only when given, so a file without it takes the default, as one saved before.
        if self._engine is not None:
            out["engine"] = self._engine
        if self.checks is not None:  # written only when set
            out["checks"] = self._serialize_component(self.checks)
        return out

    def save(self, path: Union[str, Path]) -> None:
        """Write the configuration to YAML. An exporter's relative path is written relative to the file's directory, from which
        `load` reads it, so the reloaded pipeline writes where this one does."""
        path = Path(path)
        # The text is built before the file is opened: a pipeline that can't be saved must not truncate it.
        path.write_text(dump_yaml(self.to_dict(base_dir=path.parent)))
        logger.info(f"Pipeline: Saved configuration to {path}")

    @classmethod
    def _load_component(
        cls, component_type: str, config: Dict[str, Any], base_dir: Optional[Union[str, Path]] = None
    ) -> Any:
        """Build one component. With `base_dir`, the YAML's directory, an exporter's file paths are read from it (`read_paths`)."""
        class_name = config["class"]
        params = dict(config.get("params") or {})
        if class_name not in COMPONENT_REGISTRY[component_type]:
            kind = "strategy" if component_type == "strategies" else component_type[:-1]
            raise ValueError(f"Unknown {kind}: {class_name}")
        if component_type == "evaluators" and isinstance(params.get("strategy"), dict):
            params["strategy"] = cls._load_component("strategies", params["strategy"])
        if component_type == "models" and isinstance(params.get("predictors"), dict):
            params["predictors"] = cls._load_predictor_function(class_name, params["predictors"])
        module = importlib.import_module(COMPONENT_REGISTRY[component_type][class_name])
        component_class = getattr(module, class_name)
        # A model inside a model (`PooledModel`'s model, `ResidualModel`'s base and learner), saved as {class, params}; a name
        # stays a name.
        for key in getattr(component_class, "_NESTED_MODELS", ()):
            if isinstance(params.get(key), dict):
                params[key] = cls._load_component("models", params[key])
        refs = {}
        if component_type == "exporters" and base_dir is not None:
            params, refs = read_paths(params, base_dir)
        component = component_class(**params)
        if refs:
            component._yaml_refs = refs  # what `_serialize_exporter` writes back
        if component_type == "models" and isinstance(config.get("search"), dict):
            component._search = dict(config["search"])  # where a search chose it (`_serialize_component`)
        return component

    @staticmethod
    def _load_predictor_function(class_name: str, saved: Dict[str, Any]) -> Callable:
        if set(saved) != {"function"}:
            raise ValueError(f"{class_name}: predictors must be a list or {{function: 'module:name'}}, got {saved}")
        return load_function(saved["function"])

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ModelPipeline":
        """The pipeline a YAML file describes. A null section is an empty one, an unknown key raises `ValueError`, and an exporter's
        relative path is relative to the file's directory."""
        path = Path(path)
        config = read_mapping(path, "ModelPipeline")
        check_keys(config, PIPELINE_KEYS, "ModelPipeline")
        info = config.get("information_set")
        pipeline = cls(
            information_set=InformationSet.from_dict(info) if info else None,
            availability=config.get("availability"),
            engine=engine_from_yaml(config.get("engine")),  # `engine: on` unquoted reads as True; none: the default
            checks=cls._load_component("checks", config["checks"]) if config.get("checks") else None,
        )
        for c in config.get("models") or []:
            pipeline.add_model(cls._load_component("models", c))
        for c in config.get("ensembles") or []:
            pipeline.add_ensemble(cls._load_component("ensembles", c))
        for c in config.get("evaluators") or []:
            pipeline.add_evaluator(cls._load_component("evaluators", c))
        for c in config.get("exporters") or []:
            pipeline.add_exporter(cls._load_component("exporters", c, base_dir=path.parent))
        logger.info(f"Pipeline: Loaded configuration from {path}")
        return pipeline
