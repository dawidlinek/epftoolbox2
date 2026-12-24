"""A fingerprint written next to each results JSONL (roadmap item 7).

`BaseModel.run(save_to=...)` writes a `Manifest` beside the JSONL file it resumes from. On the next run
into the same directory, the new run's manifest is compared to the stored one: if a field that defines
what a forecast *is* (predictors, their per-(period, horizon) order, target, horizon, freq, training
window, model class and hyperparameters, and the data actually used, including its time zone) has
changed, resuming would silently mix forecasts made under two different configurations. That raises
`ManifestMismatchError` unless the caller explicitly accepts it (`allow_manifest_mismatch=True`).

The information-set settings and the `availability` level are recorded (for provenance) but never compared: they gate
which predictors are allowed before fitting, and don't themselves change what a fitted model predicts. Changing only the
level between two runs therefore resumes. At the levels "warn" and "raise" the manifest also holds the listing of inputs
known after the issue time (`epftoolbox2.results.availability`), which is how a report built later can show it; level
"none" adds nothing, and leaves in place what an earlier run wrote.

Provenance fields (package version, git SHA, timestamps) are recorded but never compared: a version bump
or a new commit does not by itself invalidate a results directory.

A predictor function of `ctx` has no list per (period, horizon) to hash: which list a forecast uses depends on its day.
Its manifest records the function (import path, fingerprint of its source and of the information set it answers
through) and every distinct list by hash, and each record carries its list's hash. Resuming compares what matters
directly (`check_stored_lists`): the list and binary-column mask a fresh run would give each stored forecast. So editing
a comment or an unrelated availability rule resumes, with a note, and a change the source can't show (a list defined next
to the function) doesn't.

A list with `train_on="matching"` trains on the past days for which the function returned it, and that set can change with no
change to the list a forecast uses. So its records also carry `matching_days`, a hash of that set, compared the same way.

A directory with results but no manifest is not a mismatch. By default it is accepted with a warning and
a manifest is written for it. Pass `require_manifest=True` for the stricter behaviour of refusing those too.

A run with validation (`epftoolbox2.results.windows`) adds `windows`, the digests of its fixed lists' binary-column masks
(`binary_masks`; a predictor function's stay with each list, a test mask under the key a plain run gives it) and `actuals`,
a hash of the target up to the last day a stored `actual` reads. A plain run's manifest has none of them, except the
`binary_masks` of fixed lists where a column with no value on the first day was read on a later day and that changed a mask:
results without them were scaled before that rule, and `unrecorded_masks` refuses to resume them. Such a run may
cover another span than the results it resumes, so that validation can come first and test later: what is compared then is
the data the stored forecasts read, up to the end of the span they cover, and its manifest grows to cover both. Resuming
also compares each stored key's window and mask to what a fresh run would give it (`check_stored_lists`). A window this run
doesn't name stays recorded, like the records it holds.

Every run also records `column_hashes`, a hash of each column it reads (its predictors, the target, and what a predictor
function reads through `ctx`) on its own, with numbers as float64, and `frame_hash`, a hash of the whole frame, both over the
rows `data_columns_hash` covers. They are never compared on resume, so a change in a column a run doesn't read still resumes.
They are for what can't be seen from one model's results: two models averaged by an ensemble must have read one thing, whatever
columns each of them took (`epftoolbox2.ensembles._compute`). Manifests written before them load, and simply don't have them.

All these hashes describe the frame of the last run, so after a resume they speak for the stored forecasts only because resuming
compared them. Where nothing compared them, on an override that accepted other data or for results with no manifest, the manifest
records `data_unverified: true`, and keeps it across later resumes. It is written on those paths alone.

A run that skipped forecasts records how many per window and reason (`skipped`, `record_skips`), which is how a report merged from
the files can tell `no_matching_days` or `fit_error` from a task that crashed. A run with no skips has no such key. Each run replaces
the counts of the windows it names, since a resume tries the skipped tasks again. They are written after the run, and never compared.

How a forecast's training rows are chosen is compared too (`training_cut`). Rows were once chosen by counting them, which left a
mislabelled record on a spring switch day and a look-ahead on the days after an autumn switch, and a resume would keep those
records in the file and read them. So a manifest without this field, written before rows were chosen by date, is refused. A model
with `newest_target="published"` adds that, the target's rule (without its note) and the issue time and zone: the information set
is not compared, but these decide which targets train, so changing one refuses a resume, and changing only the level doesn't.
A model that reads history (`models._history`) adds every series' rule, the issue time and zone (`training_cut["history"]`), which
decide where its contexts end, whatever its newest target, and `history_ahead`, a hash of its known-ahead series up to `test_end`
plus the largest horizon: the last issue day's forecasts read them to the end of its target day, after `test_end`.
Results that may still hold such records, accepted over that refusal with `allow_manifest_mismatch=True` or resumed with no
manifest at all, get `{"rows": "dates", "stored": "unverified"}`, which every later resume keeps and which compares equal to the
plain one: `ModelPipeline.report()` warns about them every time. Records of a slot the clock doesn't have are left out of every
table and count wherever the zone is known (`ModelResultRef.iter_records`).

A run of some horizons only (`horizons=[1, 3, 7]`) records them as `horizons`, compared, next to `horizon`, its largest. A run of
every horizon from 1 to `horizon` has no such key, so its manifest is what it was before the field existed, and a resume with
another list refuses: the file would hold forecasts of horizons no run plans, or lack ones it does.

A run that issues on some weekdays only (`issue_days=["friday"]`) records their names as `issue_days`, compared, and only then: a
run of every day has no such key. A resume with other weekdays refuses for the same reason as other horizons.

A run that reads an input with a vintage class (`Availability(vintage=...)`, such as the built-in rules of ENTSO-E series)
records the class of each input as `vintages` (`epftoolbox2.results.vintages`), never compared and left out of
`manifest_digest`: a class moves no forecast. A run whose inputs have none has no such key. A resume under the same information
set keeps the rows of inputs only the earlier run read, as their records stay in the file.

A model with a card (`models._cards.ModelCard`: a family whose fit needs an extra or weights) adds `card`, provenance with the
contamination verdict of each window, `runtime` (the version, and VCS commit, of each runtime package its card names, plus its
own settings such as the device type and threads per fit) and `weights` (each file's sha256, and where they were found). A change
of any runtime entry or of a weight file's hash refuses a resume (`allow_manifest_mismatch=True` overrides); where the weights
were found doesn't, as that differs between machines that hold the same files. A core model has none of the three keys, so its
manifests are as before.

A model of day or pooled units (`models._units`) adds `unit_kind` ("day" or "pooled") and `target_transform` ("per_period",
"pooled" or "none"), both compared: a change of either moves every forecast. A period model, every core model, has neither key.

A model that reads another pipeline's stored forecasts (`ForecastSource`, through `InformationSet.with_source_rules`) adds
`chained_inputs`: for each such column, its upstream's path, model, horizon, issue time and zone, data zone, `available` and
manifest digest, and `coverage`, the rows its fits read where a predictor built from it had no value. A resume compares the
model, horizon, issue time and zone, data zone and `available` of each (`chained_differences`): another upstream issue time can
leave the column's values as they were and still change when they were known. Another upstream digest only warns: a changed
upstream changes the column, which `data_columns_hash` refuses. A model that reads no such column has no key.

A daily run (`freq="1D"`) records `daily_stamp`, the time of day its rows are stamped at ("12:00"), provenance: a downstream
`ForecastSource` places each forecast there. Other runs have no key.

Resumed under another information set (other rules, or an earlier issue time), a run lists what the current rules say, and its
`availability` keeps the earlier rows under `stored_under_other_rules`: the file holds records those rules judged, and a
`ForecastSource` reading it treats the model as unchecked. A later issue time over an earlier listing that was empty at "warn" or
"raise" leaves no mark. Resumed over records of a run that listed nothing (level "none") on days this run doesn't judge, the mark
is `{"listing": [], "level": "none"}`. Every later resume keeps the mark; only fresh results lose it.

`package_version` and `git_sha` name the epftoolbox2 release and commit of the last run that added a forecast. Where the file's
forecasts were made with more than one, `version_history` lists each, in the order first used, and every run into the file warns
(`warn_about_versions`). Never compared: a version bump alone doesn't invalidate a results directory. It is on file before a
run's first forecast, so a killed run leaves its release there, and a run that added none takes it back (`settle_versions`).

An ensemble's file has a manifest of its own shape (`"kind": "ensemble"`, written by `epftoolbox2.ensembles._compute`). It says
which results it was computed from and is never compared, as the file is recomputed from them every time. No model may
resume into it.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import warnings
from dataclasses import dataclass, fields
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._clock import current_clock
from .._date_utils import daily_anchor, fmt_minutes, zone_name
from ..models._calendar import issue_day_names, mask_members, resolve_issue_days
from ..models._cards import manifest_fields, version_text, window_starts
from ..models._nested import nested_models
from ..logging import get_logger
from ._manifest_file import read_manifest, write_manifest
from .availability import LISTING_TIMES, merge_listings
from .store import MODE_LIVE, RECORD_SCHEMA, LiveDirectoryError, outside_stacklevel
from .vintages import merge_vintages
from .windows import TEST, RunWindows, mask_key

logger = get_logger(__name__)

SCHEMA_VERSION = 1

# `predictor_layout_hash` of a predictor function of `ctx`: it never equals the hash of fixed lists.
PREDICTOR_FUNCTION_LAYOUT = "predictor function: lists are compared per record"

# The `kind` of an ensemble's manifest.
ENSEMBLE_KIND = "ensemble"

# Who wrote a manifest and when, which says nothing about the results it describes. `kernels` is the backend of the LEAR
# kernels (`models._lars._kernels`), or the backends, whose two agree within 1e-9, not to the bit: a mixed file warns on resume.
# `record_schema` is the version of the records the writing run appended (`results.store.RECORD_SCHEMA`): 2 from D4's keys on,
# absent before them; a file can mix them, and reads as one.
_PROVENANCE_FIELDS = ("package_version", "git_sha", "created_at", "updated_at", "kernels", "record_schema")
# `save_format` is "parquet" for results in a Parquet directory (no key for JSONL); a run in the other format is refused before
# the manifest is read (`results.store.check_no_other_format`), and `epf results convert` rewrites it.
_PROVENANCE_FIELDS += ("save_format",)
# `engine`: what an engine group's fits from shared statistics did in the last run that fitted any (`record_engine`): how many,
# how many went back to the model path and why, and how far out the issue rows were. Says nothing about the configuration.
_PROVENANCE_FIELDS += ("engine",)
# `engine_check`: with `engine="check"`, how a sample of those fits compared with the model path on the same values (fits,
# the largest absolute and relative gaps of their forecasts, how many chose another kink or penalty), in the same last run.
_PROVENANCE_FIELDS += ("engine_check",)
# `stack_check`: with `TORCH_STACKS=check`, how a sample of a torch model's calls trained in a stack with other models compared
# with the same calls trained alone (calls, how many differed, how many raised alone and weren't compared, the largest
# absolute difference), in the last such run.
_PROVENANCE_FIELDS += ("stack_check",)
# `fine_tunes`: a foundation model's fine-tunes (`models.foundation`): the key its checkpoints in `<name>.fits/` are stored
# under (what `prune_fine_tunes` keeps), how many the last run ran and loaded, and each anchor's windows, kept and dropped by
# reason, merged over the runs of the results file.
_PROVENANCE_FIELDS += ("fine_tunes",)
# `pool_start`: the start methods of the worker pools the file's records were made under, in the order the runs first used
# them, where any wasn't the platform's way: "spawn: CUDA was initialised ..." where pools fork (`models._worker.pool_start`'s
# safety net), and "fork" for the runs before or after it that forked. Carried over on resume.
_PROVENANCE_FIELDS += ("pool_start",)
# `gpu_host`: where a foundation model's backend ran in the spawned GPU host process (`models._device_worker`), what the last
# such run ran with there: {"start": "spawn", "threads": the torch threads it really used, "torch_flags": this process's
# process-wide torch flags it was given}.
_PROVENANCE_FIELDS += ("gpu_host",)
# `card`: a carded family's licence, corpus, runtime pins and weights reference, with the contamination verdict of each window
# (`models._cards.manifest_fields`): what the model is under, which a new release may reword without changing a forecast.
_PROVENANCE_FIELDS += ("card",)
# `weights_history`: every set of weight file hashes a results file's forecasts were made with, in the order first used, once a
# resume accepted other weights (`allow_manifest_mismatch=True`); a resume warns while the file mixes them (`_weights_on_file`).
_PROVENANCE_FIELDS += ("weights_history",)
# `residual_base`: a `ResidualModel`'s base's card, runtime and weights, with its first issue day (the warm-up's), for
# `report.provenance()`; the base's own manifest compares them, and this one's `residual` field its configuration.
_PROVENANCE_FIELDS += ("residual_base",)
# `daily_stamp`: a daily run's row time ("12:00"), where a downstream `ForecastSource` places its forecasts; the frame's hash
# (`data_columns_hash`, of the instants) already refuses a resume on rows stamped elsewhere.
_PROVENANCE_FIELDS += ("daily_stamp",)
# `search`: a model of `tune.SearchResult.best()`: the search it came from (its name and saved file, the trial, its rank, the
# number of candidates, the rung, validation period and validation MAE it was chosen on), for `report.choices()`. The model's
# settings are the compared fields; where they were chosen says nothing about the forecasts.
_PROVENANCE_FIELDS += ("search",)
# `nested_search`: `search` of each model of a search this model holds (a `ResidualModel`'s base or learner) or whose stored
# forecasts it reads (`ForecastSource`), by its path.
_PROVENANCE_FIELDS += ("nested_search",)
# `version_history`: every epftoolbox2 release and git SHA ({"package_version", "git_sha"}) a results file's forecasts were made
# with, in the order first used, once a resume added forecasts under another (`_versions_on_file`), which then warns;
# `package_version` and `git_sha` are the last run's that added any. Provenance, not compared: a release may change forecasts, and
# a resume under another one is allowed, so the manifest must say the file mixes them.
_PROVENANCE_FIELDS += ("version_history",)
# `scikit_learn`: the scikit-learn release a core model that fits with it (OLS, Ridge, LassoCV: `BaseModel._uses_scikit_learn`)
# ran on, or the releases in the order first used once a resume ran on another (`_scikit_learn_on_file`), which then warns.
# Provenance, not compared: every manifest written before has none, and the lock holds two releases since `[patchtst-fm]`
# resolves apart (1.7.2 there).
_PROVENANCE_FIELDS += ("scikit_learn",)

# Compared to decide whether an existing manifest is compatible with the current run. Order is the
# order differences are reported in.
_COMPARED_FIELDS = (
    "model_class",
    "predictor_layout_hash",
    "target",
    "horizon",
    "horizons",
    "issue_days",
    "freq",
    "training_window",
    "model_params",
    "data_columns_hash",
    "data_timezone",
    "training_cut",
)
# False for results written with `save_coefficients=False` (no key otherwise): a resume with the other setting would mix records
# with and without coefficients, and an empty list can't be told from a training window list's.
_COMPARED_FIELDS += ("save_coefficients",)
# The numeric path of the fits, `models._engine_worker.ENGINE_FIT_PATH` ("engine-2"; "engine-1" before OLS's refinement step)
# for an engine group's fits from shared statistics, no key for the model path: the two agree within the engine's tolerances,
# not to the bit, so one file never mixes them, nor two engine paths.
_COMPARED_FIELDS += ("fit_path",)
# A `PooledModel`'s zone (`models._pooled`): the zones of the fit in stack order, `over`, `zone_feature`, `missing` and the other zones'
# data hashes, since another zone's data moves this zone's forecasts. None (and no key) for a model fitted on one zone's rows.
_COMPARED_FIELDS += ("pooled",)
# A carded family's runtime (the version and VCS commit of each package its card names, and its own settings: device type,
# dtype, threads per fit, ...) and its weights (each file's sha256; where they were found is recorded, not compared): either can
# move every forecast (t0 0.5.0 against its git head moved single hours by up to 161 EUR/MWh). No key for a core model.
_COMPARED_FIELDS += ("runtime", "weights")
# What one fit of a model of day or pooled units holds (`models._units`): `unit_kind` "day" or "pooled", and how its targets
# are transformed, "per_period", "pooled" or "none"; no key for a period model. Either changes every forecast.
_COMPARED_FIELDS += ("unit_kind", "target_transform")
# A `ResidualModel` (`models.residual`): the hash of its base's configuration as the base's own manifest records it
# (`base_manifest`), since the base's forecasts are the learner's inputs and targets; None (and no key) for any other model.
_COMPARED_FIELDS += ("residual",)
# A model that reads history (`models._history`): [{"through", "columns", "hash"}], what its forecasts of the last issue days read
# after `test_end`: its known-ahead series up to `test_end` plus the largest horizon, and its target and past series up to the
# target's cut where a late issue time puts it after `test_end`; None (and no key) for any other model. With windows it is
# compared on the data the stored forecasts read, as `actuals` is.
_COMPARED_FIELDS += ("history_ahead",)
# Step 8f's checks before export (`ModelPipeline(checks=...)`, `ForecastChecks.to_dict()`): a day failing them has `check_failed`
# skip records in place of its forecasts, so a resume under other checks would mix days kept by two rules. None (and no key)
# without checks.
_COMPARED_FIELDS += ("checks",)
# Compared fields a configuration digest holds only when set, so that the digest of every manifest written before them (a
# `ResidualModel`'s `residual` field records its base's) doesn't move.
_DIGESTED_WHEN_SET = ("history_ahead", "checks")

# How a run chooses a forecast's training rows: `Manifest.training_cut`.
TRAINING_CUT_BY_DATE = {"rows": "dates"}
# The same, for results that may hold records written another way: see the module docstring.
TRAINING_CUT_UNVERIFIED = {**TRAINING_CUT_BY_DATE, "stored": "unverified"}


def _cut_rule(cut: Optional[Dict[str, Any]], skip: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """How a run chooses rows, without what is known of the records stored: what a resume compares. `skip` names parts to leave
    out, as `"training_cut.<part>"` (`LIVE_UNCOMPARED`)."""
    if cut is None:
        return None
    return {key: value for key, value in cut.items() if key != "stored" and f"training_cut.{key}" not in skip}


def _rows_by_date(cut: Optional[Dict[str, Any]]) -> bool:
    """Whether a manifest's `training_cut` vouches for every record in its file: rows chosen by date, and nothing stored that
    was accepted without it. A model with `newest_target="published"` adds what its newest target is read from."""
    return cut is not None and cut.get("rows") == TRAINING_CUT_BY_DATE["rows"] and "stored" not in cut


_OLD_RESULTS_NOTE = (
    ". These results were made before training rows were chosen by date, so they may hold a look-ahead on the days after an "
    "autumn switch and a mislabelled forecast on a spring one, which a resume would keep in the file"
)


def mask_rule_note(theirs: Optional[Dict[str, Any]], mine: Optional[Dict[str, Any]]) -> str:
    """Why two `training_cut`s whose `binary_mask` differs disagree, for a mismatch message: results without one (and without
    `refit`) read their binary-column masks on the test's first day, which `binary_mask=None` did up to 2.3 and
    `binary_mask="first_day"` does now. Empty where the rule isn't what differs."""
    theirs, mine = theirs or {}, mine or {}
    if theirs.get("binary_mask") == mine.get("binary_mask") or any(
        cut.get("refit") is not None for cut in (theirs, mine)
    ):
        return ""
    if theirs.get("binary_mask") is None:
        return (
            ". The existing results read each forecast's binary-column mask on the first day of its test (binary_mask=None "
            "up to 2.3, or 'first_day'), and this run reads it from each fit's own rows (binary_mask=None, the default "
            "now, or 'fit'). Pass binary_mask='first_day' to resume them as they were written, or use a new save_dir"
        )
    return (
        ". The existing results read each fit's binary-column mask from its own rows (binary_mask=None or 'fit'), and this "
        "run reads it on the first day of its test (binary_mask='first_day'). Leave binary_mask None to resume them"
    )


class ManifestMismatchError(ValueError):
    """An existing results directory was produced with a different configuration than this run."""


def _session_module_note(theirs: Any, mine: Any) -> str:
    """Why a network whose class has no module file refuses a resume (`models.torch_model.SESSION` hashes), or ""."""
    hashes = [params.get("module_hash") if isinstance(params, dict) else None for params in (theirs, mine)]
    if hashes[0] == hashes[1] or not any(isinstance(h, str) and h.startswith("session-") for h in hashes):
        return ""
    return (
        " (the network's class has no module file, as in a notebook, so its runs resume only in the same session with the "
        "same, unchanged class object: a cell run again, a class changed in place or a restart makes it another class to a "
        "resume. Define the network in a module file to resume across sessions; pass allow_manifest_mismatch=True only if you "
        "know the class is unchanged)"
    )


def _mlp_daily_scaler_note(model_class: Any, theirs: Any, mine: Any) -> str:
    """Why an `MLPDailyModel` of the default scaler refuses results written with standardised inputs, the default up to 2.3,
    or ""."""
    scalers = [params.get("scaler") if isinstance(params, dict) else None for params in (theirs, mine)]
    if model_class != "MLPDailyModel" or scalers[0] != "standard" or scalers[1] in (None, "standard"):
        return ""
    return (
        ". MLPDailyModel's inputs go through Lago's Invariant by default now; up to 2.3 they were standardised, as these "
        "results are. Pass scaler='standard' to resume them as they were written, or use a new save_dir"
    )


# Entries of a carded family's `runtime` recorded but never compared: a resume where one differs warns. The device's model
# (`models._torch.runtime.device_name`): bits are not known to hold across GPU models, nor known to differ across CPUs whose
# kernels (`cpu_capability`, compared) are the same.
RUNTIME_WARN_ONLY = ("device_name",)


def _runtime_differences(name: str, theirs: Optional[Dict[str, Any]], mine: Optional[Dict[str, Any]]) -> List[str]:
    """The entries of a carded family's `runtime` or `weights` that differ, one line each (`runtime.packages.torch: ...`). Only
    the weights' file hashes count: where the files were found (`ref`) differs between machines with the same files. A
    `RUNTIME_WARN_ONLY` entry of `runtime` that differs warns instead."""
    if name == "runtime" and isinstance(theirs, dict) and isinstance(mine, dict):
        for key in RUNTIME_WARN_ONLY:
            if key in theirs and key in mine and theirs[key] != mine[key]:
                warnings.warn(
                    f"runtime.{key}: the results were made on {theirs[key]!r} and this run is on {mine[key]!r}; the same "
                    "settings are not known to give the same bits on another device model",
                    UserWarning,
                    stacklevel=4,
                )
        theirs = {key: value for key, value in theirs.items() if key not in RUNTIME_WARN_ONLY}
        mine = {key: value for key, value in mine.items() if key not in RUNTIME_WARN_ONLY}
    if name == "weights":
        refs = f" (weights {None if theirs is None else theirs.get('ref')!r} vs {None if mine is None else mine.get('ref')!r})"
        theirs = None if theirs is None else {"files": theirs.get("files")}
        mine = None if mine is None else {"files": mine.get("files")}
    else:
        refs = ""
    if theirs == mine:
        return []
    if not isinstance(theirs, dict) or not isinstance(mine, dict):
        return [f"{name}: {theirs!r} (existing results) vs {mine!r} (this run){refs}"]
    out = []
    for key in sorted(set(theirs) | set(mine)):
        if isinstance(theirs.get(key), dict) and isinstance(mine.get(key), dict):
            out.extend(line + refs for line in _runtime_differences(f"{name}.{key}", theirs[key], mine[key]))
        elif theirs.get(key) != mine.get(key):
            out.append(f"{name}.{key}: {theirs.get(key)!r} (existing results) vs {mine.get(key)!r} (this run){refs}")
    return out


# What `stored_actual` gives for an issue day after the frame's last day: nothing to compare a stored `actual` with.
PAST_THE_FRAME = object()


class PlannedForecast(NamedTuple):
    """What a fresh run would give a stored forecast's key (`check_stored_lists`)."""

    list_hash: Optional[str]  # None for fixed lists
    mask_digest: Optional[str]  # None with `refit`: a unit reads its mask from its own rows
    mask_key: str  # where a manifest keeps the digest
    window: Optional[str] = None  # None in a plain run: the record says nothing about it
    matching_days: Optional[str] = None  # a matching list's: a hash of the days it trains on
    refit_anchor: Optional[str] = None  # with `refit`: the date of the fit the forecast uses
    # A model with a list of training windows: (mask key, digest) of each member's mask, in place of `mask_digest`.
    member_masks: Tuple[Tuple[str, str], ...] = ()


@dataclass
class Manifest:
    """Everything that defines a forecast, plus provenance. See module docstring for what is compared."""

    model_class: str
    predictors: List[str]
    predictor_layout_hash: str
    target: str
    horizon: int
    freq: str
    # An int, "expanding", or a list of them (`models._calendar.resolve_training_window`), as the model holds it.
    training_window: Union[int, str, List[Union[int, str]]]
    model_params: Dict[str, Any]
    data_columns_hash: str
    data_timezone: str
    information_set: Optional[Dict[str, Any]]
    test_start: str
    test_end: str
    package_version: str
    git_sha: Optional[str]
    created_at: str
    updated_at: str
    schema_version: int = SCHEMA_VERSION
    # Every {"package_version", "git_sha"} the file's forecasts were made with, in the order first used, once there are two or
    # more (a resume under another release or commit); None (and no key) while there is one. Provenance: never compared, and a
    # resume warns while the file mixes them (`warn_about_versions`).
    version_history: Optional[List[Dict[str, Optional[str]]]] = None
    # A predictor function of `ctx`: {"path", "fingerprint"} and one entry per distinct list (`PredictorPlan.describe`).
    predictor_function: Optional[Dict[str, str]] = None
    predictor_lists: Optional[List[Dict[str, Any]]] = None
    # {"level": "warn" or "raise", "times": "instants", "listing": rows of `results.availability.listing_rows`}; None at
    # level "none". Without "times" the rows were listed on the wall clock (see `results.availability.LISTING_TIMES`).
    availability: Optional[Dict[str, Any]] = None
    # A run with validation: `RunWindows.to_dict()`, the masks of fixed lists by `mask_key`, and
    # {"through": day, "hash": ...}, the target up to the last day a stored `actual` reads.
    windows: Optional[Dict[str, Any]] = None
    binary_masks: Optional[Dict[str, str]] = None
    actuals: Optional[Dict[str, str]] = None
    # Through `test_end`: each column this run read on its own, and the whole frame. Recorded, never compared on resume.
    column_hashes: Optional[Dict[str, str]] = None
    frame_hash: Optional[str] = None
    # True if the stored forecasts may come from another frame than the hashes above describe: see the module docstring.
    data_unverified: Optional[bool] = None
    # Window -> skip reason -> how many forecasts the last run naming that window skipped, a plain run's as "test"; recorded, never
    # compared, and absent with nothing skipped.
    skipped: Optional[Dict[str, Dict[str, int]]] = None
    # How the training rows were chosen. None in a manifest older than the field: see the module docstring.
    training_cut: Optional[Dict[str, Any]] = None
    # The horizons planned, when they aren't every one from 1 to `horizon`; None (and no key) when they are.
    horizons: Optional[List[int]] = None
    # The weekdays issued on, by name, when they aren't all seven; None (and no key) for every day.
    issue_days: Optional[List[str]] = None
    # Each input's vintage class (`results.vintages.vintage_rows`); None (and no key) when no input has one. Never compared.
    vintages: Optional[List[Dict[str, Any]]] = None
    # The backend of the LEAR kernels the model fitted with ("numpy" or "numba"), or the list of them in the order first used once
    # a resume ran on another; None (and no key) for a model without them. Provenance: never compared, and a resume warns while
    # the file holds forecasts of another backend than its own.
    kernels: Optional[Union[str, List[str]]] = None
    # The scikit-learn release of a core model that fits with it (OLS, Ridge, LassoCV), or the list of them in the order first
    # used once a resume ran on another; None (and no key) for every other model. Provenance: never compared, and a resume warns
    # while the file holds forecasts of another release than its own.
    scikit_learn: Optional[Union[str, List[str]]] = None
    # The record schema of the records the last run wrote (`results.store.RECORD_SCHEMA`); None (and no key) before it.
    # Provenance: never compared.
    record_schema: Optional[int] = None
    # "parquet" for results in `<name>.parquet/`; None (and no key) for JSONL. Provenance, rewritten by `epf results convert`.
    save_format: Optional[str] = None
    # False for records written with `save_coefficients=False` (`coefficients: []`); None (and no key) with their coefficients.
    # Compared on resume.
    save_coefficients: Optional[bool] = None
    # `ENGINE_FIT_PATH` ("engine-2") for fits from shared statistics in an engine group (`ModelPipeline(engine="on")`), None
    # (and no key) for the model path. Compared on resume: switching refuses, as does "engine-1" (before OLS's refinement
    # step) against "engine-2" (`allow_manifest_mismatch=True` overrides).
    fit_path: Optional[str] = None
    # Provenance of the fits from shared statistics of the last run that made any (`models._engine_worker.EngineCounts`):
    # {"fits", "fallbacks": {reason: count}, "max_issue_z"}; None (and no key) otherwise. Never compared.
    engine: Optional[Dict[str, Any]] = None
    # With `engine="check"`, that run's sample of fits also run on the model path (`EngineCounts.check_dict`): {"fits",
    # "max_abs", "max_rel", "other_choice"}; None (and no key) otherwise. Never compared.
    engine_check: Optional[Dict[str, Any]] = None
    # With `TORCH_STACKS=check`, that run's sample of a torch model's stacked calls also trained alone
    # (`models._torch.groups`): {"calls", "differing", "failed", "max_abs"}; None (and no key) otherwise. Never compared.
    stack_check: Optional[Dict[str, Any]] = None
    # A foundation model's fine-tunes (`record_fine_tunes`): {"key", "fine_tuned", "loaded", "windows": {"<anchor>_h<h>":
    # {"candidates", "kept", "with_gaps", "dropped": {reason: n}}}}; None (and no key) otherwise. Never compared.
    fine_tunes: Optional[Dict[str, Any]] = None
    # The start methods of the pools the file's records were made under, where any wasn't the platform's
    # (`record_pool_start`); None (and no key) where every run's was. Never compared.
    pool_start: Optional[List[str]] = None
    # What a foundation model's last run in the GPU host process ran with there (`record_gpu_host`); None (and no key)
    # otherwise. Never compared.
    gpu_host: Optional[Dict[str, Any]] = None
    # A `PooledModel`'s zone: {"zones", "over", "zone_feature", "missing", "data": {other zone: its data_columns_hash}}; None (and
    # no key) otherwise. Compared on resume.
    pooled: Optional[Dict[str, Any]] = None
    # A carded family's card (`models._cards.ModelCard.record()` with "verdicts", the contamination verdict of each window);
    # None (and no key) for a core model. Provenance: never compared.
    card: Optional[Dict[str, Any]] = None
    # A carded family's {"packages": {distribution: version or "version@commit"}, **its `_runtime_fields()`}, and its weights
    # {"ref", "files": {file: sha256}, "reference"}; None (and no key) for a core model or a family without weights. Compared on
    # resume: every runtime entry, and the weights' file hashes.
    runtime: Optional[Dict[str, Any]] = None
    weights: Optional[Dict[str, Any]] = None
    # Every set of weight file hashes ({file: sha256}) the file's forecasts were made with, once there are two or more (a resume
    # over other weights, allowed); None (and no key) while there is one. Provenance: never compared, and a resume warns.
    weights_history: Optional[List[Dict[str, str]]] = None
    # A model of day or pooled units (`models._units`): "day" or "pooled", and its targets' transform, "per_period" (each period's
    # own Invariant), "pooled" (one over every row) or "none" (the raw target); None (and no key) for a period model. Compared on
    # resume.
    unit_kind: Optional[str] = None
    target_transform: Optional[str] = None
    # A `ResidualModel`: {"base_manifest": the hash of its base's configuration (`configuration_digest` of the base's own
    # manifest)}, or {} for a run of a base held in memory; None (and no key) for any other model. Compared on resume.
    residual: Optional[Dict[str, Any]] = None
    # A `ResidualModel` whose base has a card: {"card", "runtime", "weights", "first_issue_day"}; None (and no key) otherwise.
    # Provenance: never compared.
    residual_base: Optional[Dict[str, Any]] = None
    # A model that reads history: [{"through": day, "columns", "hash"}] of what it reads after `test_end`; None (and no key)
    # otherwise.
    history_ahead: Optional[List[Dict[str, Any]]] = None
    # A model reading another pipeline's stored forecasts: column -> its upstream (`ChainedInput.record()`) and "coverage"; None
    # (and no key) otherwise. Its identity is compared on resume (`chained_differences`), its digest warns.
    chained_inputs: Optional[Dict[str, Dict[str, Any]]] = None
    # A daily run's row time, "HH:MM"; None (and no key) at any other freq. Provenance.
    daily_stamp: Optional[str] = None
    # A model of `tune.SearchResult.best()`: where it was chosen (`_search`); None (and no key) otherwise. Provenance.
    search: Optional[Dict[str, Any]] = None
    # The models of `tune.SearchResult.best()` this model holds (`models._nested.nested_models`: a `ResidualModel`'s base or
    # learner) or whose stored forecasts it reads (`models._chained`: "chained.{column}"): path ("base", "learner") -> where it
    # was chosen; None (and no key) when there is none. Provenance.
    nested_search: Optional[Dict[str, Dict[str, Any]]] = None
    # "live" for a model of a live directory (`check_and_write_live`); None (and no key) for a backtest's. Not one of
    # the compared fields, so no configuration digest moves: a backtest run refuses a live manifest, and a live call a
    # backtest's, whatever else they hold.
    mode: Optional[str] = None
    # The checks before export a run applied (step 8f, `ForecastChecks.to_dict()`); None (and no key) without them. Compared on
    # resume.
    checks: Optional[Dict[str, Any]] = None

    def differences(self, existing: "Manifest", skip: Sequence[str] = ()) -> List[str]:
        """Human-readable list of compared fields that disagree with `existing`; empty if compatible."""
        out = []
        for name in _COMPARED_FIELDS:
            if name in skip:
                continue
            mine, theirs = getattr(self, name), getattr(existing, name)
            if name in ("runtime", "weights"):
                out.extend(_runtime_differences(name, theirs, mine))
                continue
            if name == "training_cut":
                mine, theirs = _cut_rule(mine, skip), _cut_rule(theirs, skip)
            if mine != theirs:
                note = _OLD_RESULTS_NOTE if name == "training_cut" and theirs is None else ""
                if name == "training_cut" and theirs is not None:
                    note = mask_rule_note(theirs, mine)
                if name == "save_coefficients":
                    note = " (None: records with their coefficients; False: written with save_coefficients=False)"
                if name == "model_params":
                    note = _session_module_note(theirs, mine) or _mlp_daily_scaler_note(self.model_class, theirs, mine)
                if name == "fit_path":
                    note = (
                        " (None: the model path, engine off or a model the engine fits on it; 'engine-2': fits from shared "
                        "statistics, ModelPipeline(engine='on'), 'engine-1' the same before OLS's refinement step, which "
                        "moved OLS's numbers alone; they agree within the engine's tolerances, not to the bit)"
                    )
                out.append(f"{name}: {theirs!r} (existing results) vs {mine!r} (this run){note}")
        return out

    # What `settle_versions` puts back when a resume under another release adds no forecast; no field, so never written.
    _earlier_versions = None

    def to_dict(self) -> Dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.predictor_function is None:  # fixed lists: nothing to record
            del out["predictor_function"], out["predictor_lists"]
        if self.availability is None:  # level "none": nothing to record
            del out["availability"]
        for name in ("windows", "binary_masks", "actuals"):  # a plain run: nothing to record
            if out[name] is None:
                del out[name]
        for name in ("column_hashes", "frame_hash"):  # a manifest older than them, or a frame that can't be hashed
            if out[name] is None:
                del out[name]
        if out["data_unverified"] is None:  # the usual case: resuming compared what the stored forecasts read
            del out["data_unverified"]
        if out["skipped"] is None:  # nothing skipped
            del out["skipped"]
        if out["training_cut"] is None:  # a manifest older than it
            del out["training_cut"]
        if out["horizons"] is None:  # every horizon from 1 to `horizon`
            del out["horizons"]
        if out["issue_days"] is None:  # every day
            del out["issue_days"]
        if out["vintages"] is None:  # no input with a class
            del out["vintages"]
        if out["kernels"] is None:  # a model that fits with no LEAR kernel
            del out["kernels"]
        if out["scikit_learn"] is None:  # a model that doesn't fit with scikit-learn, or one with a card (its runtime)
            del out["scikit_learn"]
        if out["record_schema"] is None:  # written before record schemas
            del out["record_schema"]
        if out["save_format"] is None:  # JSONL
            del out["save_format"]
        if out["save_coefficients"] is None:  # coefficients written
            del out["save_coefficients"]
        if out["fit_path"] is None:  # the model path
            del out["fit_path"]
        if out["engine"] is None:  # no fit from shared statistics
            del out["engine"]
        if out["engine_check"] is None:  # no engine="check"
            del out["engine_check"]
        if out["stack_check"] is None:  # no TORCH_STACKS=check
            del out["stack_check"]
        if out["fine_tunes"] is None:  # no fine-tune stored
            del out["fine_tunes"]
        if not out["pool_start"] or out["pool_start"] == [_platform_start()]:  # the platform's start method alone
            del out["pool_start"]
        if out["gpu_host"] is None:  # no GPU host process
            del out["gpu_host"]
        if out["pooled"] is None:  # fitted on one zone's rows
            del out["pooled"]
        for name in ("card", "runtime", "weights", "weights_history"):  # a core model, or one set of weights
            if out[name] is None:
                del out[name]
        if out["version_history"] is None:  # one release and commit made every forecast of the file
            del out["version_history"]
        for name in ("unit_kind", "target_transform"):  # a period model
            if out[name] is None:
                del out[name]
        for name in ("residual", "residual_base"):  # no ResidualModel, or a base without a card
            if out[name] is None:
                del out[name]
        if out["history_ahead"] is None:  # a model that reads no history
            del out["history_ahead"]
        if out["chained_inputs"] is None:  # no column of another pipeline's forecasts
            del out["chained_inputs"]
        if out["daily_stamp"] is None:  # not a daily run
            del out["daily_stamp"]
        if out["search"] is None:  # a model no search chose
            del out["search"]
        if out["nested_search"] is None:  # no model a search chose inside it
            del out["nested_search"]
        if out["mode"] is None:  # a backtest's
            del out["mode"]
        if out["checks"] is None:  # no checks before export
            del out["checks"]
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Manifest":
        if isinstance(data.get("pool_start"), str):  # one run's note (28bee7e)
            data = {**data, "pool_start": [data["pool_start"]]}
        return cls(**data)

    def write(self, path: Path) -> None:
        write_manifest(path, self.to_dict())


def hash_columns(data: pd.DataFrame, columns: Sequence[str]) -> str:
    """A content hash (values and index) of `columns`, stable across processes and machines.

    The hash is over each value's own representation (e.g. a tz-aware `DatetimeIndex`'s underlying epoch
    values), not over display metadata such as the index's time zone label - two indexes with the same
    instants but a different `.tz` hash the same. Compare `data_timezone` separately for that. Time stamps are hashed in
    nanoseconds whatever unit the frame holds them in: pandas 3 reads a cached CSV in microseconds, pandas 2 in nanoseconds.
    """
    frame = data[sorted(set(columns))]
    if isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.set_axis(frame.index.as_unit("ns"))
    stamps = [name for name in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[name].dtype)]
    if stamps:
        frame = frame.assign(**{name: frame[name].dt.as_unit("ns") for name in stamps})
    row_hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def hash_frame(data: pd.DataFrame) -> Optional[str]:
    """`hash_columns` over every column of `data`, or None if a column holds values that can't be hashed (lists, say): a
    hash nothing needs must not stop a run."""
    try:
        return hash_columns(data, list(data.columns))
    except TypeError:
        return None


def hash_column(data: pd.DataFrame, column: str) -> str:
    """`hash_columns` of one column, with numbers as float64 and one bit pattern for a NaN and for zero: the same values hash
    alike whatever dtype a frame holds them in. Only `column_hashes`, which compare frames, use it."""
    series = data[column]
    if not pd.api.types.is_numeric_dtype(series):
        return hash_columns(data, [column])
    values = series.to_numpy(dtype="float64", na_value=np.nan) + 0.0
    values[np.isnan(values)] = np.nan
    return hash_columns(pd.DataFrame({column: values}, index=data.index), [column])


class FrameHashes:
    """The hashes of one frame, each computed once, for one `ModelPipeline.run`: thousands of variants on one frame would
    otherwise hash its columns again for every model.

    It belongs to that call and must not outlive it, or a frame changed in place would get a stale hash. Rows are through a day,
    as `.loc[:day]` reads them.
    """

    def __init__(self, data: pd.DataFrame):
        self._ordered = data.sort_index()
        self._rows: Dict[str, pd.DataFrame] = {}
        self._sets: Dict[Tuple[str, Tuple[str, ...]], str] = {}
        self._columns: Dict[Tuple[str, str], str] = {}
        self._frames: Dict[str, Optional[str]] = {}
        self._provenance: Optional[Tuple[str, Optional[str]]] = None

    def rows(self, through: str) -> pd.DataFrame:
        if through not in self._rows:
            self._rows[through] = self._ordered.loc[:through]
        return self._rows[through]

    def of_columns(self, through: str, columns: Sequence[str]) -> str:
        """`hash_columns` of these columns together."""
        key = (through, tuple(sorted(set(columns))))
        if key not in self._sets:
            self._sets[key] = hash_columns(self.rows(through), key[1])
        return self._sets[key]

    def of_column(self, through: str, column: str) -> str:
        """`hash_column` of this column."""
        key = (through, column)
        if key not in self._columns:
            self._columns[key] = hash_column(self.rows(through), column)
        return self._columns[key]

    def of_frame(self, through: str) -> Optional[str]:
        """`hash_frame` of every column."""
        if through not in self._frames:
            self._frames[through] = hash_frame(self.rows(through))
        return self._frames[through]

    def provenance(self) -> Tuple[str, Optional[str]]:
        """(`_package_version()`, `_git_sha()`), read once for the run's manifests, models' and ensembles' (`_git_sha` starts a
        process): `ModelPipeline.run` reads it at its start, the code the process runs. A git SHA that couldn't be read (no
        repository, a timeout) isn't kept: the next manifest tries again."""
        if self._provenance is not None:
            return self._provenance
        read = (_package_version(), _git_sha())
        if read[1] is not None:
            self._provenance = read
        return read


def hash_predictor_layout(expanded: Dict[Tuple[int, int], Sequence[str]]) -> str:
    """A hash of the ordered predictor list per (period, horizon).

    Unlike a sorted union of names, this is sensitive to order (a reordering changes what stored
    coefficients mean) and to per-task differences (`["price_d-1", "price_d-2"]` and `["price_d-{horizon}"]`
    expanded per horizon use the same names overall but a different layout per task).
    """
    canonical = {f"{period}-{horizon}": list(names) for (period, horizon), names in sorted(expanded.items())}
    payload = json.dumps(canonical, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _git_sha() -> Optional[str]:
    """The commit of the repository this package's code is in, or None: no repository, no git, a timeout, or a repository that
    doesn't track the package. One installed into a project's `.venv` lies inside the project's repository, whose commits say
    nothing about it."""
    here = Path(__file__).resolve()

    def git(*arguments: str) -> str:
        out = subprocess.run(
            ["git", *arguments], capture_output=True, text=True, timeout=2, check=True, cwd=here.parent
        )
        return out.stdout.strip()

    try:
        git("ls-files", "--error-unmatch", here.name)  # fails where the file isn't tracked
        return git("rev-parse", "HEAD") or None
    except Exception:
        return None


def _package_version() -> str:
    try:
        from importlib.metadata import version

        return version("epftoolbox2")
    except Exception:
        try:
            from .. import __version__

            return __version__
        except Exception:
            return "unknown"


def _block_params(model: Any) -> Dict[str, bool]:
    """`{"block_predict": ...}` for a model whose class defines `_predict_block`: whether its refit units predict their blocks
    in one call (`models._worker.block_calls`), so that a resume refuses a switch, since a call of a block and one row at a time
    needn't agree to the bit. Nothing for any other model, whose manifest stays as it was, nor for a pooled model, whose units
    always predict their blocks in one call (`unit_kind` says so)."""
    if getattr(type(model), "_predict_block", None) is None or getattr(model, "_unit_kind", "period") != "period":
        return {}
    from ..models._worker import block_calls  # the models import this module

    return {"block_predict": block_calls(model)}


def build_manifest(
    *,
    model: Any,
    data: pd.DataFrame,
    used_columns: Sequence[str],
    expanded: Dict[Tuple[int, int], Sequence[str]],
    target: str,
    horizon: int,
    freq: str,
    test_start: str,
    test_end: str,
    information_set: Optional[Any],
    predictor_function: Optional[Dict[str, str]] = None,
    predictor_lists: Optional[List[Dict[str, Any]]] = None,
    availability: Optional[Dict[str, Any]] = None,
    windows: Optional[RunWindows] = None,
    binary_masks: Optional[Dict[str, str]] = None,
    read_columns: Sequence[str] = (),
    frame_hashes: Optional[FrameHashes] = None,
    training_cut: Optional[Dict[str, Any]] = None,
    horizons: Optional[Sequence[int]] = None,
    issue_days: Optional[Sequence[int]] = None,
    vintages: Optional[List[Dict[str, Any]]] = None,
    kernels: Optional[str] = None,
    fit_path: Optional[str] = None,
    chained_inputs: Optional[Dict[str, Dict[str, Any]]] = None,
    chained_searches: Optional[Dict[str, Dict[str, Any]]] = None,
    scikit_learn: Optional[str] = None,
) -> Manifest:
    """The manifest for one model's run.

    `used_columns` is `[target, *predictors]` as actually resolved (after `{horizon}`/callable expansion),
    recorded for readability. `expanded` is the same resolution keyed by `(period, horizon)`
    (`BaseModel._precompute_expanded_predictors`); it is what `predictor_layout_hash` is compared on, since
    it (unlike a sorted union of names) is sensitive to predictor order and to per-task differences.

    `model_params` includes `scaler` alongside the model's own `_model_kwargs`: it changes the scale a
    model fits and predicts in just as much as a hyperparameter would, but `BaseModel` keeps it out of
    `_model_kwargs` (passed to workers separately, see `base.py`) so a subclass overriding `_model_kwargs`
    can't accidentally drop it. For the same reason a model whose class defines `_predict_block` records
    `block_predict`, whether its units predict their blocks in one call (`_block_params`).

    Only rows up to `test_end` are hashed: no forecast in `[test_start, test_end]` ever reads a later row,
    so data appended after `test_end` between runs - e.g. a source's own fetch window catching up a little
    between two runs on the same day - doesn't raise a mismatch. The lower bound is deliberately left open
    (not narrowed to the training window) so that resuming with a *different* test_start over the same,
    unchanged data - including a narrower one, as `ModelPipeline.report()`'s callers sometimes do - is not
    itself treated as a configuration change.

    `windows` is a run with validation, whose `test_start` and `test_end` are its first and last issue day.

    `read_columns` are what a predictor function read through `ctx` besides its lists: `column_hashes` covers them. `frame_hashes`
    is what a pipeline shares between the models of one run, so that it hashes each thing once.

    `training_cut` is how the model chooses its training rows (`BaseModel._training_cut`), rows by date if not given.

    `horizon` is the largest horizon and `horizons` the ones planned, recorded only when they aren't every one from 1 to it.
    `issue_days` are the weekdays issued on (`date.weekday()` numbers), recorded by name, and only when they aren't every day.
    `vintages` are the rows of `results.vintages.vintage_rows`, recorded as they are. `kernels` is the backend of the LEAR
    kernels the model fits with (`BaseModel._kernel_backend`), None for a model without them. `fit_path` is the numeric path of
    the fits ("engine-2" in an engine group whose fits come from shared statistics, None for the model path).
    `chained_inputs` are the model's chained columns as its input check found them (`models._chained`), None without any, and
    `chained_searches` which of their upstreams' models a search chose, for `nested_search`.
    """
    now = current_clock().now().isoformat()
    hashes = FrameHashes(data) if frame_hashes is None else frame_hashes
    package_version, git_sha = hashes.provenance()
    actuals = None
    if windows is not None:
        through = (date.fromisoformat(test_end) + timedelta(days=horizon)).isoformat()
        actuals = {"through": through, "hash": hashes.of_columns(through, [target])}
    carded = manifest_fields(model, window_starts(windows, test_start))  # nothing for a core model
    from ..models._units import manifest_fields as unit_fields  # the models import this module

    units = unit_fields(model)  # nothing for a period model
    from ..models._row_target import manifest_params as row_target_params  # the models import this module

    return Manifest(
        history_ahead=_history_ahead(model, data, target, test_end, horizon, horizons, freq, information_set, hashes),
        model_class=type(model).__name__,
        predictors=sorted(set(used_columns) - {target}),
        predictor_layout_hash=PREDICTOR_FUNCTION_LAYOUT if predictor_function else hash_predictor_layout(expanded),
        target=target,
        horizon=horizon,
        freq=freq,
        training_window=model.training_window,
        model_params={
            "scaler": getattr(model, "scaler", "standard"),
            **dict(model._model_kwargs),
            **_block_params(model),
            # `normalise_by`, `bounds` and `zero_when` where set (`models._row_target`): nothing without them.
            **row_target_params(model),
        },
        data_columns_hash=hashes.of_columns(test_end, used_columns),
        data_timezone=zone_name(data.index.tz) or str(data.index.tz),
        information_set=information_set.to_dict() if information_set is not None else None,
        test_start=test_start,
        test_end=test_end,
        package_version=package_version,
        git_sha=git_sha,
        created_at=now,
        updated_at=now,
        predictor_function=predictor_function,
        predictor_lists=predictor_lists,
        availability=availability,
        windows=None if windows is None else windows.to_dict(),
        binary_masks=binary_masks,
        actuals=actuals,
        column_hashes={column: hashes.of_column(test_end, column) for column in {*used_columns, *read_columns}},
        frame_hash=hashes.of_frame(test_end),
        training_cut=dict(TRAINING_CUT_BY_DATE if training_cut is None else training_cut),
        horizons=None
        if horizons is None or list(horizons) == list(range(1, horizon + 1))
        else [int(h) for h in horizons],
        issue_days=issue_day_names(issue_days),
        vintages=vintages,
        kernels=kernels,
        scikit_learn=scikit_learn,
        record_schema=RECORD_SCHEMA,
        fit_path=fit_path,
        pooled=getattr(model, "_pooled", None),  # a PooledModel's member (`models._pooled.member_of`)
        residual=getattr(model, "_residual", None),  # a ResidualModel's base (`models.residual`)
        residual_base=getattr(model, "_residual_base", None),
        chained_inputs=chained_inputs or None,
        daily_stamp=fmt_minutes(daily_anchor(data.index)) if freq == "1D" and len(data.index) else None,
        search=_search_of(model),
        nested_search={**(nested_search_of(model) or {}), **(chained_searches or {})} or None,
        **carded,
        **units,
    )


def _search_of(model: Any) -> Optional[Dict[str, Any]]:
    """A copy of where a model of `tune.SearchResult.best()` was chosen, or None."""
    search = getattr(model, "_search", None)
    return dict(search) if isinstance(search, dict) else None


def nested_search_of(model: Any) -> Optional[Dict[str, Dict[str, Any]]]:
    """`_search_of` each model `model` holds (`models._nested.nested_models`), by its path ("base", "learner"), for those a
    search chose; None when it holds none."""
    found = {path: _search_of(held) for path, held in nested_models(model)}
    return {path: search for path, search in found.items() if search is not None} or None


def _history_ahead(
    model: Any,
    data: pd.DataFrame,
    target: str,
    test_end: str,
    horizon: int,
    horizons: Optional[Sequence[int]],
    freq: str,
    information_set: Optional[Any],
    hashes: FrameHashes,
) -> Optional[List[Dict[str, Any]]]:
    """`Manifest.history_ahead` of a model that reads history: what its forecasts of the last issue day read after `test_end`,
    which `data_columns_hash` doesn't cover. Its known-ahead series up to `test_end` plus the largest horizon, and its target and
    past series up to the target's cut on that day where it is after `test_end` (an issue time after the target's publication
    under `newest_target="published"`), read from the information set. None for any other model, and for one that reads
    nothing after `test_end`."""
    from ..models._history import history_batches, history_spec_of  # the models import this module

    spec = history_spec_of(model, target)
    if spec is None:
        return None
    out = []
    if spec.known_ahead:
        through = (date.fromisoformat(test_end) + timedelta(days=horizon)).isoformat()
        columns = sorted(spec.known_ahead)
        out.append({"through": through, "columns": columns, "hash": hashes.of_columns(through, columns)})
    if information_set is not None:
        planned = tuple(range(1, horizon + 1)) if horizons is None else tuple(horizons)
        batches = history_batches(spec, data, [test_end], information_set, freq, planned, arrays=False)
        reach = max(batch.items[0].newest[spec.target].date() for batch in batches.values())
        if reach > date.fromisoformat(test_end):
            columns = sorted([target, *spec.past])
            out.append(
                {
                    "through": reach.isoformat(),
                    "columns": columns,
                    "hash": hashes.of_columns(reach.isoformat(), columns),
                }
            )
    return out or None


def horizons_of(manifest: Mapping[str, Any]) -> Optional[Tuple[int, ...]]:
    """The horizons a manifest's run planned, as a dict read from its file: `horizons` if it has them, else every one from 1 to
    `horizon`; None if it records no horizon."""
    if manifest.get("horizons"):
        return tuple(int(h) for h in manifest["horizons"])
    if manifest.get("horizon") is None:
        return None
    return tuple(range(1, int(manifest["horizon"]) + 1))


def read_horizons(path: Union[str, Path]) -> Optional[Tuple[int, ...]]:
    """The horizons the run of a manifest file planned (`horizons_of`), or None without a manifest or a horizon in it."""
    path = Path(path)
    return horizons_of(read_manifest(path)) if path.exists() else None


def issue_days_of(manifest: Mapping[str, Any]) -> Optional[Tuple[int, ...]]:
    """The weekdays a manifest's run issued on, as a dict read from its file, as `date.weekday()` numbers; None for every day."""
    return resolve_issue_days(manifest.get("issue_days"))


def read_issue_days(path: Union[str, Path]) -> Optional[Tuple[int, ...]]:
    """`issue_days_of` the manifest at `path`; None (every day) without one."""
    path = Path(path)
    return issue_days_of(read_manifest(path)) if path.exists() else None


def read_freq(path: Union[str, Path]) -> Optional[str]:
    """The `freq` a manifest's run forecast at, or None without a manifest or a freq in it."""
    path = Path(path)
    return read_manifest(path).get("freq") if path.exists() else None


def manifest_path(results_path: Path) -> Path:
    """The manifest file for a results JSONL: written next to it, e.g. `ols.jsonl` -> `ols.manifest.json`."""
    results_path = Path(results_path)
    return results_path.with_name(results_path.stem + ".manifest.json")


def is_ensemble_manifest(path: Union[str, Path]) -> bool:
    """Whether the manifest at `path` exists and is an ensemble's."""
    path = Path(path)
    return path.exists() and read_manifest(path).get("kind") == ENSEMBLE_KIND


def configuration_digest(manifest: Dict[str, Any]) -> str:
    """A hash of what a resume compares of a manifest (its `_COMPARED_FIELDS`, as a dict read from its file): equal for two runs
    of one configuration on the same data over the same last day, whichever days they ran."""
    kept = {
        name: manifest.get(name)
        for name in _COMPARED_FIELDS
        if name not in _DIGESTED_WHEN_SET or manifest.get(name) is not None
    }
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()


def manifest_digest(manifest: Dict[str, Any]) -> str:
    """A hash of a manifest's content without its provenance, skip counts and vintage classes, which say nothing about a stored
    forecast: a member re-run to the same results keeps it."""
    kept = {key: value for key, value in manifest.items() if key not in (*_PROVENANCE_FIELDS, "skipped", "vintages")}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()


def _read_manifest_of_a_model(path: Path, model_name: str) -> Manifest:
    data = read_manifest(path)
    if data.get("kind") == ENSEMBLE_KIND:
        raise ManifestMismatchError(
            f"{model_name}: {path.name} is an ensemble's, so a model of this name can't resume there. Rename one of them, "
            "or use a different save_dir."
        )
    return Manifest.from_dict(data)


def read_matching_lists(path: Union[str, Path]) -> Optional[Dict[str, int]]:
    """The hash of each `train_on="matching"` list a model's manifest records -> how many predictors it has, or None if it
    has none or there is no manifest."""
    path = Path(path)
    if not path.exists():
        return None
    entries = read_manifest(path).get("predictor_lists") or []
    return {e["hash"]: e["n_predictors"] for e in entries if e.get("train_on") == "matching"} or None


def record_skips(path: Path, manifest: Manifest, skipped: Mapping[str, Mapping[str, int]]) -> None:
    """Write what a finished run skipped into its manifest: `skipped` has every window it names, and each replaces what is on
    file for that window alone. Nothing to change writes nothing, so a run with no skips leaves its manifest as it is."""
    kept = dict(manifest.skipped or {})
    for window, counts in skipped.items():
        if counts:
            kept[window] = {reason: int(counts[reason]) for reason in sorted(counts)}
        else:
            kept.pop(window, None)
    kept = {window: kept[window] for window in sorted(kept)} or None
    if kept != manifest.skipped:
        manifest.skipped = kept
        manifest.write(path)


def record_engine(
    path: Path, manifest: Manifest, counts: Dict[str, Any], check: Optional[Dict[str, Any]] = None
) -> None:
    """Write what a run's fits from shared statistics did (`models._engine_worker.EngineCounts.to_dict`) into its manifest's
    provenance, replacing an earlier run's, with `engine_check` (`EngineCounts.check_dict`, None without `engine="check"`)
    the same run's; a run that fitted nothing from statistics leaves what is on file."""
    if not (counts.get("fits") or counts.get("fallbacks")):
        return
    check = None if check is None else dict(check)
    if counts != manifest.engine or check != manifest.engine_check:
        manifest.engine = dict(counts)
        manifest.engine_check = check
        manifest.write(path)


def record_stack_check(path: Path, manifest: Manifest, check: Dict[str, Any]) -> None:
    """Write `TORCH_STACKS=check`'s comparison of a run's stacked calls with the same calls alone (`models._torch.groups`) into
    its manifest's provenance, replacing an earlier run's."""
    check = dict(check)
    if check != manifest.stack_check:
        manifest.stack_check = check
        manifest.write(path)


def _platform_start() -> str:
    from ..models._worker import platform_start_method  # the models import this module

    return platform_start_method()


def record_pool_start(path: Path, manifest: Manifest, note: str) -> None:
    """Add how a run's pool started (`models._worker.pool_start`: "fork", "spawn", or why it spawned, `POOL_SPAWN_FOR_...`) to the start
    methods its manifest's provenance lists (`pool_start`), which the file's earlier runs' carried over (`check_manifest`)."""
    methods = list(manifest.pool_start or [])
    if note not in methods:
        manifest.pool_start = methods + [note]
        if methods or note != _platform_start():  # a list of the platform's way alone isn't written (`to_dict`)
            manifest.write(path)


def record_gpu_host(path: Path, manifest: Manifest, entry: Dict[str, Any]) -> None:
    """Write what a foundation model's run ran with in the GPU host process into its manifest's provenance (`gpu_host`)."""
    entry = json.loads(json.dumps(entry, default=str))
    if entry != manifest.gpu_host:
        manifest.gpu_host = entry
        manifest.write(path)


def record_fine_tunes(path: Path, manifest: Manifest, entry: Dict[str, Any]) -> None:
    """Write a foundation model's fine-tunes of a run into its manifest's provenance (`fine_tunes`): this run's key and
    counts, each anchor's windows merged over what earlier runs of the file recorded (this run's where both have one)."""
    windows = {**dict((manifest.fine_tunes or {}).get("windows") or {}), **dict(entry.get("windows") or {})}
    merged = {**dict(entry), "windows": dict(sorted(windows.items()))}
    if merged != manifest.fine_tunes:
        manifest.fine_tunes = json.loads(json.dumps(merged, default=str))
        manifest.write(path)


def read_skipped(
    path: Union[str, Path],
    window: str = TEST,
    period: Optional[Tuple[str, str]] = None,
    horizons: Optional[Sequence[int]] = None,
    issue_days: Optional[Sequence[int]] = None,
) -> Dict[str, int]:
    """Skip reason -> how many, of one window as a manifest records it, or nothing if it has none.

    `period` is what a plain report covers. The counts are per window and can't be split by day, so a period other than the one
    the manifest was run on gets none: such a report still has `missing`, and no reasons it can't vouch for. Nor can they be
    split by horizon, so a report told a list of `horizons` other than the run's gets none either, nor by weekday: a report on
    other `issue_days` (weekday numbers, None for every day) than the run's gets none.
    """
    path = Path(path)
    if not path.exists():
        return {}
    stored = read_manifest(path)
    if period is not None and (stored.get("test_start"), stored.get("test_end")) != tuple(period):
        return {}
    if horizons is not None and horizons_of(stored) != tuple(horizons):
        return {}
    if issue_days_of(stored) != (None if issue_days is None else tuple(issue_days)):
        return {}
    return dict((stored.get("skipped") or {}).get(window, {}))


def rows_unverified(path: Union[str, Path]) -> bool:
    """Whether the results of the manifest at `path` may hold records written before training rows were chosen by date: no
    manifest, one older than `training_cut`, or one that says so (see the module docstring)."""
    path = Path(path)
    return not path.exists() or not _rows_by_date(read_manifest(path).get("training_cut"))


def read_zone(path: Union[str, Path]) -> Optional[str]:
    """The time zone a manifest's forecasts were planned in, for an `IssueCalendar` with no data at hand, or None if it says none.

    None for no manifest, a naive index and a zone that doesn't read back by its name (`BaseModel.run` warns about those). Those
    keep the rule without a zone.
    """
    path = Path(path)
    if not path.exists():
        return None
    zone = read_manifest(path).get("data_timezone")
    if zone in (None, "None"):
        return None
    try:
        pd.Timestamp("2000-01-01").tz_localize(zone)
    except Exception:
        return None
    return zone


def read_windows(path: Union[str, Path]) -> Optional[RunWindows]:
    """The windows and segments a manifest records, or None for a plain run or no manifest.

    `path` is a results JSONL or its manifest.
    """
    path = Path(path)
    path = path if path.name.endswith(".manifest.json") else manifest_path(path)
    if not path.exists():
        return None
    windows = read_manifest(path).get("windows")
    return None if windows is None else RunWindows.from_dict(windows)


def check_and_write(
    path: Path,
    manifest: Manifest,
    *,
    has_existing_results: bool,
    allow_mismatch: bool = False,
    require_manifest: bool = False,
    model_name: str = "Model",
    frame_hashes: Optional[FrameHashes] = None,
    check_stored: Optional[Callable[[], None]] = None,
    save_format: str = "jsonl",
    save_coefficients: bool = True,
) -> None:
    """Compare `manifest` to the one at `path` (if any), then write it, with `save_format` (the format of the results it
    describes, provenance) and `save_coefficients` (compared) recorded.

    Raises `ManifestMismatchError` when an existing manifest disagrees on the run's configuration and
    `allow_mismatch` is not set, or when results exist with no manifest and `require_manifest` is set.
    A mismatch that is allowed, and a missing manifest, are both logged.

    `frame_hashes` hashes this run's frame up to a day, so that a run with validation can be compared on the span the stored
    forecasts cover. It also gives `check_stored`, which compares those forecasts themselves (`check_stored_lists`) once the
    configuration is known to agree.

    Stored forecasts that this frame can't be told to have made leave `data_unverified` on the manifest (see the module docstring).
    """
    manifest.save_format = None if save_format == "jsonl" else save_format
    manifest.save_coefficients = None if save_coefficients else False  # compared below, as the configuration is
    if manifest.mode is not None:
        raise LiveDirectoryError(
            f"{model_name}: a live manifest is written by check_and_write_live, not by a backtest's run"
        )
    if path.exists():
        existing = _read_manifest_of_a_model(path, model_name)
        if existing.mode is not None:
            raise LiveDirectoryError(
                f"{model_name}: {path} is a live directory's manifest (mode {existing.mode!r}): a backtest run doesn't resume "
                "into live revisions. Run it into another save_dir."
            )
        run_span = _issue_span(manifest)  # this run's own issue days, before the manifest grows to cover the file
        data_diffs = _compare_data(existing, manifest, frame_hashes)
        skip = () if data_diffs is None else ("data_columns_hash", "history_ahead")
        diffs = [
            *(data_diffs or []),
            *manifest.differences(existing, skip=skip),
            *chained_differences(existing.chained_inputs, manifest.chained_inputs),
            *unrecorded_masks(existing, manifest, has_existing_results),
        ]
        if diffs and not allow_mismatch:
            raise ManifestMismatchError(
                f"{model_name}: the results in {path.parent} were produced with a different configuration "
                f"than this run ({path.name}):\n"
                + "\n".join(f"  - {d}" for d in diffs)
                + "\nResuming would silently mix forecasts made under two configurations. Use a different "
                "save_dir, remove the existing results, or pass allow_manifest_mismatch=True (`epf model "
                "--allow-manifest-mismatch`) to overwrite the manifest and resume anyway."
            )
        if diffs:
            logger.warning(f"{model_name}: manifest mismatch at {path} overridden: {'; '.join(diffs)}")
        else:
            _warn_about_changed_upstreams(existing.chained_inputs, manifest.chained_inputs, model_name)
        if check_stored is not None:
            check_stored()
        manifest.kernels = _kernels_on_file(existing, manifest, model_name, path, has_existing_results)
        manifest.scikit_learn = _scikit_learn_on_file(existing, manifest, model_name, path, has_existing_results)
        manifest.weights_history = _weights_on_file(existing, manifest, model_name, path, has_existing_results)
        manifest.version_history = _versions_on_file(existing, manifest, has_existing_results)
        manifest.created_at = existing.created_at  # keep the first run's provenance
        manifest.residual_base = _earliest_base(existing.residual_base, manifest.residual_base)
        manifest.skipped = existing.skipped  # until this run finishes and says otherwise: it may not
        manifest.engine = existing.engine  # the same: until this run's fits from shared statistics are counted
        manifest.engine_check = existing.engine_check
        manifest.stack_check = existing.stack_check
        manifest.fine_tunes = existing.fine_tunes  # until this run's fine-tunes are recorded (`record_fine_tunes`)
        manifest.gpu_host = existing.gpu_host
        # The start methods of the file's records: none recorded is the platform's alone, if it has records.
        earlier = existing.pool_start or ([_platform_start()] if has_existing_results else [])
        manifest.pool_start = list(earlier) or None
        if existing.data_unverified or (
            has_existing_results and _accepted_other_data(existing, manifest, data_diffs, frame_hashes)
        ):
            manifest.data_unverified = True
        if has_existing_results and not _rows_by_date(existing.training_cut):
            _mark_rows_unverified(
                manifest, model_name, path, "its manifest was written before rows were chosen by date"
            )
        if data_diffs == []:
            _cover_both(existing, manifest, frame_hashes)
        _keep_windows(existing, manifest, allow_mismatch, model_name)
        if manifest.predictor_lists is not None and existing.predictor_lists:
            # Records outside this run's test period stay in the file: their hashes must still resolve to their lists, and
            # a wider run later must still find the masks they used.
            kept = {entry["hash"]: entry for entry in existing.predictor_lists}
            for entry in manifest.predictor_lists:
                earlier = kept.pop(entry["hash"], {}).get("binary_masks", {})
                entry["binary_masks"] = {**earlier, **entry.get("binary_masks", {})}
            manifest.predictor_lists += list(kept.values())
        if manifest.binary_masks is not None and existing.binary_masks:
            manifest.binary_masks = {**existing.binary_masks, **manifest.binary_masks}
        _keep_listing(existing, manifest, has_existing_results, run_span)
        _keep_vintages(existing, manifest)
    elif has_existing_results:
        message = f"{model_name}: {path.parent} has results but no manifest ({path.name} not found)."
        if require_manifest:
            raise ManifestMismatchError(
                f"{message} Pass require_manifest=False (the default) to accept them and start recording a "
                "manifest, or remove the results to start fresh."
            )
        logger.warning(f"{message} Continuing without checking they match this run's configuration.")
        if check_stored is not None:
            check_stored()
        manifest.data_unverified = True
        _mark_rows_unverified(manifest, model_name, path, "they have no manifest")
    manifest.write(path)


# What a live manifest doesn't compare of today's compared fields: the data, which grows every day (each revision's inputs are
# hashed in its snapshot instead), and with it the periods its values came from, which a frame that rolls on can lose.
LIVE_UNCOMPARED = ("data_columns_hash", "history_ahead", "training_cut.native_periods")


def check_and_write_live(
    path: Path,
    manifest: Manifest,
    *,
    model_name: str = "Model",
    allow_mismatch: bool = False,
    save_format: str = "jsonl",
    save_coefficients: bool = True,
    write: bool = True,
) -> None:
    """Compare a live call's `manifest` with the live directory's manifest at `path` (if any), then write it with `mode` "live",
    `save_format` (provenance) and `save_coefficients` (compared, as by `check_and_write`: one file never mixes records with
    and without coefficients).

    A live manifest compares the configuration: today's compared fields but the data (`LIVE_UNCOMPARED`), each chained column's
    upstream (`chained_differences`), and what decides when an input is known in the information set (the issue time and zone,
    the rules without their notes, the assumptions in any order, whether the defaults apply), which decides which list a revision
    uses. A difference raises `ManifestMismatchError` unless `allow_mismatch`. `path` outside a live directory, or a backtest's
    manifest there, raises `LiveDirectoryError`. The first call's `created_at` is kept. `write=False` (a dry run) compares
    and writes nothing; outside a live directory it then has nothing to compare with."""
    from ..ensembles._compute import _what_decides_availability  # the ensembles import this module
    from .store import is_live_dir

    path = Path(path)
    if not write and not is_live_dir(path.parent):
        return  # a dry run into a directory not made yet: nothing on file to compare with
    if not is_live_dir(path.parent):
        raise LiveDirectoryError(
            f"{model_name}: {path.parent} is no live directory: a live manifest is written into one"
        )
    manifest.mode = MODE_LIVE
    manifest.save_format = None if save_format == "jsonl" else save_format
    manifest.save_coefficients = None if save_coefficients else False  # compared below, as the configuration is
    if path.exists():
        existing = _read_manifest_of_a_model(path, model_name)
        if existing.mode != MODE_LIVE:
            raise LiveDirectoryError(
                f"{model_name}: {path} is a backtest's manifest in a live directory: a backtest's results were written into "
                "it. Keep backtests and live forecasts in separate directories."
            )
        diffs = [
            *manifest.differences(existing, skip=LIVE_UNCOMPARED),
            *chained_differences(existing.chained_inputs, manifest.chained_inputs),
        ]
        theirs = _what_decides_availability(existing.information_set)
        mine = _what_decides_availability(manifest.information_set)
        if theirs != mine:
            diffs.append(
                f"information_set: {json.dumps(theirs, sort_keys=True, default=str)} (live directory) vs "
                f"{json.dumps(mine, sort_keys=True, default=str)} (this call): when inputs are known decides which list a "
                "revision uses"
            )
        if diffs and not allow_mismatch:
            raise ManifestMismatchError(
                f"{model_name}: the live directory {path.parent} was made with another configuration than this call "
                f"({path.name}):\n"
                + "\n".join(f"  - {d}" for d in diffs)
                + "\nIts revisions would mix two configurations. Use another live directory, or pass "
                "allow_manifest_mismatch=True to overwrite the manifest."
            )
        if diffs:
            logger.warning(f"{model_name}: live manifest mismatch at {path} overridden: {'; '.join(diffs)}")
        manifest.created_at = existing.created_at
    if write:
        manifest.write(path)


def is_live_manifest(path: Union[str, Path]) -> bool:
    """Whether the manifest at `path` exists and is a live directory's (`mode` "live")."""
    path = Path(path)
    return path.exists() and read_manifest(path).get("mode") == MODE_LIVE


# What a resume compares of each chained column (`information_set.ChainedInput.IDENTITY`).
CHAINED_IDENTITY = ("model", "horizon", "issue_time", "issue_timezone", "data_timezone", "available")


def chained_differences(
    existing: Optional[Dict[str, Dict[str, Any]]], mine: Optional[Dict[str, Dict[str, Any]]]
) -> List[str]:
    """What refuses a resume in the chained columns of two manifests: a column chained in one and not the other, or another
    model, horizon, issue time or zone, data zone or `available` of its upstream."""
    existing, mine = existing or {}, mine or {}
    out = []
    for column in sorted(set(existing) | set(mine)):
        theirs, ours = existing.get(column), mine.get(column)
        if theirs is None or ours is None:
            out.append(
                f"chained_inputs.{column}: {None if theirs is None else _chain_label(theirs)} (existing results) vs "
                f"{None if ours is None else _chain_label(ours)} (this run)"
            )
            continue
        out.extend(
            f"chained_inputs.{column}.{key}: {theirs.get(key)!r} (existing results) vs {ours.get(key)!r} (this run)"
            for key in CHAINED_IDENTITY
            if theirs.get(key) != ours.get(key)
        )
    return out


def _warn_about_changed_upstreams(
    existing: Optional[Dict[str, Dict[str, Any]]], mine: Optional[Dict[str, Dict[str, Any]]], model_name: str
) -> None:
    """A warning for each chained column whose upstream's manifest digest changed (rerun, extended, another level) under a
    resume that goes on: where its forecasts moved, the data hash refused already; where they didn't, the stored forecasts
    read the same values, from an upstream that is not quite the one they were made with."""
    for column, ours in sorted((mine or {}).items()):
        theirs = (existing or {}).get(column)
        if theirs is not None and theirs.get("digest") != ours.get("digest"):
            warnings.warn(
                f"{model_name}: the upstream of {column} ({ours.get('model')} in {ours.get('path')}) changed since these results "
                "were made (another manifest digest), though not on the rows they read: the data hash would refuse that. "
                "The resume goes on.",
                UserWarning,
                stacklevel=outside_stacklevel(),
            )


def _chain_label(entry: Dict[str, Any]) -> str:
    return f"{entry.get('model')!r} horizon {entry.get('horizon')} issued {entry.get('issue_time')} {entry.get('issue_timezone')}"


def _earliest_base(existing: Optional[Dict[str, Any]], mine: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A `ResidualModel`'s `residual_base` after a resume: this run's card, with the earliest first issue day of the base over
    the runs into the file, since its records' learners trained on base forecasts from then on (a later start would judge a
    contaminated base clean over them)."""
    if not existing or not mine:
        return mine
    days = [day for day in (existing.get("first_issue_day"), mine.get("first_issue_day")) if day]
    return {**mine, "first_issue_day": min(days)} if days else mine


def _kernels_on_file(
    existing: Manifest, manifest: Manifest, model_name: str, path: Path, has_existing_results: bool
) -> Optional[Union[str, List[str]]]:
    """What the manifest records as `kernels` after this run: every backend the file's forecasts were fitted with, a name while
    there is one and a list in the order first used once there are more. The two backends agree within 1e-9 with the same kinks,
    not to the bit, so a resume warns whenever the file then holds forecasts of another backend than this run's, every time, not
    only on the first change. Not refused, as the backend is provenance."""
    if not (has_existing_results and existing.kernels and manifest.kernels):
        return manifest.kernels
    stored = [existing.kernels] if isinstance(existing.kernels, str) else list(existing.kernels)
    used = stored if manifest.kernels in stored else [*stored, manifest.kernels]
    if used != [manifest.kernels]:
        warnings.warn(
            f"{model_name}: the results in {path.parent} hold forecasts fitted with the {' and '.join(stored)} kernels and this "
            f"run fits with the {manifest.kernels} ones, which agree within 1e-9 with the same kinks but not to the bit, so the "
            f"file mixes them (its manifest records kernels: {used}). Set EPFTOOLBOX2_KERNELS to one backend and use a new "
            "save_dir for results of one.",
            UserWarning,
            stacklevel=5,
        )
    return used[0] if len(used) == 1 else used


def _scikit_learn_on_file(
    existing: Manifest, manifest: Manifest, model_name: str, path: Path, has_existing_results: bool
) -> Optional[Union[str, List[str]]]:
    """What the manifest records as `scikit_learn` after this run: every scikit-learn release the file's forecasts were fitted
    with, a name while there is one and a list in the order first used once there are more. A resume warns whenever the file
    then holds forecasts of another release than this run's, every time, as for the kernels. Not refused: the release is
    provenance, and a manifest written before the field (none recorded) resumes as before and takes this run's."""
    if not (has_existing_results and existing.scikit_learn and manifest.scikit_learn):
        return manifest.scikit_learn
    stored = [existing.scikit_learn] if isinstance(existing.scikit_learn, str) else list(existing.scikit_learn)
    used = stored if manifest.scikit_learn in stored else [*stored, manifest.scikit_learn]
    if used != [manifest.scikit_learn]:
        warnings.warn(
            f"{model_name}: the results in {path.parent} hold forecasts fitted with scikit-learn {' and '.join(stored)} and "
            f"this run fits with scikit-learn {manifest.scikit_learn}, whose fits needn't agree to the bit, so the file mixes "
            f"them (its manifest records scikit_learn: {used}). Install one release (the lock's, uv sync) and use a new "
            "save_dir for results of one.",
            UserWarning,
            stacklevel=5,
        )
    return used[0] if len(used) == 1 else used


def _version_of(manifest: Manifest) -> Dict[str, Optional[str]]:
    """The epftoolbox2 release and git SHA a manifest names, as an entry of `version_history`."""
    return {"package_version": manifest.package_version, "git_sha": manifest.git_sha}


def _versions_on_file(
    existing: Manifest, manifest: Manifest, has_existing_results: bool
) -> Optional[List[Dict[str, Optional[str]]]]:
    """What the manifest records as `version_history` while this run goes on: every epftoolbox2 release and git SHA the file's
    forecasts were made with, in the order first used, this run's included, once there are two or more; None while there is one.
    Written before the run's first forecast, so a run that is killed leaves its release on file; one that finishes without
    adding a forecast is taken out again (`settle_versions`), and `manifest._earlier_versions` holds what goes back then.

    A manifest written before the field counts its own `package_version` and `git_sha` as the first entry. Entries are compared
    as they are: a SHA that couldn't be read (None: no repository, a timeout) is another entry than a SHA of the same release,
    since nothing says it is the same code."""
    if not has_existing_results:
        return None
    mine = _version_of(manifest)
    stored = [dict(entry) for entry in existing.version_history or ()] or [_version_of(existing)]
    if mine != _version_of(existing):
        manifest._earlier_versions = {**_version_of(existing), "version_history": existing.version_history}
    used = stored if mine in stored else [*stored, mine]
    return used if len(used) > 1 else None


def warn_about_versions(manifest: Manifest, path: Path, model_name: str, adds: bool) -> None:
    """Warn where the results at `path` hold forecasts of another epftoolbox2 release or commit than this run's, every time, as for scikit-learn's release: before any fit when the run has keys to forecast (`adds`), and without
    any when the file mixes releases already. A run that has nothing to forecast in a file of one release mixes nothing. Never
    refused: a release may change forecasts, and a version bump alone doesn't invalidate a results directory."""
    earlier = manifest._earlier_versions
    mixed = manifest.version_history if earlier is None else earlier["version_history"]
    if not manifest.version_history or not (adds or mixed):
        return
    mine = _version_of(manifest)
    others = " and ".join(version_text(entry) for entry in manifest.version_history if entry != mine)
    if mixed and not adds:
        said = (
            f"mix forecasts of epftoolbox2 {' and '.join(version_text(entry) for entry in mixed)}, which needn't agree"
        )
    else:
        said = (
            f"hold forecasts made with epftoolbox2 {others} and this run is epftoolbox2 {version_text(mine)}: the forecasts it "
            "adds needn't agree with them, and the file then mixes them"
        )
    warnings.warn(
        f"{model_name}: the results in {path.parent} {said} (a release can change numbers: see its release notes; the manifest "
        "lists each one in version_history). Use a new save_dir for results of one release.",
        UserWarning,
        stacklevel=outside_stacklevel(),
    )


def settle_versions(path: Path, manifest: Manifest, added: bool) -> None:
    """At the end of a run: one that added no forecast (every key was on file, or was skipped again) leaves the manifest naming
    the release and commit the file's forecasts were made with, as it found it, so reading finished results back under another
    release neither lists that release nor hides theirs."""
    earlier, manifest._earlier_versions = manifest._earlier_versions, None
    if earlier is None or added:
        return
    for name, value in earlier.items():
        setattr(manifest, name, value)
    manifest.write(path)


def _weights_on_file(
    existing: Manifest, manifest: Manifest, model_name: str, path: Path, has_existing_results: bool
) -> Optional[List[Dict[str, str]]]:
    """What the manifest records as `weights_history` after this run: every set of weight file hashes the file's forecasts
    were made with, in the order first used, once there are two (a resume that `allow_manifest_mismatch` let in over other
    weights); None while there is one. As for the kernels, a resume warns every time the file mixes them."""
    mine = None if manifest.weights is None else manifest.weights.get("files")
    if not has_existing_results or mine is None:
        return None
    stored = list(existing.weights_history or ([existing.weights["files"]] if existing.weights else []))
    used = stored if mine in stored else [*stored, mine]
    if len(used) < 2:
        return None
    warnings.warn(
        f"{model_name}: the results in {path.parent} hold forecasts made with {len(used)} sets of weights (their manifest "
        "records each in weights_history), which a resume with allow_manifest_mismatch=True let in. Use a new save_dir for "
        "results of one.",
        UserWarning,
        stacklevel=5,
    )
    return used


def unrecorded_masks(existing: Manifest, manifest: Manifest, has_existing_results: bool) -> List[str]:
    """Why a plain run of fixed lists can't resume `existing`, if the stored forecasts were scaled by another rule.

    A column with no value on the test's first day used to stay unscaled for good in a fixed list; it is now read on the first
    later day with one, which changes the masks of such a run (and only of such a run). Its manifest then records the digests
    (`BaseModel._fixed_mask_digests`), and one written before that has none, so stored forecasts and new ones would be scaled
    two ways in one file. A manifest of the same configuration made since has them too."""
    if (
        not has_existing_results
        or manifest.windows is not None
        or manifest.predictor_function is not None
        or not manifest.binary_masks
        or existing.binary_masks
    ):
        return []
    return [
        f"binary_masks: none (existing results) vs {len(manifest.binary_masks)} (this run): the scaling rule changed. A column "
        "with no value on the test's first day is now read on the first later day with one, which changes how this run scales "
        "it, and the existing results were scaled the old way; rerun into a new save_dir."
    ]


def _mark_rows_unverified(manifest: Manifest, model_name: str, path: Path, why: str) -> None:
    """Results accepted though they may hold records written before rows were chosen by date keep saying so, for good."""
    if manifest.training_cut is not None and manifest.training_cut.get("stored") is None:
        warnings.warn(
            f"{model_name}: the results in {path.parent} may hold records written before training rows were chosen by date "
            f"({why}). They stay in the file, and every report() of it will say so. Run again into a new save_dir to be rid "
            "of them.",
            UserWarning,
            stacklevel=5,
        )
    manifest.training_cut = {**(manifest.training_cut or TRAINING_CUT_BY_DATE), "stored": "unverified"}


def _same_float(a: Optional[float], b: float) -> bool:
    return a == b or (a is not None and math.isnan(a) and math.isnan(b))


def _accepted_other_data(
    existing: Manifest, manifest: Manifest, data_diffs: Optional[List[str]], frame_hashes: Optional[FrameHashes]
) -> bool:
    """Whether a run going on over a mismatch may have other data under the stored forecasts than its hashes will describe.

    A run with windows has compared them (`data_diffs`). A plain one hashes other rows if it ends on another day, so that alone
    says nothing: what counts is the columns on file, up to the day on file.
    """
    if existing.data_timezone != manifest.data_timezone:
        return True
    if data_diffs is not None:
        return bool(data_diffs)
    if existing.data_columns_hash == manifest.data_columns_hash:
        return False
    if frame_hashes is None:
        return True
    try:
        return (
            frame_hashes.of_columns(existing.test_end, [existing.target, *existing.predictors])
            != existing.data_columns_hash
        )
    except KeyError:
        return True


def _compare_data(existing: Manifest, manifest: Manifest, frame_hashes: Optional[FrameHashes]) -> Optional[List[str]]:
    """What differs in the data the stored forecasts read, for a run with windows; None to compare hashes as a plain run.

    Plain results that end on another day are left to that comparison, which refuses them, as one plain run into another.
    """
    if frame_hashes is None or manifest.windows is None:
        return None
    if existing.windows is None and existing.test_end != manifest.test_end:
        return None
    out = []
    try:
        stored = frame_hashes.of_columns(existing.test_end, [existing.target, *existing.predictors])
    except KeyError as exc:
        return [f"data_columns_hash: a column the existing results read is gone: {exc}"]
    if stored != existing.data_columns_hash:
        out.append(f"data_columns_hash: the data up to {existing.test_end} is not what the existing results read")
    if existing.actuals is not None and existing.target == manifest.target:
        if frame_hashes.of_columns(existing.actuals["through"], [existing.target]) != existing.actuals["hash"]:
            out.append(
                f"actuals: {existing.target} up to {existing.actuals['through']} is not what the existing results read as "
                "`actual` (if the data has since grown, its last days had no actual then, and a fresh run would have one)"
            )
    if (existing.history_ahead is None) != (manifest.history_ahead is None):
        out.append(
            f"history_ahead: {existing.history_ahead!r} (existing results) vs {manifest.history_ahead!r} (this run)"
        )
    for ahead in existing.history_ahead or ():
        try:
            moved = frame_hashes.of_columns(ahead["through"], ahead["columns"]) != ahead["hash"]
        except KeyError as exc:
            moved, ahead = True, {**ahead, "through": f"{ahead['through']} (a column is gone: {exc})"}
        if moved:
            out.append(
                f"history_ahead: the series {ahead['columns']} up to {ahead['through']} are not what the existing results read"
            )
    return out


def _cover_both(existing: Manifest, manifest: Manifest, frame_hashes: FrameHashes) -> None:
    """Make the manifest speak for the file: the stored forecasts stay in it, whatever span this run covers."""
    manifest.test_start = min(existing.test_start, manifest.test_start)
    manifest.test_end = max(existing.test_end, manifest.test_end)
    manifest.predictors = sorted({*existing.predictors, *manifest.predictors})
    manifest.data_columns_hash = frame_hashes.of_columns(manifest.test_end, [manifest.target, *manifest.predictors])
    read = {manifest.target, *manifest.predictors, *(manifest.column_hashes or ()), *(existing.column_hashes or ())}
    # What only an earlier function read may be gone from this frame, unlike what the stored forecasts read as inputs.
    manifest.column_hashes = {
        column: frame_hashes.of_column(manifest.test_end, column)
        for column in read
        if column in frame_hashes.rows(manifest.test_end).columns
    }
    manifest.frame_hash = frame_hashes.of_frame(manifest.test_end)
    if manifest.actuals is not None and existing.actuals is not None:
        through = max(existing.actuals["through"], manifest.actuals["through"])
        manifest.actuals = {"through": through, "hash": frame_hashes.of_columns(through, [manifest.target])}
    if manifest.history_ahead is not None and existing.history_ahead is not None:
        # Each set of columns through the later of both runs' days: what the stored forecasts of both read.
        through: Dict[Tuple[str, ...], str] = {}
        for ahead in [*existing.history_ahead, *manifest.history_ahead]:
            key = tuple(ahead["columns"])
            through[key] = max(through.get(key, ahead["through"]), ahead["through"])
        manifest.history_ahead = [
            {"through": day, "columns": list(columns), "hash": frame_hashes.of_columns(day, list(columns))}
            for columns, day in through.items()
        ]


def _keep_windows(existing: Manifest, manifest: Manifest, allow_mismatch: bool, model_name: str) -> None:
    """A window this run doesn't name stays on file, like its records. If it can't stay next to what this run names, the run
    must say what the windows are now: dropping it would take its records out of every report without a word."""
    if manifest.windows is None or existing.windows is None:
        return
    run, on_file = RunWindows.from_dict(manifest.windows), RunWindows.from_dict(existing.windows)
    if (
        run.validation is not None
        and on_file.validation is not None
        and run.validation_every != on_file.validation_every
        and not allow_mismatch
    ):
        # The records on file are of the other days: kept, a report would read them as forecasts of none of its days, or of
        # some, and a search's rungs would mix what they scored.
        raise ManifestMismatchError(
            f"{model_name}: the results on file issued on every {on_file.validation_every}. day of the validation window "
            f"(validation_every={on_file.validation_every}), and this run on every {run.validation_every}. day: use a "
            "different save_dir, or pass allow_manifest_mismatch=True to resume anyway (the days of the other setting are then "
            "left out of every report)."
        )
    dropped = run.would_drop(on_file)
    if dropped is not None and not allow_mismatch:
        raise ManifestMismatchError(
            f"{model_name}: this run on {run.periods} would drop the {dropped[0]} window {dropped[1]} on file, since the "
            "validation period must end before the test period starts. Pass both validation= and test= to say what the "
            "windows are now, use a different save_dir, or pass allow_manifest_mismatch=True to resume anyway."
        )
    manifest.windows = run.keeping(on_file).to_dict()


# Under `availability`: what was listed of records a run resumed under other rules (another issue time, other rules, other
# assumptions), {"listing": rows}. Its records stay in the file, judged by rules the manifest no longer holds, so nothing vouches
# for them under the ones it does: a `ForecastSource` reading such results treats the model as unchecked. Kept by every later
# resume, never compared.
STORED_UNDER_OTHER_RULES = "stored_under_other_rules"


def _keep_listing(
    existing: Manifest,
    manifest: Manifest,
    has_existing_results: bool = True,
    run_span: Optional[Tuple[str, str]] = None,
) -> None:
    """Keep what an earlier run listed: its records stay in the file, and with them the reason to mention it.

    A run over a narrower test period adds its rows to the earlier ones. A run at level "none" looks at nothing, so it can't
    take anything back, and results that were flagged must not read as clean because of how they were last resumed. Rules that
    changed leave the listing to this run's rows, which are what the current rules say; the earlier rows go under
    `STORED_UNDER_OTHER_RULES`, with which every later resume keeps the mark that the file holds records judged by other rules.
    Without an information set there are no rules left to say otherwise. A listing made when the check compared wall-clock times
    (no `"times"`) is replaced too, without the mark: its rules are the run's.

    Two cases are clean without the mark: an earlier listing that was empty at "warn" or "raise" under the same rules but an
    earlier issue time (what was known then is known later), and records of an earlier run that listed nothing (level "none", or
    no information set) whose issue days this run's own (`run_span`, before the manifest grows) cover, since this run judged
    those days. Records of such a run outside them are marked `{"listing": [], "level": "none"}`.
    """
    if not existing.availability:
        if manifest.availability is not None and has_existing_results and not _covers(run_span, _issue_span(existing)):
            manifest.availability[STORED_UNDER_OTHER_RULES] = {"listing": [], "level": "none"}
        return
    marked = existing.availability.get(STORED_UNDER_OTHER_RULES)
    if manifest.information_set not in (None, existing.information_set):
        if manifest.availability is not None and has_existing_results and not _issued_later_alone(existing, manifest):
            earlier = (marked or {}).get("listing", [])
            manifest.availability[STORED_UNDER_OTHER_RULES] = {
                "listing": merge_listings(earlier, existing.availability.get("listing", []))
            }
        elif marked is not None and manifest.availability is not None:
            manifest.availability[STORED_UNDER_OTHER_RULES] = marked
        return
    if marked is not None and manifest.availability is not None:
        manifest.availability[STORED_UNDER_OTHER_RULES] = marked
    if existing.availability.get("times") != LISTING_TIMES:
        return  # listed on the wall clock: like rules that changed, it says nothing this run can vouch for
    earlier = existing.availability.get("windows")
    if (
        earlier is None
        and existing.windows is None
        and manifest.windows is not None
        and existing.availability.get("listing")
    ):
        earlier = {TEST: existing.availability["listing"]}  # a plain run's rows are about its test window
    if manifest.availability is None:
        manifest.availability = dict(existing.availability)
        if earlier is not None:
            manifest.availability["windows"] = earlier
        return
    manifest.availability["listing"] = merge_listings(
        existing.availability.get("listing", []), manifest.availability["listing"]
    )
    if earlier is not None:
        later = manifest.availability.get("windows") or {}
        manifest.availability["windows"] = {
            window: merge_listings(earlier.get(window, []), later.get(window, []))
            for window in sorted({*earlier, *later})
        }


def _issue_span(manifest: Manifest) -> Optional[Tuple[str, str]]:
    """The first and last issue day a manifest describes: its windows', else its test period; None if it says none."""
    if manifest.windows:
        windows = RunWindows.from_dict(manifest.windows)
        return windows.first_day, windows.last_day
    if manifest.test_start and manifest.test_end:
        return str(manifest.test_start)[:10], str(manifest.test_end)[:10]
    return None


def _covers(span: Optional[Tuple[str, str]], other: Optional[Tuple[str, str]]) -> bool:
    """Whether the issue days `span` holds every one of `other`'s; not when either is unknown."""
    return span is not None and other is not None and span[0] <= other[0] and other[1] <= span[1]


def _issued_later_alone(existing: Manifest, manifest: Manifest) -> bool:
    """Whether an earlier listing still holds under this run's information set: it was made at "warn" or "raise" and listed
    nothing, and the information set differs in nothing but a later (or the same) issue time on the same clock. Everything
    known at the earlier time is known at the later one, so its records stay vouched for."""
    earlier = existing.availability or {}
    if earlier.get("level") not in ("warn", "raise") or earlier.get("listing"):
        return False
    if any(rows for rows in (earlier.get("windows") or {}).values()):
        return False
    old, new = existing.information_set or {}, manifest.information_set or {}
    if {k: v for k, v in old.items() if k != "issue_time"} != {k: v for k, v in new.items() if k != "issue_time"}:
        return False
    try:
        return _clock_minutes(new["issue_time"]) >= _clock_minutes(old["issue_time"])
    except (KeyError, ValueError):
        return False


def _clock_minutes(text: str) -> int:
    hours, minutes = str(text).split(":")[:2]
    return int(hours) * 60 + int(minutes)


def _keep_vintages(existing: Manifest, manifest: Manifest) -> None:
    """Keep the classes of what only an earlier run read, whose records stay in the file, unless the rules changed: then this
    run's rows are what the current ones say. A run with no information set says nothing, and leaves them."""
    if not existing.vintages or manifest.information_set not in (None, existing.information_set):
        return
    manifest.vintages = merge_vintages(existing.vintages, manifest.vintages or [])


def check_stored_lists(
    path: Path,
    manifest: Manifest,
    records: Iterable[Dict[str, Any]],
    planned: Callable[[int, int, str], Optional[PlannedForecast]],
    *,
    allow_mismatch: bool = False,
    model_name: str = "Model",
    stored_actual: Optional[Callable[[int, int, str], Any]] = None,
) -> None:
    """Raise `ManifestMismatchError` if a stored forecast isn't what a fresh run would give.

    `records` are the stored records, and `planned(period, horizon, run_date)` gives the `PlannedForecast` of this run for a
    key, or None for a key outside its windows. A stored forecast differs if it used another list of a predictor function,
    if the same list now gets another binary-column mask (it is read from the first day of the list in its window, which a
    changed function or start can move), if a matching list now has other matching days (`matching_days`: a data change can do
    that through a value the function only reads, which `data_columns_hash` doesn't cover, and a day whose row a fit would drop
    anyway counts too), or if its issue day now falls in another window (a record without a `window` is from a plain run, which is the test window). Pending forecasts may change
    freely: nothing stored depends on them.

    A model with `refit` (`training_cut` names it) has no mask digests: a unit reads its mask from its own rows, a function of
    data the hash covers. Its records carry `refit_anchor` instead, the date of the fit they used, and a stored forecast differs if
    a fresh run would fit it on another anchor; that is checked for fixed lists too. A model with `binary_mask="fit"` (also in
    `training_cut`) has none either, for the same reason, and nothing in their place: its masks are no function of the run.

    A run with windows keeps one mask per (window, list, period, horizon) in a file, whichever days its records are on: a
    digest says nothing about which records used it, so a run that overwrote one would let older records pass for what they
    are not. `stored_actual(period, horizon, run_date)` gives what a fresh run's `actual` would be, or `PAST_THE_FRAME`, for
    stored records that no `actuals` hash speaks for (plain results, or results without a manifest). This is the only time
    they are looked at, since the manifest this run writes has the hash from then on, so what can't be compared is refused.
    A plain run gives one that only knows the target cells its frame has no value in (`BaseModel._lost_actual_lookup`).

    A record without a list hash comes from fixed lists, so nothing can be said about its list. `allow_mismatch` logs
    instead. A function that changed without changing anything stored resumes, with a note.
    """
    existing = _read_manifest_of_a_model(path, model_name) if path.exists() else None
    stored_masks = {
        entry["hash"]: entry.get("binary_masks", {}) for entry in (existing and existing.predictor_lists) or []
    }
    fixed_masks = (existing and existing.binary_masks) or {}
    windowed = manifest.windows is not None
    new_masks = {entry["hash"]: entry.get("binary_masks", {}) for entry in manifest.predictor_lists or []}
    new_fixed_masks = manifest.binary_masks or {}
    # A plain manifest of fixed lists holds no digests, but says on which day their masks were read.
    moved_plain = (
        existing is not None
        and existing.windows is None
        and windowed
        and manifest.windows[TEST] is not None
        and manifest.windows[TEST][0] != existing.test_start
    )
    compare_actuals = stored_actual is not None and (existing is None or existing.windows is None)
    # With `refit` a unit reads its mask from its own rows, which the data hash covers: its records carry their anchors instead.
    # With binary_mask="fit" every fit does.
    cut = manifest.training_cut or {}
    refit = cut.get("refit") is not None or cut.get("binary_mask") == "fit"
    # A list of training windows keeps a mask per member, under the key with the member (`mask_key`).
    members = mask_members(manifest.training_window)
    other_list, other_mask, other_window, other_actual, past_frame, other_days = [], [], [], [], [], []
    other_anchor = []
    for record in records:
        period, horizon, run_date = record["hour"], record["horizon"], record["run_date"]
        stored = record.get("predictor_list")
        tag = record.get("window", TEST)
        expected = planned(period, horizon, run_date)
        if compare_actuals:
            actual = stored_actual(period, horizon, run_date)
            if actual is PAST_THE_FRAME:
                past_frame.append((run_date, period, horizon))
            elif actual is not None and not _same_float(record.get("actual"), actual):
                other_actual.append((run_date, period, horizon))
        if expected is not None and expected.window is not None and tag != expected.window:
            other_window.append((run_date, period, horizon, tag, expected.window))
        if expected is not None and expected.list_hash is not None and stored != expected.list_hash:
            other_list.append((run_date, period, horizon))
            continue
        if expected is not None and expected.matching_days not in (None, record.get("matching_days")):
            other_days.append((run_date, period, horizon))
        if (
            expected is not None
            and expected.refit_anchor is not None
            and record.get("refit_anchor") != expected.refit_anchor
        ):
            other_anchor.append((run_date, period, horizon, record.get("refit_anchor"), expected.refit_anchor))
        if refit:
            continue
        if windowed:
            keys = [mask_key(tag, period, horizon, member) for member in members]
            kept = [(fixed_masks if stored is None else stored_masks.get(stored, {})).get(key) for key in keys]
            new = [(new_fixed_masks if stored is None else new_masks.get(stored, {})).get(key) for key in keys]
            if any(a is not None and b is not None and a != b for a, b in zip(kept, new)) or (
                moved_plain and stored is None and tag == TEST
            ):
                other_mask.append((run_date, period, horizon))
        elif expected is not None:
            masks = stored_masks.get(stored, {})
            each = expected.member_masks or ((expected.mask_key, expected.mask_digest),)
            if any(masks.get(key, digest) != digest for key, digest in each):
                other_mask.append((run_date, period, horizon))

    problems = []
    if other_window:
        problems.append(
            f"{len(other_window)} stored forecast(s) would change window, e.g. (run date, period, horizon, stored as, now) "
            f"{sorted(other_window)[:3]}"
        )
    if other_list:
        problems.append(
            f"{len(other_list)} stored forecast(s) used another predictor list than the predictor function returns now, "
            f"e.g. (run date, period, horizon) {sorted(other_list)[:3]}"
        )
    if other_days:
        problems.append(
            f"{len(other_days)} stored forecast(s) of a train_on='matching' list have other matching days than a fresh run "
            "would give them (the function now returns another list on some of those days, or the data's rows moved), e.g. "
            f"(run date, period, horizon) {sorted(other_days)[:3]}"
        )
    if other_anchor:
        problems.append(
            f"{len(other_anchor)} stored forecast(s) were fitted on another refit anchor than a fresh run would fit them on, "
            f"e.g. (run date, period, horizon, stored, now) {sorted(other_anchor, key=str)[:3]}"
        )
    if other_mask:
        problems.append(
            f"{len(other_mask)} stored forecast(s) used the same list with other binary columns than a fresh run would "
            f"(its first day in the window moved), e.g. {sorted(other_mask)[:3]}"
        )
    if other_actual:
        problems.append(
            f"{len(other_actual)} stored forecast(s) hold another `actual` than the data gives now (it has grown or was "
            f"revised since, or an imputer filled those cells, which a run reads as missing), e.g. {sorted(other_actual)[:3]}"
        )
    if past_frame:
        problems.append(
            f"{len(past_frame)} stored forecast(s) were issued on days past the end of this frame, so their `actual` can't be "
            f"compared with it, and later runs would no longer look at them, e.g. {sorted(past_frame)[:3]}"
        )
    if problems and not allow_mismatch:
        raise ManifestMismatchError(
            f"{model_name}: {'; '.join(problems)}. Resuming would mix forecasts of two plans in {path.parent}. Use a "
            "different save_dir, remove the existing results, or pass allow_manifest_mismatch=True to resume anyway."
        )
    if problems:
        logger.warning(f"{model_name}: resuming over a changed plan at {path}: {'; '.join(problems)}")
    elif existing is not None and existing.predictor_function != manifest.predictor_function:
        logger.warning(
            f"{model_name}: the predictor function or its information set changed since {path.name} was written "
            f"({existing.predictor_function} -> {manifest.predictor_function}), but every stored forecast keeps its list."
        )


__all__ = [
    "ENSEMBLE_KIND",
    "Manifest",
    "ManifestMismatchError",
    "PAST_THE_FRAME",
    "PREDICTOR_FUNCTION_LAYOUT",
    "PlannedForecast",
    "build_manifest",
    "check_and_write",
    "check_stored_lists",
    "FrameHashes",
    "hash_column",
    "hash_columns",
    "hash_frame",
    "hash_predictor_layout",
    "is_ensemble_manifest",
    "manifest_digest",
    "rows_unverified",
    "manifest_path",
    "read_matching_lists",
    "read_skipped",
    "read_windows",
    "read_zone",
    "record_engine",
    "record_gpu_host",
    "record_skips",
    "settle_versions",
    "warn_about_versions",
]
