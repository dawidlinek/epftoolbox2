"""A neural network's trained fits on disk: what `ModelPipeline.run(save_dir=..., save_weights=True)` writes and
`load_fit` reads back.

**What is written.** Each fit of a `TorchModel` (and of `MLPHourlyModel`, `MLPDailyModel`) that trained, one file per
fit: `<save_dir>/<model>.weights/<anchor>_h<horizon>[_p<period>][_w<window>][_l<list hash>].pt`, next to the model's
results. The anchor is the fit's refit day (`refit="1D"`: the issue day; `"7D"`: the Monday on or before it; `"once"`:
`refit_from`; `refit=None`: the issue day of the one forecast it fits), the period is a period unit's
(`output="period"`), the window the index of its training window when the model has a list of them, and the list hash a
predictor function's list. A file holds:

- every seed's trained weights (the module's `state_dict`, restored to its best early-stopping epoch) and the buffers a
  `state_dict` leaves out (`persistent=False`), and the module's import path, `module_params` and `module_hash`;
- the fit's training rows as the fit read them before any scaling: their local dates, their raw inputs (the list's
  columns, in its order) and targets (each divided by its row's value with `normalise_by`), the binary-column mask and
  the scaler spec, and the target transform (each period's Invariant);
- the scaled rows of the fit's first prediction and each seed's outputs for them, which `load_fit` compares the rebuilt
  networks with;
- the unit (period, horizon, anchor, window, list hash), a per-row target's columns and bounds, the model's training
  settings and the torch and library versions.

The scaling of a fit is a function of its training rows, so `SavedFit.predict` refits the scaler on the stored rows and
scales new inputs value by value as the run did, then maps each seed's output back and averages the seeds in target
units, as a forecast is made.

**To the bit.** On the machine (its CPU kernels or GPU), device and torch version that ran the fit, a fit trained in a
loop (`stack="loop"`, the default on a CPU) gives the run's forecasts to the bit from the rows the run predicted in one
call: a period fit from each issue row, a day fit from the issue rows of its block with finite inputs, in date order
(`refit="1D"`: the issue day's row; `"7D"`: Monday's to Sunday's, those the frame has; `"once"`: each 7 days from
`refit_from`), which are padded to the block's nominal length as the run pads them. Any other call agrees up to float32
rounding: a day fit's row without the rest of its block, and a fit trained in a vmap stack, whose seeds are run here one
by one. A day fit's issue row holds each column's last finite value on the issue day (`_units.day_arrays`). A module is
rebuilt from its seed's keys, then given its weights and buffers: anything else it changes in itself as it trains (a
plain attribute) is lost, so keep such a thing in a buffer.

Nothing of a run changes with `save_weights`: not its forecasts, records or manifest. A fit that failed (a seed
diverged, a `fit_error`) writes nothing, nor does a forecast made without a fit (`zero_when`). A resumed run fits only
what isn't stored yet, so it writes the files of those fits alone; a fit made again (a block resumed partway) writes the
same file over the old one, and stops the run if its training rows or settings are others now (`_refuse_another_fit`):
the file is of forecasts stored already. A model trained in a torch stack with others (`_torch.groups`) writes the files of its own
run. The files are written with `torch.save` and read with `torch.load(weights_only=True)`: plain values and tensors, no
pickled objects.

These files are for reading a study's networks. A live forecast's stored fits (`ModelPipeline.refit`, `models._fits`)
are others: a torch model has none there.

Importing this module imports no torch; `load_fit` and the writer do.
"""

import contextlib
import datetime
import os
import re
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from . import _row_target
from ._calendar import refit_anchor, refit_from_of, rule_name
from ._contract import period_index

__all__ = ["FORMAT", "WEIGHTS_SUFFIX", "SavedFit", "load_fit", "saved_fits", "weights_dir_of"]

FORMAT = "epftoolbox2-network-fit-4"
# The directory of a model's files, next to its results: `<model>.weights`.
WEIGHTS_SUFFIX = ".weights"
FILE_SUFFIX = ".pt"
# How far a rebuilt network's output in its fit's first prediction may be from the trained one's, relative to
# 1 + its size in the scaled target space: rounding (another device, a stack's slot run alone), with TF32's coarser one.
CHECK_TOLERANCE, CHECK_TOLERANCE_TF32 = 1e-3, 3e-2
# What training gives a fit from its rows and settings: the rest of a file says which fit it is.
_OF_THE_TRAINING = frozenset(
    (
        *("members", "unsaved_buffers", "best_epoch", "epochs", "runtime", "target_center", "target_scale"),
        *("check_scaled", "check_rows", "check"),
    )
)
_NAME = re.compile(
    r"^(?P<anchor>\d{4}-\d{2}-\d{2})_h(?P<horizon>\d+)(?:_p(?P<period>\d+))?(?:_w(?P<member>\d+))?"
    r"(?:_l(?P<list_hash>[0-9a-f]+))?\.pt\Z"
)


def weights_dir_of(save_to: Union[str, Path]) -> Path:
    """The directory a model's fits go to, next to its results `save_to` (`<name>.jsonl` or `<name>.parquet`):
    `<name>.weights`."""
    path = Path(save_to)
    return path.with_name(path.stem + WEIGHTS_SUFFIX)


def fit_file_name(anchor: datetime.date, horizon: int, period: Optional[int], member: Optional[int], list_hash) -> str:
    """`<anchor>_h<horizon>[_p<period>][_w<window>][_l<list hash>].pt` (see the module docstring)."""
    parts = [anchor.isoformat(), f"h{int(horizon)}"]
    if period is not None:
        parts.append(f"p{int(period)}")
    if member is not None:
        parts.append(f"w{int(member)}")
    if list_hash is not None:
        parts.append(f"l{list_hash}")
    return "_".join(parts) + FILE_SUFFIX


def _plain_number(value: Any) -> Any:
    """A numpy scalar as the Python number `torch.load(weights_only=True)` reads back."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {_plain_number(key): _plain(item) for key, item in value.items()}  # an integer key stays one
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return _plain_number(value)


def _scaled_inputs(
    spec: Any, train_x, train_y, scalable_mask, predictors, values: np.ndarray
) -> Tuple[Any, np.ndarray]:
    """(the fit's scaler refitted on its training rows, the networks' inputs for the raw `values`). A day fit's scaler
    scales its inputs alone (`train_y` None: its targets go through each period's Invariant); a period fit's
    standardises its target too, which `SavedFit.predict` maps back."""
    from ..scalers.registry import make_scaler

    scaler = make_scaler(spec)
    y = np.zeros(len(train_x)) if train_y is None else np.array(train_y)
    _, _, scaled = scaler.fit_transform(
        np.array(train_x), y, np.array(values), scalable_mask=np.array(scalable_mask), columns=list(predictors)
    )
    return scaler, scaled


def _same(one: Any, other: Any) -> bool:
    """Whether two entries of a file hold the same values (NaN equal to NaN)."""
    import torch

    if isinstance(one, torch.Tensor) and isinstance(other, torch.Tensor):
        return one.dtype == other.dtype and np.array_equal(
            one.numpy(), other.numpy(), equal_nan=one.is_floating_point()
        )
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(_same(value, other[key]) for key, value in one.items())
    if isinstance(one, (list, tuple)) and isinstance(other, (list, tuple)):
        return len(one) == len(other) and all(map(_same, one, other))
    return type(one) is type(other) and bool(one == other)


def _refuse_another_fit(path: Path, payload: Dict[str, Any], save: Any, unit: Any) -> None:
    """A RuntimeError if `path` holds the fit behind forecasts that are stored already and `payload` is another one:
    trained on other rows or with other settings (a run extended within a refit block after its data or the model
    changed). The file would then be of the block's new forecasts alone. The same rows and settings write the same fit
    over it, up to the rounding of another machine."""
    import torch

    stored = save.run["stored_days"].get(int(unit.horizon), ())
    if not path.exists() or not any(
        (datetime.date.fromisoformat(day) if save.rule is None else refit_anchor(day, save.rule)) == unit.anchor
        for day in stored
    ):
        return
    old = torch.load(path, map_location="cpu", weights_only=True)
    changed = [key for key in payload if key not in _OF_THE_TRAINING and not _same(old.get(key), payload[key])]
    if changed:
        raise RuntimeError(
            f"{path.name} holds the fit that made forecasts stored already, and this run's fit for the same block isn't "
            f"it ({', '.join(changed)} differ): one file can't hold both. Run into another save_dir, or without "
            "save_weights"
        )


class FitFile:
    """One fit of `model` (a `TorchModel`) on its way to its file in the run's directory. Built when the fit is made, from the
    networks as training left them: `fitted` is the model's `_Fitted`, `target` its target transform (a period unit's,
    fitted by the model; a day unit's is the worker's, `context.save.target`), `context` the fit in progress
    (`_worker.FitContext`). `write` adds the fit's first prediction, which `load_fit` compares the rebuilt networks with: the
    run's own, so that saving a fit never calls its networks, which may move something whenever they are called."""

    def __init__(self, model: Any, fitted: Any, target: Any, context: Any):
        import torch

        from .. import __version__
        from .torch_model import DTYPE

        save, unit, result = context.save, context.unit, fitted.result
        run = save.run
        day_unit = unit.period is None
        transform = save.target if day_unit else target
        sizes = model._block_sizes()
        row_target = save.row_target
        states = result.states()
        train_y = None if day_unit else save.train_y
        _, scaled = _scaled_inputs(
            save.scaler, save.train_x, train_y, save.scalable_mask, save.predictors, save.train_x[:1]
        )
        self.save, self.unit, self.run = save, unit, run
        self.name = fit_file_name(
            unit.anchor, unit.horizon, unit.period, unit.member if save.window_list else None, context.list_hash
        )
        self.payload: Dict[str, Any] = {
            "format": FORMAT,
            "model": run["model"],
            "model_class": type(model).__name__,
            "module": model._module_ref(),
            "module_hash": model._module_hash(),
            "module_params": _plain(dict(model._module_spec()[1])),
            "inputs": None if sizes is None else _plain(dict(model.inputs)),
            "input_sizes": None if sizes is None else _plain(dict(sizes)),
            "n_inputs": len(save.predictors),
            "n_outputs": int(run["periods"]) if day_unit else 1,
            "output": "day" if day_unit else "period",
            "periods": int(run["periods"]),
            "freq": run["freq"],
            "timezone": run["timezone"],
            "period": None if day_unit else int(unit.period),
            "horizon": int(unit.horizon),
            "anchor": unit.anchor.isoformat(),
            "refit": rule_name(save.rule),
            "refit_from": refit_from_of(save.rule),
            "call_rows": save.call_rows,
            "member": int(unit.member),
            "window": _plain_number(context.window),
            "list_hash": context.list_hash,
            "newest_target": run["newest_target"],
            "row_target": None if row_target is None else _plain(row_target),
            "predictors": list(save.predictors),
            "train_dates": [
                datetime.date.fromordinal(run["first_ordinal"] + int(day)).isoformat() for day in context.row_days
            ],
            "train_x": torch.from_numpy(np.ascontiguousarray(save.train_x)),
            "train_y": torch.from_numpy(np.ascontiguousarray(save.train_y)),
            "target_mask": None
            if save.target_mask is None
            else torch.from_numpy(np.ascontiguousarray(save.target_mask)),
            "scalable_mask": torch.from_numpy(np.ascontiguousarray(save.scalable_mask)),
            "scaler": _plain(save.scaler),
            "target_center": torch.from_numpy(np.array(transform.center, dtype=np.float64)),
            "target_scale": torch.from_numpy(np.array(transform.scale, dtype=np.float64)),
            "members": [state.state_dict for state in states],
            "unsaved_buffers": [state.unsaved for state in states],
            "member_seeds": list(result.predict_seeds),
            "build_keys": [list(keys) for keys in result.build_keys],
            "best_epoch": [int(epoch) for epoch in result.best_epoch],
            "epochs": [int(epoch) for epoch in result.stats["epochs"]],
            "check_scaled": torch.from_numpy(np.array(scaled, dtype=np.float64)),
            "training": _plain(model._training_kwargs()),
            "runtime": {
                "torch": str(torch.__version__),
                "epftoolbox2": __version__,
                "device": str(fitted.device),
                "stack": str(result.stats["stack"]),
                "dtype": DTYPE,
                "tf32": bool(model.tf32),
            },
        }

    def write(self, rows: np.ndarray, outputs: np.ndarray) -> Path:
        """Write the file with the networks' `outputs` for the scaled `rows` of the fit's first call, and return its path: to a
        temporary file in the same directory, then moved into place, so a reader never sees half a file."""
        import torch

        self.payload["check_rows"] = torch.from_numpy(np.array(rows, dtype=np.float64))
        self.payload["check"] = torch.from_numpy(np.array(outputs, dtype=np.float64))
        directory = Path(self.run["dir"])
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / self.name
        _refuse_another_fit(path, self.payload, self.save, self.unit)
        # A name of its own in the same directory (the permissions of any file the process writes), moved into place once
        # whole.
        temporary = directory / f".{self.name}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temporary, "xb") as f:
                torch.save(self.payload, f)
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise
        return path


class SavedFit:
    """One trained fit of a neural network, read back by `load_fit`.

    Attributes: `model` (the model's name), `output` ("day": an output per period of the target day; "period": one),
    `period` (a period unit's, else None), `horizon`, `anchor` (the refit day, a `datetime.date`), `refit` and
    `refit_from`, `window` and `member` (its training window and that window's index), `list_hash`, `newest_target`,
    `predictors` (the input columns, in order), `inputs` (named blocks, or None), `train_dates` (each training row's
    local date, a `pandas.DatetimeIndex`), `train_x` and `train_y` (the raw training inputs and targets; a day fit's
    targets NaN in a slot it didn't train on: no value, or not yet published by the issue time under
    `newest_target="published"`; each divided by its row's value with `normalise_by`), `target_mask` (a day fit's slots
    it trained on), `scaler`, `normalise_by`, `zero_when` and `bounds` (a per-row target's, its columns at the fit's
    horizon), `module` (the import path), `module_params`, `module_hash`, `best_epoch` and `epochs` per seed, `training`
    (the model's training settings), `runtime` (the torch and library versions, device and stack the fit ran with),
    `members` (one `torch.nn.Module` per seed, in eval mode)."""

    def __init__(self, payload: Dict[str, Any], path: Path, module: Optional[type] = None, check: bool = True):
        if payload.get("format") != FORMAT:
            raise ValueError(
                f"{path}: not a saved network fit of this format ({payload.get('format')!r}, expected {FORMAT!r})"
            )
        self.path = Path(path)
        self._payload = payload
        self.model = payload["model"]
        self.output = payload["output"]
        self.period = payload["period"]
        self.horizon = payload["horizon"]
        self.anchor = datetime.date.fromisoformat(payload["anchor"])
        self.refit = payload["refit"]
        self.refit_from = payload["refit_from"]
        self.window = payload["window"]
        self.member = payload["member"]
        self.list_hash = payload["list_hash"]
        self.newest_target = payload["newest_target"]
        self.predictors = list(payload["predictors"])
        self.inputs = payload["inputs"]
        self.periods = payload["periods"]
        self.freq = payload["freq"]
        self.timezone = payload["timezone"]
        self.train_dates = pd.DatetimeIndex(payload["train_dates"], name="date")
        self.train_x = payload["train_x"].numpy()
        self.train_y = payload["train_y"].numpy()
        mask = payload["target_mask"]
        self.target_mask = None if mask is None else mask.numpy()
        self.scalable_mask = payload["scalable_mask"].numpy()
        self.scaler = payload["scaler"]
        self._row_target = payload["row_target"]
        row_target = self._row_target or dict.fromkeys(("scale", "zero", "bounds"))
        self.normalise_by, self.zero_when = row_target["scale"], row_target["zero"]
        self.bounds = None if row_target["bounds"] is None else tuple(row_target["bounds"])
        self.module = payload["module"]
        self.module_params = dict(payload["module_params"])
        self.module_hash = payload["module_hash"]
        self.best_epoch = list(payload["best_epoch"])
        self.epochs = list(payload["epochs"])
        self.training = dict(payload["training"])
        self.runtime = dict(payload["runtime"])
        self._center = payload["target_center"].numpy()
        self._scale = payload["target_scale"].numpy()
        self._module_class = self._resolve(module)
        if check:
            self._check(self._build_members())
        # Built again after the check: a module may move something of its own whenever it is called.
        self.members = self._build_members()

    def __repr__(self) -> str:
        where = f"period {self.period}, " if self.period is not None else ""
        return (
            f"SavedFit({self.model!r}, {where}horizon {self.horizon}, anchor {self.anchor}, {len(self.members)} seed"
            f"{'s' if len(self.members) != 1 else ''}, {len(self.train_dates)} training rows to "
            f"{self.train_dates.max().date() if len(self.train_dates) else '-'})"
        )

    @property
    def seeds(self) -> int:
        return len(self.members)

    def _resolve(self, module: Optional[type]) -> type:
        from .torch_model import _UNSAVED, _resolve_module, module_source_hash

        where = f"load_fit({str(self.path)!r})"
        if module is not None:
            if not isinstance(module, type):
                raise TypeError(f"{where}: module must be the torch.nn.Module class, got {module!r}")
            if not str(self.module).startswith(_UNSAVED) and module_source_hash(module) != self.module_hash:
                warnings.warn(
                    f"{where}: {module.__name__}'s source differs from the module this fit was trained with "
                    f"({self.module}, module_hash {self.module_hash}): its weights may not mean what they did",
                    UserWarning,
                    stacklevel=4,
                )
            return module
        if str(self.module).startswith(_UNSAVED):
            raise ValueError(
                f"{where}: the fit's module {self.module[len(_UNSAVED) :]} has no import path (a notebook's or "
                "a script's class): pass the class itself, load_fit(path, module=MyNet)"
            )
        cls = _resolve_module(self.module, where)
        current = module_source_hash(cls)
        if self.module_hash is not None and current != self.module_hash and not self.module_hash.startswith("session-"):
            warnings.warn(
                f"{where}: the module {self.module} changed since this fit was trained (module_hash "
                f"{self.module_hash} -> {current}): its weights may not mean what they did",
                UserWarning,
                stacklevel=4,
            )
        return cls

    def _build_members(self) -> List[Any]:
        import torch

        from types import SimpleNamespace

        from ._torch.runtime import torch_scope
        from ._torch.trainer import _build, _tied_buffers, views_of_one_memory

        sizes = self._payload["input_sizes"]
        width = self._payload["n_inputs"] if sizes is None else sizes
        n_outputs = self._payload["n_outputs"]

        def factory():
            return self._module_class(width if sizes is None else dict(width), n_outputs, **self.module_params)

        dtype = getattr(torch, self.runtime["dtype"])
        out = []
        parts = ("members", "unsaved_buffers", "build_keys")
        with torch_scope("cpu", tf32=False, threads=1) as device:
            for state, unsaved, (key, stream) in zip(*(self._payload[of] for of in parts)):
                # Built as the run built it (`trainer._build`: torch's generator seeded by the seed's key, its counter
                # layers by its stream), so a plain attribute the build draws is the run's too; then its weights and
                # buffers.
                net = _build(factory, SimpleNamespace(key=key, stream=stream), device, dtype)
                # The values go into the module's own tensors, which it may hold elsewhere too (a plain list of its
                # weights). A buffer may have no room of its own there: made from None or assigned by `forward` in another
                # dtype or shape, parted from the one it was registered with, or a view of memory. That one gets a tensor
                # of its own first.
                saved = {**state, **unsaved}
                owners, tied = dict(net.named_modules()), _tied_buffers(net)
                views = {name for pair in views_of_one_memory(net) for name in pair}
                for name, value in saved.items():
                    owner, _, buffer = name.rpartition(".")
                    if owner not in owners or buffer not in owners[owner]._buffers:
                        continue
                    held = owners[owner]._buffers[buffer]
                    parted = name in tied and not torch.equal(value, saved.get(tied[name], value))
                    strided = held is not None and held.layout is torch.strided
                    viewed = name in views or (strided and 0 in held.stride())  # 0: `expand`ed
                    if held is None or held.dtype != value.dtype or held.shape != value.shape or parted or viewed:
                        owners[owner]._buffers[buffer] = value.clone()
                net.load_state_dict(state, strict=True)
                for name, value in unsaved.items():
                    owner, _, buffer = name.rpartition(".")
                    net.get_submodule(owner)._buffers[buffer].copy_(value)
                net.eval()
                out.append(net)
        return out

    def _check(self, networks: List[Any]) -> None:
        """A ValueError if the scaler doesn't scale as the fit's did, or a rebuilt network doesn't give what the trained one
        gave in the fit's first prediction: its module changed since, or keeps what training moved outside its parameters
        and buffers."""
        scaled, expected = self._payload["check_scaled"].numpy(), self._payload["check"].numpy()
        if not np.allclose(self._scaled(self.train_x[:1])[1], scaled, rtol=1e-6, atol=1e-9):
            raise ValueError(
                f"{self.path}: the scaler {self.scaler!r} doesn't scale the fit's first training row as it did in the run "
                f"(epftoolbox2 {self.runtime['epftoolbox2']}): it changed since. load_fit(path, check=False) loads the fit "
                "anyway"
            )
        got = self._members_out(networks, self._payload["check_rows"].numpy(), "cpu")
        allowed = CHECK_TOLERANCE_TF32 if self.runtime["tf32"] else CHECK_TOLERANCE
        off = np.abs(got - expected) / (1.0 + np.abs(expected))
        off = np.where((got == expected) | (np.isnan(got) & np.isnan(expected)), 0.0, off)  # the run's may be no number
        if not (off <= allowed).all():
            raise ValueError(
                f"{self.path}: the rebuilt network doesn't give the trained one's outputs (up to {np.nanmax(off):.2g} apart "
                f"in the fit's first prediction, in scaled units): {self.module} changed since (or epftoolbox2, "
                f"{self.runtime['epftoolbox2']} then), or it changes something in training that is neither a parameter nor a "
                "buffer. Its forecasts wouldn't be the run's; load_fit(path, check=False) "
                "loads it anyway"
            )

    def _refuse_other_periods(self, x: pd.DataFrame) -> None:
        """A ValueError if a period fit gets a row of another period, by a time-zone-aware index's local time."""
        if (
            self.period is None
            or self.timezone is None
            or not isinstance(x.index, pd.DatetimeIndex)
            or x.index.tz is None
        ):
            return
        periods = period_index(x.index.tz_convert(self.timezone), self.freq)
        other = np.flatnonzero(periods != self.period)
        if other.size:
            raise ValueError(
                f"{self.model}: this fit forecasts period {self.period}, and the row of {x.index[other[0]]} is of period "
                f"{int(periods[other[0]])}: give it the issue rows of its own period"
            )

    def _values(self, x: Any) -> np.ndarray:
        if isinstance(x, pd.DataFrame):
            self._refuse_other_periods(x)
            missing = [name for name in self.predictors if name not in x.columns]
            if missing:
                raise KeyError(f"{self.model}: the frame lacks {missing[:5]}{' ...' if len(missing) > 5 else ''}")
            # A column two blocks share is twice in `predictors`: a frame cut to them already has it twice.
            cut = x if list(x.columns) == self.predictors else x[self.predictors]
            values = cut.to_numpy(dtype=np.float64)
        elif isinstance(x, pd.Series):
            cut = x if list(x.index) == self.predictors else x[self.predictors]
            values = cut.to_numpy(dtype=np.float64)[None, :]
        else:
            values = np.asarray(x, dtype=np.float64)
            if values.ndim == 1:
                values = values[None, :]
        if values.ndim != 2 or values.shape[1] != len(self.predictors):
            raise ValueError(
                f"{self.model}: takes (rows, {len(self.predictors)}) inputs in the order of `predictors`, "
                f"got {values.shape}"
            )
        return values

    def _issue_values(self, x: Any, rows: int) -> Tuple[np.ndarray, np.ndarray]:
        """(scale, flag) of each row of `x`: its value of the `normalise_by` column (1 without one) and of `zero_when`'s
        (0)."""
        out = []
        for key, column, default in (("normalise_by", self.normalise_by, 1.0), ("zero_when", self.zero_when, 0.0)):
            if column is None:
                out.append(np.full(rows, default))
                continue
            if not isinstance(x, (pd.DataFrame, pd.Series)):
                raise ValueError(
                    f"{self.model}: a forecast of this fit reads {key}={column!r} on its issue row: give the rows as a "
                    "DataFrame (or a Series) with that column, not an array of the predictors"
                )
            if column not in (x.columns if isinstance(x, pd.DataFrame) else x.index):
                raise KeyError(f"{self.model}: the frame lacks {key}={column!r}")
            out.append(np.asarray(x[column], dtype=np.float64).reshape(rows))
        return out[0], out[1]

    def _scaled(self, values: np.ndarray) -> Any:
        """(the fit's scaler refitted on its training rows, the networks' inputs for `values`)."""
        train_y = None if self.output == "day" else self.train_y
        return _scaled_inputs(self.scaler, self.train_x, train_y, self.scalable_mask, self.predictors, values)

    def scale(self, x: Any) -> np.ndarray:
        """The inputs the networks get for `x` (a DataFrame with the `predictors` columns, a Series of one row, or an
        array (rows, k) in their order): the fit's scaler, refitted on its training rows, applied value by value."""
        return self._scaled(self._values(x))[1]

    def predict_members(self, x: Any, device: str = "cpu") -> np.ndarray:
        """Each seed's output for `x` before any back-transform, (seeds, rows, outputs) in the scaled target space."""
        return self._members_out(self.members, self.scale(x), device)

    def _members_out(self, networks: List[Any], scaled: np.ndarray, device: str) -> np.ndarray:
        import torch

        from ._torch.moving import moved
        from ._torch.runtime import torch_scope
        from ._torch.trainer import _cuda_devices, _inputs

        blocks = None
        if self.inputs is not None:
            blocks, start = {}, 0
            for block, size in self._payload["input_sizes"].items():
                blocks[block] = slice(start, start + size)
                start += size
        inputs = _inputs(blocks)
        dtype = getattr(torch, self.runtime["dtype"])
        values = np.ascontiguousarray(scaled, dtype=np.float64)
        n_outputs = int(self._payload["n_outputs"])
        # As the run calls them: a day fit's rows in calls of its block's nominal length, padded with copies of the
        # first; a period fit's one at a time (a product over several rows can differ in the last bits).
        length = int(self._payload["call_rows"] or 1)
        calls = [values[start : start + length] for start in range(0, len(values), length)]
        out = []
        with torch_scope(device, tf32=bool(self.runtime.get("tf32", False)), threads=1) as resolved:
            for net, seed in zip(networks, self._payload["member_seeds"]):
                moved(net, resolved)
                parts = [np.empty((0, n_outputs))]
                for call in calls:
                    padded = np.concatenate([call, np.repeat(call[:1], length - len(call), axis=0)])
                    rows = torch.as_tensor(padded, dtype=dtype, device=resolved)
                    with torch.random.fork_rng(devices=_cuda_devices(resolved)), torch.no_grad():
                        if seed is not None:
                            torch.manual_seed(seed)
                        parts.append(net(inputs(rows)).to(torch.float64).cpu().numpy()[: len(call)])
                out.append(np.concatenate(parts))
                moved(net, torch.device("cpu"))
        return np.stack(out)

    def predict(self, x: Any, device: str = "cpu") -> np.ndarray:
        """Forecasts in target units (EUR/MWh) for the rows of `x`: (rows, periods) for a day fit, column p the forecast
        of period p of the target day; (rows,) for a period fit. Each seed's output is mapped back with its period's
        Invariant, the seeds averaged (`math.fsum`), then a period fit's scaler and per-row target undone, as the run
        made its forecasts (the module docstring says when they are the same to the bit). A row the run would skip is
        NaN: a missing input, or a missing or non-positive `normalise_by`. A period with no training target is NaN in a
        day fit."""
        from ..scalers.target import MultiTargetAsinh
        from ._worker import member_mean

        values = self._values(x)
        scales, flags = self._issue_values(x, len(values))
        usable = np.isfinite(values).all(axis=1)
        result = np.full((len(values), self.periods) if self.output == "day" else len(values), np.nan)
        if not usable.any():
            return result
        scaler, scaled = self._scaled(values[usable])
        out = self._members_out(self.members, scaled, device)
        target = MultiTargetAsinh()
        target.center, target.scale = self._center, self._scale

        def seeds_mean(row: int, period: int) -> float:
            return member_mean(target.inverse(out[:, row, period], period))

        if self.output == "day":
            for row, at in enumerate(np.flatnonzero(usable)):
                for period in np.flatnonzero(self.target_mask.any(axis=0)):
                    result[at, period] = seeds_mean(row, period)
            return result
        for row, at in enumerate(np.flatnonzero(usable)):
            result[at] = self._target_units(scaler.inverse(seeds_mean(row, 0)), scales[at], flags[at])
        return result

    def _target_units(self, forecast: float, scale: float, flag: float) -> float:
        """A period fit's forecast from its scaler's, with a per-row target's issue row undone as `_worker._fit_unit`
        does: `zero_when`'s 0, `normalise_by`'s scale, `bounds`."""
        if self._row_target is None:
            return forecast
        if not np.isfinite(flag):
            return float("nan")
        if flag == 1:
            return 0.0
        if self.normalise_by is None:
            return _row_target.scaled_back(self._row_target, forecast, None)
        return _row_target.scaled_back(self._row_target, forecast, scale) if _row_target.usable_scale(scale) else np.nan


def load_fit(path: Union[str, Path], module: Optional[type] = None, check: bool = True) -> SavedFit:
    """Read one fit a run wrote with `save_weights=True` (see `saved_fits` for a model's files) and rebuild its networks
    on the CPU.

    `module` is the network's class for a fit whose module has no import path (a notebook's or a script's class); a fit
    of an importable class imports it by its path, and warns when its source changed since the fit (`module_hash`).
    Each network is checked against the outputs the trained one gave in the fit's first prediction, and a ValueError
    raised if they differ by more than rounding; `check=False` loads it unchecked."""
    import torch

    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: not a saved network fit")
    return SavedFit(payload, path, module, check)


def saved_fits(directory: Union[str, Path], model: Optional[str] = None) -> pd.DataFrame:
    """The fits in a model's weights directory (`<save_dir>/<model>.weights`), or with `model` in that model's under
    `directory` (a run's `save_dir`), one row per file by its name: `path`, `anchor` (a date), `horizon`, `period` (None
    for a day fit), `window` (None without a list of windows), `list_hash`; sorted by anchor, horizon, period, window.
    Reads no file."""
    directory = Path(directory)
    if model is not None:
        directory = directory / (model.lower().replace(" ", "_") + WEIGHTS_SUFFIX)
    rows = []
    if directory.is_dir():
        for path in directory.iterdir():
            found = _NAME.match(path.name)
            if found is None:
                continue
            rows.append(
                {
                    "path": str(path),
                    "anchor": datetime.date.fromisoformat(found["anchor"]),
                    "horizon": int(found["horizon"]),
                    "period": None if found["period"] is None else int(found["period"]),
                    "window": None if found["member"] is None else int(found["member"]),
                    "list_hash": found["list_hash"],
                }
            )
    rows.sort(
        key=lambda row: (
            row["anchor"],
            row["horizon"],
            -1 if row["period"] is None else row["period"],
            -1 if row["window"] is None else row["window"],
            row["list_hash"] or "",
        )
    )
    return pd.DataFrame(rows, columns=["path", "anchor", "horizon", "period", "window", "list_hash"])
