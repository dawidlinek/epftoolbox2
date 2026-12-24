"""The trainer of the neural-network families: one call trains the members of one fit.

A port of the research's stacked trainer (`epftoolbox2-research/code_from_wcss/nn/code/stk.py`: `train`, `_init`, the
`net_uniform`/`pcg_hash` streams, padding, the fixed validation row count and steps per epoch, the best-weights restore) and of
the TorchModel prototype's `_torch_core.py` (loop and vmap, the vmap eligibility check, a loss by name or import path).
`epftoolbox2-research/library_check_step6/torch_core/` holds the check that this trainer, given stk.py's inputs and member keys,
gives stk.py's forecasts.

**Inputs.** `x` (n, k) and `y` (n, P) are already scaled (the unit standardises its inputs and transforms its targets); `y_mask`
(n, P) says which target slots exist (a DST gap, a missing value), and only those count in a loss. A row is one local date of
the unit, or of a period unit one of its date's rows (a repeated autumn hour gives a date two). A member is a
`MemberSpec(seed_key, train_rows, lr, groups)`: it trains on its `train_rows` alone, the rows of its span, and never reads
another row of `x` or `y`; `groups` is each row's date (None: every row its own).

**What makes a member's numbers its own.** Every random choice comes from the member's `seed_key`: its early-stopping dates, a
random share of its own training dates with every row of a held-out date (`member_split`, numpy's generator seeded by the key:
stk.py's `split_indices`, which rows of distinct dates follow to the bit); its
32-bit stream key `pcg32(seed_key)`, from which come the initial weights of every `nets.Linear`, the order of its rows in each
epoch and the masks of every `nets.Dropout` (counter-based hashes, stk.py's `net_uniform`); torch's generator, seeded by the key
around the member's build (and, in the loop, its training) for any other layer. The shapes are fixed by the configuration, not by
the other members: `steps_per_epoch` from the nominal training rows (`nominal_rows`, the rows of a full window: a member with
fewer rows wraps around its own order, so every step is a full batch), the validation rows padded to the nominal count, and a
stack padded to `pad_to` members with dummies (copies of its first member with other keys, results discarded). `nominal_rows`
may be left out only when every member has the same number of rows (else `ValueError`). Then a member is bitwise the same
alone, in a stack of 4 or 16 or in any order (`nn/REPORT.md` section 5: unpadded stacks drifted by 2.39 EUR/MWh with TF32, 7.29
without), for a module made of `nets` layers (`Linear`, `Activation`, `Dropout`) and of operations exact in every element
(sums, products, `relu`, gathers). On a CPU an elementwise function that isn't exact in every element (`torch.sigmoid`,
`exp`, ...) applied by the module itself to the stacked tensor can give the last slot other last bits: a vectorised kernel
takes the tensor's tail, which belongs to the last slot, by its scalar path. `nets.Activation` takes it slot by slot.

**Two ways to train them** (`stack`), which differ in arithmetic and so in numbers, recorded in the manifest:
- "loop": one member at a time with its own module. Any module works, `torch.nn.Dropout` and batch norm too.
- "vmap": the members of a stack together (`torch.func.stack_module_state`, `vmap(functional_call)`), one `StackedAdam` with a
  learning rate per member and exact freezing of stopped members. A stack has `pad_to` slots (`runtime.DEFAULT_PAD` unless set).
  `torch.nn.Dropout`, batch norm and any random operation in `forward` are refused: their numbers would depend on the stack.
  `nets.Linear` runs as one `baddbmm` over the stack on a GPU and as one product per slot on fresh copies on the CPU, stk.py's
  arithmetic either way and the same in any slot (a CPU's batched product isn't: `nets._per_slot_linear`), and
  `nets.Activation` per slot on the CPU too; on the CPU a stack runs on one intra-op thread, so it is also the same at any
  thread count.
"auto" is the loop on a CPU, a stack on a GPU (decision 18).

**Early stopping**: each epoch ends with the member's loss on its early-stopping rows (in eval mode); a member whose loss didn't
improve for `patience` epochs stops (its weights then never move again) and its best weights are restored. With
`early_stopping=0` every member trains `max_epochs` and keeps its last weights. A member whose early-stopping loss is never
finite (it diverged from the start) has no trained weights: `TrainResult.failed` marks it (and one whose restored weights
aren't finite), its `best_epoch` is 0 and `predict` gives it NaN, for the caller to skip as a `fit_error`. Losses: "l1", "mse", a "package.module:function"
or a callable, elementwise `(prediction, target) -> loss` in the scaled space; the library masks the slots without a target and
takes each member's mean over its batch (stk.py's `mean` over rows and outputs).

The caller owns the device, TF32 and thread scope (`runtime.torch_scope`) and the threads of the process; a loop's products move
with the thread count, so predictions run in the scope of the fit.
"""

import contextlib
import hashlib
import importlib
import io
import math
import pickle
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from ..._extras import MissingExtraError

try:
    import torch
    from torch.func import functional_call, stack_module_state, vmap
except ImportError:  # pragma: no cover - the core-only CI job has no torch
    raise MissingExtraError("the torch trainer", "torch") from None

from ... import nets
from .moving import moved
from .optim import Adam, StackedAdam
from .runtime import DTYPES, resolve_device, resolve_pad, resolve_stack

_M32 = 0xFFFFFFFF
_SPREAD = 2654435761
# A row order is drawn per epoch from tag epoch * _EPOCH_TAG (stk.py), a training step's stream is epoch * _EPOCH_TAG + step + 1.
_EPOCH_TAG = 1_000_000
# Padding in a hash key sorts after every real row (hashes are below 2**32).
_LAST = 1 << 62
# Keys of the dummy members that pad a stack; their results are discarded.
_DUMMY_KEY = 0x5EED_0000_0000


def _pcg32(x: int) -> int:
    """`nets.pcg_hash` of one Python int below 2**32."""
    x = (x * 747796405 + 2891336453) & _M32
    w = (((x >> ((x >> 28) + 4)) ^ x) * 277803737) & _M32
    return (w >> 22) ^ w


def stream_key(seed_key: int) -> int:
    """A member's 32-bit stream key: its initial weights, row orders and dropout masks (stk.py's `base`)."""
    return _pcg32(int(seed_key) & _M32)


def _torch_seed(seed_key: int, purpose: str) -> int:
    """A seed of torch's generator for one purpose of one member ("build", "train")."""
    digest = hashlib.blake2b(f"{int(seed_key)}:{purpose}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF


@dataclass(frozen=True)
class MemberSpec:
    """One member of a fit: `seed_key` (a non-negative int below 2**64, such as `_calendar.unit_seed`), the rows of `x` it trains
    on (`train_rows`, its span: the early-stopping rows are a share of them), its learning rate (None: the call's `lr`) and the
    date of each of its rows (`groups`, aligned with `train_rows`; None: every row its own date), so that the early-stopping
    share is of dates and a date's rows (a period's repeated autumn hour) are held out together."""

    seed_key: int
    train_rows: Sequence[int]
    lr: Optional[float] = None
    groups: Optional[Sequence[int]] = None


class MemberState(NamedTuple):
    """A trained member's weights: its module's `state_dict`, and the buffers that leaves out (`_unsaved_buffers`)."""

    state_dict: Dict[str, "torch.Tensor"]
    unsaved: Dict[str, "torch.Tensor"]


@dataclass(frozen=True)
class TrainResult:
    """`predict(x)`: (members, rows, outputs) float64 forecasts in the scaled target space, from each member's restored weights;
    `x` is (rows, k) for every member or (members, rows, k), one block per member. `best_epoch` per member (1-based; the last
    epoch without early stopping; 0 when no epoch gave a finite early-stopping loss). `failed` per member: no epoch gave a
    finite early-stopping loss (it diverged from the start), or its restored weights aren't finite. A failed member has no
    trained weights to forecast from: `predict` gives it NaN, and a caller skips it (a `fit_error`), never averaging it in.
    `stats`: epochs trained and best early-stopping loss per member, the stack, its size, the number of stacks, steps per
    epoch, early-stopping rows, nominal rows, seconds.

    `states()`: each member's restored weights, copied to the CPU, a stack's slot taken out of the stacked tensors: the
    `state_dict` of a module the factory builds (parameters and saved buffers), which `load_state_dict` takes back, and
    the buffers a `state_dict` leaves out (`_unsaved_buffers`) as training left them.
    `predict_seeds`: the seed of torch's generator each member predicts under (the loop's), None for a stack's member
    (vmap refuses random operations). `build_keys`: each member's (seed key, stream key), which its module was built
    from (`_build`): a module rebuilt from them gets what its build drew outside the `state_dict` too (a buffer that
    isn't saved)."""

    predict: Callable[[np.ndarray], np.ndarray]
    best_epoch: np.ndarray
    failed: np.ndarray
    stats: Dict[str, Any] = field(default_factory=dict)
    states: Optional[Callable[[], List[MemberState]]] = None
    predict_seeds: Tuple[Optional[int], ...] = ()
    build_keys: Tuple[Tuple[int, int], ...] = ()


def member_split(
    seed_key: int, train_rows: Sequence[int], early_stopping: float, groups: Optional[Sequence[int]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """(fit rows, early-stopping rows) of a member, both sorted and taken from its `train_rows` only: a random
    round(early_stopping * n) of its n rows, from numpy's generator seeded by `seed_key` (stk.py's `split_indices`). With
    `groups` (each row's date, aligned with `train_rows`) the share is of its n distinct dates, drawn the same way, and a date's
    rows go to the same side; rows of distinct dates in date order split as without them."""
    given = np.asarray(train_rows, dtype=np.int64)
    order = np.argsort(given, kind="stable")
    rows = given[order]
    if rows.ndim != 1 or (len(rows) > 1 and (np.diff(rows) == 0).any()):
        raise ValueError("train_rows must be distinct row numbers")
    rng = np.random.default_rng(int(seed_key))
    if groups is None:
        n_val = int(round(early_stopping * len(rows))) if early_stopping > 0 else 0
        perm = rng.permutation(len(rows))
        return rows[np.sort(perm[n_val:])], rows[np.sort(perm[:n_val])]
    labels = np.asarray(groups, dtype=np.int64)
    if labels.shape != given.shape:
        raise ValueError(f"groups has {labels.shape} entries for {given.shape} train_rows")
    dates, place = np.unique(labels[order], return_inverse=True)
    n_val = int(round(early_stopping * len(dates))) if early_stopping > 0 else 0
    perm = rng.permutation(len(dates))
    held = np.zeros(len(dates), dtype=bool)
    held[perm[:n_val]] = True
    return rows[~held[place]], rows[held[place]]


def _l1(prediction, target):
    return (prediction - target).abs()


def _mse(prediction, target):
    return (prediction - target) ** 2


LOSSES: Dict[str, Callable] = {"l1": _l1, "mse": _mse}


def resolve_loss(loss: Union[str, Callable]) -> Callable:
    """The elementwise loss: "l1", "mse", "package.module:function" or a callable `(prediction, target) -> loss`."""
    if callable(loss):
        return loss
    if not isinstance(loss, str):
        raise TypeError(f"loss must be 'l1', 'mse', 'package.module:function' or a callable, got {loss!r}")
    if loss in LOSSES:
        return LOSSES[loss]
    module, _, qualname = loss.partition(":")
    if not module or not qualname:
        raise ValueError(f"loss={loss!r}: use 'l1', 'mse' or an elementwise function as 'package.module:function'")
    try:
        found: Any = importlib.import_module(module)
        for part in qualname.split("."):
            found = getattr(found, part)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot import the loss {loss!r}: {exc}") from exc
    if not callable(found):
        raise TypeError(f"The loss {loss!r} is not callable")
    return found


_STACK_BREAKERS = (
    torch.nn.modules.dropout._DropoutNd,
    torch.nn.modules.batchnorm._BatchNorm,
)


def check_vmappable(module: "torch.nn.Module") -> None:
    """Refuse a module whose stacked training would depend on the other members: torch's dropout (one mask drawn for the whole
    stack, so a member's mask depends on its slot), batch norm and instance norm with running statistics (updated in place).
    Random operations inside `forward` are refused by vmap itself (`randomness="error"`)."""
    for name, sub in module.named_modules():
        tracking = isinstance(sub, torch.nn.modules.instancenorm._InstanceNorm) and sub.track_running_stats
        if isinstance(sub, _STACK_BREAKERS) or tracking:
            where = f"{type(module).__name__}.{name}" if name else type(module).__name__
            raise ValueError(
                f"{where} is {type(sub).__name__}: with stack='vmap' a member's result would depend on the other members. "
                "Use epftoolbox2.nets.Dropout (counter-based), leave out batch norm, or train with stack='loop'."
            )


def _memory(tensor: "torch.Tensor") -> Optional[int]:
    """Where a tensor's values are, which its views share; None for an empty one and for a sparse one, which has no storage."""
    return tensor.untyped_storage().data_ptr() if tensor.layout is torch.strided and tensor.numel() else None


def views_of_one_memory(module: "torch.nn.Module") -> List[Tuple[str, str]]:
    """Each parameter or buffer that is another tensor over the memory of an earlier one (a view, a `detach()`, weights tied
    through `.data`), and that one's name. Two names of one tensor (a layer used twice, `_tied_buffers`) aren't."""
    first: Dict[int, str] = {}
    views = []
    for name, tensor in (*module.named_parameters(), *module.named_buffers()):
        memory = _memory(tensor)
        earlier = name if memory is None else first.setdefault(memory, name)
        if earlier != name:
            views.append((name, earlier))
    return views


class NotStackable(RuntimeError):
    """A module whose stack wouldn't compute what each of its networks computes alone, found as its stack is built or
    trained. `train_members` trains its members in a loop instead."""


_LOOPED: set = set()  # what `_warn_looped` has said in this process


def _warn_looped(exc: BaseException) -> None:
    """Warn, once in this process for each message, that a stack's members train in a loop."""
    if str(exc) in _LOOPED:
        return
    _LOOPED.add(str(exc))
    warnings.warn(
        f"{exc}. Its networks train one after another instead (stack='loop'), slower on a GPU. Warned once per process.",
        RuntimeWarning,
        stacklevel=2,
    )


@dataclass
class _Member:
    key: int
    stream: int
    lr: float
    fit: np.ndarray
    val: np.ndarray


@dataclass
class _Shapes:
    nominal: int
    val_rows: int
    steps: int
    batch: int


def _inputs(blocks: Optional[Dict[str, slice]]):
    if blocks is None:
        return lambda x: x
    return lambda x: {name: x[..., sl] for name, sl in blocks.items()}


def _member_loss(loss_fn, out, target, mask):
    """Each member's mean loss over its rows and outputs, counting only slots with a target: (members,)."""
    err = loss_fn(out, target)
    if err.shape != out.shape:
        raise ValueError(f"The loss must be elementwise: it returned shape {tuple(err.shape)} for {tuple(out.shape)}")
    dims = (out.dim() - 2, out.dim() - 1)
    return torch.where(mask, err, torch.zeros_like(err)).sum(dims) / mask.sum(dims).to(err.dtype)


def _row_orders(
    streams: "torch.Tensor", epoch: int, fit_idx: "torch.Tensor", fit_mask: "torch.Tensor"
) -> "torch.Tensor":
    """Each member's order of its fit rows for one epoch (stk.py: the hash of its key and the epoch, padding last)."""
    c = nets.pcg_hash((streams + ((epoch * _EPOCH_TAG * _SPREAD) & _M32)) & _M32)
    j = nets.pcg_hash(torch.arange(fit_idx.shape[1], device=fit_idx.device, dtype=torch.int64))
    keys = nets.pcg_hash((c[:, None] ^ j[None, :]) & _M32).masked_fill(~fit_mask, _LAST)
    return torch.argsort(keys, dim=1, stable=True)


def _padded(rows: Sequence[np.ndarray], width: int) -> Tuple[np.ndarray, np.ndarray]:
    """(index, valid) arrays of shape (len(rows), width): each member's rows, padded with its first row."""
    idx = np.zeros((len(rows), width), dtype=np.int64)
    ok = np.zeros((len(rows), width), dtype=bool)
    for i, r in enumerate(rows):
        idx[i, : len(r)] = r
        idx[i, len(r) :] = r[0] if len(r) else 0
        ok[i, : len(r)] = True
    return idx, ok


def _build(module_factory: Callable[[], "torch.nn.Module"], member: _Member, device, dtype) -> "torch.nn.Module":
    """A member's module: built on the CPU with torch's generator seeded by the member (so a layer of torch's own starts the
    same on every device), moved to the device (`moving.moved`: what shared memory still does), then its counter-based layers
    seeded by its stream key there (the same values on every device: integer hashes and correctly rounded float steps)."""
    with torch.random.fork_rng(devices=_cuda_devices(device)):
        torch.manual_seed(_torch_seed(member.key, "build"))
        module = module_factory()
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"module_factory must return a torch.nn.Module, got {type(module).__name__}")
    module = moved(module, device, dtype)
    nets.seed_counters(module, member.stream)
    return module


# The library's own layers, whose state given their constructor's arguments is torch's generator's for nothing: a module of these
# alone keeps its parameters in `nets.Linear`s (drawn again from the member's stream key) and its buffers in `nets.Dropout`s.
_COUNTER_LAYERS = (nets.MLP, torch.nn.Sequential, nets.Linear, nets.Activation, nets.Dropout)
# Slots whose initial weights are drawn at once (`_stacked_counters`): a bound on the integer temporaries of a large layer.
_DRAW_SLOTS = 64


def _counter_only(module: "torch.nn.Module") -> bool:
    """Whether `module` is made of the library's own layers alone (`_COUNTER_LAYERS`: `nets.MLP` and its parts), so that a
    member's state is its factory's buffers (a `Dropout`'s rate) and its counter-based values (`nets.seed_counters`), never a
    draw of torch's generator: then a stack's state on a GPU is drawn for all its members at once (`_stacked_counters`), one
    build per factory instead of one per slot (a stack of 256 slots built them one by one in about a second)."""
    return all(type(sub) in _COUNTER_LAYERS for sub in module.modules())


def _stacked_counters(first_module, factories, slots, device, dtype) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """`stack_module_state` of every slot's built module (`_build`), without building one per slot: a module of
    `_counter_only` layers is its factory's (built once per factory, with the first slot that uses it) but for its `Linear`
    weights and biases, each slot's drawn from its own stream key as `nets.Linear.reset_from_key` draws them (the same
    integer hashes and float steps, element by element, for all the slots at once), and its `Dropout` seeds, its stream key.
    `first_module` is the first slot's module."""
    templates = {id(factories[0]): first_module}
    for factory, member in zip(factories, slots):
        if id(factory) not in templates:
            templates[id(factory)] = _build(factory, member, device, dtype)
    numbers = {id(sub): k for k, sub in enumerate(m for m in first_module.modules() if isinstance(m, nets.Linear))}
    owners = dict(first_module.named_modules())
    keys = torch.as_tensor([member.stream & _M32 for member in slots], dtype=torch.int64, device=device)
    params: Dict[str, Any] = {}
    for name, param in first_module.named_parameters():
        owner, _, attr = name.rpartition(".")
        layer = owners[owner]
        tag = nets.INIT_TAG + 2 * numbers[id(layer)] + (0 if attr == "weight" else 1)
        bound = 1.0 / math.sqrt(layer.in_features)
        spread = torch.tensor((tag * nets._SPREAD) & _M32, dtype=torch.int64, device=device)
        n = int(param.numel())
        parts = []
        for start in range(0, len(slots), _DRAW_SLOTS):
            u = nets._stream(keys[start : start + _DRAW_SLOTS, None], spread, n, device, param.dtype)
            parts.append((2 * u - 1) * bound)
        stacked = torch.cat(parts).view(len(slots), *param.shape).detach()  # a leaf, as stack_module_state's
        params[name] = stacked.requires_grad_(param.requires_grad)
    buffers: Dict[str, Any] = {}
    for name, _ in first_module.named_buffers():
        if name.rpartition(".")[2] == "seed":
            buffers[name] = keys.clone()
        else:
            buffers[name] = torch.stack([dict(templates[id(factory)].named_buffers())[name] for factory in factories])
    return params, buffers


def _cuda_devices(device) -> List[int]:
    return [device.index or 0] if device.type == "cuda" else []


@contextlib.contextmanager
def _stack_threads(device):
    """A stack on the CPU runs on one intra-op thread: its products are one per slot (`nets._per_slot_linear`, so a member is the
    same in any slot), and a product's bits move with its thread count, so one thread makes a stack the same at any count.
    On a GPU nothing changes."""
    if torch.device(device).type != "cpu":
        yield
        return
    saved = torch.get_num_threads()
    torch.set_num_threads(1)  # always: get_num_threads() reads OpenMP alone, the call sets the bundled MKL too
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_members(
    module_factory: Callable[[], "torch.nn.Module"],
    x: np.ndarray,
    y: np.ndarray,
    y_mask: Optional[np.ndarray],
    members: Sequence[MemberSpec],
    *,
    loss: Union[str, Callable] = "l1",
    lr: float = 3e-4,
    max_epochs: int = 300,
    patience: int = 20,
    batch_size: int = 64,
    early_stopping: float = 0.2,
    weight_decay: float = 0.0,
    stack: str = "loop",
    pad_to: Optional[int] = None,
    device: Any = "cpu",
    dtype: str = "float32",
    nominal_rows: Optional[int] = None,
    blocks: Optional[Dict[str, slice]] = None,
) -> TrainResult:
    """Train each member on its rows of (x, y) and return their restored networks (`TrainResult.predict`).

    `module_factory()` returns a fresh module (`(batch, k)` in, `(batch, P)` out, or a dict of `blocks` views of the columns
    in); `nominal_rows` is the training rows of a full window (default: the most any member has), which fixes the steps per
    epoch and the early-stopping rows, so pass it for a member to be the same whatever it trains with. See the module
    docstring for the rest."""
    from .groups import _structure

    prepared = prepare_members(
        x,
        y,
        y_mask,
        members,
        loss=loss,
        lr=lr,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        early_stopping=early_stopping,
        weight_decay=weight_decay,
        stack=stack,
        pad_to=pad_to,
        device=device,
        dtype=dtype,
        nominal_rows=nominal_rows,
        blocks=blocks,
    )
    planned, shapes, kind, pad = prepared.members, prepared.shapes, prepared.kind, prepared.pad
    x, resolved, settings = prepared.x, prepared.device, prepared.settings
    torch_dtype = settings["dtype"]
    data = tensors(prepared.x, prepared.y, prepared.mask, resolved, torch_dtype)
    started = time.perf_counter()
    with torch.enable_grad():
        if kind == "loop":
            fits = [_LoopFit(module_factory, member, data, shapes, settings) for member in planned]
        else:
            fits = []
            with _stack_threads(resolved):
                for start in range(0, len(planned), pad):
                    chunk = planned[start : start + pad]
                    try:
                        fits.append(_StackFit(module_factory, chunk, pad, data, shapes, settings, _structure))
                    except (NotStackable, StructureMismatch) as exc:
                        _warn_looped(exc)
                        fits += [_LoopFit(module_factory, member, data, shapes, settings) for member in chunk]
    _sync(resolved)
    seconds = time.perf_counter() - started
    n_members = len(planned)
    best_epoch = np.concatenate([f.best_epoch for f in fits])[:n_members]
    failed = np.concatenate([f.failed for f in fits])[:n_members]
    stats = {
        "epochs": np.concatenate([f.epochs for f in fits])[:n_members],
        "best_val": np.concatenate([f.best_val for f in fits])[:n_members],
        "stack": kind,
        "pad_to": pad,
        "stacks": sum(isinstance(fit, _StackFit) for fit in fits),
        "steps_per_epoch": shapes.steps,
        "val_rows": shapes.val_rows,
        "nominal_rows": shapes.nominal,
        "train_seconds": seconds,
    }

    def predict(rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim == 2:
            rows = np.broadcast_to(rows, (n_members, *rows.shape))
        if rows.ndim != 3 or rows.shape[0] != n_members or rows.shape[2] != x.shape[1]:
            raise ValueError(
                f"predict takes (rows, {x.shape[1]}) or ({n_members}, rows, {x.shape[1]}), got {rows.shape}"
            )
        out, done = [], 0
        for f in fits:
            take = f.real
            block = np.array(rows[done : done + take], dtype=np.float64)
            out.append(f.predict(torch.as_tensor(block, dtype=torch_dtype, device=resolved)))
            done += take
        out = np.concatenate(out)
        out[failed] = np.nan
        return out

    def states() -> List[MemberState]:
        return [f.state(j) for f in fits for j in range(f.real)]

    return TrainResult(
        predict=predict,
        best_epoch=best_epoch,
        failed=failed,
        stats=stats,
        states=states,
        predict_seeds=tuple(f.seed for f in fits for _ in range(f.real)),
        build_keys=tuple((int(m.key), int(m.stream)) for m in planned),
    )


@dataclass
class Prepared:
    """One `train_members` call, checked and planned, before any torch work: each member's fit and early-stopping rows
    (`_Member`, rows of this call's `x`), the shapes, the arrays as the trainer reads them (`x`, `y` float64, `mask` the slots
    with a finite target), the stack ("loop" or "vmap"), its size, the resolved device and the settings of a fit (the loss
    function, epochs, patience, early stopping, weight decay, the blocks' views, device and torch dtype). A torch stack of
    several models (`_torch.groups`) trains the members of several calls from theirs in one `_StackFit`."""

    members: List[_Member]
    shapes: _Shapes
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    kind: str
    pad: Optional[int]
    device: Any
    settings: Dict[str, Any]


def prepare_members(
    x: np.ndarray,
    y: np.ndarray,
    y_mask: Optional[np.ndarray],
    members: Sequence[MemberSpec],
    *,
    loss: Union[str, Callable] = "l1",
    lr: float = 3e-4,
    max_epochs: int = 300,
    patience: int = 20,
    batch_size: int = 64,
    early_stopping: float = 0.2,
    weight_decay: float = 0.0,
    stack: str = "loop",
    pad_to: Optional[int] = None,
    device: Any = "cpu",
    dtype: str = "float32",
    nominal_rows: Optional[int] = None,
    blocks: Optional[Dict[str, slice]] = None,
) -> Prepared:
    """What `train_members` checks and plans before it trains (it raises what this raises): see `Prepared`."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype={dtype!r}: use one of {DTYPES}")
    if not members:
        raise ValueError("train_members needs at least one member")
    if not 0.0 <= float(early_stopping) < 1.0:
        raise ValueError(f"early_stopping={early_stopping!r}: a share of the training rows in [0, 1)")
    if int(max_epochs) < 1 or int(batch_size) < 1 or int(patience) < 1:
        raise ValueError("max_epochs, batch_size and patience must be at least 1")
    resolved = resolve_device(device)
    kind = resolve_stack(stack, resolved)
    pad = resolve_pad(kind, pad_to)
    torch_dtype = getattr(torch, dtype)
    loss_fn = resolve_loss(loss)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError(
            f"x must be (rows, inputs) and y (rows, outputs) with the same rows, got {x.shape} and {y.shape}"
        )
    mask = np.isfinite(y) if y_mask is None else (np.asarray(y_mask, dtype=bool) & np.isfinite(y))
    if mask.shape != y.shape:
        raise ValueError(f"y_mask has shape {mask.shape}, y {y.shape}")

    planned, shapes = _plan(members, len(x), float(early_stopping), float(lr), nominal_rows, int(batch_size), mask)
    used = np.unique(np.concatenate([np.concatenate([m.fit, m.val]) for m in planned]))
    if not np.isfinite(x[used]).all():
        raise ValueError("x has a value that is not finite on a training row of a member")
    settings = dict(
        loss_fn=loss_fn,
        max_epochs=int(max_epochs),
        patience=int(patience),
        early=float(early_stopping) > 0,
        weight_decay=float(weight_decay),
        inputs=_inputs(blocks),
        device=resolved,
        dtype=torch_dtype,
    )
    return Prepared(planned, shapes, x, y, mask, kind, pad, resolved, settings)


def tensors(x: np.ndarray, y: np.ndarray, mask: np.ndarray, device, dtype) -> Tuple[Any, Any, Any]:
    """(X, Y, M) on the device, as a fit reads them: x and y in `dtype` (a slot without a target holds 0), the mask as bool."""
    X = torch.as_tensor(x, dtype=dtype, device=device)
    Y = torch.as_tensor(np.where(mask, y, 0.0), dtype=dtype, device=device)
    M = torch.as_tensor(mask, device=device)
    return X, Y, M


def _plan(members, n_rows, early, lr, nominal_rows, batch, mask) -> Tuple[List[_Member], _Shapes]:
    out = []
    for i, spec in enumerate(members):
        key = int(spec.seed_key)
        if key < 0 or key >= 1 << 64:
            raise ValueError(f"member {i}: seed_key must be a non-negative int below 2**64, got {spec.seed_key!r}")
        fit, val = member_split(key, spec.train_rows, early, spec.groups)
        rows = np.concatenate([fit, val])
        if len(rows) and (rows.min() < 0 or rows.max() >= n_rows):
            raise ValueError(f"member {i}: train_rows outside the {n_rows} rows of x")
        if len(fit) == 0:
            raise ValueError(f"member {i}: no training rows left (it has {len(rows)})")
        if early and not mask[val].any():
            raise ValueError(
                f"member {i}: early_stopping={early} leaves it {len(val)} early-stopping rows with no target; give it more "
                "training rows or set early_stopping=0"
            )
        out.append(_Member(key, stream_key(key), lr if spec.lr is None else float(spec.lr), fit, val))
    counts = {len(m.fit) + len(m.val) for m in out}
    largest = max(counts)
    if nominal_rows is None and len(counts) > 1:
        raise ValueError(
            f"members have {sorted(counts)} training rows: give nominal_rows (the rows of a full training window), else a "
            "member's steps per epoch and early-stopping rows would depend on the largest member it trains with"
        )
    nominal = largest if nominal_rows is None else int(nominal_rows)
    if nominal < largest:
        raise ValueError(f"nominal_rows={nominal_rows} is below the {largest} training rows of a member")
    # A date with two rows (a period's repeated autumn hour) can put one more row on the early-stopping side than its share of
    # dates: the width counts each member's extra rows, a function of its own rows alone (a unit's members share them).
    extra = max(_extra_rows(m, spec.groups) for m, spec in zip(out, members))
    val_rows = int(round(early * nominal)) + extra if early > 0 else 0
    fit_rows = int(round((1 - early) * nominal)) if early > 0 else nominal
    return out, _Shapes(nominal, val_rows, max(1, math.ceil(fit_rows / batch)), batch)


def _extra_rows(member: "_Member", groups: Optional[Sequence[int]]) -> int:
    """A member's rows beyond one per date (0 without `groups`): a date's second row can join the early-stopping side."""
    if groups is None:
        return 0
    return len(member.fit) + len(member.val) - int(np.unique(np.asarray(groups, dtype=np.int64)).size)


class _LoopFit:
    """One member alone with its own module: the loop."""

    real = 1

    def __init__(self, module_factory, member: _Member, data, shapes: _Shapes, s: Dict[str, Any]):
        X, Y, M = data
        device = s["device"]
        self.inputs = s["inputs"]
        self.seed = _torch_seed(member.key, "train")
        self.devices = _cuda_devices(device)
        with torch.random.fork_rng(devices=self.devices):
            torch.manual_seed(self.seed)
            module = _build(module_factory, member, device, s["dtype"])
            self.module = module
            params = [p for p in module.parameters() if p.requires_grad]
            opt = Adam(params, member.lr, weight_decay=s["weight_decay"])
            fit = torch.as_tensor(member.fit, device=device)
            fit_mask = torch.ones((1, len(member.fit)), dtype=torch.bool, device=device)
            stream = torch.tensor([member.stream], dtype=torch.int64, device=device)
            arange = torch.arange(shapes.batch, device=device)
            n_fit = len(member.fit)
            dropouts = [sub for sub in module.modules() if isinstance(sub, nets.Dropout)]
            if s["early"]:
                val_idx, val_ok = _padded([member.val], shapes.val_rows)
                vi = torch.as_tensor(val_idx[0], device=device)
                xv, yv = X[vi], Y[vi]
                mv = M[vi] & torch.as_tensor(val_ok[0], device=device)[:, None]
            # The best state is the module's state_dict (its parameters and saved buffers, a batch norm's running statistics
            # too); nets.Dropout's buffers aren't saved, so a restore leaves them.
            best = {k: v.detach().clone() for k, v in module.state_dict().items()}
            best_loss, bad, best_epoch, epoch = math.inf, 0, 0, 0
            for epoch in range(1, s["max_epochs"] + 1):
                module.train()
                order = fit[_row_orders(stream, epoch, fit[None, :], fit_mask)[0]]
                for step in range(shapes.steps):
                    idx = order[(step * shapes.batch + arange) % n_fit]
                    for sub in dropouts:
                        sub.step.fill_(epoch * _EPOCH_TAG + step + 1)
                    out = module(self.inputs(X[idx]))
                    per = _member_loss(s["loss_fn"], out[None], Y[idx][None], M[idx][None])[0]
                    loss = torch.where(torch.isfinite(per), per, torch.zeros_like(per))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if not s["early"]:
                    continue
                module.eval()
                with torch.no_grad():
                    vl = float(_member_loss(s["loss_fn"], module(self.inputs(xv))[None], yv[None], mv[None])[0])
                if not math.isfinite(vl):
                    vl = math.inf
                if vl < best_loss:
                    best_loss, bad, best_epoch = vl, 0, epoch
                    # A copy of its own dtype: a buffer registered as an integer may be assigned a float in `forward`.
                    best = {k: v.detach().clone() for k, v in module.state_dict().items()}
                else:
                    bad += 1
                    if bad >= s["patience"]:
                        break
            if s["early"]:
                module.load_state_dict(best)
            else:
                best_epoch = epoch
        module.eval()
        finite = all(bool(torch.isfinite(p).all()) for p in module.parameters())
        self.best_epoch = np.array([best_epoch])
        self.epochs = np.array([epoch])
        self.best_val = np.array([best_loss if s["early"] else math.nan])
        self.failed = np.array([not finite or (s["early"] and not math.isfinite(best_loss))])

    def predict(self, rows: "torch.Tensor") -> np.ndarray:
        with torch.random.fork_rng(devices=self.devices), torch.no_grad():
            torch.manual_seed(self.seed)
            return self.module(self.inputs(rows[0])).to(torch.float64).cpu().numpy()[None]

    def state(self, slot: int = 0) -> MemberState:
        """The member's weights and unsaved buffers, on the CPU."""
        held = dict(self.module.named_buffers(remove_duplicate=False))
        return MemberState(
            {name: _on_cpu(name, value) for name, value in self.module.state_dict().items()},
            {name: _on_cpu(name, held[name]) for name in _unsaved_buffers(self.module) if name in held},
        )


class _ByName(pickle.Pickler):
    """Pickles a layer of the module as its name: its attributes are compared under that name, and its `training` flag, which
    the trainer sets, is no change of whatever refers to it."""

    def __init__(self, file: Any, layers: Dict[int, str]):
        super().__init__(file)
        self.layers = layers

    def persistent_id(self, obj: Any) -> Optional[str]:
        return self.layers.get(id(obj)) if isinstance(obj, torch.nn.Module) else None


def _plain_state(module: "torch.nn.Module") -> Dict[str, Any]:
    """What a module and its layers keep as plain attributes, each as a value that differs once its content does."""
    from .groups import _MODULE_INTERNALS

    layers = {id(sub): f"layer {name}" for name, sub in module.named_modules()}
    return {
        _joined(name, attr): _content(value, layers)
        for name, sub in module.named_modules()
        for attr, value in vars(sub).items()
        if attr != "training" and attr not in _MODULE_INTERNALS
    }


def _content(value: Any, layers: Dict[int, str]) -> Any:
    from .groups import _describe

    if isinstance(value, torch.Tensor):
        # What `forward` stores under vmap is a tensor of the stack's, dead after the call.
        return "a stack's" if torch._C._functorch.is_functorch_wrapped_tensor(value) else _describe(value)
    if isinstance(value, dict):
        return ("dict", tuple((repr(key), _content(v, layers)) for key, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_content(v, layers) for v in value))
    if isinstance(value, torch.Generator):
        return _describe(value.get_state())
    try:  # an object's state, that of a numpy generator too, which its repr doesn't show
        pickled = io.BytesIO()
        _ByName(pickled, layers).dump(value)
        return hashlib.blake2b(pickled.getvalue(), digest_size=16).hexdigest()
    except Exception:  # a function made in `__init__`, a lock
        return repr(value)


def _held_elsewhere(module: "torch.nn.Module") -> Optional[str]:
    """The name of a plain attribute that holds, itself or in a container, the memory of a parameter or a buffer of the
    module, or a layer it doesn't register; None without one."""
    from .groups import _MODULE_INTERNALS

    own = {_memory(v) for v in (*module.parameters(), *module.buffers())} - {None}
    layers = {id(sub) for sub in module.modules()}

    def held(value):
        if isinstance(value, torch.Tensor):
            return _memory(value) in own
        if isinstance(value, torch.nn.Module):
            return id(value) not in layers
        if isinstance(value, dict):
            return any(held(v) for v in value.values())
        return isinstance(value, (list, tuple, set)) and any(held(v) for v in value)

    for name, sub in module.named_modules():
        for attr, value in vars(sub).items():
            if attr not in _MODULE_INTERNALS and held(value):
                return _joined(name, attr)
    return None


def _refuse_unstackable(module: "torch.nn.Module") -> None:
    """`NotStackable` for a module, as built, with weights, buffers or layers that a stack can't replace by each network's."""
    name, views, elsewhere = type(module).__name__, views_of_one_memory(module), _held_elsewhere(module)
    if views:
        raise NotStackable(
            f"{name}: {views[0][0]!r} is a view of {views[0][1]!r}, which a stack gives memory of its own (for a buffer, "
            ".clone() makes it one of its own)"
        )
    sparse = [at for at, v in (*module.named_parameters(), *module.named_buffers()) if v.layout is not torch.strided]
    if sparse:
        raise NotStackable(f"{name}: {sparse[0]!r} is a sparse tensor, which a stack can't put back for each network")
    if elsewhere is not None:
        raise NotStackable(
            f"{name}: the plain attribute {elsewhere!r} holds weights, a buffer or a layer of the module, where a stack can't "
            "put each network's"
        )


def _refuse_moved(module: "torch.nn.Module", state: Dict[str, Any]) -> None:
    """`NotStackable` when a stack's module shows, after a call, that it isn't run with each slot's own state: a gradient went
    to the tensors it was built with, or `forward` moved a plain attribute (`state`: `_plain_state` before the call), of
    which a stack has one for every slot, moved by every slot's rows until the last one stops."""
    name = type(module).__name__
    if any(p.grad is not None for p in module.parameters()):
        raise NotStackable(
            f"{name}: forward reads weights from somewhere else than the module's attributes, where a stack can't put each "
            "network's"
        )
    now = _plain_state(module)
    moved = [attr for attr in {**state, **now} if now.get(attr) != state.get(attr)]
    if moved:
        raise NotStackable(
            f"{name}: forward changes the plain attribute {moved[0]!r}, which a stack has once for all its networks (a buffer is "
            "each network's own)"
        )


# The buffers `nets.Dropout` itself registers: a subclass may have others, which are its own. (Here, not in `nets`: that
# file's hash is the presets' `module_hash`, so results made before an edit of it refuse to resume.)
_DROPOUT_BUFFERS = ("rate", "seed", "step")


def _joined(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _is_counter(module: "torch.nn.Module", name: str) -> bool:
    """Whether the module's buffer `name` is one of `nets.Dropout`'s own, not one a subclass added."""
    return isinstance(module, nets.Dropout) and name in _DROPOUT_BUFFERS


def _unsaved_buffers(module: "torch.nn.Module") -> List[str]:
    """The buffers the module's `state_dict` leaves out (`persistent=False`), which it may draw when it is built or
    change as it trains and forecast from. Not `nets.Dropout`'s own: they matter in training alone, and in a stack
    its step counts on until the stack's last member stops, whichever models share it."""
    return [
        _joined(prefix, name)
        for prefix, sub in module.named_modules()
        for name in sorted(sub._non_persistent_buffers_set)
        if not _is_counter(sub, name)
    ]


def _tied_buffers(module: "torch.nn.Module") -> Dict[str, str]:
    """Each buffer that is one tensor with an earlier one (two names registered with one `torch.zeros(k)`), and that one's
    name: a stack holds the tensor under the first alone. A module used under two names has its buffers once."""
    first: Dict[int, str] = {}
    tied: Dict[str, str] = {}
    for prefix, sub in module.named_modules():
        for name, buffer in sub._buffers.items():
            if buffer is not None:
                full = _joined(prefix, name)
                earlier = first.setdefault(id(buffer), full)
                if earlier != full:
                    tied[full] = earlier
    return tied


def _refuse_parted(tied: Dict[str, str]) -> Callable:
    """A forward hook of a stack's module: `NotStackable` once two buffers registered with one tensor (`_tied_buffers`) are
    two, since `forward` assigned them: a stack has one tensor for both."""

    def held(module, name):
        owner, _, buffer = name.rpartition(".")
        return module.get_submodule(owner)._buffers[buffer]

    def hook(module, args, out):
        for name, first in tied.items():
            if held(module, name) is not held(module, first):
                raise NotStackable(
                    f"{type(module).__name__}: the buffers {first!r} and {name!r} are registered with one tensor and "
                    "forward assigns them, which a stack can't tell apart (torch.zeros(k) twice is a tensor for each)"
                )

    return hook


def _state_names(module: "torch.nn.Module", names: Sequence[str]) -> Dict[str, str]:
    """Each of `names` (parameters and buffers of the module) and the name `stack_module_state` holds its tensor under:
    a layer used twice has one tensor under two names, stacked under the first alone."""
    canonical: Dict[str, str] = {}
    for named in (module.named_parameters, module.named_buffers):
        first: Dict[int, str] = {}
        for name, tensor in named(remove_duplicate=False):
            canonical[name] = first.setdefault(id(tensor), name)
    return {name: canonical.get(name, name) for name in names}


def _on_cpu(name: str, value: Any, slot: Optional[int] = None) -> "torch.Tensor":
    """A copy of one entry of a `state_dict` (or of its `slot`) on the CPU; a TypeError for one that isn't a parameter
    or a buffer (`get_extra_state`), which a file of plain tensors can't hold."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"the module's state {name!r} is no parameter or buffer, so its weights can't be saved")
    return (value if slot is None else value[slot]).detach().to("cpu", copy=True)


class StructureMismatch(ValueError):
    """A stack's members whose modules aren't of one structure (`_StackFit`'s `structure`): vmap runs the first slot's module
    code for every slot, so they can't share a stack. `slots` are the real slots whose structure isn't the first's."""

    def __init__(self, slots: Sequence[int]):
        super().__init__(
            "The networks of a stack aren't built alike (a plain attribute drawn at random, a function made in "
            "__init__, or an object without a repr)"
        )
        self.slots = list(slots)


class _StackFit:
    """The members of one stack together, padded to `pad` slots: vmap over their stacked modules. `module_factory` is one
    factory for every member, or a list of one per member of `chunk` (a torch stack of several models, `_torch.groups`:
    modules of one structure, which may differ in their buffers, such as a `nets.Dropout`'s rate); a dummy is built by the
    first member's. With `structure` (a function of a module, `_torch.groups._structure`), the members' modules as built
    are compared with the first's and `StructureMismatch` raised for any other: a module that draws a plain attribute from
    torch's generator when it is built (each member's seeded by its own key) may differ from member to member."""

    # No member draws from torch's generator (`randomness="error"`), which `_LoopFit.seed` seeds for its own.
    seed = None

    def __init__(
        self,
        module_factory,
        chunk: List[_Member],
        pad: int,
        data,
        shapes: _Shapes,
        s: Dict[str, Any],
        structure: Optional[Callable[[Any], Any]] = None,
    ):
        X, Y, M = data
        device = s["device"]
        self.real = len(chunk)
        first = chunk[0]
        slots = chunk + [
            _Member(_DUMMY_KEY + j, stream_key(_DUMMY_KEY + j), first.lr, first.fit, first.val)
            for j in range(pad - len(chunk))
        ]
        factories = list(module_factory) if isinstance(module_factory, (list, tuple)) else [module_factory] * len(chunk)
        if len(factories) != len(chunk):
            raise ValueError(f"{len(factories)} module factories for a stack of {len(chunk)} members")
        factories += [factories[0]] * (pad - len(chunk))
        first_module = _build(factories[0], slots[0], device, s["dtype"])
        check_vmappable(first_module)
        # More than the library's layers, each with weights of its own, whose stacks need no check.
        names = [name for name, _ in first_module.named_parameters(remove_duplicate=False)]
        tied = len(names) > len(list(first_module.parameters())) or bool(views_of_one_memory(first_module))
        own_code = tied or not _counter_only(first_module)
        if own_code:
            _refuse_unstackable(first_module)
        self.state_names = _state_names(first_module, list(first_module.state_dict()))
        self.unsaved_names = _state_names(first_module, _unsaved_buffers(first_module))
        # Built, not copied from `first_module`: a copy's functions made in `__init__` (a lambda, a hook) would still read
        # the module it was copied from.
        base = _build(factories[0], slots[0], device, s["dtype"])
        for sub in base.modules():
            if isinstance(sub, (nets.Linear, nets.Activation)):
                sub.stacked = True
        if device.type != "cpu" and not own_code:  # on a CPU slot by slot is faster (each in cache)
            params, buffers = _stacked_counters(first_module, factories, slots, device, s["dtype"])
        else:
            modules = [first_module] + [
                _build(factory, member, device, s["dtype"]) for factory, member in zip(factories[1:], slots[1:])
            ]
            if structure is not None:
                expected = structure(first_module)
                other = [j for j in range(1, len(chunk)) if structure(modules[j]) != expected]
                if other:
                    raise StructureMismatch(other)
            params, buffers = stack_module_state(modules)
            del modules
        del first_module
        self.base, self.params, self.buffers = base, params, buffers
        step_buffers = [
            f"{name}.step" if name else "step" for name, sub in base.named_modules() if isinstance(sub, nets.Dropout)
        ]
        inputs = s["inputs"]

        def forward_of(module):
            def one(p, b, rows):
                return functional_call(module, (p, b), (inputs(rows),))

            return vmap(one, in_dims=(0, 0, 0), randomness="error")

        self.forward = forward_of(base)

        # Buffers a module may move while it trains (a running mean): each member's are those of its own training, as in the
        # loop, though its slot is computed until the stack's last member stops. `nets.Dropout`'s are counters, set below.
        counters = {
            _joined(prefix, name)
            for prefix, sub in base.named_modules()
            for name in sub._buffers
            if _is_counter(sub, name)
        }
        own = [name for name in buffers if name not in counters]
        if _tied_buffers(base):
            base.register_forward_hook(_refuse_parted(_tied_buffers(base)))

        def one_and_buffers(p, b, rows):
            held = {**p, **b}  # `functional_call` leaves the buffers it ends with here, also those `forward` assigned
            out = functional_call(base, held, (inputs(rows),))
            return out, {name: held[name].detach() for name in own}

        moving_forward = vmap(one_and_buffers, in_dims=(0, 0, 0), randomness="error")

        def trained_forward(rows):
            if not own:
                return self.forward(params, buffers, rows)
            out, moved = moving_forward(params, buffers, rows)
            buffers.update(moved)
            return out

        def where_slot(mask, new, old):
            return torch.where(mask.view((-1,) + (1,) * (new.dim() - 1)), new, old)

        S = len(slots)
        trained = [name for name, p in params.items() if p.requires_grad]
        # What training moves but the optimiser: the buffers, and a parameter without a gradient that `forward` updates (an
        # average of weights). (where it is held, its name, whether a `state_dict` has it).
        saved = set(self.state_names.values())
        moving = [(buffers, name, name in saved) for name in own]
        moving += [(params, name, True) for name, p in params.items() if not p.requires_grad]
        plist = [params[name] for name in trained]
        opt = StackedAdam(plist, [m.lr for m in slots], weight_decay=s["weight_decay"])
        fit_idx, fit_ok = _padded([m.fit for m in slots], max(len(m.fit) for m in slots))
        fit_idx = torch.as_tensor(fit_idx, device=device)
        fit_ok = torch.as_tensor(fit_ok, device=device)
        n_fit = fit_ok.sum(1)
        streams = torch.as_tensor([m.stream for m in slots], dtype=torch.int64, device=device)
        arange = torch.arange(shapes.batch, device=device)
        if s["early"]:
            val_idx, val_ok = _padded([m.val for m in slots], shapes.val_rows)
            vi = torch.as_tensor(val_idx, device=device)
            xv, yv = X[vi], Y[vi]
            mv = M[vi] & torch.as_tensor(val_ok, device=device)[..., None]
        best = {name: params[name].detach().clone() for name in trained}
        best_moving = {name: held[name].clone() for held, name, in_state in moving if in_state}
        best_loss = torch.full((S,), math.inf, dtype=s["dtype"], device=device)
        bad = torch.zeros(S, dtype=torch.long, device=device)
        active = torch.ones(S, dtype=torch.bool, device=device)
        epochs = torch.zeros(S, dtype=torch.long, device=device)
        best_epoch = torch.zeros(S, dtype=torch.long, device=device)
        plain = _plain_state(base) if own_code else {}
        for epoch in range(1, s["max_epochs"] + 1):
            base.train()
            running = active
            before = [held[name].clone() for held, name, _ in moving] if s["early"] else []
            epochs += active.long()
            order = _row_orders(streams, epoch, fit_idx, fit_ok)
            for step in range(shapes.steps):
                pos = torch.gather(order, 1, (step * shapes.batch + arange)[None, :] % n_fit[:, None])
                idx = torch.gather(fit_idx, 1, pos)
                for name in step_buffers:
                    buffers[name].fill_(epoch * _EPOCH_TAG + step + 1)
                out = trained_forward(X[idx])
                per = _member_loss(s["loss_fn"], out, Y[idx], M[idx])
                loss = torch.where(active & torch.isfinite(per), per, torch.zeros_like(per)).sum()
                opt.zero_grad()
                loss.backward()
                if own_code and epoch == 1 and step == 0:
                    _refuse_moved(base, plain)
                opt.step(active)
            if not s["early"]:
                continue
            base.eval()
            with torch.no_grad():
                vl = _member_loss(s["loss_fn"], trained_forward(xv), yv, mv)
                vl = torch.where(torch.isfinite(vl), vl, torch.full_like(vl, math.inf))
                improved = (vl < best_loss) & active
                best_loss = torch.where(improved, vl, best_loss)
                best_epoch = torch.where(improved, torch.full_like(best_epoch, epoch), best_epoch)
                for name in trained:
                    p = params[name]
                    best[name].copy_(torch.where(improved.view((S,) + (1,) * (p.dim() - 1)), p, best[name]))
                for (held, name, in_state), old in zip(moving, before):
                    held[name] = where_slot(running, held[name], old)  # a stopped member's stay
                    if in_state:
                        best_moving[name] = where_slot(improved, held[name], best_moving[name])
                bad = torch.where(improved, torch.zeros_like(bad), bad + active.long())
                active = active & (bad < s["patience"])
            if not bool(active[: self.real].any()):
                break
        with torch.no_grad():
            if s["early"]:
                for name in trained:
                    params[name].copy_(best[name])
                for held, name, in_state in moving:
                    if in_state:
                        held[name] = best_moving[name]
            else:
                best_epoch = epochs.clone()
            for p in params.values():
                p.requires_grad_(False)
            finite = torch.ones(S, dtype=torch.bool, device=device)
            for p in params.values():
                finite &= torch.isfinite(p).reshape(S, -1).all(1)
            failed = ~finite | (~torch.isfinite(best_loss) if s["early"] else torch.zeros_like(finite))
        base.eval()
        if own_code:
            # One call as a forecast's, on copies: what it moves would be moved for every slot whenever one is asked.
            held = [{name: v.clone() for name, v in tensors.items()} for tensors in (params, buffers)]
            with torch.no_grad():
                _, moved = moving_forward(*held, X[: shapes.batch].expand(S, -1, -1))
            _refuse_moved(base, plain)
            for name, v in {**params, **buffers}.items():
                after = moved.get(name, {**held[0], **held[1]}[name])
                if after.shape != v.shape or not bool(((after == v) | ((after != after) & (v != v))).all()):
                    raise NotStackable(
                        f"{type(base).__name__}: forward changes {name!r} when it forecasts, which a stack would do to all its "
                        "networks whenever one of them forecasts"
                    )
        made = [name for name, _ in base.named_buffers() if name not in buffers]
        if made:
            raise NotStackable(
                f"{type(base).__name__}: forward made the buffer {made[0]!r}, registered as None, which a stack holds no "
                "values of its members for (a tensor of its shape can be registered instead)"
            )
        self.slots = S
        self.best_epoch = best_epoch.cpu().numpy()[: self.real]
        self.epochs = epochs.cpu().numpy()[: self.real]
        self.best_val = (best_loss.cpu().numpy() if s["early"] else np.full(S, math.nan))[: self.real]
        self.failed = failed.cpu().numpy()[: self.real]

    def predict(self, rows: "torch.Tensor") -> np.ndarray:
        """rows (real members, m, k), padded to the stack's slots with copies of the first member's."""
        if rows.shape[0] < self.slots:
            rows = torch.cat([rows, rows[:1].expand(self.slots - rows.shape[0], *rows.shape[1:])])
        return self.run_slots(rows)[: self.real]

    def run_slots(self, rows: "torch.Tensor") -> np.ndarray:
        """Every slot's forecasts of its own rows, (slots, m, k) in, (slots, m, outputs) float64 out: a slot's are its own
        whatever the other slots hold (one product per slot on the CPU, one batched product of fixed shape on a GPU)."""
        with torch.no_grad(), _stack_threads(rows.device):
            out = self.forward(self.params, self.buffers, rows.contiguous())
        return out.to(torch.float64).cpu().numpy()

    def state(self, slot: int) -> MemberState:
        """A slot's weights and unsaved buffers under the names its own module has them by, on the CPU."""
        held = {**self.params, **self.buffers}
        return MemberState(
            {name: _on_cpu(name, held.get(at), slot) for name, at in self.state_names.items()},
            {name: _on_cpu(name, held[at], slot) for name, at in self.unsaved_names.items() if at in held},
        )
