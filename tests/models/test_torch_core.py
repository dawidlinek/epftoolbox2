"""The torch core (step 6g): nets, the trainer's determinism, early stopping, the TF32 and thread scope, thread pinning in the
pool initialiser, and the fine-tune helper. Needs the [torch] extra (the torch-extra CI job); skipped without it.

The determinism claims are the research's (`torchmodel/REPORT.md` section 3, `nn/REPORT.md` section 5): a member is bitwise the
same alone and in a padded stack of any size or order, at any thread count, and with other learning rates in the stack; the
loop at one thread is bitwise the same in another process. `epftoolbox2-research/library_check_step6/torch_core/` holds the
check against the research trainer (stk.py) and the measures; the GPU tests here (`-m gpu`) need a CUDA device.
"""

import hashlib
import math
import multiprocessing
import subprocess
import sys
import textwrap
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from epftoolbox2 import nets  # noqa: E402
from epftoolbox2.models import OLSModel  # noqa: E402
from epftoolbox2.models._torch import finetune, runtime, trainer  # noqa: E402
from epftoolbox2.models._torch.optim import StackedAdam  # noqa: E402
from epftoolbox2.models._torch.trainer import MemberSpec, member_split, train_members  # noqa: E402
from epftoolbox2.models import _worker  # noqa: E402
from epftoolbox2.models._fork_check import AUTOGRAD, lost_in_a_fork  # noqa: E402
from epftoolbox2.models._worker import _pool_init  # noqa: E402

# Subprocesses import the library from this checkout, whatever the working directory of the test run.
ROOT = Path(__file__).resolve().parents[2]
K, P, ROWS = 20, 6, 240
FAST = dict(max_epochs=6, patience=3, lr=1e-2, batch_size=32, nominal_rows=200)


def data(seed=0, n=ROWS, k=K, outputs=P):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k))
    y = np.tanh(x[:, :outputs] @ rng.normal(size=(outputs, outputs))) + 0.1 * rng.normal(size=(n, outputs))
    return x, y, rng.normal(size=(7, k))


def mlp(dropout=0.1, hidden=(24, 12)):
    return lambda: nets.MLP(K, P, hidden=hidden, dropout=dropout)


def spans(n_members, first=0):
    """Each member its own span of rows (windows of different starts and lengths, all within the nominal 200)."""
    return [np.arange(first + 3 * i, first + 3 * i + 150 + 7 * (i % 5)) for i in range(n_members)]


def fit(keys, rows, stack="vmap", factory=None, lrs=None, x=None, y=None, mask=None, **kw):
    if x is None:
        x, y, _ = data()
    members = [MemberSpec(k, r, None if lrs is None else lrs[i]) for i, (k, r) in enumerate(zip(keys, rows))]
    settings = dict(FAST, **kw)
    return train_members(factory or mlp(), x, y, mask, members, stack=stack, **settings)


@pytest.fixture
def torch_state():
    """Put back torch's thread count and precision flags after a test that changes them."""
    threads = torch.get_num_threads()
    state = runtime.precision_state()
    yield
    runtime._restore_precision(state)
    torch.set_num_threads(threads)


# --- streams and layers -----------------------------------------------------------------------------------------------


def _stk_pcg_hash(x):
    x = (x * 747796405 + 2891336453) & 0xFFFFFFFF
    w = (((x >> ((x >> 28) + 4)) ^ x) * 277803737) & 0xFFFFFFFF
    return (w >> 22) ^ w


def _stk_net_uniform(base, tag, shape_tail):
    """stk.py's (dnn.py's) net_uniform, copied: the stream the library must keep."""
    c = _stk_pcg_hash((base + ((int(tag) * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF)
    n = int(np.prod(shape_tail))
    j = torch.arange(n, dtype=torch.int64)
    u = _stk_pcg_hash((c[:, None] ^ _stk_pcg_hash(j)[None, :]) & 0xFFFFFFFF)
    return (u.float() + 0.5) / 4294967296.0


def test_counter_streams_are_the_research_trainers():
    keys = [0, 1, 2**31 + 5, 2**32 - 1]
    base = torch.tensor(keys, dtype=torch.int64)
    for tag in (0, 7, nets.INIT_TAG, 300 * 1_000_000 * 8 + 3):
        ref = _stk_net_uniform(base, tag, (3, 5))
        mine = torch.stack([nets.counter_uniform(k, tag, (15,), dtype=torch.float32) for k in keys])
        assert torch.equal(ref, mine)
    assert trainer.stream_key(12 * 1000003 + 4) == int(_stk_pcg_hash(torch.tensor((12 * 1000003 + 4) & 0xFFFFFFFF)))


def test_dropout_mask_is_the_stream_of_its_step_and_number_and_identity_in_eval():
    layer = nets.Dropout(0.3)
    x = torch.ones(4, 50)
    layer.seed.fill_(123)
    layer.step.fill_(1_000_001)
    layer.number = 1
    out = layer(x)
    u = _stk_net_uniform(torch.tensor([123]), 1_000_001 * 8 + 1, (4, 50)).view(4, 50)
    assert torch.equal(out, x * (u >= torch.tensor(0.3)).float() / (1 - torch.tensor(0.3)))
    assert 0.5 < float((out == 0).float().mean()) / 0.3 < 1.5
    layer.step.fill_(1_000_002)
    assert not torch.equal(layer(x), out)
    layer.eval()
    assert torch.equal(layer(x), x)
    with pytest.raises(ValueError):
        nets.Dropout(1.0)


def test_mlp_layers_and_their_counter_init():
    net = nets.MLP(5, 3, hidden=[8, 4], dropout=0.2, activation="tanh")
    kinds = [type(m).__name__ for m in net.net]
    assert kinds == ["Linear", "Activation", "Dropout", "Linear", "Activation", "Dropout", "Linear"]
    assert [m.name for m in net.net if isinstance(m, nets.Activation)] == ["tanh", "tanh"]
    assert [type(m).__name__ for m in nets.MLP(5, 3, hidden=[8], dropout=0.0).net] == ["Linear", "Activation", "Linear"]
    x = torch.randn(4, 6)
    for name, module in (("sigmoid", torch.nn.Sigmoid()), ("silu", torch.nn.SiLU()), ("elu", torch.nn.ELU())):
        assert torch.equal(nets.Activation(name)(x), module(x))  # as torch.nn's module of that name
    nets.seed_counters(net, 77)
    first, last = net.net[0], net.net[6]
    assert torch.equal(first.weight, (2 * nets.counter_uniform(77, nets.INIT_TAG, (5, 8)) - 1) * (1 / math.sqrt(5)))
    assert torch.equal(last.bias, (2 * nets.counter_uniform(77, nets.INIT_TAG + 5, (1, 3)) - 1) * (1 / math.sqrt(4)))
    assert [m.number for m in net.modules() if isinstance(m, nets.Dropout)] == [0, 1]
    assert net(torch.zeros(2, 5)).shape == (2, 3)
    for bad in (dict(activation="swish"), dict(dropout=1.2), dict(hidden=[0])):
        with pytest.raises(ValueError):
            nets.MLP(5, 3, **bad)


def test_stacked_linear_computes_each_slot_as_the_member_alone_in_any_slot():
    """7 x 12 inputs and 6 outputs: a shape where the CPU's batched product (baddbmm) gives odd slots other bits."""
    from torch.func import functional_call, stack_module_state, vmap

    layers = [nets.Linear(12, 6) for _ in range(8)]
    for i, layer in enumerate(layers):
        nets.seed_counters(layer, i)
    base = nets.Linear(12, 6)
    base.stacked = True
    run = vmap(lambda p, rows: functional_call(base, p, (rows,)))
    x = torch.randn(8, 7, 12)
    params, _ = stack_module_state(layers)
    out = run(params, x)
    for i, layer in enumerate(layers):
        assert torch.equal(out[i], layer(x[i].clone()))
    same = {
        name: p.detach()[:1].expand(8, *p.shape[1:]).contiguous().requires_grad_(True) for name, p in params.items()
    }
    rows = x[:1].expand(8, 7, 12).contiguous().requires_grad_(True)
    result = run(same, rows)
    (result * torch.linspace(-1, 1, 42).view(7, 6)).sum().backward()
    for t in (result, same["weight"].grad, same["bias"].grad, rows.grad):
        assert all(torch.equal(t[0], t[s]) for s in range(8))


# --- determinism of the trainer --------------------------------------------------------------------------------------


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_a_member_alone_equals_it_in_padded_stacks_at_each_thread_count(threads, torch_state):
    keys = [101 + i for i in range(16)]
    rows = spans(16)
    x, y, issue = data()
    with runtime.torch_scope("cpu", threads=threads):
        alone = fit(keys[:1], rows[:1], pad_to=16).predict(issue)
        four = fit(keys[:4], rows[:4], pad_to=16).predict(issue)
        sixteen = fit(keys, rows, pad_to=16).predict(issue)
        alone4 = fit(keys[:1], rows[:1], pad_to=4).predict(issue)
        in4 = fit(keys[:4], rows[:4], pad_to=4).predict(issue)
    assert np.array_equal(alone[0], four[0]) and np.array_equal(alone[0], sixteen[0])
    assert np.array_equal(four, sixteen[:4])
    assert np.array_equal(alone4[0], in4[0])
    with runtime.torch_scope("cpu", threads=1):
        reference = fit(keys[:4], rows[:4], pad_to=16).predict(issue)
    assert np.array_equal(four, reference), "a padded stack moved with the thread count"


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@pytest.mark.parametrize("pad", [3, 4])
def test_every_slot_of_a_stack_equals_its_member_alone_with_a_transcendental_activation(activation, pad, torch_state):
    """Batches of 30 rows and 4 forecast rows, 25 hidden units: over the whole stacked tensor (3 x 30 x 25, 4 x 4 x 25) the
    vectorised kernel's scalar tail falls in the last slot and gives it other bits than the member alone (sigmoid, silu, elu,
    softplus); slot by slot every member is its own."""
    _, _, issue = data()
    keys, rows = [101 + i for i in range(pad)], spans(pad)
    kw = dict(pad_to=pad, max_epochs=8, batch_size=30)
    net = lambda: nets.MLP(K, P, hidden=(25,), activation=activation)  # noqa: E731
    with runtime.torch_scope("cpu", threads=1):
        full = fit(keys, rows, factory=net, **kw).predict(issue[:4])
        for slot in range(pad):
            alone = fit([keys[slot]], [rows[slot]], factory=net, **kw).predict(issue[:4])
            assert np.array_equal(alone[0], full[slot]), f"slot {slot} of {pad} moved"


def test_learning_rate_variants_in_one_stack_equal_each_alone():
    lrs = [3e-3, 1e-2, 3e-2, 5e-2] * 2
    keys = [7, 7, 7, 7, 8, 8, 8, 8]
    rows = spans(8)
    _, _, issue = data()
    together = fit(keys, rows, lrs=lrs, pad_to=8).predict(issue)
    for i in (0, 3, 6):
        alone = fit([keys[i]], [rows[i]], lrs=[lrs[i]], pad_to=8).predict(issue)
        assert np.array_equal(alone[0], together[i])
    assert not np.array_equal(together[0], together[1])


@pytest.mark.parametrize("stack", ["vmap", "loop"])
def test_permuting_members_leaves_each_members_result_unchanged(stack):
    keys = [31, 32, 33, 34, 35]
    rows = spans(5)
    _, _, issue = data()
    order = [3, 0, 4, 2, 1]
    a = fit(keys, rows, stack=stack, pad_to=8)
    b = fit([keys[i] for i in order], [rows[i] for i in order], stack=stack, pad_to=8)
    pa, pb = a.predict(issue), b.predict(issue)
    for position, i in enumerate(order):
        assert np.array_equal(pa[i], pb[position])
        assert a.best_epoch[i] == b.best_epoch[position]


def test_per_member_blocks_predict_each_members_own_rows():
    keys, rows = [1, 2, 3], spans(3)
    x, y, issue = data()
    result = fit(keys, rows, pad_to=4)
    blocks = np.stack([issue, issue * 2, issue[::-1]])
    each = result.predict(blocks)
    for i in range(3):
        assert np.array_equal(each[i], result.predict(blocks[i])[i])


_LOOP_SCRIPT = textwrap.dedent(
    """
    import hashlib, sys
    import numpy as np
    import torch
    from epftoolbox2 import nets
    from epftoolbox2.models._torch.trainer import MemberSpec, train_members
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(240, 20))
    y = np.tanh(x[:, :6] @ rng.normal(size=(6, 6))) + 0.1 * rng.normal(size=(240, 6))
    issue = rng.normal(size=(7, 20))
    members = [MemberSpec(5, np.arange(0, 150)), MemberSpec(6, np.arange(40, 200))]
    result = train_members(lambda: nets.MLP(20, 6, hidden=(24, 12), dropout=0.1), x, y, None, members, stack="loop",
                           max_epochs=6, patience=3, lr=1e-2, batch_size=32, nominal_rows=200)
    sys.stdout.write(hashlib.sha256(result.predict(issue).tobytes()).hexdigest())
    """
)


def test_the_loop_at_one_thread_is_bitwise_the_same_in_other_processes(torch_state):
    hashes = [
        subprocess.run(
            [sys.executable, "-c", _LOOP_SCRIPT], capture_output=True, text=True, check=True, cwd=ROOT
        ).stdout.strip()
        for _ in range(2)
    ]
    x, y, issue = data()
    with runtime.torch_scope("cpu", threads=1):  # the forecasts too: the loop's products move with the thread count
        here = train_members(
            mlp(),
            x,
            y,
            None,
            [MemberSpec(5, np.arange(0, 150)), MemberSpec(6, np.arange(40, 200))],
            stack="loop",
            **FAST,
        )
        digest = hashlib.sha256(here.predict(issue).tobytes()).hexdigest()
    assert hashes[0] == hashes[1] == digest


def test_a_member_never_reads_a_row_outside_its_span():
    x, y, issue = data()
    keys, rows = [11, 12], [np.arange(20, 170), np.arange(60, 200)]
    used = np.unique(np.concatenate(rows))
    for stack in ("vmap", "loop"):
        ref = fit(keys, rows, stack=stack, pad_to=4, x=x, y=y).predict(issue)
        x2, y2 = x.copy(), y.copy()
        outside = np.setdiff1d(np.arange(ROWS), used)
        x2[outside], y2[outside] = np.nan, 1e9
        assert np.array_equal(ref, fit(keys, rows, stack=stack, pad_to=4, x=x2, y=y2).predict(issue))
        x3, y3 = x.copy(), y.copy()
        y3[rows[0][-1]] += 100.0  # a row of the first member's span (and the second's) moves both
        assert not np.array_equal(ref[0], fit(keys, rows, stack=stack, pad_to=4, x=x3, y=y3).predict(issue)[0])


def test_the_early_stopping_split_holds_training_dates_only():
    rows = np.arange(30, 180)
    fit_rows, val_rows = member_split(99, rows, 0.2)
    assert len(val_rows) == round(0.2 * len(rows)) and len(fit_rows) + len(val_rows) == len(rows)
    assert set(fit_rows) | set(val_rows) == set(rows) and not set(fit_rows) & set(val_rows)
    assert np.all(np.diff(fit_rows) > 0) and np.all(np.diff(val_rows) > 0)
    again = member_split(99, rows[::-1], 0.2)  # the set of rows decides, not their order
    assert np.array_equal(again[0], fit_rows) and np.array_equal(again[1], val_rows)
    assert not np.array_equal(member_split(100, rows, 0.2)[1], val_rows)
    assert len(member_split(99, rows, 0.0)[1]) == 0


def test_masked_target_slots_do_not_count():
    x, y, issue = data()
    mask = np.ones_like(y, dtype=bool)
    mask[::5, 2] = False
    keys, rows = [3], [np.arange(0, 180)]
    ref = fit(keys, rows, mask=mask, x=x, y=y).predict(issue)
    y2 = y.copy()
    y2[~mask] = np.nan
    assert np.array_equal(ref, fit(keys, rows, x=x, y=y2).predict(issue))  # NaN is a missing slot too
    y2[~mask] = 1e6
    assert np.array_equal(ref, fit(keys, rows, mask=mask, x=x, y=y2).predict(issue))


class Planted:
    """L1, until `after` training steps: then gradient ascent, so the weights run away and the early-stopping loss (computed
    without grad, so always plain L1) gets worse."""

    def __init__(self, after):
        self.after, self.calls = after, 0

    def __call__(self, prediction, target):
        err = (prediction - target).abs()
        if torch.is_grad_enabled():
            self.calls += 1
            if self.calls > self.after:
                return -50.0 * err
        return err


@pytest.mark.parametrize("stack", ["vmap", "loop"])
def test_early_stopping_restores_the_best_weights_after_a_planted_divergence(stack):
    _, _, issue = data()
    keys, rows = [21], [np.arange(0, 200)]
    steps = trainer._plan([MemberSpec(21, rows[0])], ROWS, 0.2, 1e-2, 200, 32, np.ones((ROWS, P), bool))[1].steps
    diverge_after = 5
    planted = fit(keys, rows, stack=stack, loss=Planted(diverge_after * steps), max_epochs=40, patience=4, lr=3e-3)
    best = int(planted.best_epoch[0])
    assert 1 <= best <= diverge_after < planted.stats["epochs"][0]
    plain = fit(keys, rows, stack=stack, max_epochs=best, patience=4, lr=3e-3)
    assert int(plain.best_epoch[0]) == best
    assert np.array_equal(planted.predict(issue), plain.predict(issue))


class Centred(torch.nn.Module):
    """A layer on inputs less their running mean, a buffer the training forward moves: in place or by assignment, in the
    `state_dict` or left out of it."""

    def __init__(self, k, outputs, persistent, assigned):
        super().__init__()
        self.layer = nets.Linear(k, outputs)
        self.assigned = assigned
        self.register_buffer("mean", torch.zeros(k), persistent=persistent)

    def forward(self, x):
        if self.training:
            step = 0.1 * (x.detach().mean(-2) - self.mean)
            if self.assigned:
                self.mean = self.mean + step
            else:
                self.mean.add_(step)
        return self.layer(x - self.mean)


@pytest.mark.parametrize("assigned", [False, True], ids=["in-place", "assigned"])
@pytest.mark.parametrize("persistent", [True, False], ids=["saved", "unsaved"])
def test_a_buffer_that_moves_in_training_is_the_members_own_in_a_stack(persistent, assigned):
    """A stack computes a member that has stopped until its last one stops, and used to go on moving its buffer: its forecasts
    depended on the others and weren't the loop's, whose buffers end with the member's training (the best epoch's, in the
    `state_dict`). An assigned buffer never moved at all."""
    _, _, issue = data()
    keys, rows = [1, 2, 3, 4], spans(4)
    how = dict(
        factory=lambda: Centred(K, P, persistent, assigned),
        lrs=[3e-2, 1e-2, 3e-3, 1e-3],
        dtype="float64",
        max_epochs=40,
        patience=2,
    )
    loop, stacked = fit(keys, rows, stack="loop", **how), fit(keys, rows, pad_to=8, **how)
    assert loop.best_epoch.tolist() == stacked.best_epoch.tolist()
    assert len(set(loop.best_epoch.tolist())) > 1  # they stop at other epochs, or nothing would be left to move
    np.testing.assert_allclose(stacked.predict(issue), loop.predict(issue), rtol=0, atol=1e-10)


class Moments(torch.nn.Module):
    """Two running statistics registered with one tensor, each moved in place or assigned (then they part)."""

    def __init__(self, n_inputs, n_outputs, assigned=True):
        super().__init__()
        zeros = torch.zeros(n_inputs)
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.assigned = assigned
        self.register_buffer("mean", zeros)
        self.register_buffer("square", zeros)

    def forward(self, x):
        if self.training and self.assigned:
            self.mean = 0.9 * self.mean + 0.1 * x.detach().mean(-2)
            self.square = 0.9 * self.square + 0.1 * (x.detach() ** 2).mean(-2)
        elif self.training:
            self.mean.mul_(0.9).add_(0.1 * x.detach().mean(-2))
        return self.layer((x - self.mean) / torch.sqrt((self.square - self.mean**2).clamp_min(0) + 1.0))


class Counted(torch.nn.Module):
    """A buffer registered as an integer that training assigns a float."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("n", torch.tensor(0))

    def forward(self, x):
        if self.training:
            self.n = self.n + 0.01
        return self.layer(x) + self.n


class Averaged(torch.nn.Module):
    """A running mean in a parameter without a gradient."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.mean = torch.nn.Parameter(torch.zeros(n_inputs), requires_grad=False)

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                self.mean.add_(0.1 * (x.detach().mean(-2) - self.mean))
        return self.layer(x - self.mean)


class CentredDropout(nets.Dropout):
    """The library's dropout with a buffer of its own."""

    def __init__(self, k):
        super().__init__(0.1)
        self.register_buffer("mean", torch.zeros(k), persistent=False)

    def forward(self, x):
        if self.training:
            self.mean.add_(0.1 * (x.detach().mean(-2) - self.mean))
        return super().forward(x - self.mean)


class Lazy(torch.nn.Module):
    """A buffer that the first training batch makes."""

    def __init__(self, n_inputs, n_outputs, persistent=False):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("mean", None, persistent=persistent)

    def forward(self, x):
        if self.training:
            mean = x.detach().mean(-2)
            self.mean = mean if self.mean is None else self.mean + 0.1 * (mean - self.mean)
        return self.layer(x if self.mean is None else x - self.mean)


class Scaled(torch.nn.Module):
    """Two constants registered with one tensor."""

    def __init__(self, n_inputs):
        super().__init__()
        ones = torch.ones(n_inputs)
        self.register_buffer("scale", ones)
        self.register_buffer("width", ones)

    def forward(self, x):
        return x * self.scale / (1 + self.width)


class ScaledTwice(torch.nn.Module):
    """One layer of them under two names."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.a = self.b = Scaled(n_inputs)
        self.layer = nets.Linear(n_inputs, n_outputs)

    def forward(self, x):
        return self.layer(self.b(self.a(x)))


ODD_MODULES = {
    "one constant in a layer used twice": lambda: ScaledTwice(K, P),
    "one tensor in place": lambda: Moments(K, P, assigned=False),
    "integer assigned a float": lambda: Counted(K, P),
    "parameter without a gradient": lambda: Averaged(K, P),
    "dropout with a buffer": lambda: torch.nn.Sequential(CentredDropout(K), nets.Linear(K, P)),
}


@pytest.mark.parametrize("early_stopping", [0.2, 0.0])
@pytest.mark.parametrize("which", ODD_MODULES)
def test_whatever_training_moves_ends_in_a_stack_as_in_the_loop(which, early_stopping):
    """In float32, the library's own: a move to another dtype would part two buffers of one tensor."""
    _, _, issue = data()
    how = dict(factory=ODD_MODULES[which], lrs=[3e-2, 1e-2, 3e-3, 1e-3], patience=2, early_stopping=early_stopping)
    how["max_epochs"] = 40 if early_stopping else 3
    loop = fit([1, 2, 3, 4], spans(4), stack="loop", **how)
    stacked = fit([1, 2, 3, 4], spans(4), pad_to=8, **how)
    assert loop.best_epoch.tolist() == stacked.best_epoch.tolist()
    assert not early_stopping or len(set(loop.best_epoch.tolist())) > 1
    np.testing.assert_allclose(stacked.predict(issue), loop.predict(issue), rtol=0, atol=2e-5)


class ByList(torch.nn.Module):
    """Reads its weights from a plain list, as hand-written cells do."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(0.1 * torch.randn(K, P))
        self.bias = torch.nn.Parameter(torch.zeros(P))
        self.held = [self.weight, self.bias]

    def forward(self, x):
        weight, bias = self.held
        return x @ weight + bias


class ByFunction(torch.nn.Module):
    """Calls its layers through a function made in `__init__`."""

    def __init__(self):
        super().__init__()
        self.body, self.head = nets.Linear(K, 4), nets.Linear(4, P)
        self.net = lambda x: self.head(torch.tanh(self.body(x)))

    def forward(self, x):
        return self.net(x)


class Hooked(torch.nn.Module):
    """A hook, a function over the module, keeps a running mean that `forward` reads."""

    def __init__(self):
        super().__init__()
        self.layer = nets.Linear(K, P)
        self.register_buffer("mean", torch.zeros(K))

        def track(module, args, out):
            if self.training:
                self.mean.mul_(0.9).add_(0.1 * args[0].detach().mean(-2))

        self.layer.register_forward_hook(track)

    def forward(self, x):
        return self.layer(x) + self.mean.sum()


class Drawn(torch.nn.Module):
    """A projection drawn when it is built, kept as a plain attribute."""

    def __init__(self):
        super().__init__()
        self.projection = torch.randn(K, 4)
        self.layer = nets.Linear(4, P)

    def forward(self, x):
        return self.layer(x @ self.projection)


class Calls(torch.nn.Module):
    """Counts its calls in a plain attribute, those in training or the others."""

    def __init__(self, training):
        super().__init__()
        self.layer = nets.Linear(K, P)
        self.counted, self.count = training, 0

    def forward(self, x):
        self.count += self.training == self.counted
        return self.layer(x) + 0.01 * self.count


class Average(torch.nn.Module):
    """A running mean in a plain tensor."""

    def __init__(self):
        super().__init__()
        self.layer = nets.Linear(K, P)
        self.mean = torch.zeros(K)

    def forward(self, x):
        if self.training:
            self.mean = 0.9 * self.mean + 0.1 * x.detach().mean(-2)
        return self.layer(x - self.mean)


class Viewed(torch.nn.Module):
    """A buffer over a weight's own memory, which training moves with it."""

    def __init__(self):
        super().__init__()
        self.layer = nets.Linear(K, P)
        self.register_buffer("weight", self.layer.weight.detach())

    def forward(self, x):
        return self.layer(x) + self.weight.sum()


class Forward(torch.nn.Module):
    """A layer whose output `move(self, x)` shifts: what the module keeps in `kept`, and how it moves it, is the case's."""

    def __init__(self, kept, move, prepare=lambda self: None):
        super().__init__()
        self.layer = nets.Linear(K, P)
        self.register_buffer("mean", torch.zeros(K))
        self.kept, self.move = kept(), move
        prepare(self)

    def forward(self, x):
        return self.layer(x) + self.move(self, x)


class Clock:
    """An object that shows nothing of its state."""

    def __init__(self):
        self.now = 0.0


def _tick(self, x):
    self.kept += self.training
    return 0.01 * self.kept


def _cool(self, x):
    if self.training:
        self.kept["temperature"] *= 0.97
    return self.kept["temperature"]


def _clock(self, x):
    self.kept.now += 0.01 * self.training
    return self.kept.now


def _draw(self, x):
    return 0.1 * float(self.kept.normal()) if self.training else 0.0


def _first_mean(self, x):
    if self.training:
        now = x.detach().mean()
        self.kept = now if self.kept is None else 0.9 * self.kept + 0.1 * now
    return self.kept


def _listed_mean(self, x):
    if self.training:
        self.mean.mul_(0.9).add_(0.1 * x.detach().mean(-2))
    return self.kept[0].sum()


def _adapt(self, x):
    if not self.training:
        self.mean = 0.9 * self.mean + 0.1 * x.detach().mean(-2)
    return self.mean.sum()


def _sparse_sum(self, x):
    return torch.sparse.mm(self.mix, x.T).T.sum(-1, keepdim=True)


def _tie(self):
    self.other = nets.Linear(K, P)
    self.other.weight.data = self.layer.weight.data


def _start(self):
    self.kept = self.layer.weight.detach()


def _hide(self):
    self.kept = [torch.nn.Linear(K, P)]


UNSTACKED = {
    "a plain tensor moved in place": (
        lambda: Forward(lambda: torch.zeros(()), _tick),
        "changes the plain attribute 'kept'",
    ),
    "a number in a dict": (lambda: Forward(lambda: {"temperature": 1.0}, _cool), "changes the plain attribute 'kept'"),
    "a number in an object": (lambda: Forward(Clock, _clock), "changes the plain attribute 'kept'|aren't built alike"),
    "a numpy generator": (
        lambda: Forward(lambda: np.random.default_rng(3), _draw),
        "changes the plain attribute 'kept'|aren't built alike",
    ),
    "a mean that starts as None": (lambda: Forward(lambda: None, _first_mean), "changes the plain attribute 'kept'"),
    "a buffer read from a list": (
        lambda: Forward(list, _listed_mean, lambda self: self.kept.append(self.mean)),
        "'kept' holds weights, a buffer or a layer",
    ),
    "a buffer moved by a forecast": (lambda: Forward(list, _adapt), "changes 'mean' when it forecasts"),
    "weights tied through .data": (
        lambda: Forward(list, lambda self, x: self.other(x), _tie),
        "'other.weight' is a view of 'layer.weight'",
    ),
    "its first weights, detached": (
        lambda: Forward(list, lambda self, x: (self.layer.weight - self.kept).sum(), _start),
        "'kept' holds weights, a buffer or a layer",
    ),
    "a sparse buffer": (
        lambda: Forward(list, _sparse_sum, lambda self: self.register_buffer("mix", torch.eye(K).to_sparse())),
        "'mix' is a sparse tensor",
    ),
    "a layer in a list": (
        lambda: Forward(list, lambda self, x: self.kept[0](x), _hide),
        "'kept' holds weights, a buffer or a layer",
    ),
    "two buffers of one tensor, assigned": (lambda: Moments(K, P), "registered with one tensor"),
    "a buffer made by forward": (lambda: Lazy(K, P), "registered as None"),
    "a buffer over a weight's memory": (Viewed, "is a view of"),
    "weights in a list": (ByList, "'held' holds weights, a buffer or a layer"),
    "a function made in __init__": (ByFunction, "aren't built alike"),
    "an attribute drawn at build": (Drawn, "aren't built alike"),
    "a count of training calls": (lambda: Calls(True), "changes the plain attribute 'count'"),
    "a count of the other calls": (lambda: Calls(False), "changes the plain attribute 'count'"),
    "a mean in a plain tensor": (Average, "changes the plain attribute 'mean'"),
}


@pytest.mark.parametrize("keys", [[1, 2], [1]], ids=["two networks", "one"])
@pytest.mark.parametrize("factory, match", UNSTACKED.values(), ids=list(UNSTACKED))
def test_a_module_no_stack_computes_trains_in_a_loop(monkeypatch, factory, match, keys):
    """Weights in a list, or behind a function, never trained in a stack, and two seeds shared the first's projection: other
    forecasts than the loop's by up to 16 EUR/MWh, and no word of it."""
    monkeypatch.setattr(trainer, "_LOOPED", set())
    _, _, issue = data()
    loop = fit(keys, spans(len(keys)), factory=factory, stack="loop")
    if len(keys) == 1 and factory in (
        ByFunction,
        Drawn,
    ):  # one network, built as the stack's: a stack of one computes it
        stacked = fit(keys, spans(1), factory=factory, pad_to=2)
        assert stacked.stats["stacks"] == 1
        np.testing.assert_allclose(stacked.predict(issue), loop.predict(issue), rtol=1e-4, atol=1e-4)
        return
    with pytest.warns(RuntimeWarning, match=match):
        fallen = fit(keys, spans(len(keys)), factory=factory, pad_to=2)
    assert fallen.stats["stacks"] == 0
    for _ in range(2):  # a forecast may move what the next one starts from
        assert np.array_equal(fallen.predict(issue), loop.predict(issue))
    assert fallen.stats["epochs"].tolist() == loop.stats["epochs"].tolist()


def _turn(self):
    self.other = nets.Linear(P, K)
    self.other.weight.data = self.layer.weight.data.T


def _count(self):
    """A step count and a scale it drives, read through a list; the count has a second name."""
    count = torch.zeros(())
    self.register_buffer("count", count)
    self.register_buffer("steps", count)
    self.kept = [self.count, {"steps": self.steps}]


def _counted(self, x):
    if self.training:
        self.count += 1
    return self.kept[0] * x[..., :1] / 100 + self.kept[1]["steps"] / 50 + self.steps / 50


# Modules whose tensors share memory, which `Module.to` parts: (the extra term, what sets it up).
SHARING = {
    "weights tied through .data": (lambda self, x: self.other(x), _tie),
    "a transposed view of the weights": (lambda self, x: torch.tanh(x) @ self.other.weight.T, _turn),
    "a buffer read from a list": (_listed_mean, lambda self: setattr(self, "kept", [self.mean])),
    "a count with two names, read from a list": (_counted, _count),
}


def _sharing(name, built=torch.float32):
    """The module, built with weights and buffers of dtype `built`."""
    extra, setup = SHARING[name]

    def factory():
        torch.set_default_dtype(built)
        try:
            return Forward(list, extra, setup)
        finally:
            torch.set_default_dtype(torch.float32)

    return factory


@pytest.mark.parametrize("name", SHARING)
def test_what_shares_memory_still_does_after_a_move(name):
    """A move to float64 parts tensors as one to a GPU does: the weights then trained apart, and a list kept the buffer as it was
    built, up to 13 scaled units from the module that is built in float64, which moves nothing. Moved together, equal to it."""
    _, _, issue = data()
    settings = dict(stack="loop", max_epochs=6, early_stopping=0.0, dtype="float64")
    built, moved = (
        fit([1, 2], spans(2), factory=_sharing(name, dtype), **settings) for dtype in (torch.float64, torch.float32)
    )
    assert np.array_equal(moved.predict(issue), built.predict(issue))
    trainer._LOOPED.clear()
    with pytest.warns(RuntimeWarning, match="is a view of|holds weights, a buffer or a layer"):
        fallen = fit([1, 2], spans(2), factory=_sharing(name), **{**settings, "stack": "vmap"})
    assert np.array_equal(fallen.predict(issue), built.predict(issue))


class Reader(torch.nn.Module):
    """Reads another layer's weight, registered here as a buffer."""

    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, x):
        return torch.tanh(x) @ self.weight.T


def test_moved_keeps_a_weight_registered_as_a_buffer_and_views_of_another_dtype():
    """A layer moved before the weight's own kept a copy of it as it was built, and a mask read from a byte buffer came back as
    bytes, of which `~` is true everywhere."""
    from epftoolbox2.models._torch.moving import moved

    layer = nets.Linear(K, P)
    net = torch.nn.Module()
    net.read, net.layer = Reader(layer.weight), layer
    net.register_buffer("flags", torch.tensor([1, 0, 1], dtype=torch.uint8))
    net.register_buffer("keep", net.flags.view(torch.bool))
    net.kept = [net.flags]
    values = torch.tensor([1.5, 2.5, -1.0])
    net.register_buffer("values", values)
    net.register_buffer("bits", values.view(torch.int32))
    bits = net.bits.tolist()
    moved(net, torch.device("cpu"), torch.float64)
    assert net.read.weight is net.layer.weight and net.layer.weight.dtype == torch.float64
    assert net.keep.tolist() == [True, False, True] and (~net.keep).tolist() == [False, True, False]
    net.flags[1] = 1
    assert net.keep.tolist() == [True, True, True] and net.kept[0] is net.flags
    assert net.values.tolist() == [1.5, 2.5, -1.0] and net.bits.tolist() == bits and net.bits.dtype == torch.int32
    before = {name: value.dtype for name, value in net.state_dict().items()}
    net.kept.append(net.layer.weight)
    moved(net, torch.device("meta"))  # a device without a dtype casts nothing; torch makes new parameters for this one
    assert {name: value.dtype for name, value in net.state_dict().items()} == before
    assert {value.device.type for value in net.state_dict().values()} == {"meta"}
    assert net.read.weight is net.layer.weight is net.kept[1] and isinstance(net.layer.weight, torch.nn.Parameter)


@pytest.mark.parametrize("part", [0, 1], ids=["its first row", "its second"])
@pytest.mark.parametrize("first", ["part", "whole"])
def test_moved_keeps_buffers_over_one_numpy_array_together(part, first):
    """Each `torch.from_numpy` makes a storage of its own over the array's memory: the move read past the end of a part, or took
    one that starts elsewhere for another memory."""
    from epftoolbox2.models._torch.moving import moved

    stats = np.arange(8.0).reshape(2, 4)
    tensors = {"part": torch.from_numpy(stats[part]), "whole": torch.from_numpy(stats)}
    net = torch.nn.Module()
    for name in (first, *(name for name in tensors if name != first)):
        net.register_buffer(name, tensors[name])
    net.kept = [torch.from_numpy(stats[:, 1:3].copy()), torch.from_numpy(stats)[:, 2]]
    moved(net, torch.device("cpu"), torch.float32)
    assert np.array_equal(net.whole.numpy(), stats) and np.array_equal(net.part.numpy(), stats[part])
    assert net.kept[1].tolist() == [2.0, 6.0] and net.kept[0].dtype == torch.float64  # one of its own stays
    net.part.fill_(-1.0)
    assert net.whole[part].tolist() == [-1.0] * 4 and net.whole[1 - part].tolist() == stats[1 - part].tolist()
    assert net.kept[1][part] == -1.0


def test_one_weight_of_two_library_layers_starts_as_the_module_builds_it():
    """On a GPU a stack of library layers alone drew the shared weight as the first layer's, a module as the last one's."""

    def factory():
        net = torch.nn.Sequential(nets.Linear(K, K), nets.Activation("relu"), nets.Linear(K, K), nets.Linear(K, P))
        net[2].weight = net[0].weight
        return net

    _, _, issue = data()
    with runtime.torch_scope("cpu", threads=1):
        loop, stacked = (fit([1, 2], spans(2), factory=factory, stack=s, pad_to=2) for s in ("loop", "vmap"))
    assert stacked.stats["stacks"] == 1
    np.testing.assert_allclose(stacked.predict(issue), loop.predict(issue), rtol=1e-4, atol=1e-4)


def test_library_layers_tied_through_data_train_in_a_loop():
    """A stack of the library's layers alone went unchecked, and untied them."""

    def factory():
        net = torch.nn.Sequential(nets.Linear(K, K), nets.Activation("relu"), nets.Linear(K, K), nets.Linear(K, P))
        net[2].weight.data = net[0].weight.data
        return net

    trainer._LOOPED.clear()
    _, _, issue = data()
    with runtime.torch_scope(
        "cpu", threads=1
    ):  # as a worker's, and a stack's: a product's bits move with the thread count
        loop = fit([1, 2], spans(2), factory=factory, stack="loop")
        with pytest.warns(RuntimeWarning, match="is a view of"):
            fallen = fit([1, 2], spans(2), factory=factory, pad_to=2)
        assert np.array_equal(fallen.predict(issue), loop.predict(issue))


def test_moved_changes_nothing_but_where_the_tensors_are():
    """Every way to hold a shared tensor, there and back: the objects that `Module.to` keeps are kept, a free plain tensor stays,
    and two halves of one memory, which share no value, get memories of their own."""
    from epftoolbox2.models._torch.moving import moved

    net = Forward(list, _counted, _count)
    _tie(net)
    net.row, net.free = net.layer.weight.data[1], torch.ones(2)
    halves = torch.arange(6.0)
    net.register_buffer("low", halves[:3])
    net.register_buffer("high", halves[3:])
    net.register_buffer("wide", torch.arange(3.0).expand(4, 3))
    net.kept.append((net.count, net.kept))  # a list that holds itself
    weight, before = net.layer.weight, {k: v.clone() for k, v in net.state_dict().items()}
    assert moved(net, torch.device("cpu"), torch.float32) is net and net.kept[0] is net.count  # nothing to move
    for dtype in (torch.float64, torch.float32):
        assert moved(net, torch.device("cpu"), dtype) is net
        assert {v.dtype for v in net.state_dict().values()} == {dtype}
        assert all(torch.equal(v, before[k].to(dtype)) for k, v in net.state_dict().items())
        assert net.layer.weight is weight and net.free.dtype == torch.float32
        assert net.count is net.steps is net.kept[0] is net.kept[1]["steps"] is net.kept[2][0]
        assert net.kept[2][1] is net.kept
        with torch.no_grad():
            net.layer.weight[1, 0] += 1
        assert net.other.weight[1, 0] == net.row[0] == net.layer.weight[1, 0]
        assert net.low.untyped_storage().data_ptr() != net.high.untyped_storage().data_ptr()
        before = {k: v.clone() for k, v in net.state_dict().items()}


@pytest.mark.parametrize("early_stopping", [0.2, 0.0])
def test_a_module_with_constants_and_a_training_mean_stays_in_its_stack(recwarn, early_stopping):
    """The refusals above are of what moves, not of plain attributes."""

    def mean(self, x):
        if self.training:
            self.mean.mul_(0.9).add_(0.1 * x.detach().mean(-2))
        return self.kept["scale"] * self.mean.sum() + self.kept["sizes"][0] * self.kept["grid"].sum()

    def factory():
        return Forward(lambda: {"scale": 0.5, "sizes": [1, 2], "grid": torch.ones(2), "of": Clock}, mean)

    _, _, issue = data()
    loop, stacked = (
        fit([1, 2], spans(2), factory=factory, stack=stack, pad_to=2, early_stopping=early_stopping)
        for stack in ("loop", "vmap")
    )
    assert stacked.stats["stacks"] == 1 and not [w for w in recwarn if w.category is RuntimeWarning]
    np.testing.assert_allclose(stacked.predict(issue), loop.predict(issue), rtol=1e-4, atol=1e-4)


class Steps(torch.nn.Module):
    """Refers to its registered layers in a list and by a method of one, and holds a sparse constant and a bfloat16 one."""

    def __init__(self):
        super().__init__()
        self.a, self.b = nets.Linear(K, 4), nets.Linear(4, P)
        self.steps, self.last = [self.a, self.b], self.b.forward
        self.half = torch.ones(2, dtype=torch.bfloat16)
        self.grid = torch.eye(K).to_sparse()

    def forward(self, x):
        return self.last(torch.tanh(self.steps[0](x))) + self.half.sum().to(x.dtype)


@pytest.mark.parametrize("keys", [[1, 2], [1]], ids=["two networks", "one"])
def test_a_module_that_refers_to_its_own_layers_stays_in_its_stack(recwarn, keys):
    """A layer in a list differed by its `training` flag alone, and a sparse or bfloat16 tensor stopped the run."""
    _, _, issue = data()
    loop, stacked = (fit(keys, spans(len(keys)), factory=Steps, stack=stack, pad_to=2) for stack in ("loop", "vmap"))
    print([str(w.message) for w in recwarn])
    np.testing.assert_allclose(stacked.predict(issue), loop.predict(issue), rtol=1e-4, atol=1e-4)
    assert stacked.stats["stacks"] == 1 and not [w for w in recwarn if w.category is RuntimeWarning]


def test_a_hook_over_the_module_moves_the_stack_s_own_buffers():
    """The stack's module is built as the others are: a copy's hook moved the buffers of the module it was copied from."""
    _, _, issue = data()
    loop, stacked = (fit([1], spans(1), factory=Hooked, stack=stack, pad_to=2) for stack in ("loop", "vmap"))
    np.testing.assert_allclose(stacked.predict(issue), loop.predict(issue), rtol=1e-4, atol=1e-4)


def test_without_early_stopping_every_member_trains_max_epochs_and_keeps_its_last_weights():
    for stack in ("vmap", "loop"):
        result = fit([1, 2], spans(2), stack=stack, early_stopping=0.0, max_epochs=4, pad_to=2)
        assert result.best_epoch.tolist() == [4, 4] and result.stats["epochs"].tolist() == [4, 4]
        assert result.stats["val_rows"] == 0 and result.failed.tolist() == [False, False]


@pytest.mark.parametrize("stack", ["vmap", "loop"])
def test_a_member_that_never_has_a_finite_early_stopping_loss_is_failed_not_its_initial_weights(stack):
    """lr=1e30 diverges in the first epoch: nothing improves on an infinite loss, so its 'best' weights would be the untrained
    ones, finite forecasts reported as trained."""
    _, _, issue = data()
    result = fit([5, 6], spans(2), stack=stack, lrs=[1e30, 1e-2], max_epochs=30, patience=3, pad_to=4)
    assert result.failed.tolist() == [True, False]
    assert result.best_epoch[0] == 0 and result.best_epoch[1] > 0 and np.isinf(result.stats["best_val"][0])
    forecasts = result.predict(issue)
    assert np.isnan(forecasts[0]).all() and np.isfinite(forecasts[1]).all()


class TorchDropoutNet(torch.nn.Module):
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_inputs, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, n_outputs)
        )

    def forward(self, x):
        return self.net(x)


class BatchNormNet(torch.nn.Module):
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_inputs, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, n_outputs)
        )

    def forward(self, x):
        return self.net(x)


class RandomNet(torch.nn.Module):
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.lin = torch.nn.Linear(n_inputs, n_outputs)

    def forward(self, x):
        return self.lin(x) + 0.01 * torch.randn_like(x[:, :1])


@pytest.mark.parametrize("module", [TorchDropoutNet, BatchNormNet])
def test_torch_dropout_and_batch_norm_are_refused_under_vmap_and_run_in_the_loop(module):
    with pytest.raises(ValueError, match="nets.Dropout"):
        fit([1], spans(1), factory=lambda: module(K, P), stack="vmap", pad_to=2)
    _, _, issue = data()
    alone = fit([1], spans(1), factory=lambda: module(K, P), stack="loop").predict(issue)
    pair = fit([2, 1], [spans(2)[1], spans(1)[0]], factory=lambda: module(K, P), stack="loop").predict(issue)
    assert np.array_equal(alone[0], pair[1]), "the loop seeds torch's generator per member"


def test_a_random_operation_in_forward_is_refused_under_vmap():
    with pytest.raises(RuntimeError, match="random"):
        fit([1], spans(1), factory=lambda: RandomNet(K, P), stack="vmap", pad_to=2)


def l1_times_two(prediction, target):  # a loss by import path: elementwise, the library masks and reduces
    return 2 * (prediction - target).abs()


def test_losses_by_name_import_path_and_callable():
    _, _, issue = data()
    by_path = fit([4], spans(1), loss=f"{__name__}:l1_times_two").predict(issue)
    by_callable = fit([4], spans(1), loss=l1_times_two).predict(issue)
    assert np.array_equal(by_path, by_callable)
    assert np.isfinite(fit([4], spans(1), loss="mse").predict(issue)).all()
    with pytest.raises(ValueError, match="elementwise"):
        fit([4], spans(1), loss=lambda p, t: (p - t).abs().mean())
    for bad in ("huber", "nomodule:"):
        with pytest.raises(ValueError):
            fit([4], spans(1), loss=bad)


def test_named_blocks_reach_the_module_as_views():
    class Blocks(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nets.Linear(8, P), nets.Linear(K - 8, P)

        def forward(self, blocks):
            return self.a(blocks["a"]) + self.b(blocks["b"])

    _, _, issue = data()
    blocks = {"a": slice(0, 8), "b": slice(8, K)}
    alone = fit([5], spans(1), factory=Blocks, blocks=blocks, pad_to=4).predict(issue)
    pair = fit([6, 5], spans(2)[::-1], factory=Blocks, blocks=blocks, pad_to=4).predict(issue)
    assert np.array_equal(alone[0], pair[1])


def test_shapes_are_fixed_by_the_configuration_and_bad_calls_raise():
    result = fit([1], [np.arange(100)], nominal_rows=200)
    assert result.stats["steps_per_epoch"] == 5 and result.stats["val_rows"] == 40  # round(0.8 * 200) / 32; 0.2 * 200
    with pytest.raises(ValueError, match="nominal_rows"):
        fit([1], [np.arange(230)], nominal_rows=200)
    for stack in ("vmap", "loop"):  # without nominal_rows, members of different lengths would shape each other
        with pytest.raises(ValueError, match="give nominal_rows"):
            fit([1, 2], [np.arange(150), np.arange(180)], stack=stack, nominal_rows=None)
        same = fit([1, 2], [np.arange(150), np.arange(10, 160)], stack=stack, nominal_rows=None, pad_to=2)
        assert same.stats["nominal_rows"] == 150
    with pytest.raises(ValueError, match="outside"):
        fit([1], [np.arange(ROWS - 5, ROWS + 5)])
    with pytest.raises(ValueError, match="seed_key"):
        fit([-1], [np.arange(50)])
    x, y, _ = data()
    x[10, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit([1], [np.arange(50)], x=x, y=y)


def test_stacked_adam_freezes_an_inactive_member_exactly():
    p = torch.zeros(3, 2, requires_grad=True)
    opt = StackedAdam([p], [0.1, 0.2, 0.1])
    for active in ([True, True, True], [True, False, True]):
        before = p.detach().clone()
        (p * torch.tensor([[1.0], [1.0], [2.0]])).sum().backward()
        opt.step(torch.tensor(active))
        opt.zero_grad()
    assert torch.equal(p[1], before[1]) and not torch.equal(p[0], before[0])
    assert torch.allclose(p[0], -0.2 * torch.ones(2)) and torch.allclose(p[2], -0.2 * torch.ones(2))


# --- the scope, the runtime fields and the pool initialiser ----------------------------------------------------------


def _legacy():
    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )


@pytest.mark.parametrize("raise_inside", [False, True])
def test_torch_scope_puts_back_tf32_flags_precision_and_threads(raise_inside, torch_state):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("medium")
    torch.set_num_threads(3)
    before, state = _legacy(), runtime.precision_state()

    class Boom(Exception):
        pass

    try:
        with runtime.torch_scope("cpu", tf32=False, threads=1) as device:
            assert device == torch.device("cpu")
            assert _legacy() == (False, False, "highest") and torch.get_num_threads() == 1
            with runtime.torch_scope("cpu", tf32=True, threads=2):
                assert _legacy() == (True, True, "high") and torch.get_num_threads() == 2
            assert _legacy() == (False, False, "highest") and torch.get_num_threads() == 1
            if raise_inside:
                raise Boom
    except Boom:
        assert raise_inside
    assert _legacy() == before and runtime.precision_state() == state and torch.get_num_threads() == 3


def test_torch_scope_puts_back_a_state_set_through_the_new_interface(torch_state):
    if not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        pytest.skip("this torch has no fp32_precision attributes")
    torch.backends.cuda.matmul.fp32_precision = (
        "tf32"  # the legacy flags can't express this mix: they refuse to be read
    )
    state = runtime.precision_state()
    with runtime.torch_scope("cpu", tf32=False, threads=None):
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert runtime.precision_state() == state


def test_runtime_fields_are_resolved_settings():
    fields = runtime.runtime_fields(device="cpu")
    capability = torch.backends.cpu.get_cpu_capability()
    assert fields == {
        "torch": torch.__version__,
        "device": "cpu",
        "dtype": "float32",
        "tf32": False,
        "threads_per_fit": 1,
        "stack": "loop",
        "pad_to": None,
        "cpu_capability": capability,  # AVX2 against the generic kernels moved a fit by 1e-6
        "device_name": runtime.cpu_name(),  # recorded; a resume on another model only warns
    }
    assert runtime.runtime_fields(device="cpu", stack="vmap")["pad_to"] == runtime.DEFAULT_PAD
    assert runtime.runtime_fields(
        device="cpu", stack="vmap", pad_to=256, dtype="float64", tf32=True, threads_per_fit=2
    ) == {
        "torch": torch.__version__,
        "device": "cpu",
        "dtype": "float64",
        "tf32": True,
        "threads_per_fit": 2,
        "stack": "vmap",
        "pad_to": 256,
        "cpu_capability": capability,
        "device_name": runtime.cpu_name(),
    }
    for bad in (dict(dtype="float16"), dict(stack="stacked"), dict(stack="vmap", pad_to=0)):
        with pytest.raises(ValueError):
            runtime.runtime_fields(device="cpu", **bad)


def test_device_resolution_without_a_usable_gpu():
    if runtime.cuda_probe(0)[0]:
        pytest.skip("a usable GPU is present")
    assert runtime.resolve_device("auto") == torch.device("cpu")
    assert runtime.resolve_device(None) == torch.device("cpu")
    assert runtime.resolve_device("cpu") == torch.device("cpu")
    assert runtime.device_name("auto") == runtime.cpu_name() != ""  # the CPU's model, recorded to warn
    with pytest.raises(RuntimeError, match="device='cuda'"):
        runtime.resolve_device("cuda")


def test_auto_says_when_there_is_a_gpu_it_cannot_use(monkeypatch):
    """A GPU another job has filled fails the probe as one torch has no kernels for does: "auto" trained on the CPU silently."""
    full = {"available": False, "there": True, "error": "OutOfMemoryError: CUDA out of memory"}
    no_gpu, cpu_torch = {"available": False, "there": False}, {"available": False, "error": "built without CUDA"}
    for answer, warned in ((full, True), (no_gpu, False), (cpu_torch, False)):
        monkeypatch.setattr(runtime, "_ANSWERS", {})
        monkeypatch.setattr(runtime, "_ask", lambda index, answer=answer: dict(answer))
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            assert [runtime.resolve_device("auto").type for _ in range(2)] == ["cpu", "cpu"]
        assert ["CUDA out of memory" in str(w.message) for w in seen] == ([True] if warned else [])
    monkeypatch.setattr(runtime, "_ANSWERS", {0: dict(full)})
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        runtime.resolve_device("cuda")


def test_auto_says_when_the_check_for_a_gpu_gave_no_answer(monkeypatch):
    """Killed by a job's memory limit, the check left the run on the CPU without a word."""
    monkeypatch.setattr(runtime, "_ANSWERS", {})
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: True)
    monkeypatch.setattr(runtime, "_PROBE", "import os; os._exit(9)  # %d %d %d")
    with pytest.warns(RuntimeWarning, match="isn't known .the CUDA probe failed: it ended with exit code 9"):
        assert runtime.resolve_device("auto").type == "cpu"


def _fork_fit():
    """In a pool worker: a loop fit at the worker's own thread counts; its forecasts' sha256 and the bundled MKL's count."""
    rng = np.random.default_rng(0)
    x, y, issue = rng.normal(size=(800, 247)), rng.normal(size=(800, 24)), rng.normal(size=(7, 247))
    result = train_members(
        lambda: nets.MLP(247, 24, hidden=(256, 128)),
        x,
        y,
        None,
        [MemberSpec(1, np.arange(728))],
        max_epochs=2,
        stack="loop",
    )
    info = torch.__config__.parallel_info().splitlines()
    mkl = [line.split(":")[-1].strip() for line in info if "mkl_get_max_threads" in line]
    return hashlib.sha256(result.predict(issue).tobytes()).hexdigest(), mkl


def _in_fork_pool(fn, torch_threads, timeout=120):
    pool = ProcessPoolExecutor(
        1,
        mp_context=multiprocessing.get_context("fork"),
        initializer=_pool_init,
        initargs=({}, {}, {"torch_threads": torch_threads}, OLSModel, {}),
    )
    try:
        return pool.submit(fn).result(timeout=timeout)
    finally:
        for process in list(pool._processes.values()):  # a hung worker would keep the pool open forever
            process.kill()
        pool.shutdown(wait=False, cancel_futures=True)


def test_the_pool_initialiser_pins_torch_and_its_mkl_in_a_forked_worker(torch_state):
    """The BLAS limits set torch's OpenMP to one thread, so `get_num_threads()` said 1 and the pin skipped the one call that
    reaches the MKL torch bundles: a forked worker kept the parent's count, other numbers, and after the parent's parallel
    work a hang on its first product."""
    if lost_in_a_fork((AUTOGRAD,)):
        pytest.skip("an earlier test's backward pass, where torch sees a GPU: no fork of this process can train")
    torch.set_num_threads(1)
    reference = _in_fork_pool(_fork_fit, 1)
    torch.set_num_threads(6)
    float((torch.ones(1500, 1500) @ torch.ones(1500, 1500)).sum())  # parallel work in the parent, at 6 threads
    float(torch.sigmoid(torch.ones(4_000_000)).sum())
    worker = _in_fork_pool(_fork_fit, 1)
    assert worker == reference and worker[1] in (["1"], [])  # [] where torch has no MKL


def test_more_than_one_torch_thread_is_refused_where_the_pool_forks():
    """GNU OpenMP in a forked worker hangs on a parallel operation once the parent ran parallel torch work."""
    with pytest.raises(ValueError, match="MAX_PROCESSES"):
        runtime.check_torch_threads(2, forked=True)
    assert runtime.check_torch_threads(2, forked=False) == 2 and runtime.check_torch_threads(1, forked=True) == 1
    with pytest.raises(ValueError, match="at least 1"):
        runtime.check_torch_threads(0, forked=False)
    if not _worker._POOLS_SPAWN:  # refused before it touches anything of this process
        with pytest.raises(ValueError, match="one thread"):
            _pool_init({}, {}, {"torch_threads": 2}, OLSModel, {})


def test_the_pool_initialiser_pins_torch_in_a_fresh_process_and_imports_none_without_the_setting():
    code = textwrap.dedent(
        """
        import sys
        from epftoolbox2.models import OLSModel
        from epftoolbox2.models._worker import _pool_init
        from epftoolbox2.models import _worker
        _pool_init({}, {}, {}, OLSModel, {})
        assert "torch" not in sys.modules, "a core model's pool imported torch"
        _worker._POOLS_SPAWN = True  # a spawned worker, which may run torch on two threads
        _pool_init({}, {}, {"torch_threads": 2}, OLSModel, {})
        import torch
        print(torch.get_num_threads(), torch.get_num_interop_threads())
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.split()
    assert out == ["2", "1"]


def test_importing_the_library_and_the_torch_package_imports_no_torch():
    code = textwrap.dedent(
        """
        import sys
        import epftoolbox2, epftoolbox2.models, epftoolbox2.pipelines
        import epftoolbox2.models._torch, epftoolbox2.models._torch.runtime
        assert "torch" not in sys.modules, sorted(m for m in sys.modules if m.startswith("torch"))
        sys.modules["torch"] = None  # as if the extra were missing
        from epftoolbox2._extras import MissingExtraError
        for name in ("epftoolbox2.nets", "epftoolbox2.models._torch.trainer"):
            try:
                __import__(name)
            except MissingExtraError as exc:
                assert exc.extra == "torch", exc
            else:
                raise AssertionError(name + " imported without torch")
        print("ok")
        """
    )
    assert (
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
        ).stdout.strip()
        == "ok"
    )


# --- fine_tune --------------------------------------------------------------------------------------------------------


def _windows(n_days=120, cut=None, bias=3.0):
    """Windows of a module that should learn a bias: one window per day, its loss the squared error of its target."""
    days = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-01") + n_days)
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.normal(size=(n_days, 1)), dtype=torch.float32)
    y = 2 * x + bias

    def loss(model, idx):
        idx = torch.as_tensor(np.asarray(idx))
        return ((model(x[idx]) - y[idx]) ** 2).mean(dim=1)

    return finetune.FineTuneWindows(dates=days, cut=days[-1] if cut is None else cut, loss=loss), days


def test_fine_tune_refuses_a_window_after_the_cut_before_any_step():
    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    windows, days = _windows(cut=np.datetime64("2024-03-01"))
    with pytest.raises(AssertionError, match="after the cut"):
        finetune.fine_tune(model, windows)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


@pytest.mark.parametrize(
    "cut, dates_patch",
    [
        (None, None),
        (np.datetime64("NaT"), None),
        ("pandas-NaT", None),
        ("tz-aware", None),
        ("last", "NaT"),
    ],
)
def test_fine_tune_refuses_a_missing_cut_a_missing_date_and_a_zoned_timestamp(cut, dates_patch):
    """A missing cut compared False with every date and let every target through; pd.NaT raised a TypeError."""
    import pandas as pd

    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    windows, days = _windows()
    dates = days.copy()
    if dates_patch == "NaT":
        dates[5] = np.datetime64("NaT")
    value = {"pandas-NaT": pd.NaT, "tz-aware": pd.Timestamp("2024-04-29 23:30", tz="UTC"), "last": days[-1]}.get(
        cut, cut
    )
    with pytest.raises(ValueError, match="missing|time zone"):
        finetune.fine_tune(model, finetune.FineTuneWindows(dates=dates, cut=value, loss=windows.loss), max_steps=5)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_fine_tune_refuses_a_gradient_clip_that_is_not_positive():
    windows, _ = _windows()
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="grad_clip"):
            finetune.fine_tune(torch.nn.Linear(1, 1), windows, grad_clip=bad, max_steps=5, holdout_days=30)
    result = finetune.fine_tune(
        torch.nn.Linear(1, 1), windows, grad_clip=None, max_steps=20, eval_every=10, holdout_days=30
    )
    assert result.stats["steps"] == 20


def test_fine_tune_holds_out_the_newest_days_and_returns_the_best_step_and_data_end():
    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1)
    windows, days = _windows()
    train_idx, hold_idx, end = finetune.split_holdout(days, 30)
    assert end == days[-1] and len(hold_idx) == 30 and set(hold_idx) == set(range(90, 120))
    rng_state = torch.random.get_rng_state()
    result = finetune.fine_tune(model, windows, lr=0.05, max_steps=200, batch_size=8, holdout_days=30, eval_every=10)
    assert torch.equal(torch.random.get_rng_state(), rng_state), "the caller's generator moved"
    assert result.data_end == days[-1].astype(object) and result.stats["holdout_windows"] == 30
    assert result.stats["train_windows"] == 90
    assert result.best_step > 0 and result.best_step % 10 == 0
    assert result.stats["best_loss"] < result.stats["base_loss"]
    assert dict(result.stats["holdout"])[result.best_step] == result.stats["best_loss"]
    assert all(torch.equal(result.state_dict[k], v) for k, v in model.state_dict().items())
    torch.manual_seed(0)
    again = finetune.fine_tune(
        torch.nn.Linear(1, 1), windows, lr=0.05, max_steps=200, batch_size=8, holdout_days=30, eval_every=10
    )
    assert again.best_step == result.best_step
    assert all(torch.equal(again.state_dict[k], result.state_dict[k]) for k in result.state_dict)


def test_fine_tune_keeps_the_starting_weights_when_nothing_improves():
    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1)
    start = {k: v.clone() for k, v in model.state_dict().items()}
    windows, _ = _windows()
    result = finetune.fine_tune(model, windows, lr=0.0, max_steps=60, eval_every=10, patience=2, holdout_days=30)
    assert result.best_step == 0 and result.stats["steps"] == 20
    assert all(torch.equal(start[k], v) for k, v in model.state_dict().items())


# --- GPU (WCSS H100; `-m gpu`, never in the fast suite) ---------------------------------------------------------------


def _gpu():
    if not runtime.cuda_probe(0)[0]:
        pytest.skip("needs a usable CUDA device")
    return torch.device("cuda:0")


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("stack", ["loop", "vmap"])
@pytest.mark.parametrize("name", SHARING)
def test_on_gpu_what_shares_memory_trains_as_on_the_cpu(name, stack, torch_state):
    """`Module.to` parted it: the GPU trained another model, by up to 13 scaled units, without a word."""
    _gpu()
    trainer._LOOPED.clear()
    _, _, issue = data()
    settings = dict(factory=_sharing(name), max_epochs=6, early_stopping=0.0, dtype="float64")
    cpu = fit([1, 2], spans(2), stack="loop", **settings).predict(issue)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # no stack computes these: a loop, which says so
        gpu = fit([1, 2], spans(2), stack=stack, device="cuda", **settings).predict(issue)
    np.testing.assert_allclose(gpu, cpu, atol=1e-9)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("tf32", [False, True])
def test_on_gpu_a_member_alone_equals_it_in_16_and_in_256_padded(tf32, torch_state):
    _gpu()
    rng = np.random.default_rng(1)
    n, k = 900, 247
    x = rng.normal(size=(n, k))
    y = np.tanh(x[:, :24] + 0.5 * x[:, 24:48]) + 0.1 * rng.normal(size=(n, 24))
    issue = rng.normal(size=(7, k))
    keys = [int(v) for v in rng.integers(0, 2**62, 256)]
    rows = [np.arange(s, s + 728) for s in rng.integers(0, n - 728, 256)]
    kw = dict(max_epochs=20, patience=5, lr=1e-3, batch_size=64, nominal_rows=728, pad_to=256, device="cuda")

    def run(order):
        members = [MemberSpec(keys[i], rows[i]) for i in order]
        factory = lambda: nets.MLP(k, 24, hidden=(256, 128), dropout=0.1)  # noqa: E731
        with runtime.torch_scope("cuda", tf32=tf32, threads=1):
            return train_members(factory, x, y, None, members, stack="vmap", **kw).predict(issue)

    alone, sixteen, full = run([0]), run(range(16)), run(range(256))
    assert np.array_equal(alone[0], sixteen[0]) and np.array_equal(alone[0], full[0])
    assert np.array_equal(sixteen, full[:16])
    assert np.array_equal(run(range(15, -1, -1))[::-1], sixteen), "a member moved with its slot"
