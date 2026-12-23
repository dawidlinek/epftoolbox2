"""A pool whose forked workers couldn't use the GPU or train a network spawns them (`_fork_check`, `_worker.pool_start`).

`torch.cuda.is_available()` before a run made every fit of a `device="cuda"` model fail ("Cannot re-initialize CUDA in forked
subprocess"), and a backward pass before one, on the CPU too on a machine with a GPU, every fit of any torch model ("Unable to
handle autograd's threading in combination with fork-based multiprocessing"): both leave `torch.cuda.is_initialized()` False."""

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from epftoolbox2.models import LEARModel, OLSModel, ResidualModel, XGBoostModel, _fork_check, _worker
from epftoolbox2.models._fork_check import AUTOGRAD, CUDA, lost_in_a_fork

ROOT = Path(__file__).resolve().parents[2]
forks = pytest.mark.skipif(sys.platform == "win32", reason="Windows spawns every worker")


@pytest.fixture
def machine(monkeypatch):
    """A machine where a forked child can do what `can` says, whatever this one has."""

    def set_up(**can):
        monkeypatch.setitem(
            sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=bool))
        )
        monkeypatch.setattr(_fork_check, "_driver", lambda: "a driver")
        monkeypatch.setattr(
            _fork_check, "_TRIES", {need: can.get(need, lambda driver: True) for need in (CUDA, AUTOGRAD)}
        )

    monkeypatch.setattr(_worker, "_SPAWNS_WARNED", set())
    return set_up


def no(driver):
    return False


def dies(driver):
    os.kill(os.getpid(), signal.SIGKILL)


def raises(driver):
    raise OSError("in the child")


@forks
@pytest.mark.parametrize(
    "can, lost",
    [
        ({}, set()),
        ({CUDA: no}, {CUDA}),
        ({AUTOGRAD: no}, {AUTOGRAD}),
        ({CUDA: no, AUTOGRAD: no}, {CUDA, AUTOGRAD}),
        ({AUTOGRAD: raises}, {CUDA, AUTOGRAD}),
        ({CUDA: dies}, {CUDA, AUTOGRAD}),
    ],
)
def test_a_forked_child_tells_what_it_lost(machine, can, lost):
    machine(**can)
    assert lost_in_a_fork((AUTOGRAD, CUDA)) == lost
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lost_in_a_fork(()) == set()
        assert lost_in_a_fork((CUDA,)) == ({CUDA} if CUDA in can else set())  # what isn't needed isn't tried


@forks
def test_a_child_that_hangs_is_stopped(machine, monkeypatch):
    machine(**{AUTOGRAD: lambda driver: time.sleep(60)})
    monkeypatch.setattr(_fork_check, "_TIMEOUT", 0.2)
    started = time.monotonic()
    assert lost_in_a_fork((AUTOGRAD,)) == {AUTOGRAD}
    assert time.monotonic() - started < 10


def test_nothing_is_asked_without_torch_or_a_driver(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(_fork_check, "_driver", lambda: None)
    monkeypatch.setattr(os, "fork", None, raising=False)  # calling it raises
    assert lost_in_a_fork((AUTOGRAD, CUDA)) == set()
    assert "torch" not in sys.modules


@forks
def test_a_pool_spawns_only_for_what_its_workers_need(machine):
    machine(**{CUDA: no})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for needs in ((), (AUTOGRAD,)):
            context, note = _worker.pool_start(needs)
            assert (context.get_start_method(), note) == ("fork", "fork")
    with pytest.warns(UserWarning, match=r"torch.cuda.is_available\(\) does it.*the run is refused"):
        context, note = _worker.pool_start((AUTOGRAD, CUDA))
    assert (context.get_start_method(), note) == ("spawn", _worker.POOL_SPAWN_FOR_DRIVER)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # once per process
        assert _worker.pool_start((CUDA,))[1] == _worker.POOL_SPAWN_FOR_DRIVER
    machine(**{CUDA: no, AUTOGRAD: no})
    with pytest.warns(UserWarning, match="couldn't train with torch"):
        assert _worker.pool_start((AUTOGRAD, CUDA))[1] == _worker.POOL_SPAWN_FOR_AUTOGRAD


@forks
def test_gradients_switched_off_here_lose_nothing():
    """The trainer switches them on; read as lost, a run on any machine spawned its workers after `torch.no_grad()`."""
    torch = pytest.importorskip("torch")
    before = lost_in_a_fork((AUTOGRAD,))  # by whatever ran in this process before
    with torch.no_grad():
        assert lost_in_a_fork((AUTOGRAD,)) == before


def _settings():
    import torch

    from epftoolbox2.models._torch import runtime

    return str(torch.get_default_dtype()), torch.are_deterministic_algorithms_enabled(), runtime._ANSWERS


def _pool_of_a_model(config):
    return _worker._pool_init, ({}, {}, config, OLSModel, {})


def _pool_of_a_stack(config):
    from epftoolbox2.models._torch import groups

    return groups._stack_init, ({}, [("m", {}, config, OLSModel, {})])


@pytest.mark.parametrize("pool", [_pool_of_a_model, _pool_of_a_stack])
def test_a_spawned_worker_has_this_process_s_torch_settings(pool, monkeypatch):
    """A module of torch's own layers builds its weights in the default dtype: up to 9 EUR/MWh between a forked and a spawned
    worker, with nothing in the manifest. And `device="auto"` is what this process found: a worker whose own probe failed, on a
    GPU that had filled up since, trained on the CPU among others on the GPU."""
    torch = pytest.importorskip("torch")
    from epftoolbox2.models._torch import runtime

    answers = {0: {"available": True, "there": True, "value": 1.0, "name": "a GPU"}}
    monkeypatch.setattr(runtime, "_ANSWERS", answers)
    context = multiprocessing.get_context("spawn")
    if _worker.platform_start_method() == "fork":
        assert _worker.torch_settings(multiprocessing.get_context("fork")) == {}  # it has them
    dtype, deterministic = torch.get_default_dtype(), torch.are_deterministic_algorithms_enabled()
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    try:
        initializer, initargs = pool({"torch_threads": 1, **_worker.torch_settings(context)})
        with ProcessPoolExecutor(1, mp_context=context, initializer=initializer, initargs=initargs) as workers:
            assert workers.submit(_settings).result(timeout=120) == ("torch.float64", True, answers)
    finally:
        torch.set_default_dtype(dtype)
        torch.use_deterministic_algorithms(deterministic)


NOTEBOOK = """
import sys
from concurrent.futures import ProcessPoolExecutor
from epftoolbox2.models import _worker

class Mine:
    pass

_worker.cuda_initialised = lambda: True
try:
    context, note = _worker.pool_start((), Mine if sys.argv[1] == "named" else None)
    with ProcessPoolExecutor(2, mp_context=context, initializer=print, initargs=(Mine, bytes(10_000_000))) as pool:
        print("WORKED", pool.submit(abs, -1).result())
except Exception as error:
    print(type(error).__name__, error)
"""


@pytest.mark.skipif(_worker.platform_start_method() == "spawn", reason="this platform's own spawn")
def test_a_spawned_worker_that_cannot_start_stops_the_run():
    """Python 3.11, 3.12 and 3.14.0 waited forever: the pipe to the dead worker was full (64 KB), and its reading end open here. A class
    known to be out of the workers' reach is named before one starts."""

    def session(how):
        command = [sys.executable, "-W", "ignore", "-c", NOTEBOOK, how]
        return subprocess.run(command, capture_output=True, text=True, timeout=60)

    named, died = session("named"), session("sent only")
    assert named.stdout.startswith("TypeError __main__:Mine: "), named
    assert "CUDA was initialised" in named.stdout and "a .py file" in named.stdout and not named.stderr
    assert died.stdout.startswith("BrokenProcessPool a spawned worker process ended while it was starting"), died
    assert "AttributeError" in died.stderr and "'Mine'" in died.stderr


def test_what_a_spawned_worker_can_import(monkeypatch):
    def local():
        pass

    check = _worker.check_importable
    check([(OLSModel, {"predictors": ["load"], "loss": json.dumps})], "why")
    check(local, "why")  # can't be pickled either: the pool's start says so
    key = "<unsaved>__main__:Mine@session-0a1b"  # a network of a notebook or a main script (`torch_model._class_key`)
    with pytest.raises(TypeError, match=r"^__main__:Mine: .* they are spawned \(why\)"):
        check([(OLSModel, {}), (OLSModel, {"module": key})], "why")
    loss = [(OLSModel, {"loss": "__main__:my_loss"})]
    main = types.ModuleType("__main__")
    monkeypatch.setitem(sys.modules, "__main__", main)
    main.__file__ = __file__  # a script, which a worker runs again
    check(loss, "why")
    del main.__file__  # a notebook
    check([(OLSModel, {"loss": "mae"})], "why")
    with pytest.raises(TypeError, match=r"^__main__:my_loss: "):
        check(loss, "why")
    main.__file__ = "/nowhere/<stdin>"
    with pytest.raises(RuntimeError, match="isn't a file"):
        check(OLSModel, "why")


@pytest.mark.skipif(_worker.platform_start_method() == "spawn", reason="this platform's own spawn")
@pytest.mark.parametrize(
    "version, own", [((3, 12, 13), True), ((3, 14, 0), True), ((3, 14, 1), False), ((3, 15, 0), False)]
)
def test_the_python_versions_whose_start_can_wait_forever(version, own, monkeypatch):
    """CPython's fix (gh-118981) came with 3.14.1, and CI runs the newest patch of each version alone."""
    from epftoolbox2.models import _spawn

    used = []
    monkeypatch.setattr(_spawn, "sys", types.SimpleNamespace(version_info=version))
    monkeypatch.setattr(_spawn._Popen, "_launch_as_3_14_1", lambda self, process: used.append(True))
    monkeypatch.setattr(_spawn.popen_spawn_posix.Popen, "_launch", lambda self, process: used.append(False))
    _spawn._Popen(None)
    assert used == [own]


def _total(numbers):
    return len(numbers)


@pytest.mark.skipif(_worker.platform_start_method() == "spawn", reason="this platform's own spawn")
def test_spawned_workers_get_work_larger_than_a_pipe_holds(monkeypatch):
    monkeypatch.setattr(_worker, "_POOLS_SPAWN", True)
    context, note = _worker.pool_start()
    assert note == context.get_start_method() == "spawn"
    with ProcessPoolExecutor(2, mp_context=context, initializer=_total, initargs=(bytes(10_000_000),)) as pool:
        assert list(pool.map(_total, [bytes(1_000_000)] * 4, timeout=60)) == [1_000_000] * 4


def test_what_each_model_s_workers_need():
    ols, tree = OLSModel(["a"], name="o"), XGBoostModel(["a"], device="cuda", name="x")
    assert ols._workers_need() == LEARModel(["a"], name="l")._workers_need() == ()
    assert XGBoostModel(["a"], name="x")._workers_need() == () and tree._workers_need() == (CUDA,)
    assert ResidualModel(base=ols, learner=tree, name="r")._workers_need() == (CUDA,)


@forks
def test_the_thread_variables_reach_a_pool_that_spawns_inside_a_forking_hold(monkeypatch):
    """The run's hold is taken before its pools are known: one that spawns sets the variables its workers load BLAS with, and
    the end of the run's hold puts them back."""
    name = _worker.NATIVE_THREAD_ENV_VARS[0]
    monkeypatch.setattr(_worker, "cuda_initialised", lambda: False)
    monkeypatch.setenv(name, "7")
    with _worker.pool_native_threads():
        assert os.environ[name] == "7"
        for _ in range(2):
            with _worker.pool_native_threads(spawned=True):
                assert os.environ[name] == str(_worker.NATIVE_THREADS_PER_TASK)
        assert os.environ[name] == str(_worker.NATIVE_THREADS_PER_TASK)
    assert os.environ[name] == "7"


def _script(path, body, *args):
    path.write_text(textwrap.dedent(body))
    return subprocess.run(
        [sys.executable, str(path), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": str(ROOT), "MAX_PROCESSES": "2"},
    )


@forks
def test_a_script_whose_body_a_spawn_would_run_again_is_refused(tmp_path):
    body = """
    import warnings
    from epftoolbox2.models import _worker
    warnings.simplefilter("ignore")
    _worker.cuda_initialised = lambda: True
    """
    bare = _script(tmp_path / "bare.py", body + "print(_worker.pool_start()[1])")
    assert bare.returncode != 0
    assert "bare.py runs a model pipeline without an `if __name__" in bare.stderr
    assert (
        "since CUDA was initialised in the process that ran the pipeline, the pool's workers are spawned" in bare.stderr
    )
    guarded = _script(
        tmp_path / "guarded.py", body + "if __name__ == '__main__':\n        print(_worker.pool_start()[1])"
    )
    assert guarded.stdout.strip() == _worker.POOL_SPAWN_FOR_CUDA, guarded.stderr


GPU_RUN = """
import json, sys, warnings
import torch
from epftoolbox2.models import MLPDailyModel, OLSModel
from epftoolbox2.pipelines import ModelPipeline
from tests.models.test_torch_model import DAY, PERIOD, frame

if __name__ == "__main__":
    how, device, folder = sys.argv[1:]
    if how == "available":
        assert torch.cuda.is_available()
    if how == "backward":
        torch.ones(2, requires_grad=True).sum().backward()
    assert not torch.cuda.is_initialized()
    models = [
        MLPDailyModel(DAY, hidden=(8,), max_epochs=3, seeds=2, training_window=56, refit="7D", device=device, name="mlp"),
        OLSModel(PERIOD, training_window=56, name="ols"),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline = ModelPipeline()
        for model in models:
            pipeline.add_model(model)
        pipeline.run(frame(), target="price", test=("2023-03-20", "2023-03-22"), horizon=1, save_dir=folder)
    starts = {name: json.load(open(f"{folder}/{name}.manifest.json")).get("pool_start") for name in ("mlp", "ols")}
    said = [str(w.message) for w in caught if "spawn their workers" in str(w.message)]
    print(json.dumps({"rows": sum(1 for name in starts for line in open(f"{folder}/{name}.jsonl") if "prediction" in line), "starts": starts, "warned": len(said)}))
"""


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize(
    "how, device, why",
    [
        ("nothing", "cuda", None),
        ("available", "cpu", None),
        ("available", "cuda", _worker.POOL_SPAWN_FOR_DRIVER),
        ("backward", "cpu", _worker.POOL_SPAWN_FOR_AUTOGRAD),
        ("backward", "cuda", _worker.POOL_SPAWN_FOR_AUTOGRAD),
    ],
)
def test_on_gpu_a_run_works_whatever_torch_did_before_it(how, device, why, tmp_path):
    pytest.importorskip("torch")
    from epftoolbox2.models._torch import runtime

    if not runtime.cuda_probe(0)[0]:
        pytest.skip("needs a usable CUDA device")
    done = _script(tmp_path / "run.py", GPU_RUN, how, device, tmp_path / "out")
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out == {"rows": 2 * 3 * 24, "starts": {"mlp": why and [why], "ols": None}, "warned": int(why is not None)}
