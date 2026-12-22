"""The workers of every pool end with a pipeline that is killed alone (the out-of-memory killer, `kill -9`), in the middle of a task
too, where they stayed for good before; and they exit as they always did otherwise."""

import ast
import importlib
import inspect
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

import epftoolbox2
from epftoolbox2.models import OLSModel, _parent_watch, _worker
from epftoolbox2.models._engine_worker import _engine_init
from epftoolbox2.models._parent_watch import end_with_parent
from epftoolbox2.models._worker import pool_context
from epftoolbox2.pipelines import ModelPipeline
from tests.synthetic import PREDICTORS, make_market_data

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(epftoolbox2.__file__).parent
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and fork")


def gone(pid):
    """Whether process `pid` has ended (a zombie waiting for its reaper counts)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].startswith("Z")
    except (OSError, IndexError):
        return False


def wait_until(condition, seconds=15.0):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


# Two workers of one of the library's initialisers, both in a two-minute task; a third task waits for them.
BUSY_POOL = """
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

from epftoolbox2.models import NaiveModel, _parent_watch
from epftoolbox2.models._engine_worker import _engine_init
from epftoolbox2.models._pooled import _pooled_init
from epftoolbox2.models._worker import _pool_init

POOLS = {{
    "model": (_pool_init, ({{}}, {{}}, {{}}, NaiveModel, {{}})),
    "engine": (_engine_init, ({{}}, [])),
    "pooled": (_pooled_init, ((), None, NaiveModel, {{}})),
}}
if {polling}:
    _parent_watch._PRCTL = None  # as where the kernel has no such signal

if __name__ == "__main__":
    initializer, initargs = POOLS[{pool!r}]
    context = multiprocessing.get_context({start!r})
    with ProcessPoolExecutor(2, mp_context=context, initializer=initializer, initargs=initargs) as pool:
        futures = [pool.submit(time.sleep, 120) for _ in range(3)]
        while not all(future.running() for future in futures[:2]):
            time.sleep(0.05)
        print(*pool._processes, flush=True)
        futures[2].result()
"""


@pytest.mark.parametrize(
    "pool, start, polling",
    [
        ("model", "fork", False),
        ("engine", "fork", False),
        ("pooled", "fork", False),
        ("model", "spawn", False),
        ("engine", "fork", True),
        ("engine", "spawn", True),
    ],
)
def test_a_pools_workers_end_with_a_parent_that_is_killed_alone(tmp_path, pool, start, polling):
    script = tmp_path / "busy_pool.py"
    script.write_text(textwrap.dedent(BUSY_POOL.format(pool=pool, start=start, polling=polling)))
    parent = subprocess.Popen([sys.executable, str(script)], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    workers = []
    try:
        workers = [int(pid) for pid in parent.stdout.readline().split()]
        assert len(workers) == 2
        time.sleep(0.5)  # both are past their initialiser
        assert not any(map(gone, workers))
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(10)
        assert wait_until(lambda: all(map(gone, workers))), "workers outlived their SIGKILLed parent"
    finally:
        parent.kill()
        parent.stdout.close()
        for worker in workers:
            if not gone(worker):
                os.kill(worker, signal.SIGKILL)


def _initializers():
    """(module, initialiser) of every process pool the package starts."""
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ProcessPoolExecutor":
                given = {keyword.arg: keyword.value for keyword in node.keywords}
                name = ast.unparse(given["initializer"]) if "initializer" in given else None
                yield ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts), name


def test_every_process_pool_of_the_package_watches_its_parent_first_of_all():
    """Read from the source, so that a pool added later, and the torch one where torch isn't installed, are checked too."""
    pools = list(_initializers())
    assert len(pools) >= 5
    for module, name in pools:
        assert name, f"{module} starts a pool without an initialiser: its workers would outlive a killed parent"
        # Named in the module, or imported where the pool starts (`_fits`).
        initializer = getattr(importlib.import_module(module), name, None) or getattr(_worker, name)
        body = ast.parse(inspect.getsource(initializer)).body[0].body
        calls = [ast.unparse(line) for line in body if isinstance(line, ast.Expr) and isinstance(line.value, ast.Call)]
        assert calls[0] == "end_with_parent()", f"{module}.{name}"


@pytest.mark.parametrize("polling", [False, True], ids=["kernel", "polling"])
def test_the_workers_of_a_pool_that_shuts_down_exit_normally(monkeypatch, polling):
    if polling:
        monkeypatch.setattr(_parent_watch, "_PRCTL", None)
    with ProcessPoolExecutor(2, mp_context=pool_context(), initializer=_engine_init, initargs=({}, [])) as pool:
        assert sum(pool.map(abs, range(-50, 0))) == 1275
        workers = list(pool._processes.values())
        started = time.monotonic()
    assert time.monotonic() - started < 5
    assert [worker.exitcode for worker in workers] == [0] * len(workers)


def test_nothing_is_watched_in_the_pipelines_own_process(monkeypatch):
    """An initialiser called there (a loader run in the caller's process) must not tie it to whatever started it."""
    monkeypatch.setattr(_parent_watch, "signal_when_parent_ends", lambda signum: pytest.fail("asked the kernel"))
    before = threading.active_count()
    end_with_parent()
    assert threading.active_count() == before


@pytest.mark.parametrize("engine", ["on", "off"])
def test_a_pipeline_run_from_a_thread_that_ends_gives_the_same_forecasts(monkeypatch, engine):
    """The kernel's signal is for the thread that started a worker: a pool lives and ends in one thread, so runs from
    short-lived threads, one after another, lose no worker."""
    monkeypatch.setenv("MAX_PROCESSES", "2")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")
    frame = make_market_data(days=60, noise=5.0, seed=1)

    def run():
        made = ModelPipeline(engine=engine).add_model(OLSModel(PREDICTORS, training_window=30, name="OLS"))
        return made.run(frame, "2023-02-15", "2023-02-18", target="price", horizon=1).predictions()

    expected, held = run(), []
    for _ in range(2):
        thread = threading.Thread(target=lambda: held.append(run()))
        thread.start()
        thread.join()
    assert len(held) == 2 and all(frame.equals(expected) for frame in held)
