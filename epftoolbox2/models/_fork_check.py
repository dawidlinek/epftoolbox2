"""`lost_in_a_fork`: what a worker forked from this process now couldn't do, asked of a forked child that tries it.

Two things a process may have done make its forked children useless for GPU work or for training, both long before
`torch.cuda.is_initialized()` turns True, and neither can be read from the process itself:

- the CUDA driver was started here (`cuInit`): `torch.cuda.is_available()` does it, so does an XGBoost fit on a GPU, and a
  forked child then fails on its first CUDA call. (`torch.cuda.device_count()` alone doesn't, nor `is_available()` with
  `PYTORCH_NVML_BASED_CUDA_CHECK=1`.)
- torch ran a backward pass here on a machine with a GPU, on the CPU too: autograd started a thread per device, and a forked
  child's first backward pass raises "Unable to handle autograd's threading in combination with fork-based multiprocessing"."""

import contextlib
import ctypes
import os
import signal
import sys
import warnings
from multiprocessing import connection
from typing import FrozenSet, Iterable

# What a pool's workers may need (`BaseModel._workers_need`): to start CUDA, and to train with torch.
CUDA, AUTOGRAD = "cuda", "autograd"
_BITS = {CUDA: 1, AUTOGRAD: 2}
_TIMEOUT = 20.0  # seconds; the child takes about 0.1


def lost_in_a_fork(needs: Iterable[str]) -> FrozenSet[str]:
    """Those of `needs` (`CUDA`, `AUTOGRAD`) that a process forked from this one can't do. Without either of torch and the CUDA
    driver there is nothing to lose, and nothing is imported to find out. A child that dies or hangs has lost them all."""
    needs = {need for need in needs if need == CUDA or "torch" in sys.modules}
    driver = _driver() if CUDA in needs else None
    if driver is None:
        needs.discard(CUDA)
    if not needs:
        return frozenset()
    answer, tell = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # "multi-threaded, use of fork()": as the pools' own forks
        child = os.fork()
    if child == 0:  # pragma: no cover - coverage doesn't follow it
        try:
            os.write(tell, bytes([sum(_BITS[need] for need in needs if not _TRIES[need](driver))]))
        finally:
            os._exit(0)
    os.close(tell)
    try:
        found = os.read(answer, 1) if connection.wait([answer], timeout=_TIMEOUT) else b""
    finally:
        os.close(answer)
    with contextlib.suppress(ChildProcessError, ProcessLookupError):  # reaped already, where SIGCHLD is ignored
        if not found:
            os.kill(child, signal.SIGKILL)  # it hangs, or has died
        os.waitpid(child, 0)
    return frozenset(need for need in needs if not found or found[0] & _BITS[need])


def _driver():
    try:
        return ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None


def _starts_cuda(driver) -> bool:
    return driver.cuInit(0) == 0


def _trains(driver) -> bool:
    torch = sys.modules["torch"]
    try:
        with torch.enable_grad():  # as the trainer: `no_grad` in this process loses nothing
            torch.ones(1, requires_grad=True).sum().backward()
    except RuntimeError:
        return False
    return True


_TRIES = {CUDA: _starts_cuda, AUTOGRAD: _trains}
