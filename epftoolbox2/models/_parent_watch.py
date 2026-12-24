"""A child process that ends with the process that started it: the workers of every pool (`end_with_parent`, the first line of each
pool's initialiser) and the GPU host (`_device_worker`).

A pool's worker waits for work on a pipe whose other end its siblings hold too, so one whose parent is killed alone (the kernel's
out-of-memory killer, `kill -9`) is told nothing: it would stay for good, holding the inputs it loaded. So:

- On Linux the kernel ends it (`PR_SET_PDEATHSIG`, SIGKILL): no thread, no polling, in the middle of a native call too. The
  kernel means the *thread* that started the child, which for a pool is as good as the process: a pool is opened, fed and shut
  down by one thread (`with ProcessPoolExecutor(...)`), so that thread outlives its workers.
- Elsewhere, or where the kernel refuses, a daemon thread looks once a second whether the parent is still there (`poll_parent`).

Both end the child with no clean-up: its results went to nobody. A worker whose pool shuts down exits as it always did.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import sys
import threading
from typing import Any

_PR_SET_PDEATHSIG = 1  # linux/prctl.h


def _load_prctl() -> Any:
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        prctl = ctypes.CDLL(None, use_errno=True).prctl
        prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        prctl.restype = ctypes.c_int
        return prctl
    except (ImportError, OSError, AttributeError):
        return None


# Found here, in the parent, so that a forked worker loads nothing. None where there is none: the parent is polled.
_PRCTL = _load_prctl()


def signal_when_parent_ends(signum: int) -> bool:
    """Ask the kernel to send this process `signum` when the thread that started it ends. False where it can't be asked. Call it
    from the main thread, and compare `os.getppid()` after it: a parent that ended before is not reported."""
    return _PRCTL is not None and _PRCTL(_PR_SET_PDEATHSIG, int(signum), 0, 0, 0) == 0


def poll_parent(parent: int) -> None:
    """End this process once its parent (process id `parent`) is gone: a thread's target, where the kernel doesn't tell it."""
    from multiprocessing.connection import wait

    started_by = multiprocessing.parent_process()
    sentinels = [started_by.sentinel] if started_by is not None else []
    idle = threading.Event()
    while True:
        ready = wait(sentinels, timeout=1.0) if sentinels else idle.wait(1.0)
        if (
            sys.platform == "win32"
        ):  # the sentinel is the parent's handle, signalled when it exits; getppid() never changes
            if ready:
                os._exit(0)
            continue
        if os.getppid() != parent:
            os._exit(0)
        if ready:  # the parent let the pipe go but runs: watch its pid alone
            sentinels = []


def end_with_parent() -> None:
    """Make this pool worker end with the process that started it. Does nothing in a process no other started through
    `multiprocessing` (an initialiser called in the pipeline's own process)."""
    started_by = multiprocessing.parent_process()
    if started_by is None:
        return
    parent = started_by.pid
    if not signal_when_parent_ends(getattr(signal, "SIGKILL", signal.SIGTERM)):
        threading.Thread(target=poll_parent, args=(parent,), daemon=True, name="epftoolbox2-parent-watch").start()
    if sys.platform != "win32" and os.getppid() != parent:  # it ended before the watch was set
        os._exit(0)
