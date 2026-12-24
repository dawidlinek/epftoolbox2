"""Whether another process has ended, for tests that kill one."""

import os
import time
from pathlib import Path


def gone(pid):
    """Whether process `pid` has ended (a zombie waiting for its reaper counts).

    Its state is read before its id is looked up, so that one reaped between the two is gone. The other way round it was found,
    then had no state to read, and passed for alive: 17 of 5,581 workers that had ended with their killed parent."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1]
    except (OSError, IndexError):  # it ended, or there is no /proc (macOS)
        state = ""
    if state.startswith("Z"):
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def wait_until(condition, seconds=15.0):
    """Whether `condition()` came true within `seconds`. Once true it isn't asked again."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True
