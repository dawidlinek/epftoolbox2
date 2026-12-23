"""What a pool that spawns its workers needs: `check_importable`, which refuses a class they couldn't import before one starts,
and `spawn_context`, a multiprocessing context whose start fails where Python's can wait forever.

A spawned worker reads what it needs from a pipe. One that can't be set up (a class of a notebook's `__main__`, which it can't
import) ends before it has read it all. On Python 3.11, 3.12 and 3.14.0 the process that started it keeps the pipe's reading
end open while it writes, so once the pipe is full (64 KB; a model's arrays are more) it waits forever for a reader that is
itself. Python 3.14.1 (gh-118981) closes that end first and the write raises BrokenPipeError. Here every version does, and the
error says what to do.
"""

import io
import multiprocessing
import os
import pickle
import re
import sys
import types
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Set


# How a model's settings name a class of its own that has no import path (`torch_model._class_key`), before `module:name@hash`.
UNSAVED = "<unsaved>"
_UNSAVED_KEYS = re.compile(re.escape(UNSAVED.encode()) + rb"([^@\x00]+)@")
_MAIN_PATHS = re.compile(rb"__main__:[\w.]+")  # an import path into the main script, as `loss="__main__:my_loss"`


class _MainNames(pickle.Pickler):
    """Pickles into memory and keeps the names of the classes and functions of `__main__` it meets."""

    def __init__(self) -> None:
        self.payload = io.BytesIO()
        super().__init__(self.payload)
        self.names: Set[str] = set()

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, (type, types.FunctionType)) and obj.__module__ == "__main__":
            self.names.add(f"__main__:{obj.__qualname__}")
        return NotImplemented


def check_importable(sent: Any, why: str) -> None:
    """Refuse to spawn workers that couldn't import a class or function in `sent` (what they get, without the arrays): a
    network's class without an import path (`UNSAVED`), or anything defined in the `__main__` of a notebook, an interactive
    session or `python -c`, which has no file for them to run. A main script read from stdin is refused whatever is sent, since
    a worker fails as it looks for the file. `why` says why the pool spawns."""
    from multiprocessing import spawn

    prepared = spawn.get_preparation_data("epftoolbox2-pool")
    script = prepared.get("init_main_from_path")
    runs_again = (
        "init_main_from_name" in prepared or getattr(sys, "frozen", False) or (script and os.path.isfile(script))
    )
    if script and not os.path.exists(script) and os.path.splitext(os.path.basename(script))[0] != "ipython":
        raise RuntimeError(
            f"the main script {script} isn't a file, and the pool's worker processes run it again as they start, since they "
            f"are spawned ({why}): save it to a .py file and run that"
        )
    found = _MainNames()
    try:
        found.dump(sent)
    except Exception:
        return  # what can't be pickled fails in the pool's own start, with its own error
    names = {key.decode(errors="replace") for key in _UNSAVED_KEYS.findall(found.payload.getvalue())}
    if not runs_again:
        names |= found.names | {path.decode() for path in _MAIN_PATHS.findall(found.payload.getvalue())}
    if names:
        raise TypeError(
            f"{', '.join(sorted(names))}: this run's worker processes can't import it, since they are spawned ({why}). Define "
            "it at the top level of a .py file and import it from there"
        )


if sys.platform == "win32":  # its pipe breaks when the worker ends

    def spawn_context() -> Any:
        """The platform's own "spawn" context."""
        return multiprocessing.get_context("spawn")

else:
    from multiprocessing import context, popen_spawn_posix, resource_tracker, spawn, util

    class _Popen(popen_spawn_posix.Popen):
        """The start of a spawned worker, which raises if the worker ends before it has read its work."""

        def _launch(self, process_obj: Any) -> None:
            try:
                if sys.version_info >= (3, 14, 1):
                    super()._launch(process_obj)
                else:
                    self._launch_as_3_14_1(process_obj)
            except BrokenPipeError as error:
                raise BrokenProcessPool(
                    f"a spawned worker process ended while it was starting (exit code {self.wait(timeout=10)}); its own error is on "
                    "stderr. It runs the main script again and imports what the model needs, so a class or function defined "
                    'under `if __name__ == "__main__":` isn\'t there: define it above, or in a .py file that the script imports'
                ) from error

        def _launch_as_3_14_1(self, process_obj: Any) -> None:
            """Python 3.14.1's `_launch`, for those before it: the child's ends of both pipes are closed before the write."""
            tracker_fd = resource_tracker.getfd()
            self._fds.append(tracker_fd)
            prep_data = spawn.get_preparation_data(process_obj._name)
            work = io.BytesIO()
            context.set_spawning_popen(self)
            try:
                context.reduction.dump(prep_data, work)
                context.reduction.dump(process_obj, work)
            finally:
                context.set_spawning_popen(None)
            ours, theirs = [], []
            try:
                parent_r, child_w = os.pipe()
                ours.append(parent_r), theirs.append(child_w)
                child_r, parent_w = os.pipe()
                ours.append(parent_w), theirs.append(child_r)
                command = spawn.get_command_line(tracker_fd=tracker_fd, pipe_handle=child_r)
                self._fds.extend([child_r, child_w])
                self.pid = util.spawnv_passfds(spawn.get_executable(), command, self._fds)
                while theirs:
                    os.close(theirs.pop())
                self.sentinel = parent_r
                with open(parent_w, "wb", closefd=False) as pipe:
                    pipe.write(work.getbuffer())
            finally:
                self.finalizer = util.Finalize(self, util.close_fds, ours)
                while theirs:
                    os.close(theirs.pop())

    class _SpawnProcess(context.SpawnProcess):
        @staticmethod
        def _Popen(process_obj: Any) -> _Popen:
            return _Popen(process_obj)

    class _SpawnContext(context.SpawnContext):
        Process = _SpawnProcess

    _CONTEXT = _SpawnContext()

    def spawn_context() -> Any:
        """A "spawn" context whose pools raise `BrokenProcessPool` where a worker can't start."""
        return _CONTEXT
