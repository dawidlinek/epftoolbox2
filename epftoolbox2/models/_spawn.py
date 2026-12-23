"""`spawn_context`: the multiprocessing context of a pool that spawns its workers, whose start fails where Python's can wait
forever.

A spawned worker reads what it needs from a pipe. One that can't be set up (a class of a notebook's `__main__`, which it can't
import) ends before it has read it all. On Python 3.11 and 3.12 the process that started it keeps the pipe's reading end open
while it writes, so once the pipe is full (64 KB; a model's arrays are more) it waits forever for a reader that is itself.
Python 3.14 closes that end first and the write raises BrokenPipeError. Here every version does, and the error says what to do.
"""

import io
import multiprocessing
import os
import sys
from concurrent.futures.process import BrokenProcessPool
from typing import Any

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
                if sys.version_info >= (3, 14):
                    super()._launch(process_obj)
                else:
                    self._launch_as_3_14(process_obj)
            except BrokenPipeError as error:
                raise BrokenProcessPool(
                    f"a spawned worker process ended while it was starting (exit code {self.wait(timeout=10)}); its own error is on "
                    "stderr, which a notebook shows in the terminal or the log of its server. It imports what the model needs, "
                    "so a class or function defined in a notebook cell, in `python -c` or in a script read from stdin isn't "
                    "there: move it into a .py file and import it, or start again and run the pipeline before the step that made "
                    "its workers spawn (the warning before this names it)"
                ) from error

        def _launch_as_3_14(self, process_obj: Any) -> None:
            """Python 3.14's `_launch`, for 3.11 to 3.13: the child's ends of both pipes are closed before the write."""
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
