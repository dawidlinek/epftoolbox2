"""The progress bars of a run, and the one bar a `verify` shows in place of the bars of its many probe runs."""

import contextlib
import contextvars
from typing import Callable, Iterator, Optional

from rich.console import Console
from rich.progress import Progress

# Set while `one_bar` is open: it advances that bar.
_advance: contextvars.ContextVar[Optional[Callable[[], None]]] = contextvars.ContextVar("advance", default=None)


def run_progress() -> Progress:
    """The bar of one run; shows nothing inside `one_bar`."""
    if _advance.get() is None:
        return Progress()
    # A disabled bar still ends with an empty line where the output isn't a terminal: its console is silent too.
    return Progress(console=Console(quiet=True), disable=True)


@contextlib.contextmanager
def one_bar(description: str, total: int) -> Iterator[None]:
    """One bar of `total` steps (`step`) over everything run inside it, whose own bars are off. Inside another `one_bar` it
    does nothing: that one shows. It has no refresh thread, since runs inside it fork their worker pools."""
    if _advance.get() is not None:
        yield
        return
    with Progress(auto_refresh=False) as progress:
        task = progress.add_task(description, total=total)
        progress.refresh()

        def advance() -> None:
            progress.advance(task)
            progress.refresh()

        token = _advance.set(advance)
        try:
            yield
            progress.update(task, completed=total)
        finally:
            _advance.reset(token)


def step() -> None:
    """One step of the open `one_bar` is done; nothing without one."""
    advance = _advance.get()
    if advance is not None:
        advance()
