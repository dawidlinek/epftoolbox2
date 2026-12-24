"""Reading and writing a manifest file, a model's (`results.manifest`) or an ensemble's (`ensembles._compute`): written whole or
not at all, and one that can't be read says which file it is and what to do."""

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Union

from .._files import atomic_write
from .store import is_live_dir


def read_manifest(path: Union[str, Path]) -> Dict[str, Any]:
    """The manifest file at `path` as a dict. A file that holds none (cut short, damaged) raises ValueError, naming it and what to
    do about it."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        problem = str(exc)
    else:
        if isinstance(data, dict):
            return data
        problem = f"it holds a {type(data).__name__}, not an object"
    if is_live_dir(path.parent):
        # No advice to delete it: a live call compares its configuration with this file alone, and without it says nothing.
        raise ValueError(
            f"{path} can't be read as a manifest ({problem}): the file was cut short or damaged, by a full disk, say. It records the "
            "configuration every live call is compared with. Put back a copy of the file, or issue into a new live directory. "
            "Don't delete it: the next call would take any configuration, and mix its forecasts with those on file."
        )
    raise ValueError(
        f"{path} can't be read as a manifest ({problem}): the file was cut short or damaged, by a full disk or a run killed while "
        "writing it, say. It records what the results beside it were made with, so they can't be resumed or reported without it. "
        "Put back a copy of the file, or run into a new save_dir. Only if neither the pipeline nor its data changed since those "
        "results were made, delete the file and run again: the run accepts the results with a warning and writes a new manifest. "
        "(An ensemble's: delete its .jsonl as well, and both are computed again from its members.)"
    )


def write_manifest(path: Union[str, Path], data: Mapping[str, Any]) -> None:
    """Write `data` as the manifest file at `path`: a run killed meanwhile leaves the file that was there."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, default=str, sort_keys=False) + "\n"
    atomic_write(path, lambda tmp: tmp.write_text(text))


__all__ = ["read_manifest", "write_manifest"]
