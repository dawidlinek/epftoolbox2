"""YAML reading, conversion and writing shared by the pipelines' and the workflow's ``load()`` and ``save()`` methods."""

import difflib
import importlib
import inspect
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import yaml


class NoAliasSafeDumper(yaml.SafeDumper):
    """A ``SafeDumper`` that writes an object used twice (a predictor list shared by two models) in full each time,
    instead of as an anchor and alias (``&id001`` / ``*id001``). The aliases are valid YAML, but they make a saved
    configuration hard to read and to edit, since changing one model's list would silently change the other's."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def dump_yaml(data: Any) -> str:
    """``data`` as block-style YAML text with the keys in their given order and no anchors or aliases.

    Returns the text instead of writing to a stream, so a value YAML cannot represent raises before the caller
    opens (and truncates) the file it was going to replace.
    """
    return yaml.dump(data, Dumper=NoAliasSafeDumper, default_flow_style=False, sort_keys=False)


def read_mapping(path: Union[str, Path], what: str) -> Dict[str, Any]:
    """The mapping the YAML file ``path`` holds; a ``ValueError`` naming the file for an empty one or anything else."""
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        found = "is empty" if config is None else f"holds a {type(config).__name__}, not a mapping of keys to values"
        raise ValueError(f"the {what} file {path} {found}")
    return config


def check_keys(config: Mapping, known: Sequence[str], where: str) -> None:
    """Raise ``ValueError`` for a key of the section ``where`` that isn't in ``known``: nothing reads it, so a misspelled
    setting would be left out without a word. The message names each such key and the known one closest to it."""
    unknown = [key for key in config if key not in known]
    if not unknown:
        return
    shown = []
    for key in unknown:
        close = difflib.get_close_matches(str(key), known, n=1)
        shown.append(f"{key!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
    raise ValueError(f"{where}: unknown key(s) {', '.join(shown)}; the keys are {list(known)}")


def read_section(config: Mapping, name: str, known: Sequence[str]) -> Dict[str, Any]:
    """The section ``name`` of a workflow's ``config``, its keys checked (``check_keys``). A null one (``name:`` with nothing
    under it) is empty."""
    section = config[name]
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(f"{name}: is a mapping of keys to values, got {section!r}")
    check_keys(section, known, name)
    return section


def is_path_param(name: str) -> bool:
    """Whether a component's parameter ``name`` is a file or directory path, read from the YAML's directory."""
    return name == "path" or name.endswith(("_path", "_file", "_dir"))


def portable_path(value: str, base_dir: Optional[Path], was_relative: bool) -> str:
    """Absolute paths stay absolute; relative ones (to the working directory, or to the YAML they were loaded from)
    are written relative to the directory of the YAML being saved."""
    local = os.path.expanduser(value)
    if base_dir is None or (os.path.isabs(local) and not was_relative):
        return value
    try:
        return Path(os.path.relpath(os.path.abspath(local), os.path.abspath(base_dir))).as_posix()
    except ValueError:  # e.g. different drives on Windows
        return os.path.abspath(local)


def read_paths(params: Mapping, base_dir: Union[str, Path]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """``params`` of an exporter with each file path as it is read: ``$VAR`` and ``~`` expanded, and a relative one taken from
    ``base_dir``, the YAML's directory. And ``{key: {raw, value, relative}}`` of those paths, for ``written_paths``."""
    read, refs = dict(params), {}
    for key, raw in params.items():
        if is_path_param(key) and isinstance(raw, str) and raw:
            local = os.path.expanduser(os.path.expandvars(raw))
            read[key] = os.path.join(os.path.abspath(base_dir), local)
            refs[key] = {"raw": raw, "value": read[key], "relative": not os.path.isabs(local)}
    return read, refs


def written_paths(params: Mapping, refs: Mapping, base_dir: Optional[Path]) -> Dict[str, Any]:
    """The reverse of ``read_paths`` for a file saved in ``base_dir``: a path with ``$VAR`` or ``~`` as it was written, another
    relative one relative to ``base_dir``, an absolute one as it is."""
    written = dict(params)
    for key, value in params.items():
        if is_path_param(key) and isinstance(value, str) and value:
            ref = refs.get(key)
            unchanged = ref is not None and Path(ref["value"]) == Path(value)
            if unchanged and ("$" in ref["raw"] or ref["raw"].startswith("~")):
                written[key] = ref["raw"]
            else:
                written[key] = portable_path(value, base_dir, was_relative=unchanged and ref["relative"])
    return written


def class_path(cls: type, where: str) -> str:
    """``package.module:Class``, the import path a class parameter is saved by (a component's ``_CLASS_PARAMS``, such as
    ``TorchModel(module=...)``), if importing it gives the
    class back; a ``TypeError`` naming ``where`` otherwise: a class defined in the script being run (``__main__``) or inside a
    function, which a later load can't import, or one whose import path gives another object."""
    module, qualname = getattr(cls, "__module__", None), getattr(cls, "__qualname__", None)
    if not module or not qualname:
        reason = "it has no import path"
    elif "<locals>" in qualname:
        reason = "it is defined inside a function"
    elif module == "__main__":
        reason = "it is defined in the script being run (__main__), which a later load can't import"
    else:
        try:
            found = _import(module, qualname)
            reason = None if found is cls else f"importing {module}:{qualname} gives another object"
        except (ImportError, AttributeError) as exc:
            reason = f"{module}:{qualname} can't be imported ({exc})"
    if reason:
        raise TypeError(
            f"Cannot save {where}: a class is saved by its import path, and {reason}. Define it at the top level of a module "
            "that can be imported wherever the file is loaded."
        )
    return f"{module}:{qualname}"


def load_class(path: str, where: str) -> type:
    """The class a saved file names as ``package.module:Class`` (``class_path``). A module that can't be imported raises its
    ``ImportError`` (``MissingExtraError`` is one), a missing name or a value that isn't a class ``ValueError``/``TypeError``
    naming ``where``."""
    module, _, qualname = str(path).partition(":")
    if not module or not qualname:
        raise ValueError(f"{where}: a class is given as 'package.module:Class', got {path!r}")
    try:
        found = _import(module, qualname)
    except AttributeError as exc:
        raise ValueError(f"{where}: {path!r} names nothing that {module} defines ({exc})") from None
    if not inspect.isclass(found):
        raise TypeError(f"{where}: {path!r} is a {type(found).__name__}, not a class")
    return found


def _import(module: str, qualname: str) -> Any:
    found: Any = importlib.import_module(module)
    for part in qualname.split("."):
        found = getattr(found, part)
    return found


def to_yaml_value(value: Any, where: str) -> Any:
    """Plain YAML-safe value (numpy scalars and arrays, tuples, ranges and paths converted); raises otherwise.

    ``where`` names the parameter in the ``TypeError`` raised for a value YAML cannot represent, so a parameter is
    never silently dropped or rewritten as a Python object that ``yaml.safe_load`` cannot read back. A class is refused too:
    a component whose parameter is a class lists it in its ``_CLASS_PARAMS``, and ``ModelPipeline._serialize_param`` writes
    it by its import path (``class_path``).
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, np.generic):
        return to_yaml_value(value.item(), where)
    if isinstance(value, np.ndarray):
        return to_yaml_value(value.tolist(), where)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple, range)):
        return [to_yaml_value(v, where) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, (str, int)) for k in value):
            raise TypeError(f"Cannot save {where}: dictionary keys must be strings or integers")
        return {k: to_yaml_value(v, f"{where}.{k}") for k, v in value.items()}
    kind = "a callable" if callable(value) else f"a {type(value).__name__}"
    raise TypeError(
        f"Cannot save {where}: it is {kind}, which YAML cannot represent "
        "(use str, int, float, bool, None, list or dict)"
    )
