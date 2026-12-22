#!/usr/bin/env python3
"""The test files closest to a change, from the import statements of the tests.

    python3 .claude/hooks/affected_tests.py                 # for the files that differ from HEAD
    python3 .claude/hooks/affected_tests.py path/to/a.py    # for these files
    python3 .claude/hooks/affected_tests.py --all           # no cap on how many

Prints one path per line, closest first: changed test files, then tests that import a changed module (an import of
`epftoolbox2.models` counts for the module that defines the name), those named after it and those that import little else
first. A fast check while working and in the Stop hook, never a replacement for the whole suite: a module such as
`models/base.py` is also exercised through every model.
"""

import ast
import subprocess
import sys
from pathlib import Path

PACKAGE = "epftoolbox2"
MAX_FILES = 25


def imports_of(path: Path, module: str = ""):
    """(module, name, alias) of every import in the file, relative ones resolved against `module`."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None, alias.asname or alias.name
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join(parts + ([node.module] if node.module else []))
            for alias in node.names:
                yield base, alias.name, alias.asname or alias.name


def module_name(root: Path, path: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def affected_tests(root: Path, changed: list[str], limit: int | None = MAX_FILES) -> tuple[list[str], int]:
    """The test files to run for the changed paths (relative to root), closest first, and how many there were before the cap."""
    modules = {module_name(root, p): p for p in (root / PACKAGE).rglob("*.py")}
    exports = {
        name: {alias: (base, item) for base, item, alias in imports_of(path, name) if base.startswith(PACKAGE)}
        for name, path in modules.items()
        if path.name == "__init__.py"
    }

    def defining_module(base: str, item: str | None, depth: int = 0) -> str | None:
        if item and f"{base}.{item}" in modules:
            return f"{base}.{item}"
        if item and item in exports.get(base, {}) and depth < 6:
            return defining_module(*exports[base][item], depth + 1)
        return base if base in modules else None

    touched = {module_name(root, root / c) for c in changed if c.startswith(f"{PACKAGE}/") and c.endswith(".py")}
    stems = {name.rpartition(".")[2].lstrip("_") for name in touched} - {"base", PACKAGE}
    first = sorted(
        c for c in changed if c.startswith("tests/") and Path(c).name.startswith("test_") and (root / c).is_file()
    )

    ranked = []
    for path in (root / "tests").rglob("test_*.py"):
        name = str(path.relative_to(root))
        if name in first:
            continue
        used = {defining_module(base, item) for base, item, _ in imports_of(path) if base.startswith(PACKAGE)} - {None}
        hits = used & touched
        named = any(path.stem == f"test_{stem}" for stem in stems)
        if hits or named:
            ranked.append((not named, len(used) / max(len(hits), 1), name))
    found = first + [name for *_, name in sorted(ranked)]
    return (found if limit is None else found[: max(limit, len(first))]), len(found)


def changed_against_head(root: Path) -> list[str]:
    run = ["git", "-C", str(root)]
    diff = subprocess.run([*run, "diff", "--name-only", "HEAD"], capture_output=True, text=True).stdout
    new = subprocess.run([*run, "ls-files", "--others", "--exclude-standard"], capture_output=True, text=True).stdout
    return [line for line in (diff + new).splitlines() if line.endswith(".py")]


if __name__ == "__main__":
    arguments = sys.argv[1:]
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    repo = Path(top or ".").resolve()
    named_files = [str(Path(a).resolve().relative_to(repo)) for a in arguments if not a.startswith("--")]
    tests, _ = affected_tests(
        repo, named_files or changed_against_head(repo), None if "--all" in arguments else MAX_FILES
    )
    print("\n".join(tests))
