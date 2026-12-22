#!/usr/bin/env python3
"""Stop hook: before Claude finishes, lint the project and run the tests closest to the Python code that changed.

The whole fast suite takes longer than this hook may (300 s), so a hook that ran it was cancelled and checked nothing. This
one runs ruff on everything and the test files `affected_tests.py` picks, within TEST_SECONDS. The whole suite stays a step
of its own before a merge.

What changed is measured against the last state that passed (`epf-stop-checks.json` in the git directory), so a turn that
changed no Python code costs nothing. After a switch to another branch, or without a recorded state, it is what differs from
HEAD. A failure goes back to Claude with exit code 2, once per turn (`stop_hook_active` prevents a loop). When time
runs out, the user is told how much ran without a failure, and nothing is repeated until the code changes again.

Disable for a session with EPF_SKIP_STOP_CHECKS=1.
"""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from affected_tests import affected_tests, changed_against_head  # noqa: E402

TAIL_LINES = 60
TEST_SECONDS = 150
PYTEST_ARGS = ["-m", "not integration", "-q", "-x", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider"]
# A worker takes about 10 s to start, so a few files run faster in one process.
PARALLEL_ARGS = ["-n", "auto", "--dist", "worksteal"]


def git(project: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=project, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def file_hashes(project: Path) -> dict[str, str]:
    listed = git(
        project, "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py", "pyproject.toml", "uv.lock"
    )
    paths = sorted({name for name in listed.splitlines() if name})
    return {n: hashlib.sha256((project / n).read_bytes()).hexdigest() for n in paths if (project / n).is_file()}


def changed_files(project: Path, hashes: dict[str, str], last: dict) -> list[str]:
    """What differs from the last state that passed, or from HEAD when that state isn't in this branch's history."""
    head = last.get("head")
    if head:
        known = subprocess.run(["git", "merge-base", "--is-ancestor", head, "HEAD"], cwd=project, capture_output=True)
        if known.returncode == 0:
            before = last.get("files", {})
            return sorted(n for n in hashes.keys() | before.keys() if hashes.get(n) != before.get(n))
    return changed_against_head(project)


def run_tests(project: Path, files: list[str]) -> tuple[int | None, str]:
    """pytest's exit code (None when it ran out of time) and its output."""
    parallel = PARALLEL_ARGS if len(files) > 2 else []
    command = ["uv", "run", "--frozen", "--quiet", "pytest", *PYTEST_ARGS, *parallel, *files]
    # Its own session, so that running out of time stops the workers too.
    process = subprocess.Popen(
        command, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        output, _ = process.communicate(timeout=TEST_SECONDS)
        return process.returncode, output
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        return None, output


def tail(text: str) -> str:
    return "\n".join(text.strip().splitlines()[-TAIL_LINES:])


def main() -> int:
    payload = json.load(sys.stdin)
    if payload.get("stop_hook_active") or os.environ.get("EPF_SKIP_STOP_CHECKS") == "1":
        return 0

    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()).resolve()
    try:
        hashes = file_hashes(project)
        head = git(project, "rev-parse", "HEAD")
        state_file = Path(git(project, "rev-parse", "--absolute-git-dir")) / "epf-stop-checks.json"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0  # not a git checkout; nothing sensible to compare against
    try:
        last = json.loads(state_file.read_text())
    except (OSError, ValueError):
        last = {}
    if last.get("files") == hashes:
        return 0
    changed = changed_files(project, hashes, last)
    if not changed:
        state_file.write_text(json.dumps({"head": head, "files": hashes}))
        return 0

    problems, notes = [], []
    ruff = ["uv", "run", "--frozen", "--quiet", "ruff"]
    lint = subprocess.run(
        [*ruff, "check", "--output-format", "concise", "."], cwd=project, capture_output=True, text=True
    )
    if lint.returncode != 0:
        problems.append(f"ruff check failed:\n{tail(lint.stdout)}")
    layout = subprocess.run([*ruff, "format", "--check", "."], cwd=project, capture_output=True, text=True)
    if layout.returncode != 0:
        problems.append(f"ruff format --check failed (run `uv run ruff format .`):\n{tail(layout.stdout)}")

    files, found = affected_tests(project, changed)
    if files:
        code, output = run_tests(project, files)
        if code is None:
            done = re.findall(r"\[ *(\d+)%\]", output)
            notes.append(
                f"no failure in the {done[-1] if done else 0}% of the nearest tests that ran within {TEST_SECONDS} s"
            )
        elif code not in (0, 5):  # 5: every test of these files is deselected
            missing = (
                "\n(pytest-xdist is missing: run `uv sync --extra dev`)" if "unrecognized arguments" in output else ""
            )
            problems.append(
                f"pytest failed on the {len(files)} test files nearest the change:\n{tail(output)}{missing}"
            )
        if found > len(files):
            notes.append(f"{len(files)} of the {found} test files that use the changed code ran")

    if problems:
        print(
            "Checks failed before finishing. Fix them or explain why they fail:\n\n" + "\n\n".join(problems),
            file=sys.stderr,
        )
        return 2
    state_file.write_text(json.dumps({"head": head, "files": hashes}))
    if notes:
        message = "Stop checks: " + "; ".join(notes) + ". Run the whole fast suite before merging."
        print(json.dumps({"systemMessage": message}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
