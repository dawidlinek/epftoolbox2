"""Tests of the project's Claude Code hooks: `uv run pytest .claude/hooks -q` (outside the package's own suite)."""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

HOOKS = Path(__file__).parent
ROOT = HOOKS.parents[1]
sys.path.insert(0, str(HOOKS))

from affected_tests import affected_tests  # noqa: E402
from stop_checks import changed_files, file_hashes  # noqa: E402


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(repo), *identity, *args], capture_output=True, text=True, check=True).stdout


def run_hook(name, payload, project):
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project)}
    env.pop("EPF_SKIP_STOP_CHECKS", None)
    command = [sys.executable, str(HOOKS / name)]
    return subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True, env=env)


@pytest.fixture
def repos(tmp_path):
    """The session's checkout, clean, and another one whose changes hold a key."""
    clean, dirty = tmp_path / "clean", tmp_path / "with space"
    for repo in (clean, dirty):
        (repo / "epftoolbox2").mkdir(parents=True)
        (repo / "epftoolbox2" / "__init__.py").write_text("")
        git(repo, "init", "-q")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "start")
    (dirty / "pipeline.yaml").write_text(f'api_key: "{uuid.uuid4()}"\n')
    return clean, dirty


@pytest.mark.parametrize(
    "command",
    [
        "git -C '{dirty}' commit -am x",
        'git -C "{dirty}" add . && git -C "{dirty}" commit -m x',
        "git -c user.name=a -C '{dirty}' commit -m x",
        "git -C '{dirty}' --no-pager commit -m x",
        "cd '{dirty}' && git commit -m x",
    ],
)
def test_a_key_is_found_in_the_repository_the_command_commits_in(repos, command):
    clean, dirty = repos
    payload = {"cwd": str(clean), "tool_input": {"command": command.format(dirty=dirty)}}
    result = run_hook("block_secrets.py", payload, clean)
    assert result.returncode == 2
    assert "pipeline.yaml" in result.stderr


def test_a_key_elsewhere_blocks_nothing(repos):
    clean, dirty = repos
    for command in ("git commit -m x", f"git -C '{clean}' commit -m x", f"git -C '{dirty}' log -1"):
        assert (
            run_hook("block_secrets.py", {"cwd": str(clean), "tool_input": {"command": command}}, clean).returncode == 0
        )


def test_the_session_directory_decides_without_an_option(repos):
    clean, dirty = repos
    payload = {"cwd": str(dirty), "tool_input": {"command": "git commit -m x"}}
    assert run_hook("block_secrets.py", payload, clean).returncode == 2


def test_an_edit_in_another_worktree_is_formatted(repos):
    _, other = repos
    file = other / "epftoolbox2" / "x.py"
    file.write_text("a = {  'k':1 }\n")
    assert run_hook("ruff_on_edit.py", {"tool_input": {"file_path": str(file)}}, ROOT).returncode == 0
    assert file.read_text() == 'a = {"k": 1}\n'


def test_a_file_of_no_checkout_is_left_alone(tmp_path):
    file = tmp_path / "x.py"
    file.write_text("a = {  'k':1 }\n")
    assert run_hook("ruff_on_edit.py", {"tool_input": {"file_path": str(file)}}, ROOT).returncode == 0
    assert file.read_text() == "a = {  'k':1 }\n"


def test_the_tests_of_a_module_come_closest_first():
    tests, found = affected_tests(ROOT, ["epftoolbox2/models/lasso.py"])
    assert 0 < len(tests) <= 12 < found  # `from epftoolbox2 import LassoCVModel` counts for models/lasso.py
    tests, _ = affected_tests(ROOT, ["epftoolbox2/data/archive.py", "tests/test_golden_metrics.py"])
    assert tests[0] == "tests/test_golden_metrics.py"
    assert any("archive" in name for name in tests[1:3])
    assert affected_tests(ROOT, ["examples/x.py"]) == ([], 0)


def test_changes_count_from_the_last_state_that_passed(repos):
    clean, _ = repos
    file = clean / "epftoolbox2" / "a.py"
    passed = {"head": git(clean, "rev-parse", "HEAD").strip(), "files": file_hashes(clean)}
    file.write_text("a = 1\n")
    git(clean, "add", ".")
    git(clean, "commit", "-qm", "a")
    assert changed_files(clean, file_hashes(clean), passed) == ["epftoolbox2/a.py"]  # committed since, still unchecked
    assert changed_files(clean, file_hashes(clean), {}) == []  # no state: what differs from HEAD
    assert changed_files(clean, file_hashes(clean), {**passed, "head": "0" * 40}) == []  # another branch's state
