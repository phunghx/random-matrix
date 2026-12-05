"""env.txt must pin the run to code + packages (CLAUDE.md reproducibility rule).

Regression (major revision, Dec 2026): the CPU server's venv is built by uv and has no pip
module, so `python -m pip freeze` returned nothing and every env.txt held only the
Python version. env_text() must not depend on pip.
"""
import re

from src.runenv import env_text, git_state


def test_env_text_records_python_commit_dirty_and_packages():
    txt = env_text()
    assert txt.startswith("python: ")
    assert re.search(r"^git_commit: ([0-9a-f]{40}|<unknown>)$", txt, re.M)
    assert re.search(r"^git_dirty: (true|false|<unknown>)$", txt, re.M)
    # packages come from importlib.metadata, so numpy is listed even without pip
    assert re.search(r"^numpy==\S+$", txt, re.M)


def test_git_state_in_this_repo_is_a_full_hash():
    commit, dirty = git_state()
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert dirty in ("true", "false")
