"""Run-environment record written to each run's env.txt.

Lists installed distributions through importlib.metadata rather than `pip freeze`, so it
also works in venvs built without pip (e.g. by uv), and records the git commit and
whether the working tree had uncommitted changes when the run started.
"""
import subprocess
import sys
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def git_state():
    """(commit hash, "true"/"false" dirty flag); "<unknown>" when git is unavailable."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                                capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                cwd=str(REPO), capture_output=True, text=True,
                                check=True).stdout
        return commit, ("true" if status.strip() else "false")
    except (OSError, subprocess.CalledProcessError):
        return "<unknown>", "<unknown>"


def env_text():
    commit, dirty = git_state()
    pkgs = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()
                   if d.metadata["Name"]}, key=str.lower)
    return (f"python: {sys.version}\n"
            f"git_commit: {commit}\n"
            f"git_dirty: {dirty}\n\n" + "\n".join(pkgs) + "\n")
