"""Config loading and run provenance."""

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml


def load(path: Path) -> dict:
    raw = Path(path).read_bytes()
    cfg = yaml.safe_load(raw)
    cfg["config_hash"] = hashlib.sha256(raw).hexdigest()
    return cfg


def git_commit() -> str:
    """Current commit, marked -dirty when tracked or new files are uncommitted."""
    root = Path(__file__).parent

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def record_run(cfg: dict, step: str, **details) -> dict:
    now = datetime.now(UTC)
    run = {
        "run_id": f"{step}-{now:%Y%m%dT%H%M%S%fZ}",
        "step": step,
        "event_id": cfg["event_id"],
        "scenes": cfg["scenes"],
        "config_hash": cfg["config_hash"],
        "git_commit": git_commit(),
        **details,
    }
    path = Path(cfg["data_dir"]) / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(run) + "\n")
    return run
