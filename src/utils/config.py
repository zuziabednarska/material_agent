"""Configuration loading, boolean parsing, timestamped run folders, and Git metadata."""

import os
import re
import subprocess
import time
from typing import Any, Dict, Optional

import yaml

from src import var


def parse_bool(value: Any, default: bool = False) -> bool:
    """Safely parse a YAML/config value into a boolean without using ``eval``.

    Args:
        value (Any): Raw config value (``bool``, ``str``, ``int``, or ``None``).
        default (bool): Fallback returned when ``value`` is ``None``.

    Returns:
        bool: Parsed boolean value.

    Raises:
        ValueError: If ``value`` is a string that cannot be interpreted as a boolean.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off", ""}:
            return False
    raise ValueError(f"Cannot parse boolean value from: {value!r}")


def _sanitize_path_component(value: str, fallback: str = "run") -> str:
    """Sanitize a string so it is safe to embed in a directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (value or "").strip()).strip("._-")
    return cleaned or fallback


def create_run_directory(
    base_dir: str,
    task_name: str,
    model_name: Optional[str] = None,
    run_name: Optional[str] = None,
) -> str:
    """Create a unique, timestamped directory for a single experiment run.

    Never overwrites or deletes existing run folders. If a folder with the same
    second-level timestamp already exists, appends an incrementing suffix
    (``_01``, ``_02``, ...).

    Args:
        base_dir (str): Parent directory where experiment run folders are stored
            (e.g. ``"./runs"``).
        task_name (str): Name of the selected task (e.g. ``"testMessage"``).
        model_name (str | None): Optional LLM identifier (short tail used in folder name).
        run_name (str | None): Optional custom label overriding ``<task>_<model>``.

    Returns:
        str: Path to the newly created experiment directory.
    """
    if not base_dir or not str(base_dir).strip():
        base_dir = "./runs"

    os.makedirs(base_dir, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")

    if run_name and str(run_name).strip():
        label = _sanitize_path_component(str(run_name), fallback="run")
    else:
        task_part = _sanitize_path_component(task_name, fallback="task")
        if model_name and str(model_name).strip():
            short_model = str(model_name).strip().split("/")[-1]
            model_part = _sanitize_path_component(short_model, fallback="model")
            label = f"{task_part}_{model_part}"
        else:
            label = task_part

    base_name = f"{timestamp}_{label}"
    candidate = os.path.join(base_dir, base_name)
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(base_dir, f"{base_name}_{suffix:02d}")
        suffix += 1

    os.makedirs(candidate, exist_ok=False)
    return candidate


def get_git_metadata() -> Dict[str, Optional[str]]:
    """Return current git branch and short commit hash (or ``None`` if unavailable)."""
    meta: Dict[str, Optional[str]] = {"git_branch": None, "git_commit": None}
    try:
        meta["git_branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        meta["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass
    return meta


def load_config(path: str) -> dict:
    """Load a YAML configuration file and populate ``src.var`` globals.

    Copies every entry into ``var.OTHER_GLOBAL_VARIABLES`` and sets
    ``var.my_WORKING_DIRECTORY`` from ``config["RUNS_DIR"]`` (falling back to
    legacy ``config["WORKING_DIR"]`` or ``"./runs"``).

    Args:
        path (str): Path to the YAML configuration file.

    Returns:
        dict: Parsed configuration dictionary.
    """
    with open(path, "r") as f:
        config = yaml.safe_load(f) or {}
    for key, value in config.items():
        var.OTHER_GLOBAL_VARIABLES[key] = value
    var.my_WORKING_DIRECTORY = config.get("RUNS_DIR") or config.get("WORKING_DIR") or "./runs"
    return config
