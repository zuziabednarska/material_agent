"""Utility functions for config, pseudopotentials, run folders, token accounting, workspace inspection, DFT analysis, and SQLite.

Provides supporting helpers used across ``invoke.py``, ``src/tools.py``, and
``src/planNexe2.py``, including YAML config loading into ``src.var``, safe boolean
parsing, non-destructive timestamped run-directory creation, Git metadata
capture, automatic cross-platform SSSP PBE Efficiency pseudopotential
provisioning (:func:`ensure_pseudopotentials`), centralized deduplicated LLM
token usage tracking/reporting, sandboxed read-only working-directory inspection
for ``Supervisor``, DFT convergence parameter selection, BEEF-vdW ensemble
parsing, ``pysqa`` SLURM template generation, and ``resource_suggestions.db``
management.
"""

import hashlib
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from ase.io import read

from src import var

INTERNAL_WORKING_DIR_FILES = {
    "his.txt",
    "status.txt",
    "canvas.pickle",
    "canvas.pickle.txt",
    "token_usage.json",
    "resource_suggestions.db",
    "agent_stream.log",
    "run_metadata.json",
}
INTERNAL_WORKING_DIR_SKIP_DIRS = {"__pycache__", "out", ".git"}

SSSP_PBE_EFFICIENCY_VERSION = "1.3.0"
SSSP_PBE_EFFICIENCY_URL = (
    "https://archive.materialscloud.org/api/records/rcyfm-68h65/"
    "files/SSSP_1.3.0_PBE_efficiency.tar.gz/content"
)
SSSP_PBE_EFFICIENCY_MD5 = "a58f1b3373f330179fd0832c48bb9a52"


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


def list_upf_files(pseudo_dir: str) -> List[str]:
    """Return sorted paths (relative to ``pseudo_dir``) of non-empty ``.UPF`` files."""
    if not pseudo_dir or not os.path.isdir(pseudo_dir):
        return []
    found: List[str] = []
    for root, _, files in os.walk(pseudo_dir):
        for fname in files:
            if not fname.lower().endswith(".upf"):
                continue
            full_path = os.path.join(root, fname)
            try:
                if os.path.isfile(full_path) and os.path.getsize(full_path) > 0:
                    found.append(os.path.relpath(full_path, pseudo_dir))
            except OSError:
                continue
    return sorted(found)


def ensure_pseudopotentials(
    pseudo_dir: str,
    auto_download: bool = True,
    url: str = SSSP_PBE_EFFICIENCY_URL,
    expected_md5: Optional[str] = SSSP_PBE_EFFICIENCY_MD5,
    timeout: int = 120,
) -> str:
    """Ensure ``pseudo_dir`` contains real ``.UPF`` pseudopotential files.

    Resolves ``pseudo_dir`` to a cross-platform absolute path. If the directory
    already contains at least one non-empty ``.UPF``/``.upf`` file, returns it
    immediately without network access. Otherwise, when ``auto_download=True``,
    downloads the official SSSP PBE Efficiency archive from Materials Cloud
    Archive, verifies its MD5 checksum, and extracts all ``.UPF`` files flat
    into ``pseudo_dir``.

    Args:
        pseudo_dir (str): Target pseudopotential directory (relative or absolute).
        auto_download (bool): Whether to automatically download SSSP when no
            ``.UPF`` files are present. Set to ``False`` on offline HPC nodes.
        url (str): Direct download URL for the ``.tar.gz`` pseudopotential archive.
        expected_md5 (str | None): Optional MD5 hex digest to verify integrity.
        timeout (int): Network socket timeout in seconds.

    Returns:
        str: Resolved absolute path to ``pseudo_dir``.

    Raises:
        ValueError: If ``pseudo_dir`` is empty.
        FileNotFoundError: If no ``.UPF`` files exist and ``auto_download`` is ``False``.
        RuntimeError: If downloading, checksum verification, or extraction fails.
    """
    if not pseudo_dir or not str(pseudo_dir).strip():
        raise ValueError("PSEUDO_DIR must be a non-empty path.")

    resolved_dir = os.path.abspath(os.path.expanduser(str(pseudo_dir).strip()))
    existing = list_upf_files(resolved_dir)
    if existing:
        print(f"Pseudopotentials ready: {len(existing)} UPF files in {resolved_dir}")
        return resolved_dir

    if not auto_download:
        raise FileNotFoundError(
            f"No non-empty .UPF pseudopotential files found in '{resolved_dir}' "
            "and AUTO_DOWNLOAD_PSEUDOS is disabled. Either enable AUTO_DOWNLOAD_PSEUDOS "
            "or set PSEUDO_DIR to an existing SSSP/UPF library directory."
        )

    os.makedirs(resolved_dir, exist_ok=True)
    print(
        f"No .UPF pseudopotentials found in {resolved_dir}.\n"
        f"Downloading SSSP PBE Efficiency v{SSSP_PBE_EFFICIENCY_VERSION} from Materials Cloud Archive..."
    )

    try:
        with tempfile.TemporaryDirectory(prefix=".sssp_download_", dir=resolved_dir) as tmp_dir:
            archive_path = os.path.join(tmp_dir, f"SSSP_{SSSP_PBE_EFFICIENCY_VERSION}_PBE_efficiency.tar.gz")
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "DREAMS-material-agent/1.0"},
            )
            md5 = hashlib.md5()
            downloaded_bytes = 0
            next_report_mb = 10
            chunk_size = 1024 * 1024  # 1 MiB

            with urllib.request.urlopen(request, timeout=timeout) as response, open(archive_path, "wb") as out_f:
                total_header = response.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else None
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    md5.update(chunk)
                    downloaded_bytes += len(chunk)
                    downloaded_mb = downloaded_bytes / (1024 * 1024)
                    if downloaded_mb >= next_report_mb:
                        if total_bytes:
                            total_mb = total_bytes / (1024 * 1024)
                            print(f"  ... {downloaded_mb:.1f} / {total_mb:.1f} MiB", flush=True)
                        else:
                            print(f"  ... {downloaded_mb:.1f} MiB", flush=True)
                        next_report_mb += 10

            digest = md5.hexdigest()
            if expected_md5 and digest.lower() != expected_md5.lower():
                raise RuntimeError(
                    f"Checksum mismatch for downloaded SSSP archive: expected {expected_md5}, got {digest}."
                )

            extracted_count = 0
            with tarfile.open(archive_path, mode="r:gz") as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    base_name = os.path.basename(member.name)
                    if not base_name or not base_name.lower().endswith(".upf"):
                        continue
                    src_obj = tar.extractfile(member)
                    if src_obj is None:
                        continue
                    dest_path = os.path.join(resolved_dir, base_name)
                    with src_obj, open(dest_path, "wb") as dst_f:
                        shutil.copyfileobj(src_obj, dst_f)
                    extracted_count += 1

            if extracted_count == 0:
                raise RuntimeError(
                    f"Downloaded archive from {url} did not contain any .UPF files."
                )
    except (urllib.error.URLError, OSError, tarfile.TarError) as exc:
        raise RuntimeError(
            f"Failed to download or extract SSSP pseudopotentials into '{resolved_dir}': {exc}. "
            "If you are on an offline machine/HPC node, place .UPF files manually in PSEUDO_DIR "
            "or point PSEUDO_DIR to a pre-installed cluster library."
        ) from exc

    print(
        f"Downloaded and extracted {extracted_count} SSSP PBE Efficiency "
        f"v{SSSP_PBE_EFFICIENCY_VERSION} UPF files into {resolved_dir}"
    )
    return resolved_dir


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


def list_working_dir_files(working_dir: Optional[str] = None, max_files: int = 80) -> str:
    """List artifact files currently present in ``working_dir`` for Supervisor grounding.

    Excludes internal bookkeeping files (``his.txt``, ``status.txt``,
    ``canvas.pickle*``, ``token_usage.json``, ``resource_suggestions.db``) and
    Quantum ESPRESSO binary scratch directories (``out/``).

    Args:
        working_dir (str | None): Target directory; defaults to ``var.my_WORKING_DIRECTORY``.
        max_files (int): Maximum number of files listed before truncating.

    Returns:
        str: Bulleted list of relative paths with byte sizes, or a placeholder if empty.
    """
    target_dir = working_dir or var.my_WORKING_DIRECTORY
    if not target_dir or not os.path.isdir(target_dir):
        return "(working directory not available)"

    found = []
    for root, dirs, files in os.walk(target_dir):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d not in INTERNAL_WORKING_DIR_SKIP_DIRS
        )
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            rel_path = os.path.relpath(os.path.join(root, fname), target_dir)
            if rel_path in INTERNAL_WORKING_DIR_FILES:
                continue
            full_path = os.path.join(root, fname)
            try:
                size_bytes = os.path.getsize(full_path)
            except OSError:
                size_bytes = 0
            found.append((rel_path, size_bytes))

    if not found:
        return "(no artifact files generated yet)"

    found.sort(key=lambda item: item[0])
    lines = [f"- {rel_path} ({size_bytes} bytes)" for rel_path, size_bytes in found[:max_files]]
    if len(found) > max_files:
        lines.append(f"... ({len(found) - max_files} more files omitted)")
    return "\n".join(lines)


def read_working_file(
    filename: str,
    working_dir: Optional[str] = None,
    max_chars: int = 6000,
) -> str:
    """Safely read a text artifact file inside ``working_dir`` (sandboxed read-only).

    Accepts either a path relative to ``working_dir`` (e.g. ``"Li_bcc_scfs.pwi"``)
    or a path whose resolved realpath falls inside ``working_dir`` (e.g.
    ``"./runs/test_dry_run/Li-bcc.xyz"`` stored on ``CANVAS``). Rejects path
    traversal outside ``working_dir`` and binary files. Truncates very large text
    files using a head+tail window so both headers and final energies/errors remain visible.

    Args:
        filename (str): File path to inspect.
        working_dir (str | None): Sandbox root directory; defaults to ``var.my_WORKING_DIRECTORY``.
        max_chars (int): Maximum character count returned for a single file.

    Returns:
        str: File contents (possibly head+tail truncated) or a descriptive error string.
    """
    target_dir = working_dir or var.my_WORKING_DIRECTORY
    if not target_dir or not os.path.isdir(target_dir):
        return "Error: Working directory is not initialized."

    raw_name = (filename or "").strip()
    if not raw_name:
        return "Error: Empty filename."

    base_dir = os.path.realpath(target_dir)
    candidates = []
    if os.path.isabs(raw_name):
        candidates.append(os.path.realpath(raw_name))
    else:
        candidates.append(os.path.realpath(os.path.join(base_dir, raw_name)))
        cwd_candidate = os.path.realpath(os.path.abspath(raw_name))
        if cwd_candidate not in candidates:
            candidates.append(cwd_candidate)

    allowed_candidates = [
        p for p in candidates if os.path.commonpath([base_dir, p]) == base_dir
    ]
    if not allowed_candidates:
        return f"Error: Access denied for '{filename}'. Path must stay inside working directory."

    target_path = next((p for p in allowed_candidates if os.path.isfile(p)), None)
    if target_path is None:
        return f"Error: File '{filename}' not found in working directory."

    max_read_bytes = 2 * 1024 * 1024
    file_size = os.path.getsize(target_path)
    with open(target_path, "rb") as f:
        if file_size <= max_read_bytes:
            raw_bytes = f.read()
        else:
            head_bytes = f.read(max_read_bytes // 2)
            f.seek(max(0, file_size - max_read_bytes // 2))
            tail_bytes = f.read(max_read_bytes // 2)
            raw_bytes = head_bytes + b"\n... [binary/byte middle omitted] ...\n" + tail_bytes

    if b"\x00" in raw_bytes:
        return f"Error: '{filename}' appears to be a binary file and cannot be displayed as text."

    text = raw_bytes.decode("utf-8", errors="replace")
    if len(text) > max_chars:
        head_len = int(max_chars * 0.6)
        tail_len = max_chars - head_len
        omitted = len(text) - max_chars
        text = (
            text[:head_len]
            + f"\n... [truncated {omitted} chars out of {len(text)} total] ...\n"
            + text[-tail_len:]
        )
    return text


_RY_TO_EV = 13.605693122994


def summarize_qe_pwo_text(text: str, max_chars: int = 1200) -> str:
    """Extract a compact, faithful summary of a Quantum ESPRESSO ``.pwo`` output.

    Preserves status (``JOB DONE`` vs error/non-convergence), final converged
    total energy (both in Ry as printed by QE and converted to eV), SCF
    iteration count, key cutoffs/k-points/atom counts, and any QE ``WARNING:``
    or ``Error in routine`` diagnostics. Keeps multi-file ``ReadFiles`` rounds
    well inside 16k context windows.
    """
    if not text or not text.strip():
        return "(empty .pwo file)"

    lines = text.splitlines()
    summary_lines: List[str] = []

    job_done = any("JOB DONE." in ln for ln in lines)
    ecutwfc = None
    ecutrho = None
    nat = None
    ntyp = None
    nkpts = None
    dft_xc = None
    final_energy_ry = None
    scf_conv_line = None
    is_bfgs = False
    bfgs_conv_line = None
    bfgs_max_steps = False
    warnings: List[str] = []
    errors: List[str] = []

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        low = s.lower()
        if "kinetic-energy cutoff" in low:
            ecutwfc = s
        elif "charge density cutoff" in low:
            ecutrho = s
        elif "number of atoms/cell" in low:
            nat = s
        elif "number of atomic types" in low:
            ntyp = s
        elif "number of k points=" in low:
            nkpts = s
        elif "exchange-correlation" in low and dft_xc is None:
            dft_xc = s
        elif s.startswith("!") and "total energy" in low:
            m = re.search(r"=\s*([-+]?\d+(?:\.\d+)?)\s*Ry", s, re.IGNORECASE)
            if m:
                final_energy_ry = float(m.group(1))
        elif "convergence has been achieved" in low or "convergence not achieved" in low:
            scf_conv_line = s
        elif "bfgs geometry optimization" in low:
            is_bfgs = True
        elif "bfgs converged" in low:
            bfgs_conv_line = s
        elif "maximum number of steps has been reached" in low:
            bfgs_max_steps = True
        elif "error in routine" in low or ("from " in low and ": error #" in low):
            block = [s]
            for j in range(i + 1, min(len(lines), i + 3)):
                nxt = lines[j].strip()
                if nxt and not set(nxt) <= {"%"}:
                    block.append(nxt)
            errors.append(" | ".join(block))
            i += 2
            continue
        elif low.startswith("warning:") and "card &" not in low:
            warnings.append(s)
        i += 1

    if errors:
        status = "FAILED"
    elif is_bfgs and not bfgs_conv_line:
        status = "BFGS NOT CONVERGED (JOB DONE)" if job_done else "BFGS NOT CONVERGED / INCOMPLETE"
    elif job_done and final_energy_ry is not None:
        status = "CONVERGED (JOB DONE)"
    elif job_done:
        status = "FINISHED (no converged energy)"
    else:
        status = "INCOMPLETE / FAILED"

    summary_lines.append(f"Status: {status}")
    if final_energy_ry is not None:
        energy_ev = final_energy_ry * _RY_TO_EV
        summary_lines.append(f"Total energy: {final_energy_ry:.8f} Ry ({energy_ev:.6f} eV)")
    if bfgs_conv_line:
        summary_lines.append(f"BFGS: {bfgs_conv_line}")
    elif is_bfgs:
        reason = " (maximum number of steps reached)" if bfgs_max_steps else ""
        summary_lines.append(f"BFGS: NOT CONVERGED{reason}")
    if scf_conv_line:
        summary_lines.append(f"SCF: {scf_conv_line}")
    for meta in (ecutwfc, ecutrho, nkpts, nat, ntyp, dft_xc):
        if meta:
            summary_lines.append(meta)
    for w in list(dict.fromkeys(warnings))[:4]:
        summary_lines.append(w)
    for e in list(dict.fromkeys(errors))[:4]:
        summary_lines.append(f"ERROR: {e}")

    result = "\n".join(summary_lines)
    if len(result) > max_chars:
        return result[: max_chars - 20] + "\n... [truncated]"
    return result


def reset_token_usage() -> None:
    """Reset accumulated token usage records and seen message IDs for a new session."""
    var.TOKEN_USAGE.clear()
    var.SEEN_USAGE_MESSAGE_IDS.clear()


def extract_token_usage(message: Any) -> Optional[Dict[str, int]]:
    """Extract normalized token counts from a LangChain message object.

    Checks ``message.usage_metadata`` first (standard LangChain 0.3 format) and
    falls back to ``message.response_metadata['token_usage']`` (OpenAI-compatible
    servers that only populate ``prompt_tokens`` / ``completion_tokens``).

    Args:
        message (Any): LangChain message (typically ``AIMessage``).

    Returns:
        dict[str, int] | None: Dictionary with ``input_tokens``, ``output_tokens``,
        and ``total_tokens``, or ``None`` if no usage metadata is present.
    """
    usage_meta = getattr(message, "usage_metadata", None)
    if isinstance(usage_meta, dict) and ("input_tokens" in usage_meta or "output_tokens" in usage_meta):
        input_tokens = int(usage_meta.get("input_tokens", 0) or 0)
        output_tokens = int(usage_meta.get("output_tokens", 0) or 0)
        total_tokens = int(usage_meta.get("total_tokens", input_tokens + output_tokens) or (input_tokens + output_tokens))
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict) and ("prompt_tokens" in token_usage or "completion_tokens" in token_usage):
            input_tokens = int(token_usage.get("prompt_tokens", 0) or 0)
            output_tokens = int(token_usage.get("completion_tokens", 0) or 0)
            total_tokens = int(token_usage.get("total_tokens", input_tokens + output_tokens) or (input_tokens + output_tokens))
            return {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            }

    return None


def record_token_usage(message: Any, agent_name: str, log_to_history: bool = True) -> Optional[Dict[str, Any]]:
    """Record token usage for a single LLM response without double counting.

    Deduplicates by ``message.id`` (when present) via :data:`src.var.SEEN_USAGE_MESSAGE_IDS`,
    appends the normalized entry to :data:`src.var.TOKEN_USAGE`, prints a formatted
    usage line, and optionally appends it to ``<WORKING_DIRECTORY>/his.txt``.

    Args:
        message (Any): LangChain message returned by an LLM call.
        agent_name (str): Logical agent/caller identifier (e.g. ``"Supervisor"``,
            ``"DFT_Agent"``, ``"HPC_Agent"``, ``"Convergence_Helper"``).
        log_to_history (bool): Whether to append the token line to ``his.txt``
            when ``var.my_SAVE_DIALOGUE`` is enabled. Defaults to True.

    Returns:
        dict | None: Recorded usage entry, or ``None`` if the message has no
        usage metadata or was already counted.
    """
    message_id = getattr(message, "id", None)
    if message_id and message_id in var.SEEN_USAGE_MESSAGE_IDS:
        return None

    usage = extract_token_usage(message)
    if usage is None:
        return None

    if message_id:
        var.SEEN_USAGE_MESSAGE_IDS.add(message_id)

    entry = {
        "agent": agent_name,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
        "message_id": message_id,
    }
    var.TOKEN_USAGE.append(entry)

    line = (
        f"[{agent_name}] input_tokens: {entry['input_tokens']}, "
        f"output_tokens: {entry['output_tokens']}, "
        f"total_tokens: {entry['total_tokens']}"
    )
    print(line)
    if log_to_history and var.my_SAVE_DIALOGUE and var.my_WORKING_DIRECTORY:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write(line + "\n")

    return entry


def summarize_token_usage() -> Dict[str, Any]:
    """Aggregate :data:`src.var.TOKEN_USAGE` globally and per agent.

    Returns:
        dict: Dictionary with keys ``"total"`` (overall counts), ``"by_agent"``
        (per-agent breakdown), and ``"calls"`` (chronological list of all calls).
    """
    by_agent: Dict[str, Dict[str, int]] = {}
    total = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    for entry in var.TOKEN_USAGE:
        agent = entry.get("agent", "Unknown")
        in_tok = int(entry.get("input_tokens", 0))
        out_tok = int(entry.get("output_tokens", 0))
        tot_tok = int(entry.get("total_tokens", in_tok + out_tok))

        if agent not in by_agent:
            by_agent[agent] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        by_agent[agent]["calls"] += 1
        by_agent[agent]["input_tokens"] += in_tok
        by_agent[agent]["output_tokens"] += out_tok
        by_agent[agent]["total_tokens"] += tot_tok

        total["calls"] += 1
        total["input_tokens"] += in_tok
        total["output_tokens"] += out_tok
        total["total_tokens"] += tot_tok

    return {
        "total": total,
        "by_agent": by_agent,
        "calls": list(var.TOKEN_USAGE),
    }


def format_token_usage_summary(summary: Dict[str, Any], duration_seconds: Optional[float] = None) -> str:
    """Format an aggregated token usage summary into a human-readable report block."""
    lines = ["=== Token Usage Summary ==="]
    if duration_seconds is not None:
        lines.append(f"Wall-clock duration: {duration_seconds:.2f} s")
    for agent, stats in summary["by_agent"].items():
        lines.append(
            f"  - {agent}: {stats['calls']} calls | "
            f"input={stats['input_tokens']}, output={stats['output_tokens']}, total={stats['total_tokens']}"
        )
    tot = summary["total"]
    lines.append(
        f"  TOTAL: {tot['calls']} calls | "
        f"input={tot['input_tokens']}, output={tot['output_tokens']}, total={tot['total_tokens']}"
    )
    lines.append("===========================")
    return "\n".join(lines)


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


def get_hpc_config(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Resolve cluster-agnostic HPC/SLURM settings from config and environment.

    Reads ``HPC_*`` keys from ``config`` (defaulting to
    :data:`src.var.OTHER_GLOBAL_VARIABLES`), falling back to safe defaults for
    ICM UW Topola. The SLURM billing account (``HPC_ACCOUNT``) is resolved in
    order: YAML ``HPC_ACCOUNT`` → env ``HPC_ACCOUNT`` → env ``SLURM_JOB_ACCOUNT``
    → ``""`` (omitted from ``#SBATCH`` when empty, supporting clusters without
    mandatory ``--account``).

    Args:
        config (dict | None): Optional configuration dictionary.

    Returns:
        dict[str, Any]: Normalized HPC configuration dictionary.
    """
    cfg = config if config is not None else var.OTHER_GLOBAL_VARIABLES

    def _get(key: str, default: Any) -> Any:
        val = cfg.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            return default
        return val

    account = str(
        _get("HPC_ACCOUNT", "")
        or os.environ.get("HPC_ACCOUNT", "").strip()
        or os.environ.get("SLURM_JOB_ACCOUNT", "").strip()
    ).strip()

    max_cores_per_node = int(_get("HPC_MAX_CORES_PER_NODE", 28))
    max_nodes = int(_get("HPC_MAX_NODES", 1))
    max_walltime_hours = int(_get("HPC_MAX_WALLTIME_HOURS", 168))
    max_runtime_minutes = int(_get("HPC_MAX_RUNTIME_MINUTES", max_walltime_hours * 60))

    raw_extra = cfg.get("HPC_EXTRA_SBATCH") or []
    if isinstance(raw_extra, str):
        extra_sbatch = [line.strip() for line in raw_extra.splitlines() if line.strip()]
    else:
        extra_sbatch = [str(item).strip() for item in raw_extra if str(item).strip()]

    return {
        "cluster_name": str(_get("HPC_CLUSTER_NAME", "ICM UW Topola")).strip(),
        "partition": str(_get("HPC_PARTITION", "topola")).strip(),
        "account": account,
        "nodes_count": int(_get("HPC_NODES_COUNT", 192)),
        "max_cores_per_node": max_cores_per_node,
        "max_nodes": max_nodes,
        "node_memory_gb": int(_get("HPC_NODE_MEMORY_GB", 62)),
        "mem_per_cpu_mb": int(_get("HPC_MEM_PER_CPU_MB", 2000)),
        "max_walltime_hours": max_walltime_hours,
        "max_runtime_minutes": max_runtime_minutes,
        "default_runtime_minutes": int(_get("HPC_DEFAULT_RUNTIME_MINUTES", 60)),
        "qe_load_cmd": str(_get("HPC_QE_LOAD_CMD", "module load apps/quantum-espresso/7.5")).strip(),
        "mpi_cmd": str(_get("HPC_MPI_CMD", "srun")).strip(),
        "shell_shebang": str(_get("HPC_SHELL_SHEBANG", "#!/bin/bash -l")).strip(),
        "extra_sbatch": extra_sbatch,
        "poll_interval_seconds": int(_get("HPC_POLL_INTERVAL_SECONDS", 10)),
    }


def create_pysqa_prerequisites(
    WORKING_DIRECTORY: str,
    hpc_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write cluster-parameterized ``slurm.sh`` and ``queue.yaml`` templates for ``pysqa``.

    Generates clean SLURM directives (without trailing inline comments) using
    values resolved via :func:`get_hpc_config`, supporting login-shell module
    loading (``#!/bin/bash -l``), optional ``--account`` grants, explicit
    ``--chdir``, and optional cluster-specific ``HPC_EXTRA_SBATCH`` lines.

    Args:
        WORKING_DIRECTORY (str): Target directory where template files are created.
        hpc_config (dict | None): Optional pre-resolved HPC config from
            :func:`get_hpc_config`.

    Returns:
        dict[str, Any]: Resolved HPC configuration used to render the templates.
    """
    cfg = hpc_config if hpc_config is not None else get_hpc_config()
    total_cores_cap = max(1, cfg["max_cores_per_node"] * cfg["max_nodes"])

    extra_sbatch_lines = []
    for directive in cfg.get("extra_sbatch", []):
        if directive.startswith("#SBATCH"):
            extra_sbatch_lines.append(directive)
        else:
            extra_sbatch_lines.append(f"#SBATCH {directive}")
    extra_sbatch_block = ("\n".join(extra_sbatch_lines) + "\n") if extra_sbatch_lines else ""

    slurm_template = (
        f"{cfg['shell_shebang']}\n"
        "#SBATCH --job-name={{job_name}}\n"
        "{%- if working_directory %}\n"
        "#SBATCH --chdir={{working_directory}}\n"
        "{%- endif %}\n"
        "#SBATCH --nodes={{nodes_max}}\n"
        "#SBATCH --ntasks={{cores_max}}\n"
        "#SBATCH --time={{run_time_max | int}}\n"
        "#SBATCH --partition={{partition}}\n"
        "{%- if account %}\n"
        "#SBATCH --account={{account}}\n"
        "{%- endif %}\n"
        "#SBATCH --mem-per-cpu={{memory_max}}M\n"
        "#SBATCH --error={{errNoutName}}.err\n"
        "#SBATCH --output={{errNoutName}}.out\n"
        f"{extra_sbatch_block}"
        "\n"
        "# Clear inherited parent-job SLURM task/memory variables on nested sbatch\n"
        "unset SLURM_NTASKS_PER_NODE SLURM_CPUS_PER_TASK SLURM_MEM_PER_NODE 2>/dev/null || true\n"
        "set -eo pipefail\n"
        "\n"
        "{{command}}\n"
    )

    with open(os.path.join(WORKING_DIRECTORY, "slurm.sh"), "w") as file:
        file.write(slurm_template)

    queue_cfg = {
        "queue_type": "SLURM",
        "queue_primary": "slurm",
        "queues": {
            "slurm": {
                "job_name": "dreams_qe",
                "cores_max": total_cores_cap,
                "cores_min": 1,
                "nodes_max": cfg["max_nodes"],
                "memory_max": cfg["mem_per_cpu_mb"],
                "run_time_max": cfg["max_runtime_minutes"],
                "partition": cfg["partition"],
                "script": "slurm.sh",
            }
        },
    }
    if cfg["account"]:
        queue_cfg["queues"]["slurm"]["account"] = cfg["account"]

    with open(os.path.join(WORKING_DIRECTORY, "queue.yaml"), "w") as file:
        yaml.safe_dump(queue_cfg, file, sort_keys=False)

    return cfg


def select_k_ecut(convergence_data: pd.DataFrame, error_threshold: float, natom: int):
    """Select optimal ``kspacing`` and ``ecutwfc`` values from DFT convergence test results.

    Evaluates energy error relative to the finest grid (minimum ``kspacing`` and
    maximum ``ecutwfc``) in meV/atom, choosing the cheapest parameters below
    ``error_threshold``.

    Args:
        convergence_data (pd.DataFrame): DataFrame containing columns
            ``kspacing`` (float), ``ecutwfc`` (int/float), and ``energy`` (float, in eV).
        error_threshold (float): Acceptable energy error threshold in meV/atom.
        natom (int): Number of atoms in the simulation cell.

    Returns:
        tuple: ``(k_chosen, ecutwfc_chosen, finnerEcut, df_kspacing, df_ecutwfc, finnerKspacing)``,
        where ``finnerEcut`` and ``finnerKspacing`` flag whether the chosen parameter
        hit the boundary of the tested range (indicating finer grids may be needed).
    """
    finnerEcut = False
    finnerKspacing = False

    min_kspacing = convergence_data['kspacing'].min()
    max_ecutwfc = convergence_data['ecutwfc'].max()
    df_kspacing = convergence_data.loc[convergence_data['kspacing'] == min_kspacing].sort_values(by='ecutwfc', ascending=True)
    # convert the energy to meV/atom
    df_kspacing['error'] = (df_kspacing['energy'] - df_kspacing.iloc[-1]['energy']).abs() / natom * 1000
    df_kspacing['Acceptable'] = df_kspacing['error'] < error_threshold
    ecutwfc_chosen = df_kspacing[df_kspacing['Acceptable'] == True].iloc[0]['ecutwfc']
    print(df_kspacing)
    print(f'Chosen ecutwfc: {ecutwfc_chosen}')
    if ecutwfc_chosen == max_ecutwfc:
        finnerEcut = True

    df_ecutwfc = convergence_data.loc[convergence_data['ecutwfc'] == max_ecutwfc].sort_values(by='kspacing', ascending=False)
    # convert the energy to meV/atom
    df_ecutwfc['error'] = (df_ecutwfc['energy'] - df_ecutwfc.iloc[-1]['energy']).abs() / natom * 1000
    df_ecutwfc['Acceptable'] = df_ecutwfc['error'] < error_threshold
    k_chosen = df_ecutwfc[df_ecutwfc['Acceptable'] == True].iloc[0]['kspacing']

    if k_chosen == min_kspacing:
        finnerKspacing = True

    print(df_ecutwfc)
    print(f'Chosen kspacing: {k_chosen}')

    return k_chosen, ecutwfc_chosen, finnerEcut, df_kspacing, df_ecutwfc, finnerKspacing


def initialize_database(db_file: str):
    """Create the SQLite database and ``resources`` table for HPC job metadata.

    Args:
        db_file (str): Path to the SQLite database file (typically
            ``<WORKING_DIRECTORY>/resource_suggestions.db``).
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS resources (
        filename TEXT PRIMARY KEY,
        partition TEXT,
        nnodes INTEGER,
        ntasks INTEGER,
        runtime INTEGER,
        submissionScript TEXT,
        outputFilename TEXT
    )
    ''')

    conn.commit()
    conn.close()


def add_to_database(resource_dict: dict, db_file: str):
    """Insert or replace per-job SLURM resource suggestions in the SQLite database.

    Args:
        resource_dict (dict): Mapping of ``input_filename`` to a dict with keys
            ``partition``, ``nnodes``, ``ntasks``, ``runtime``, ``submissionScript``,
            and ``outputFilename``.
        db_file (str): Path to the SQLite database file.
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    for filename, resources in resource_dict.items():
        cursor.execute('''
        INSERT OR REPLACE INTO resources (filename, partition, nnodes, ntasks, runtime, submissionScript, outputFilename)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (filename,
              resources['partition'],
              resources['nnodes'],
              resources['ntasks'],
              resources['runtime'],
              resources['submissionScript'],
              resources['outputFilename']))

    conn.commit()
    conn.close()


def read_BEEF_output(file_path: str):
    """Parse a Quantum ESPRESSO BEEF-vdW output file and extract ensemble energies.

    Reads the reference total energy via ASE and adds each of the 2000 ensemble
    energy perturbations printed under ``BEEFens 2000 ensemble energies``.

    Args:
        file_path (str): Path to the Quantum ESPRESSO ``.pwo`` output file.

    Returns:
        numpy.ndarray | str: Array of absolute ensemble energies (in eV), or the
        string ``"WrongCalc"`` if the BEEF ensemble block is missing.
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()
    atoms = read(file_path)
    reference = atoms.get_potential_energy()
    start_index = 0
    end_index = 0
    for i, line in enumerate(lines):
        if 'BEEFens 2000 ensemble energies' in line:
            start_index = i + 1
        if 'BEEF-vdW xc energy contributions' in line:
            end_index = i - 2

    if start_index == 0 or end_index == 0:
        return "WrongCalc"

    energies = []
    for i in range(start_index, end_index + 1):
        line = lines[i].split()
        energies.append(float(line[0]) + reference)

    return np.array(energies)
