"""Sandboxed read-only working-directory inspection and compact QE ``.pwo`` summaries for ``Supervisor``."""

import os
import re
from typing import List, Optional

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

_RY_TO_EV = 13.605693122994
_BOHR_TO_ANGSTROM = 0.529177210903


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


def summarize_qe_pwo_text(text: str, max_chars: int = 1600) -> str:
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
    total_mag = None
    abs_mag = None
    hubbard_energy = None
    final_cell_block: Optional[List[str]] = None
    in_final_coords = False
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
        elif "total magnetization" in low and "=" in s:
            total_mag = s
        elif "absolute magnetization" in low and "=" in s:
            abs_mag = s
        elif "hubbard energy" in low and "=" in s:
            hubbard_energy = s
        elif "begin final coordinates" in low:
            in_final_coords = True
        elif "end final coordinates" in low:
            in_final_coords = False
        elif in_final_coords and low.startswith("cell_parameters"):
            block = [s]
            for j in range(i + 1, min(len(lines), i + 4)):
                vec_line = lines[j].strip()
                if vec_line:
                    block.append(vec_line)
            if len(block) == 4:
                final_cell_block = block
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
    if total_mag:
        summary_lines.append(total_mag)
    if abs_mag:
        summary_lines.append(abs_mag)
    if hubbard_energy:
        summary_lines.append(hubbard_energy)
    if final_cell_block:
        summary_lines.append("Final " + final_cell_block[0])
        lengths_summary = []
        for vec_ln in final_cell_block[1:]:
            summary_lines.append(f"  {vec_ln}")
            parts = vec_ln.split()
            if len(parts) >= 3:
                try:
                    vx, vy, vz = float(parts[0]), float(parts[1]), float(parts[2])
                    lengths_summary.append((vx * vx + vy * vy + vz * vz) ** 0.5)
                except ValueError:
                    pass
        if len(lengths_summary) == 3:
            hdr_low = final_cell_block[0].lower()
            cell_scale_a = None
            if "angstrom" in hdr_low:
                cell_scale_a = 1.0
            elif "bohr" in hdr_low:
                cell_scale_a = _BOHR_TO_ANGSTROM
            elif "alat" in hdr_low:
                m_al = re.search(r"alat\s*=\s*([0-9.+-eEdD]+)", hdr_low)
                if not m_al:
                    m_al = re.search(r"lattice\s+parameter\s*\(\s*alat\s*\)\s*=\s*([0-9.+-eEdD]+)\s*a\.u\.", text, re.IGNORECASE)
                if m_al:
                    try:
                        cell_scale_a = float(m_al.group(1).replace("d", "e").replace("D", "e")) * _BOHR_TO_ANGSTROM
                    except ValueError:
                        cell_scale_a = None
            if cell_scale_a is not None:
                summary_lines.append(
                    f"Final cell lengths (A): a={lengths_summary[0] * cell_scale_a:.6f}, "
                    f"b={lengths_summary[1] * cell_scale_a:.6f}, c={lengths_summary[2] * cell_scale_a:.6f}"
                )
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
