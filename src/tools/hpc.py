"""HPC / SLURM input inspection, resource sizing, and ``pysqa`` job execution tools.

Bound to ``HPC_Agent`` in :mod:`src.agent_workflow.graph`. Implements:
    * :func:`read_job_input_file` — sandboxed ``.pwi`` inspection with ASE formula,
      cell volume, cutoff summary, and large-box FFT RAM hints.
    * :func:`add_resource_suggestion` — cluster-validated SQLite resource storage
      with programmatic RAM/core/runtime safety floors.
    * :func:`submit_and_monitor_job` — cluster-agnostic ``[HPC Auto-Fill]`` for
      missing pending rows, automatic ``pysqa`` SLURM template refresh, dynamic
      QE host-RAM calibration
      (:func:`_estimate_qe_mem_per_cpu_mb`), automatic GPU BFGS warm-resume
      wrapper (:func:`_wrap_relax_script_with_auto_resume`), ``squeue`` fallback
      polling, and 5-point ``.pwo`` verification (``JOB DONE.``, ``bfgs converged``,
      and ``BEEFens 2000`` block).
"""

import json
import math
import os
import re
import sqlite3
import threading
import time
from copy import deepcopy
from typing import Any, Annotated, Dict, List, Optional

import numpy as np
from ase.io import read
from langchain_core.tools import tool
from pysqa import QueueAdapter

from src import var
from src.myCANVAS import CANVAS
from src.utils.hpc import (
    add_to_database,
    create_pysqa_prerequisites,
    get_hpc_config,
    initialize_database,
)
from src.utils.workspace import read_working_file


@tool
def read_job_input_file(
    filename: Annotated[str, "Filename of a DFT input script inside the working directory (e.g., 'Li_bcc.pwi')"]
) -> str:
    """Read a DFT input file from the working directory (read-only) and summarize atom count for resource estimation."""
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    content = read_working_file(filename, working_dir=WORKING_DIRECTORY, max_chars=4000)
    if content.startswith("Error:"):
        return content

    summary_prefix = ""
    clean_name = os.path.basename((filename or "").strip())
    full_path = os.path.join(WORKING_DIRECTORY, clean_name)
    if clean_name.endswith(".pwi") and os.path.isfile(full_path):
        try:
            atoms = read(full_path, format="espresso-in")
            nat = len(atoms)
            ntyp = len(set(atoms.get_chemical_symbols()))
            vol = float(atoms.get_volume())
            calc_match = re.search(
                r"\bcalculation\s*=\s*['\"]?([a-zA-Z0-9_-]+)['\"]?",
                content,
                flags=re.IGNORECASE,
            )
            calc_type = calc_match.group(1).lower() if calc_match else "scf"
            ecutwfc_match = re.search(
                r"\becutwfc\s*=\s*([0-9]+(?:\.[0-9]*)?)",
                content,
                flags=re.IGNORECASE,
            )
            ecutrho_match = re.search(
                r"\becutrho\s*=\s*([0-9]+(?:\.[0-9]*)?)",
                content,
                flags=re.IGNORECASE,
            )
            parts = [
                f"formula={atoms.get_chemical_formula()}",
                f"nat={nat}",
                f"ntyp={ntyp}",
                f"calculation={calc_type}",
                f"cell_volume_A3={vol:.1f}",
            ]
            if ecutwfc_match:
                parts.append(f"ecutwfc={ecutwfc_match.group(1)}")
            if ecutrho_match:
                parts.append(f"ecutrho={ecutrho_match.group(1)}")
            summary_prefix = f"[Parsed QE summary: {', '.join(parts)}]\n"
            if vol >= 1000.0:
                _max_c = int(get_hpc_config().get("max_cores_per_node", 1))
                if _max_c == 1:
                    summary_prefix += (
                        f"[RAM hint: large cell volume ({vol:.1f} A^3); keep nnodes=1, ntasks=1 "
                        "(1 MPI rank per GPU) — host RAM is calibrated automatically.]\n"
                    )
                else:
                    summary_prefix += (
                        f"[RAM hint: large cell volume ({vol:.1f} A^3) needs significant FFT-grid memory; "
                        "allocate at least half-node to full-node cores rather than 2 cores so per-CPU memory suffices.]\n"
                    )
        except Exception:
            summary_prefix = ""

    return f"{summary_prefix}{content}"


_RESOURCE_DB_LOCK = threading.Lock()


@tool
def add_resource_suggestion(
    qeInputFileName: Annotated[str, "Filename of the DFT input script in the working directory (e.g., 'Li_bcc.pwi')"],
    partition: Annotated[str, "SLURM partition name matching the configured cluster (e.g., 'topola')"],
    nnodes: Annotated[int, "Number of compute nodes to request (positive integer)"],
    ntasks: Annotated[int, "Total number of MPI tasks/cores to request (positive integer within cluster node limits)"],
    runtime: Annotated[int, "Wall-time limit for the job in minutes (positive integer, e.g., 60)"],
    submissionScript: Annotated[str, "Shell commands to run the calculation (do NOT include #SBATCH headers). Must write output to <qeInputFileName>.pwo."],
    outputFilename: Annotated[str, "Expected output filename, e.g., '<qeInputFileName>.pwo'"],
) -> Annotated[str, "Confirmation of saved resource suggestion or validation error message"]:
    """Validate and save per-job SLURM resource suggestions and execution script into resource_suggestions.db in WORKING_DIRECTORY.

    Do not include #SBATCH directives in submissionScript (they are generated automatically from cluster configuration).
    For Quantum ESPRESSO (.pwi) jobs, outputFilename must be '<qeInputFileName>.pwo'.
    """
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    hpc_cfg = get_hpc_config()

    clean_input = os.path.basename((qeInputFileName or "").strip())
    if not clean_input:
        return "Invalid qeInputFileName: empty filename provided."

    orig_input_stem = None
    input_path = os.path.join(WORKING_DIRECTORY, clean_input)
    if (
        not os.path.isfile(input_path)
        and not clean_input.endswith(".pwi")
        and os.path.isfile(os.path.join(WORKING_DIRECTORY, f"{clean_input}.pwi"))
    ):
        orig_input_stem = clean_input
        clean_input = f"{clean_input}.pwi"
        input_path = os.path.join(WORKING_DIRECTORY, clean_input)

    if not os.path.isfile(input_path):
        available = sorted(
            f for f in os.listdir(WORKING_DIRECTORY)
            if os.path.isfile(os.path.join(WORKING_DIRECTORY, f)) and f.endswith(".pwi")
        ) if os.path.isdir(WORKING_DIRECTORY) else []
        return (
            f"Input file '{clean_input}' not found in working directory. "
            f"Available .pwi files: {available}. Check CANVAS and supply an existing filename."
        )

    clean_partition = (partition or "").strip() or hpc_cfg["partition"]
    expected_partition = hpc_cfg["partition"]
    if clean_partition != expected_partition:
        return (
            f"Invalid partition '{clean_partition}': configured cluster '{hpc_cfg['cluster_name']}' "
            f"uses partition '{expected_partition}'. Please call add_resource_suggestion with "
            f"partition='{expected_partition}'."
        )

    if isinstance(nnodes, bool) or not isinstance(nnodes, int) or nnodes < 1:
        return f"Invalid nnodes={nnodes}: must be a positive integer."
    if nnodes > hpc_cfg["max_nodes"]:
        return (
            f"Invalid nnodes={nnodes}: exceeds configured HPC_MAX_NODES={hpc_cfg['max_nodes']} "
            f"for cluster '{hpc_cfg['cluster_name']}'."
        )

    max_allowed_tasks = nnodes * hpc_cfg["max_cores_per_node"]
    if isinstance(ntasks, bool) or not isinstance(ntasks, int) or ntasks < 1:
        return f"Invalid ntasks={ntasks}: must be a positive integer."
    if ntasks > max_allowed_tasks:
        return (
            f"Invalid ntasks={ntasks}: exceeds {max_allowed_tasks} cores "
            f"({nnodes} node(s) x {hpc_cfg['max_cores_per_node']} cores/node on '{hpc_cfg['cluster_name']}')."
        )

    try:
        runtime_min = int(str(runtime).strip())
    except (TypeError, ValueError):
        return f"Invalid runtime={runtime!r}: must be a positive integer number of minutes (e.g., 60)."
    if runtime_min < 1 or runtime_min > hpc_cfg["max_runtime_minutes"]:
        return (
            f"Invalid runtime={runtime_min} min: must be between 1 and "
            f"{hpc_cfg['max_runtime_minutes']} minutes ({hpc_cfg['max_walltime_hours']} h)."
        )

    clean_script = (submissionScript or "").strip()
    if not clean_script:
        return "Invalid submissionScript: script body cannot be empty."

    if any(line.lstrip().startswith("#SBATCH") for line in clean_script.splitlines()):
        return (
            "Invalid submissionScript: do NOT include '#SBATCH' directives in submissionScript. "
            "SLURM headers are added automatically from cluster configuration."
        )

    qe_load_cmd = hpc_cfg["qe_load_cmd"]
    mpi_cmd = hpc_cfg["mpi_cmd"]
    if "spack load" in clean_script.lower() and "spack" not in qe_load_cmd.lower():
        return (
            f"Invalid submissionScript: 'spack load' is not configured for cluster '{hpc_cfg['cluster_name']}'. "
            f"Use '{qe_load_cmd}' and launch Quantum ESPRESSO with '{mpi_cmd} pw.x -i {clean_input} > {clean_input}.pwo'."
        )

    clean_output = os.path.basename((outputFilename or "").strip())
    if orig_input_stem:
        if clean_output in (f"{orig_input_stem}.pwo", f"{orig_input_stem}.out"):
            clean_output = f"{clean_input}.pwo"
        clean_script = re.sub(
            rf"(?<![A-Za-z0-9_.-]){re.escape(orig_input_stem)}\.pwo(?![A-Za-z0-9_.-])",
            f"{clean_input}.pwo",
            clean_script,
        )
        clean_script = re.sub(
            rf"(?<![A-Za-z0-9_.-]){re.escape(orig_input_stem)}(?!\.pwi)(?![A-Za-z0-9_.-])",
            clean_input,
            clean_script,
        )
    if clean_input.endswith(".pwi"):
        expected_output = f"{clean_input}.pwo"
        if not clean_output:
            clean_output = expected_output
        elif clean_output != expected_output:
            return (
                f"Invalid outputFilename '{clean_output}': for Quantum ESPRESSO input '{clean_input}', "
                f"outputFilename must be '{expected_output}'."
            )
        if "pw.x" not in clean_script:
            return (
                f"Invalid submissionScript: Quantum ESPRESSO input '{clean_input}' must invoke 'pw.x' "
                f"(e.g., '{mpi_cmd} pw.x -i {clean_input} > {expected_output}')."
            )
        if clean_input not in clean_script or expected_output not in clean_script:
            return (
                f"Invalid submissionScript: script must read '{clean_input}' and redirect output to '{expected_output}' "
                f"(e.g., '{mpi_cmd} pw.x -i {clean_input} > {expected_output}')."
            )

    # Programmatic SLURM resource safety floors for Quantum ESPRESSO inputs:
    # prevents OOM on large vacuum boxes (e.g. CO in 8460 A^3 box) and prevents
    # under-sized cores or 60-min timeouts on multi-step slab relaxations.
    effective_ntasks = ntasks
    effective_runtime = runtime_min
    floor_notes: List[str] = []
    if clean_input.endswith(".pwi"):
        try:
            with open(input_path, "r", encoding="utf-8", errors="replace") as fh:
                pwi_txt = fh.read()
            m_calc = re.search(
                r"calculation\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?",
                pwi_txt,
                re.IGNORECASE,
            )
            calc_type = m_calc.group(1).lower() if m_calc else "scf"
            atoms_in = read(input_path, format="espresso-in")
            nat_in = len(atoms_in)
            vol_in = float(atoms_in.get_volume()) if atoms_in.cell is not None else 0.0
            full_node = min(max_allowed_tasks, int(hpc_cfg["max_cores_per_node"]))
            half_node = min(max_allowed_tasks, max(2, int(hpc_cfg["max_cores_per_node"]) // 2))
            if vol_in >= 1000.0 and effective_ntasks < half_node:
                effective_ntasks = half_node
                floor_notes.append(f"ntasks raised to {effective_ntasks} for RAM safety (V={vol_in:.0f} A^3)")
            if nat_in >= 8 and effective_ntasks < full_node:
                effective_ntasks = full_node
                floor_notes.append(f"ntasks raised to full node {effective_ntasks} (nat={nat_in})")
            is_beef_dft = bool(re.search(r"input_dft\s*=\s*['\"]?beef", pwi_txt, re.IGNORECASE))
            m_kpts = re.search(r"K_POINTS\s+automatic\s*\n\s*(\d+)\s+(\d+)\s+(\d+)", pwi_txt, re.IGNORECASE)
            n_k_2d = (int(m_kpts.group(1)) * int(m_kpts.group(2))) if m_kpts else 0
            is_reorient = bool(re.search(r"(?:90deg|180deg|_90\b|_180\b|down)", clean_input, re.IGNORECASE))
            if is_beef_dft or n_k_2d >= 64 or is_reorient:
                base_relax_min = 540
            else:
                base_relax_min = 360
            min_relax_rt = min(base_relax_min, int(hpc_cfg["max_runtime_minutes"]))
            if nat_in >= 8 and calc_type in {"relax", "vc-relax"} and effective_runtime < min_relax_rt:
                effective_runtime = min_relax_rt
                floor_notes.append(f"runtime raised to {effective_runtime} min for slab {calc_type} (k2d={n_k_2d})")
            elif calc_type == "ensemble":
                min_ens_rt = min(180 if nat_in >= 8 else 60, int(hpc_cfg["max_runtime_minutes"]))
                if effective_runtime < min_ens_rt:
                    effective_runtime = min_ens_rt
                    floor_notes.append(f"runtime raised to {effective_runtime} min for BEEF-vdW ensemble")
        except Exception:
            pass

    new_resource_dict = {
        clean_input: {
            "partition": clean_partition,
            "nnodes": nnodes,
            "ntasks": effective_ntasks,
            "runtime": effective_runtime,
            "submissionScript": clean_script,
            "outputFilename": clean_output,
        }
    }

    db_file = os.path.join(WORKING_DIRECTORY, "resource_suggestions.db")
    with _RESOURCE_DB_LOCK:
        if not os.path.exists(db_file):
            initialize_database(db_file)
        add_to_database(new_resource_dict, db_file)

    est_mem_mb, est_mem_note = _estimate_qe_mem_per_cpu_mb(input_path, effective_ntasks, hpc_cfg)
    floor_str = f"; safety floor applied: {', '.join(floor_notes)}" if floor_notes else ""
    return (
        f"Resource suggestion for {clean_input} saved successfully "
        f"(cluster={hpc_cfg['cluster_name']}, partition={clean_partition}, "
        f"nnodes={nnodes}, ntasks={effective_ntasks}, mem_per_cpu={est_mem_mb}M [{est_mem_note}], "
        f"runtime={effective_runtime} min, outputFilename={clean_output}{floor_str})"
    )


_ACTIVE_PYSQA_STATES = {
    "pending", "running", "queued", "refresh",
    "configuring", "completing", "submitted", "suspending",
}



_QE_RESUME_HELPER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "utils", "qe_resume.py")
)


def _wrap_relax_script_with_auto_resume(
    submission_script: str,
    pwi_path: str,
    input_file: str,
    output_file: str,
    max_rounds: int = 6,
) -> str:
    """Wrap a QE ``relax``/``vc-relax`` SLURM command in an automatic BFGS warm-resume loop.

    Mitigates the known Quantum ESPRESSO 7.2 / NVHPC GPU VRAM leak (SIGSEGV after
    ~11-13 BFGS steps on large metallic slabs at 120 Ry): if ``pw.x`` exits non-zero
    or stops without ``bfgs converged`` AFTER making real BFGS progress, ``qe_resume.py``
    copies the latest ``ATOMIC_POSITIONS`` back into ``<input_file>`` (preserving
    ``0 0 0`` fixed-layer constraints) and launches a fresh ``pw.x`` process with
    clean GPU VRAM (up to ``max_rounds`` rounds inside the same SLURM allocation).
    """
    try:
        pwi_txt = open(pwi_path, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        return submission_script
    m_calc = re.search(r'calculation\s*=\s*["\']([^"\']+)["\']', pwi_txt, re.IGNORECASE)
    if not m_calc or m_calc.group(1).strip().lower() not in {"relax", "vc-relax"}:
        return submission_script

    lines = submission_script.splitlines()
    pw_idx = next((i for i, ln in enumerate(lines) if "pw.x" in ln and not ln.strip().startswith("#")), None)
    if pw_idx is None:
        return submission_script

    setup_block = "\n".join(lines[:pw_idx])
    pw_line = lines[pw_idx]
    teardown_block = "\n".join(lines[pw_idx + 1 :])
    out_name = output_file or f"{input_file}.pwo"
    resume_py = _QE_RESUME_HELPER

    wrapped = (
        f"{setup_block}\n"
        f"_PW_RC=0\n"
        f"for _BFGS_ROUND in $(seq 1 {max_rounds}); do\n"
        f"  echo \"[DREAMS Auto-Resume] Starting {input_file} BFGS round $_BFGS_ROUND/{max_rounds} at $(date)\"\n"
        f"  set +e\n"
        f"  {pw_line}\n"
        f"  _PW_RC=$?\n"
        f"  set -e\n"
        f"  if [ $_PW_RC -eq 0 ] && grep -q \"JOB DONE.\" \"{out_name}\" 2>/dev/null && grep -q \"bfgs converged\" \"{out_name}\" 2>/dev/null; then\n"
        f"    echo \"[DREAMS Auto-Resume] {input_file} converged cleanly on round $_BFGS_ROUND!\"\n"
        f"    break\n"
        f"  fi\n"
        f"  if [ $_BFGS_ROUND -lt {max_rounds} ] && python3 \"{resume_py}\" \"{input_file}\" \"{out_name}\" \"{out_name}.round${{_BFGS_ROUND}}\"; then\n"
        f"    echo \"[DREAMS Auto-Resume] {input_file} exited rc=$_PW_RC without convergence; warm-restarting fresh pw.x process (clean GPU VRAM) for round $((_BFGS_ROUND+1))...\"\n"
        f"    continue\n"
        f"  fi\n"
        f"  echo \"[DREAMS Auto-Resume] {input_file} stopped on round $_BFGS_ROUND (rc=$_PW_RC) with no further resumable BFGS progress.\"\n"
        f"  exit $([ $_PW_RC -ne 0 ] && echo $_PW_RC || echo 1)\n"
        f"done\n"
        f"{teardown_block}"
    )
    return wrapped


def _query_slurm_active_ids(job_ids: List[int]) -> Optional[set[int]]:
    """Query ``squeue`` directly as a ground-truth fallback for active SLURM job IDs.

    Returns a set of still-active job IDs if ``squeue`` is available and succeeds,
    or ``None`` if ``squeue`` is unavailable or fails transiently.
    """
    if not job_ids:
        return set()
    try:
        import subprocess
        id_arg = ",".join(str(int(jid)) for jid in job_ids)
        proc = subprocess.run(
            ["squeue", "-h", "-j", id_arg, "-o", "%i %t"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            # squeue exits non-zero if all requested jobs have already left the queue
            # ("Invalid job id specified"), which means 0 active jobs.
            stderr_low = (proc.stderr or "").lower()
            if "invalid job id" in stderr_low:
                return set()
            return None
        active: set[int] = set()
        for line in (proc.stdout or "").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    jid = int(parts[0].split("_")[0])
                except ValueError:
                    continue
                st = parts[1].upper()
                if st in {"PD", "R", "CF", "CG", "S", "RQ", "RS", "SI", "SO", "ST"}:
                    active.add(jid)
        return active
    except Exception:
        return None


def _read_stderr_tail(working_directory: str, input_file: str, max_chars: int = 240) -> str:
    """Return a short tail snippet of `<input_file>.err` if present and non-empty."""
    err_path = os.path.join(working_directory, f"{input_file}.err")
    if not os.path.isfile(err_path):
        return ""
    try:
        with open(err_path, "r", errors="replace") as f:
            text = f.read().strip()
        if not text:
            return ""
        return text[-max_chars:] if len(text) > max_chars else text
    except OSError:
        return ""



def _estimate_qe_mem_per_cpu_mb(
    pwi_path: str,
    ntasks: int,
    hpc_cfg: Dict[str, Any],
) -> tuple[int, str]:
    """Estimate safe per-CPU host RAM (MB) for a Quantum ESPRESSO ``.pwi`` job.

    Calibrated against empirical ICM UW Rysy GPU ``sacct MaxRSS`` measurements
    (covering small bulk crystals, 16-18 atom transition-metal slabs at 40-160 Ry,
    large-box isolated molecules, and BEEF-vdW / ensemble runs) with a 1.75x
    headroom cushion to prevent OOM while avoiding over-requesting host RAM on
    shared multi-GPU nodes (which triggers ``QOSMaxNodePerUserLimit``).

    On CPU clusters with small per-core RAM (``mem_per_cpu_mb <= 4000``), keeps
    the cluster default untouched because total RAM scales with ``ntasks``.
    """
    cap_mb = int(hpc_cfg.get("mem_per_cpu_mb", 2000))
    if cap_mb <= 4000 or not pwi_path or not pwi_path.endswith(".pwi") or not os.path.isfile(pwi_path):
        return cap_mb, "cluster default"

    try:
        with open(pwi_path, "r", encoding="utf-8", errors="replace") as fh:
            pwi_txt = fh.read()
        atoms_in = read(pwi_path, format="espresso-in")
        nat = max(1, len(atoms_in))
        vol_a3 = float(atoms_in.get_volume()) if atoms_in.cell is not None else 0.0

        def _parse_float(pattern: str, default: float) -> float:
            m = re.search(pattern, pwi_txt, re.IGNORECASE)
            if not m:
                return default
            try:
                return float(m.group(1).replace("d", "e").replace("D", "e"))
            except ValueError:
                return default

        ecutwfc = max(20.0, _parse_float(r"\becutwfc\s*=\s*([0-9.+eEdD-]+)", 60.0))
        ecutrho = max(4.0 * ecutwfc, _parse_float(r"\becutrho\s*=\s*([0-9.+eEdD-]+)", 8.0 * ecutwfc))

        kpts_total = 1
        m_kpts = re.search(r"K_POINTS\s+automatic\s*\n\s*(\d+)\s+(\d+)\s+(\d+)", pwi_txt, re.IGNORECASE)
        if m_kpts:
            kpts_total = max(1, int(m_kpts.group(1)) * int(m_kpts.group(2)) * int(m_kpts.group(3)))

        m_calc = re.search(r"calculation\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?", pwi_txt, re.IGNORECASE)
        calc_type = m_calc.group(1).lower() if m_calc else "scf"
        is_vdw_or_beef = bool(re.search(r"input_dft\s*=\s*['\"]?[^'\"\n]*(?:beef|vdw)", pwi_txt, re.IGNORECASE))

        # 3D FFT charge-density grid scales with V * ecutrho^(3/2); dominates large vacuum boxes
        # (e.g., isolated CO in a 15x15x15 A^3 box at 960 Ry uses ~14.2 GB MaxRSS on GPU QE 7.2).
        fft_gb = 0.32 * (vol_a3 / 1000.0) * ((ecutrho / 320.0) ** 1.5)
        # Wavefunction / band / k-point buffers + CUDA/NVHPC host mirrors
        wf_gb = 0.16 * nat * ((ecutwfc / 80.0) ** 1.2) * (1.0 + 0.012 * min(kpts_total, 200))
        base_gb = 1.5
        # Non-local vdW-DF / BEEF-vdW allocates ~20 complex 3D spline arrays on the
        # dense FFT grid (~3.5x FFT memory vs PBE, empirically observed on Job 224356).
        fft_vdw_mult = 3.50 if is_vdw_or_beef else 1.0
        wf_vdw_mult = 1.15 if is_vdw_or_beef else 1.0
        ens_mult = 1.10 if calc_type == "ensemble" else 1.0
        safety_factor = 1.75

        total_gb = (base_gb + fft_gb * fft_vdw_mult + wf_gb * wf_vdw_mult) * ens_mult * safety_factor
        raw_per_cpu_mb = (total_gb * 1000.0) / max(1, int(ntasks))
        rounded_mb = int(math.ceil(raw_per_cpu_mb / 2000.0) * 2000)
        floor_mb = min(6000, cap_mb)
        final_mb = max(floor_mb, min(cap_mb, rounded_mb))
        note = (
            f"dynamic QE RAM: nat={nat}, V={vol_a3:.0f} A^3, "
            f"ecut={ecutwfc:.0f}/{ecutrho:.0f} Ry, kpts={kpts_total}"
            + (", BEEF/vdW" if is_vdw_or_beef else "")
            + f" -> {final_mb}M (cap {cap_mb}M)"
        )
        return final_mb, note
    except Exception:
        return cap_mb, "fallback to cluster cap"


def _read_qe_pwo_diagnostic(out_path: str, max_chars: int = 260) -> str:
    """Extract concise Quantum ESPRESSO error/warning diagnostics from a ``.pwo`` file."""
    if not out_path or not os.path.isfile(out_path):
        return "output file missing"
    try:
        with open(out_path, "r", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return ""
    if not lines:
        return "output file is empty"

    highlights: List[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        low = stripped.lower()
        if "error in routine" in low or "from " in low and ": error #" in low:
            block = [stripped]
            for j in range(i + 1, min(len(lines), i + 3)):
                nxt = lines[j].strip()
                if nxt and not set(nxt) <= {"%"}:
                    block.append(nxt)
            highlights.append(" | ".join(block))
            i += 2
            continue
        if (
            "convergence not achieved" in low
            or "warning: integrated charge" in low
            or "stopping ..." in low
        ):
            highlights.append(stripped)
        i += 1

    if highlights:
        # Preserve order, deduplicate, prefer the last relevant diagnostics
        dedup = list(dict.fromkeys(highlights))
        summary = "; ".join(dedup)
    else:
        tail = [ln.strip() for ln in lines[-5:] if ln.strip()]
        summary = " | ".join(tail)

    if len(summary) > max_chars:
        return summary[-max_chars:]
    return summary


def _warm_restart_pwi_from_pwo(pwi_path: str, pwo_path: str) -> bool:
    """Update ``ATOMIC_POSITIONS`` in a ``relax`` ``.pwi`` from the last BFGS step of a timed-out ``.pwo``.

    Preserves all fixed-layer flags (``0 0 0``) from the original ``.pwi`` and
    only rewrites when element counts, element order, and units (``angstrom``)
    match exactly. Returns ``True`` if coordinates were updated.
    """
    if not (pwi_path and pwo_path and os.path.isfile(pwi_path) and os.path.isfile(pwo_path)):
        return False
    try:
        with open(pwi_path, "r", encoding="utf-8", errors="replace") as fh:
            pwi_lines = fh.readlines()
        pwi_text = "".join(pwi_lines)
        m_calc = re.search(
            r"calculation\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?",
            pwi_text,
            re.IGNORECASE,
        )
        if not m_calc or m_calc.group(1).lower() != "relax":
            return False

        # Locate ATOMIC_POSITIONS block in .pwi
        pwi_start = None
        pwi_unit = ""
        for idx, line in enumerate(pwi_lines):
            stripped = line.strip()
            if stripped.upper().startswith("ATOMIC_POSITIONS"):
                pwi_start = idx
                pwi_unit = stripped.lower()
                break
        if pwi_start is None or "angstrom" not in pwi_unit:
            return False

        pwi_rows: List[tuple[int, str, str]] = []
        j = pwi_start + 1
        while j < len(pwi_lines):
            row = pwi_lines[j].strip()
            if not row:
                break
            parts = row.split()
            if len(parts) < 4:
                break
            try:
                float(parts[1]); float(parts[2]); float(parts[3])
            except ValueError:
                break
            flags = ("   " + " ".join(parts[4:])) if len(parts) > 4 else ""
            pwi_rows.append((j, parts[0], flags))
            j += 1
        if not pwi_rows:
            return False

        # Find the LAST 'ATOMIC_POSITIONS (angstrom)' block in .pwo
        with open(pwo_path, "r", encoding="utf-8", errors="replace") as fh:
            pwo_lines = fh.readlines()
        last_block: Optional[List[tuple[str, float, float, float]]] = None
        idx = 0
        n_pwo = len(pwo_lines)
        while idx < n_pwo:
            st = pwo_lines[idx].strip()
            if st.upper().startswith("ATOMIC_POSITIONS") and "angstrom" in st.lower():
                block: List[tuple[str, float, float, float]] = []
                k = idx + 1
                while k < n_pwo and len(block) < len(pwi_rows):
                    r = pwo_lines[k].strip()
                    if not r:
                        break
                    ps = r.split()
                    if len(ps) < 4:
                        break
                    try:
                        block.append((ps[0], float(ps[1]), float(ps[2]), float(ps[3])))
                    except ValueError:
                        break
                    k += 1
                if len(block) == len(pwi_rows) and all(
                    block[m][0] == pwi_rows[m][1] for m in range(len(pwi_rows))
                ):
                    last_block = block
                idx = k
                continue
            idx += 1

        if not last_block:
            return False

        updated = list(pwi_lines)
        for (line_idx, sym, flags), (_, x, y, z) in zip(pwi_rows, last_block):
            updated[line_idx] = f"{sym} {x:.10f} {y:.10f} {z:.10f}{flags}\n"
        with open(pwi_path, "w", encoding="utf-8") as fh:
            fh.writelines(updated)
        return True
    except Exception:
        return False


def _verify_qe_job_output(
    out_path: str,
    pwi_path: Optional[str] = None,
) -> tuple[bool, Optional[float], str]:
    """Verify that a Quantum ESPRESSO ``.pwo`` output represents a genuinely converged run.

    Checks:
      1. Output file exists and is non-empty.
      2. No fatal QE error block (``Error in routine`` / ``convergence NOT achieved``).
      3. ``JOB DONE.`` marker is present (rules out crashes, OOM, and SLURM timeouts).
      4. For ``relax`` / ``vc-relax`` runs (detected from ``.pwi`` or ``.pwo``),
         ``bfgs converged`` is present (prevents treating a post-SCF-1 BFGS crash
         or max-step stop as a converged relaxation).
      5. ASE can extract a finite potential energy from ``out_path``.
    """
    if not out_path or not os.path.isfile(out_path):
        return False, None, "output file missing"
    try:
        with open(out_path, "r", errors="replace") as f:
            pwo_text = f.read()
    except OSError as exc:
        return False, None, f"failed to read output file ({exc})"
    if not pwo_text.strip():
        return False, None, "output file is empty"

    pwo_low = pwo_text.lower()
    if "error in routine" in pwo_low or "convergence not achieved" in pwo_low:
        return False, None, "QE reported a fatal error or SCF non-convergence"
    if "job done." not in pwo_low:
        return False, None, "missing 'JOB DONE.' (job crashed, timed out, or was cancelled)"

    is_relax = "bfgs geometry optimization" in pwo_low
    is_ensemble = False
    if pwi_path and os.path.isfile(pwi_path):
        try:
            with open(pwi_path, "r", errors="replace") as f:
                pwi_text = f.read()
            m_calc = re.search(
                r"calculation\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?",
                pwi_text,
                re.IGNORECASE,
            )
            if m_calc:
                c_val = m_calc.group(1).lower()
                if c_val in {"relax", "vc-relax"}:
                    is_relax = True
                elif c_val == "ensemble":
                    is_ensemble = True
        except OSError:
            pass

    if is_relax and "bfgs converged" not in pwo_low:
        return False, None, "BFGS geometry optimization did NOT converge (missing 'bfgs converged')"
    if is_ensemble and "beefens 2000 ensemble energies" not in pwo_low:
        return False, None, "BEEF-vdW ensemble output missing 'BEEFens 2000 ensemble energies' block"

    try:
        tmp = read(out_path)
        energy = float(tmp.get_potential_energy())
    except Exception as exc:
        exc_msg = str(exc).strip() or type(exc).__name__
        return False, None, exc_msg

    if not np.isfinite(energy):
        return False, None, f"non-finite energy ({energy})"
    return True, energy, ""


def _format_failed_job_diagnostics(
    failed_entries: list[tuple[str, str, str, str]],
) -> str:
    """Group failed jobs with identical ``(exc_msg, pwo_diag)`` diagnostics concisely.

    When a Quantum ESPRESSO ``.pwo`` diagnostic is available, noisy SLURM
    ``srun`` abort stderr is omitted to avoid flooding agent prompts with
    repetitive tokens.
    """
    if not failed_entries:
        return "no converged energy found"

    grouped: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for job, exc_msg, pwo_diag, err_tail in failed_entries:
        key = (exc_msg, pwo_diag)
        grouped.setdefault(key, []).append((job, err_tail))

    parts = []
    for (exc_msg, pwo_diag), items in grouped.items():
        jobs = [j for j, _ in items]
        if len(jobs) == 1:
            header = f"{jobs[0]} ({exc_msg})"
        else:
            header = f"{len(jobs)} jobs [{', '.join(jobs)}] ({exc_msg})"
        if pwo_diag:
            parts.append(f"{header} [pwo: {pwo_diag}]")
        else:
            first_err = next((e for _, e in items if e), "")
            if first_err:
                parts.append(f"{header} [stderr: {first_err}]")
            else:
                parts.append(header)
    return "; ".join(parts)


@tool
def submit_and_monitor_job(
    jobType: Annotated[str, "The type of job to be submitted, e.g. DFT, LAMMPS"]
) -> str:
    '''
    Submit jobs in the job list to supercomputer, return the location of the output file once the job is done. Do not call this tool until you added the resource suggestion.
    '''
    WORKING_DIRECTORY = os.path.abspath(var.my_WORKING_DIRECTORY)
    hpc_cfg = get_hpc_config()
    poll_interval = max(1, int(hpc_cfg["poll_interval_seconds"]))

    db_file = os.path.join(WORKING_DIRECTORY, "resource_suggestions.db")
    if not os.path.exists(db_file):
        return "Resource suggestion file not found, please use the add_resource_suggestion tool to add the resource suggestion"

    job_list = []
    with _RESOURCE_DB_LOCK:
        conn = sqlite3.connect(db_file, timeout=30.0)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM resources")
        rows = cursor.fetchall()
        conn.close()

    resource_dict = {}
    for row in rows:
        filename, partition, nnodes, ntasks, runtime, submissionScript, outputFilename = row
        job_list.append(filename)
        resource_dict[filename] = {
            "partition": partition,
            "nnodes": nnodes,
            "ntasks": ntasks,
            "runtime": runtime,
            "submissionScript": submissionScript,
            "outputFilename": outputFilename,
        }

    print(f"loaded resource suggestions: {json.dumps(resource_dict, indent=4)}")

    if len(job_list) == 0:
        return "Resource suggestion not found, please use the add_resource_suggestion tool to add the resource suggestion."

    # Guard against partial batch submissions where HPC_Agent registered fewer jobs in
    # resource_suggestions.db than are currently pending in CANVAS['ready_to_run_job_list']
    # (e.g. submitting 5/6 convergence jobs silently erased the 6th job from CANVAS).
    existing_ready_jobs = CANVAS.canvas.get("ready_to_run_job_list") or []
    finished_jobs_set = set(CANVAS.canvas.get("finished_job_list") or [])
    missing_from_db = [
        f
        for f in existing_ready_jobs
        if isinstance(f, str)
        and f.strip()
        and f not in resource_dict
        and f not in finished_jobs_set
        and os.path.isfile(os.path.join(WORKING_DIRECTORY, f))
    ]
    if missing_from_db:
        # Auto-register cluster-valid defaults for any pending jobs missing from resource_suggestions.db
        # (prevents HPC_Agent fatigue/deadlock on large batches while keeping the complete batch together).
        sample_entry = next(iter(resource_dict.values()), {}) if resource_dict else {}
        is_gpu_cluster = (
            int(hpc_cfg.get("max_cores_per_node", 1)) == 1
            or any("--gres=gpu" in str(x).lower() for x in hpc_cfg.get("extra_sbatch", []))
        )
        max_tasks_cap = max(1, int(hpc_cfg["max_nodes"]) * int(hpc_cfg["max_cores_per_node"]))
        fallback_partition = str(sample_entry.get("partition") or hpc_cfg["partition"])
        fallback_nnodes = min(int(hpc_cfg["max_nodes"]), max(1, int(sample_entry.get("nnodes") or 1)))
        default_ntasks = 1 if is_gpu_cluster else min(4, max_tasks_cap)
        fallback_ntasks = min(max_tasks_cap, max(1, int(sample_entry.get("ntasks") or default_ntasks)))
        fallback_runtime = min(
            int(hpc_cfg["max_runtime_minutes"]),
            max(1, int(sample_entry.get("runtime") or hpc_cfg["default_runtime_minutes"])),
        )
        qe_load_cmd = hpc_cfg["qe_load_cmd"]
        mpi_cmd = hpc_cfg["mpi_cmd"]
        if "mpirun" in mpi_cmd and "-np" not in mpi_cmd and " -n " not in mpi_cmd:
            mpi_launch = f"{mpi_cmd} -np {fallback_ntasks}"
        else:
            mpi_launch = mpi_cmd
        with _RESOURCE_DB_LOCK:
            conn2 = sqlite3.connect(db_file, timeout=30.0)
            try:
                cur2 = conn2.cursor()
                for m_file in missing_from_db:
                    m_runtime = fallback_runtime
                    m_ntasks = fallback_ntasks
                    m_pwi_path = os.path.join(WORKING_DIRECTORY, m_file)
                    if m_file.endswith(".pwi") and os.path.isfile(m_pwi_path):
                        try:
                            with open(m_pwi_path, "r", encoding="utf-8", errors="replace") as mfh:
                                m_pwi_txt = mfh.read()
                            m_atoms = read(m_pwi_path, format="espresso-in")
                            m_nat = len(m_atoms)
                            m_vol = float(m_atoms.get_volume()) if m_atoms.cell is not None else 0.0
                            m_calc_m = re.search(r"calculation\s*=\s*[\x27\x22]?([A-Za-z0-9_-]+)[\x27\x22]?", m_pwi_txt, re.IGNORECASE)
                            m_calc = m_calc_m.group(1).lower() if m_calc_m else "scf"
                            full_node_cap = min(max_tasks_cap, int(hpc_cfg["max_cores_per_node"]))
                            half_node_cap = min(max_tasks_cap, max(1, int(hpc_cfg["max_cores_per_node"]) // 2))
                            if m_vol >= 1000.0 and m_ntasks < half_node_cap:
                                m_ntasks = half_node_cap
                            if m_nat >= 8 and m_ntasks < full_node_cap:
                                m_ntasks = full_node_cap
                            if m_nat >= 8 and m_calc in {"relax", "vc-relax"}:
                                is_heavy = bool(
                                    re.search(r"input_dft\s*=\s*[\x27\x22]?beef", m_pwi_txt, re.IGNORECASE)
                                    or re.search(r"(?:90deg|180deg|_90\b|_180\b|down)", m_file, re.IGNORECASE)
                                )
                                m_runtime = max(m_runtime, min(540 if is_heavy else 360, int(hpc_cfg["max_runtime_minutes"])))
                            elif m_calc == "ensemble":
                                m_runtime = max(m_runtime, min(180 if m_nat >= 8 else 60, int(hpc_cfg["max_runtime_minutes"])))
                        except Exception:
                            pass
                    m_mpi = f"{mpi_cmd} -np {m_ntasks}" if ("mpirun" in mpi_cmd and "-np" not in mpi_cmd and " -n " not in mpi_cmd) else mpi_launch
                    m_script = (
                        f"{qe_load_cmd}\n\n"
                        'echo "Job started on $(hostname) at $(date)"\n\n'
                        f"{m_mpi} pw.x -i {m_file} > {m_file}.pwo\n\n"
                        'echo "Job ended at $(date)"'
                    )
                    m_out = f"{m_file}.pwo"
                    cur2.execute(
                        """
                        INSERT OR REPLACE INTO resources
                        (filename, partition, nnodes, ntasks, runtime, submissionScript, outputFilename)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (m_file, fallback_partition, fallback_nnodes, m_ntasks, m_runtime, m_script, m_out),
                    )
                    resource_dict[m_file] = {
                        "partition": fallback_partition,
                        "nnodes": fallback_nnodes,
                        "ntasks": m_ntasks,
                        "runtime": m_runtime,
                        "submissionScript": m_script,
                        "outputFilename": m_out,
                    }
                    if m_file not in job_list:
                        job_list.append(m_file)
                conn2.commit()
            finally:
                conn2.close()
        print(
            f"[HPC Auto-Fill] Auto-registered {len(missing_from_db)} pending job(s) in "
            f"resource_suggestions.db (partition={fallback_partition}, nnodes={fallback_nnodes}, "
            f"ntasks={fallback_ntasks}, runtime={fallback_runtime} min): {missing_from_db}"
        )

    CANVAS.write("ready_to_run_job_list", job_list.copy(), overwrite=True)
    wasJobList = deepcopy(job_list)

    for job in job_list:
        if job not in resource_dict:
            return f"Resource suggestion for {job} is not found, please use the add_resource_suggestion tool to add the resource suggestion"

    print(f"loaded {len(job_list)} jobs from resource_suggestions.db")

    print("Refreshing pysqa SLURM templates from active HPC config...")
    create_pysqa_prerequisites(WORKING_DIRECTORY, hpc_config=hpc_cfg)

    qa = QueueAdapter(directory=WORKING_DIRECTORY)

    queueIDList = []
    job_id_to_file: Dict[int, str] = {}
    slurm_error_jobs: Dict[int, str] = {}

    for inputFile in job_list:
        if not os.path.exists(os.path.join(WORKING_DIRECTORY, inputFile)):
            return f"Input file {inputFile} does not exist, please inspect CANVAS and submit an existing file."
        print(f"Generating batch script for {inputFile}...")

        outputFile = resource_dict[inputFile]["outputFilename"]
        pwi_path = os.path.join(WORKING_DIRECTORY, inputFile)
        if outputFile:
            out_full = os.path.join(WORKING_DIRECTORY, outputFile)
            if os.path.exists(out_full):
                already_ok, _, stale_reason = _verify_qe_job_output(out_full, pwi_path)
                if already_ok:
                    print(f"Output file {outputFile} already converged (JOB DONE.), skipping resubmission.")
                    continue
                print(
                    f"Existing output file {outputFile} is incomplete/unconverged ({stale_reason}); "
                    f"removing stale output before resubmission."
                )
                if _warm_restart_pwi_from_pwo(pwi_path, out_full):
                    print(
                        f"Warm-restarted {inputFile} using the last BFGS ATOMIC_POSITIONS "
                        f"from incomplete {outputFile} (fixed-layer constraints preserved)."
                    )
                try:
                    os.remove(out_full)
                except OSError:
                    pass

        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(inputFile)[0])[:24] or "job"
        job_mem_mb, job_mem_note = _estimate_qe_mem_per_cpu_mb(
            pwi_path,
            resource_dict[inputFile]["ntasks"],
            hpc_cfg,
        )
        print(
            f"[DREAMS Resources] {inputFile}: ntasks={resource_dict[inputFile]['ntasks']}, "
            f"runtime={resource_dict[inputFile]['runtime']} min, mem_per_cpu={job_mem_mb}M ({job_mem_note})"
        )
        try:
            job_id = qa.submit_job(
                working_directory=WORKING_DIRECTORY,
                cores=resource_dict[inputFile]["ntasks"],
                memory_max=job_mem_mb,
                queue="slurm",
                job_name=f"dreams_{safe_stem}",
                cores_max=resource_dict[inputFile]["ntasks"],
                nodes_max=resource_dict[inputFile]["nnodes"],
                partition=resource_dict[inputFile]["partition"],
                account=hpc_cfg["account"],
                run_time_max=resource_dict[inputFile]["runtime"],
                command=_wrap_relax_script_with_auto_resume(
                    resource_dict[inputFile]["submissionScript"],
                    pwi_path,
                    inputFile,
                    outputFile or f"{inputFile}.pwo",
                ),
                errNoutName=inputFile,
            )
        except Exception as exc:
            return f"Job submission failed for {inputFile}: {exc}"

        if job_id is None:
            return f"Job submission failed for {inputFile}: scheduler returned no job ID."

        queueIDList.append(job_id)
        job_id_to_file[job_id] = inputFile

        run_queue_path = os.path.join(WORKING_DIRECTORY, "run_queue.sh")
        if os.path.exists(run_queue_path):
            os.replace(run_queue_path, os.path.join(WORKING_DIRECTORY, f"slurm_{inputFile}.sh"))
        time.sleep(0.5)

    if queueIDList:
        # Give slurmctld a short startup buffer before the first queue poll so
        # newly submitted jobs are visible in squeue.
        time.sleep(min(3, poll_interval))
        prevCount = len(queueIDList)
        consecutive_empty_polls = 0
        required_empty_polls = 3
        while True:
            active_jobs = []
            for queueID in queueIDList:
                status = qa.get_status_of_job(process_id=queueID)
                norm_status = str(status).strip().lower() if status is not None else ""
                if norm_status in _ACTIVE_PYSQA_STATES:
                    active_jobs.append((queueID, norm_status))
                elif norm_status == "error":
                    slurm_error_jobs[queueID] = job_id_to_file[queueID]

            # Ground-truth fallback via squeue whenever pysqa reports 0 active jobs:
            # prevents premature exit caused by pysqa/SLURM visibility lag or transient errors.
            if not active_jobs:
                direct_active = _query_slurm_active_ids(queueIDList)
                if direct_active is None:
                    # Transient squeue failure — do not treat as finished yet.
                    consecutive_empty_polls = 0
                    print("squeue status temporarily unavailable; retrying poll...", flush=True)
                    time.sleep(poll_interval)
                    continue
                if direct_active:
                    active_jobs = [(jid, "slurm-active") for jid in sorted(direct_active)]

            count = len(active_jobs)
            if count > 0:
                consecutive_empty_polls = 0
                status_str = ", ".join(f"{jid}({st})" for jid, st in active_jobs)
                print(f"waiting for {status_str} to finish", flush=True)
            else:
                consecutive_empty_polls += 1
                if consecutive_empty_polls >= required_empty_polls:
                    break
                print(
                    f"SLURM queue empty check {consecutive_empty_polls}/{required_empty_polls}; "
                    f"confirming job completion...",
                    flush=True,
                )
            if count < prevCount:
                prevCount = count
            time.sleep(poll_interval)

        print("All jobs in job_list have finished in SLURM.")
        print("waiting for filesystem sync...")
        time.sleep(min(5, poll_interval))

    # Reset resource_suggestions.db; only truly converged jobs are appended to
    # finished_job_list below, and both lists are persisted via CANVAS.write().
    if os.path.exists(db_file):
        os.remove(db_file)
    initialize_database(db_file)

    slurm_error_names = set(slurm_error_jobs.values())
    failed_entries: list[tuple[str, str, str, str]] = []
    notConvergedJobs = []
    succeededJobs = []
    numberOfSucc = 0
    for job in job_list:
        out_name = resource_dict[job]["outputFilename"] or f"{job}.pwo"
        out_path = os.path.join(WORKING_DIRECTORY, out_name)
        pwi_path = os.path.join(WORKING_DIRECTORY, job)
        if job in slurm_error_names:
            notConvergedJobs.append(job)
            pwo_diag = _read_qe_pwo_diagnostic(out_path)
            err_tail = _read_stderr_tail(WORKING_DIRECTORY, job)
            failed_entries.append((job, "SLURM reported non-zero/error exit state", pwo_diag, err_tail))
            continue

        ok, energy, reason = _verify_qe_job_output(out_path, pwi_path)
        if ok and energy is not None:
            print(f"Job {job} finished successfully (energy={energy:.6f} eV)")
            numberOfSucc += 1
            succeededJobs.append(job)
        else:
            notConvergedJobs.append(job)
            pwo_diag = _read_qe_pwo_diagnostic(out_path)
            err_tail = _read_stderr_tail(WORKING_DIRECTORY, job)
            failed_entries.append((job, reason, pwo_diag, err_tail))

    # Note: finished_job_list is read-only in CANVAS.write() (to prevent LLM tampering),
    # so we update CANVAS.canvas directly and persist via the subsequent CANVAS.write().
    finishedJobs = list(CANVAS.canvas.get("finished_job_list", []))
    for j in succeededJobs:
        if j not in finishedJobs:
            finishedJobs.append(j)
    CANVAS.canvas["finished_job_list"] = finishedJobs
    CANVAS.write("ready_to_run_job_list", list(notConvergedJobs), overwrite=True)

    diag = _format_failed_job_diagnostics(failed_entries) if failed_entries else ""
    if slurm_error_jobs:
        err_summary = ", ".join(f"{fname} (job {jid})" for jid, fname in slurm_error_jobs.items())
        slurm_note = f"SLURM reported error state for: {err_summary}"
        diag = f"{diag}; {slurm_note}" if diag else slurm_note

    if numberOfSucc == 0:
        diag = diag or "no converged energy found"
        return (
            f"All jobs failed ({diag}). Please figure out why they failed, then regenerate the job. "
            "Tell the supervisor in your response that new runs, with problems resolved, need to be regenerated and calculated."
        )

    notConvergedListString = ""
    if notConvergedJobs:
        notConvergedListString = (
            f"However, the following jobs did not converge: {', '.join(notConvergedJobs)} "
            f"({diag}). "
        )

    return f"All jobs in job_list have finished ({numberOfSucc}/{len(job_list)} converged). {notConvergedListString}Please check the output files in {WORKING_DIRECTORY}"
