"""Cluster-agnostic HPC/SLURM configuration, ``pysqa`` templates, and SQLite resource database helpers."""

import os
import sqlite3
from typing import Any, Dict, Optional

import yaml

from src import var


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
    ``--chdir``, optional cluster-specific ``HPC_EXTRA_SBATCH`` lines, parent
    SLURM environment sanitization (``unset SLURM_*``), ``OMP_NUM_THREADS=1``
    (prevents NVHPC OpenMP+OpenACC deadlocks on GPU), and ``set -eo pipefail``.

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
        "export OMP_NUM_THREADS=1\n"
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
