"""Compatibility package re-exporting DREAMS utility submodules.

To keep existing ``from src.utils import ...`` imports working across
``invoke.py``, ``src/agent_workflow/``, and ``src/tools/``, this package entry
point re-exports all utilities from their focused thematic submodules:

* :mod:`src.utils.config` — YAML config loading, boolean parsing, timestamped run folders, Git metadata.
* :mod:`src.utils.workspace` — Sandboxed read-only working-directory inspection and QE ``.pwo`` summaries for ``Supervisor``.
* :mod:`src.utils.tokens` — Deduplicated LLM token usage tracking and summary formatting.
* :mod:`src.utils.physics` — SSSP pseudopotential provisioning and DFT/BEEF analysis helpers.
* :mod:`src.utils.hpc` — Cluster-agnostic SLURM config, ``pysqa`` templates, and SQLite resource database helpers.
* :mod:`src.utils.qe_resume` — Standalone pure-Python helper invoked inside SLURM batch scripts for automatic BFGS warm-restarts after GPU VRAM exhaustion.
"""

from src.utils.config import (
    _sanitize_path_component,
    create_run_directory,
    get_git_metadata,
    load_config,
    parse_bool,
)
from src.utils.hpc import (
    add_to_database,
    create_pysqa_prerequisites,
    get_hpc_config,
    initialize_database,
)
from src.utils.physics import (
    SSSP_PBE_EFFICIENCY_MD5,
    SSSP_PBE_EFFICIENCY_URL,
    SSSP_PBE_EFFICIENCY_VERSION,
    ensure_pseudopotentials,
    list_upf_files,
    read_BEEF_output,
    select_k_ecut,
)
from src.utils.tokens import (
    extract_token_usage,
    format_token_usage_summary,
    record_token_usage,
    reset_token_usage,
    summarize_token_usage,
)
from src.utils.workspace import (
    INTERNAL_WORKING_DIR_FILES,
    INTERNAL_WORKING_DIR_SKIP_DIRS,
    _RY_TO_EV,
    list_working_dir_files,
    read_working_file,
    summarize_qe_pwo_text,
)

__all__ = [
    # config
    "parse_bool",
    "_sanitize_path_component",
    "create_run_directory",
    "get_git_metadata",
    "load_config",
    # workspace
    "INTERNAL_WORKING_DIR_FILES",
    "INTERNAL_WORKING_DIR_SKIP_DIRS",
    "_RY_TO_EV",
    "list_working_dir_files",
    "read_working_file",
    "summarize_qe_pwo_text",
    # tokens
    "reset_token_usage",
    "extract_token_usage",
    "record_token_usage",
    "summarize_token_usage",
    "format_token_usage_summary",
    # physics
    "SSSP_PBE_EFFICIENCY_VERSION",
    "SSSP_PBE_EFFICIENCY_URL",
    "SSSP_PBE_EFFICIENCY_MD5",
    "list_upf_files",
    "ensure_pseudopotentials",
    "select_k_ecut",
    "read_BEEF_output",
    # hpc
    "get_hpc_config",
    "create_pysqa_prerequisites",
    "initialize_database",
    "add_to_database",
]
