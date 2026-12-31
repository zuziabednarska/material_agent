"""Compatibility package re-exporting thematic LangChain ``@tool`` submodules.

To keep existing ``from src.tools import ...`` imports working across
:mod:`src.agent_workflow` and tests, this package entry point re-exports all
20 ``@tool`` functions and key internal helpers from their focused submodules:

* :mod:`src.tools.canvas` — Shared ``CANVAS`` blackboard tools
  (``inspect_my_canvas``, ``read_my_canvas``, ``write_my_canvas``).
* :mod:`src.tools.dft_structure` — Atomic structures, surfaces, adsorbates,
  pseudopotential lookup, and Quantum ESPRESSO ``.pwi`` script/sweep generation
  (bound to ``DFT_Agent``).
* :mod:`src.tools.dft_analysis` — Post-processing, convergence parameter
  selection, EOS lattice constant, adsorption energy, convergence diagnosis,
  and BEEF-vdW uncertainty analysis (bound to ``DFT_Agent``).
* :mod:`src.tools.hpc` — QE input inspection, SLURM resource suggestions, and
  ``pysqa`` job submission/monitoring (bound to ``HPC_Agent``).

Important documentation note:
    In LangChain, the docstring of every ``@tool``-decorated function is sent
    directly to the LLM as the tool description prompt. Individual ``@tool``
    docstrings are kept intact inside the submodules.
"""

from src.tools.canvas import (
    inspect_my_canvas,
    read_my_canvas,
    write_my_canvas,
)
from src.tools.dft_analysis import (
    _extract_pwo_cutoffs,
    _resolve_beef_pwo_path,
    analyze_BEEF_result,
    calculate_formation_E,
    calculate_lc,
    get_convergence_suggestions,
    get_kspacing_ecutwfc,
    read_energy_from_output,
)
from src.tools.dft_structure import (
    _compute_kpoints_from_kspacing,
    _detect_vacuum_axes,
    _extract_element_from_upf,
    _extract_pp_names_from_pwi_lines,
    _infer_ecutrho_multiplier,
    _lookup_dft_lattice_constant,
    _rewrite_qe_control_isolation,
    _sanitize_qe_job_stem,
    _scale_qe_atomic_positions,
    _validate_qe_pwi_template,
    add_myAdsorbate,
    find_pseudopotential,
    generateSurface_and_getPossibleSite,
    generate_convergence_test,
    generate_eos_test,
    generate_myAdsorbate,
    init_structure_data,
    write_QE_script_w_ASE,
)
from src.tools.hpc import (
    _ACTIVE_PYSQA_STATES,
    _estimate_qe_mem_per_cpu_mb,
    _format_failed_job_diagnostics,
    _query_slurm_active_ids,
    _read_qe_pwo_diagnostic,
    _read_stderr_tail,
    _verify_qe_job_output,
    _warm_restart_pwi_from_pwo,
    _wrap_relax_script_with_auto_resume,
    add_resource_suggestion,
    read_job_input_file,
    submit_and_monitor_job,
)

__all__ = [
    # canvas
    "inspect_my_canvas",
    "read_my_canvas",
    "write_my_canvas",
    # dft_structure
    "init_structure_data",
    "generateSurface_and_getPossibleSite",
    "generate_myAdsorbate",
    "add_myAdsorbate",
    "write_QE_script_w_ASE",
    "find_pseudopotential",
    "generate_convergence_test",
    "generate_eos_test",
    "_sanitize_qe_job_stem",
    "_infer_ecutrho_multiplier",
    "_extract_pp_names_from_pwi_lines",
    "_rewrite_qe_control_isolation",
    "_detect_vacuum_axes",
    "_compute_kpoints_from_kspacing",
    "_extract_element_from_upf",
    "_validate_qe_pwi_template",
    "_scale_qe_atomic_positions",
    "_lookup_dft_lattice_constant",
    # dft_analysis
    "get_convergence_suggestions",
    "calculate_formation_E",
    "calculate_lc",
    "get_kspacing_ecutwfc",
    "analyze_BEEF_result",
    "read_energy_from_output",
    "_extract_pwo_cutoffs",
    "_resolve_beef_pwo_path",
    # hpc
    "read_job_input_file",
    "add_resource_suggestion",
    "submit_and_monitor_job",
    "_ACTIVE_PYSQA_STATES",
    "_estimate_qe_mem_per_cpu_mb",
    "_wrap_relax_script_with_auto_resume",
    "_query_slurm_active_ids",
    "_read_stderr_tail",
    "_read_qe_pwo_diagnostic",
    "_warm_restart_pwi_from_pwo",
    "_verify_qe_job_output",
    "_format_failed_job_diagnostics",
]
