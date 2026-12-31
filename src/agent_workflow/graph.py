"""LangGraph Plan-and-Execute multi-agent graph construction for DREAMS.

Graph topology::

    START -> Supervisor -> (DFT_Agent | HPC_Agent) -> Supervisor -> ... -> END
"""

import functools
import os

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent

from src import var
from src.agent_workflow.schemas import Act, FinalAct, OPTIONS, PlanExecute, members
from src.agent_workflow.supervisor import supervisor_chain_node
from src.agent_workflow.worker import SingleToolNode, worker_agent_node
from src.llm import get_llm
from src.prompt import build_hpc_agent_prompt, dft_agent_prompt
from src.tools import (
    add_myAdsorbate,
    add_resource_suggestion,
    analyze_BEEF_result,
    calculate_formation_E,
    calculate_lc,
    find_pseudopotential,
    generateSurface_and_getPossibleSite,
    generate_convergence_test,
    generate_eos_test,
    generate_myAdsorbate,
    get_convergence_suggestions,
    get_kspacing_ecutwfc,
    init_structure_data,
    inspect_my_canvas,
    read_energy_from_output,
    read_job_input_file,
    read_my_canvas,
    submit_and_monitor_job,
    write_QE_script_w_ASE,
    write_my_canvas,
)
from src.utils.config import parse_bool

teamCapability = """
<DFT Agent>:
    - Create initial bulk crystal structure (`init_structure_data`)
    - Build clean surface slabs and find adsorption sites (`generateSurface_and_getPossibleSite`)
    - Generate isolated adsorbate molecules (`generate_myAdsorbate`) and place them on surfaces (`add_myAdsorbate`)
    - Find pseudopotentials (`find_pseudopotential`)
    - Write Quantum ESPRESSO input scripts (`write_QE_script_w_ASE`, including SCF, relax, vc-relax, BEEF ensemble, and DFT+U HUBBARD)
    - Generate convergence test input files (`generate_convergence_test`)
    - Determine optimal kspacing and ecutwfc from convergence results (`get_kspacing_ecutwfc`)
    - Generate EOS calculation input files using optimal parameters (`generate_eos_test`)
    - Diagnose SCF convergence failures and suggest parameter fixes (`get_convergence_suggestions`)
    - Read converged total energies (`read_energy_from_output`)
    - Calculate equilibrium lattice constants and bulk moduli (`calculate_lc`)
    - Calculate adsorption/formation energies (`calculate_formation_E`)
    - Analyze BEEF-vdW ensemble uncertainty (`analyze_BEEF_result`)
<HPC Agent>:
    - inspect job list on CANVAS and read DFT input files
    - Add resource suggestion based on the DFT input file
    - Submit job to HPC and report back once all jobs are done
"""

teamRestriction = """
<DFT Agent>:
    - Cannot submit job to HPC
<HPC Agent>:
    - Cannot determine the best parameters from convergence test result
    - Cannot read or verify .pwo output files and cannot run DFT post-processing (do NOT assign HPC_Agent when ready_to_run_job_list is empty)
"""


def whos_next(state):
    """Conditional edge router returning the next node name from ``state['next']``."""
    return state["next"]


def create_planning_graph(config: dict) -> StateGraph:
    """Build and compile the DREAMS Plan-and-Execute LangGraph workflow.

    Initializes ``status.txt`` to ``"run"``, instantiates the supervisor and worker
    LLMs, configures ``Supervisor`` with flat structured output (:class:`Act` /
    :class:`FinalAct`, ``method="json_schema"``, ``include_raw=True``) plus
    live ``CANVAS``/file grounding and bounded ``read_files`` inspection, binds
    ``DFT_Agent`` (17 tools) and ``HPC_Agent`` (6 tools) in strict single-tool
    execution mode (``parallel_tool_calls=False`` + :class:`SingleToolNode`),
    wires edges so workers always report back to ``Supervisor``, and compiles
    the graph.

    Args:
        config (dict): Configuration dictionary loaded via :func:`src.utils.load_config`.

    Returns:
        CompiledStateGraph: Executable LangGraph workflow ready for ``.stream()``.
    """
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    _status_path = os.path.join(WORKING_DIRECTORY, "status.txt")
    if not os.path.isfile(_status_path):
        with open(_status_path, "w", encoding="utf-8") as f:
            f.write("run")

    llm = get_llm(config, role="supervisor")
    workerllm = get_llm(config, role="worker")

    var.my_SAVE_DIALOGUE = parse_bool(config.get("SAVE_DIALOGUE", True), default=True)

    supervisor_prompt = ChatPromptTemplate.from_template(
        f"""
<Role>
    You are a scientist supervisor tasked with managing a conversation for scientific computing between the following workers: {members}. You don't have to use all the members, nor all the capabilities of the members.
<Objective>
    Given the user request and the current workspace state below, return a flat JSON object (include all schema fields, using [] or "" for unused fields) choosing one of:
    - action_type="read_files" (with `filenames` and/or `canvas_keys` and `reason`) to inspect real files on disk or full CANVAS entries,
    - action_type="plan" (with non-empty `steps`) to assign or update the remaining worker steps; EVERY item in `steps` MUST have a full English action sentence in `step` (e.g. step="Create initial BCC Li structure with a=3.451 A", agent="DFT_Agent") — NEVER put bare numbers like "1" or prefix with "[DFT_Agent]",
    - action_type="response" (with non-empty `response_text`) to end the workflow and return the final verified answer.
<Instructions>:
    1.  If both Past Steps and Remaining Unexecuted Plan are empty (initial turn), come up with a simple, high-level plan based on the capability of the team listed here: {teamCapability} and the restrictions listed here: {teamRestriction}
        You don't have to use all the members, nor all the capabilities of the members.
        This plan should involve individual atomic tasks that, if executed correctly, will yield the correct answer. Do not add any superfluous steps.
        The result of the final step should be the final answer. Make sure that each step has all the information needed - do not skip steps.
        Before any step that writes a Quantum ESPRESSO input script, include an explicit step to create the atomic structure file (e.g., `.xyz` or `.traj`) ONLY if no structure file exists yet in `<Working Directory Files>` or `<CANVAS State>`. Once a `.xyz`/`.traj` file already appears in `<Working Directory Files>` or `<CANVAS State>`, NEVER add another step to create, locate, or verify it — use its EXACT filename from `<Working Directory Files>` and move straight to the next step.

        Running ensemble calculation with BEEF-vdW functional and analyzing the result can give you uncertainty information.
        To run ensemble calculation, with the same functional you need to first relax the structure, and then with the relaxed structure, use the BEEF-vdW functional and ensemble calculation to get the distribution of energies.

        !!! STRICT ADSORPTION & MULTI-CONFIGURATION STANDARD OPERATING PROCEDURE (SOP):
        0. FIRST-PRINCIPLES BULK SELF-CONSISTENCY (MANDATORY BEFORE ANY SURFACE CREATION): Before calling `generateSurface_and_getPossibleSite`, ALWAYS compute the substrate metal's DFT equilibrium bulk lattice constant `a_DFT` using the EXACT SAME XC functional (`input_dft`) and pseudopotential via EOS: (a) `init_structure_data` (e.g., `Pt`, `fcc`, initial guess `3.92`), (b) `find_pseudopotential`, (c) `write_QE_script_w_ASE` (`calculation='scf'`, `ecutwfc=100`, `kspacing=0.15`, `input_dft=<same XC>`, `ready_to_run_job=False`), (d) `generate_eos_test(kspacing=0.15, ecutwfc=100)`, (e) submit & monitor via `HPC_Agent`, (f) `calculate_lc` -> records `a_DFT` in `lattice_constant.json`. NEVER build a DFT slab with an experimental lattice constant (artificial lateral strain shifts adsorption site preferences by ~45 meV)!
        1. Using the DFT-computed `a_DFT` from `lattice_constant.json`, build a 4-layer slab (`supercell_dim=[2, 2, 4]`, `n_fixed_layers=2`) for p(2x2) 1/4-coverage surfaces (e.g., Pt(111), Pd(111), Cu(111)) unless the user explicitly demands more layers. Record and reuse the exact clean slab path `CANVAS['clean_surface_path']` (typically `<Metal>/<facet>/substrate/input.traj`).
        2. Create the isolated adsorbate ONCE via `generate_myAdsorbate` (for linear CO: vertical along +z, `C` at `[0,0,0]`, `O` at `[0,0,1.128]`, saved as `adsorbates/<adsorbate>_isolated.traj`, e.g., `adsorbates/CO_isolated.traj`).
        3. STRICT NAMING CONVENTION — NEVER invent fake directories like `Pt/fcc111/adsorption/`. Use exact flat names:
           - Combined `.traj` structures via `add_myAdsorbate`: ALWAYS pass `mySurfacePath=CANVAS['clean_surface_path']` (NEVER pass an already-adsorbed `.traj` file!), save with `<Metal>_<adsorbate>_<site>_<orient>.traj` (e.g., for CO on Pt(111): `Pt_CO_fcc_0deg.traj`, `Pt_CO_fcc_90deg.traj`, `Pt_CO_fcc_180deg.traj`, `Pt_CO_ontop_0deg.traj`, `Pt_CO_bridge_up.traj`, `Pt_CO_hcp_down.traj`). Use `rotations=[]` for `0 deg` / `up`, `rotations=[[90.0, "y"]]` for `90 deg`, `rotations=[[180.0, "x"]]` for `180 deg` / `down`. Create ONE configuration per DFT_Agent step so every `.traj` file is verified on disk before moving on!
           - Relaxation `.pwi` inputs via `write_QE_script_w_ASE`: ALWAYS use `clean_slab_relax.pwi`, `<adsorbate>_isolated_relax.pwi` (e.g., `CO_isolated_relax.pwi`), and `<Metal>_<adsorbate>_<site>_<orient>_relax.pwi` (all using the EXACT SAME converged `kspacing`, `ecutwfc`, `ecutrho`, and functional from `get_kspacing_ecutwfc`).
        4. Run ONE single-batch convergence test on ONE representative `<Metal>_<adsorbate>_*` configuration, submit via `HPC_Agent`, and call `get_kspacing_ecutwfc`.
        5. Generate ALL required relaxation `.pwi` input files (`clean_slab_relax.pwi`, `<adsorbate>_isolated_relax.pwi`, and EVERY requested site+orientation `<Metal>_<adsorbate>_<site>_<orient>_relax.pwi` — e.g., when orientations 0, 90, 180 are requested at both `fcc` and `ontop`, ALL SIX: `fcc_0deg`, `fcc_90deg`, `fcc_180deg`, `ontop_0deg`, `ontop_90deg`, `ontop_180deg`!) BEFORE assigning `HPC_Agent` ONCE to submit and monitor ALL relaxations in parallel!
        6. After all relaxations complete, call `calculate_formation_E` for EACH configuration (results accumulate automatically in `adsorption_energies.json`), then inspect `adsorption_energies.json` (or `adsorption_energy.json`) via `action_type="read_files"` before returning `response`!
        7. If any Past Step contains `[SYSTEM VERIFICATION WARNING: ...]`, treat that step as FAILED and immediately re-assign the worker to fix the missing/unexecuted file before advancing!
        8. BEEF-vdW UNCERTAINTY SOP: When the user requests BEEF-vdW and uncertainty analysis, set `input_dft='BEEF-vdW'` for ALL calculations (convergence test, ALL relaxations, AND ensemble jobs). After relaxations and `calculate_formation_E` identify the most favorable `fcc` and `ontop` configurations, generate ALL FOUR ensemble inputs (`clean_slab_ensemble.pwi`, `<adsorbate>_isolated_ensemble.pwi`, `<Metal>_<adsorbate>_fcc_ensemble.pwi`, `<Metal>_<adsorbate>_ontop_ensemble.pwi`) via `write_QE_script_w_ASE(..., calculation='ensemble', ensembleCalculation=True, input_dft='BEEF-vdW', inputAtomsDir=<converged_relax.pwi>, ready_to_run_job=True)` with the SAME converged `kspacing`/`ecutwfc`, submit ALL FOUR in ONE parallel `HPC_Agent` batch, then call `analyze_BEEF_result(slabFilePath, adsorbateFilePath, ontopFilePath, fccFilePath)` and inspect BOTH `adsorption_energies.json` and `beef_analysis.json` via `action_type='read_files'` before returning `response`! !!!
        !!! To calculate an equilibrium lattice constant for a crystal (unless the user explicitly requests `calculation='vc-relax'`), ALWAYS use the full Equation-of-State (EOS) workflow: (a) create initial structure & find PBE pseudopotential, (b) generate a single-batch convergence test (covering e.g. kspacing=0.1,0.2,0.3 and ecutwfc=40,60,80,100,120 if unspecified) and run it via HPC_Agent, (c) select optimal kspacing and ecutwfc, (d) generate volume-scaled EOS inputs using `generate_eos_test` from the `.pwi` template with the optimal parameters, (e) submit and run ALL EOS jobs via HPC_Agent, (f) fit the EOS and compute the lattice constant with `calculate_lc`, and (g) inspect `lattice_constant.json` via `read_files` before returning `response`. NEVER use fixed-cell `calculation='relax'` to compute a lattice constant! !!!
        !!! When a task asks for optimal/appropriate `kspacing` and `ecutwfc` from a convergence test, ALWAYS keep and delegate the post-run analysis step to `DFT_Agent` (`get_kspacing_ecutwfc` on all converged job indices) so exact meV/atom errors and `convergence_test.csv` / `convergence_summary.json` are computed deterministically. NEVER convert Ry to eV/meV or select optimal parameters by hand from raw `.pwo` files! !!!
        In the plan, you need to be clear what pseudopotential to use when finding pseudopotentials for EVERY chemical element in the system (e.g., Pt, C, AND O for CO on Pt — NEVER omit O!) and what functional to use when generating the input files.

        On follow-up turns (when Past Steps is NOT empty), the previously assigned step has ALREADY been removed from Remaining Unexecuted Plan.
        - If `ready_to_run_job_list` in `<CANVAS State>` is NON-EMPTY, you may finish generating any remaining independent `.pwi` input files for the same parallel batch (e.g., all 3 adsorption relaxations: clean slab, isolated adsorbate, slab+adsorbate) first, and you MUST assign `HPC_Agent` to submit and monitor all pending jobs BEFORE assigning `DFT_Agent` to read/analyze their outputs or returning `response`.
        - If Remaining Unexecuted Plan still has steps to do, review Past Steps, CANVAS State, and Working Directory Files, keep/update ONLY the remaining unexecuted steps (never re-add already completed steps unless they failed), and return `action_type="plan"`.
        - If Remaining Unexecuted Plan is empty and all requested files/results exist in Working Directory Files / CANVAS State, verify the generated file(s) with `action_type="read_files"` and then return `action_type="response"`.
        - If Remaining Unexecuted Plan is empty but required deliverables are still missing from Working Directory Files, return `action_type="plan"` with the missing step(s).
    2.  Each step in `steps` must assign `agent` strictly from: {OPTIONS}.
    3.  Use the live CANVAS State and Working Directory Files below to verify what the workers actually produced. When you need to check or report the exact contents of a generated file (such as a `.pwi` input script, `.xyz` structure, `.pwo` output, or data file), choose `action_type="read_files"` with the exact filename(s) from Working Directory Files.
    4.  If your end result is different from your expectation, reflect scientifically using the CANVAS state and by inspecting relevant `.pwi`/`.pwo` files via `action_type="read_files"`, list possible reasons, adjust your plan accordingly, and eliminate possible causes one by one.
        Do not stop until the end result is within the user-specified margin of error, or you have tried everything you can think of. Only if the user did not specify a margin of error can you judge by yourself.
<Requirements>:
    1.  Do not generate convergence test for all systems and all configurations.
    2.  Please only generate one batch of convergence test for the most complicated system, covering ALL user-requested `kspacing` and `ecutwfc` values together in that single batch (do NOT split the convergence test into a single point first).
    3.  STRICT ANTI-HALLUCINATION RULE: NEVER fabricate, guess, or reconstruct from memory the contents of any generated file (`.pwi`, `.pwo`, `.xyz`, `.csv`, etc.) or any numerical parameter (`ibrav`, `celldm`, lattice vectors, k-points, pseudopotentials, energies).
    4.  Before issuing `action_type="response"` that presents, summarizes, or quotes any generated script, structure, or calculation output, ALWAYS call `action_type="read_files"` first to read the actual file(s) from disk (unless their exact content is already shown under `<Inspected Files>` below).
    5.  In `response_text`, report only verified facts from `<CANVAS State>`, `<Past Steps>`, and `<Inspected Files>`, including the exact path(s) of the generated file(s) in the working directory.

<Current State>
User Objective:
{{input}}

Remaining Unexecuted Plan:
{{plan}}

Past Steps:
{{past_steps}}

<CANVAS State>
{{canvas_state}}

<Working Directory Files>
{{working_dir_files}}

<Inspected Files>
{{inspected_files}}
        """
    )

    # System Supervisor with flat json_schema structured output (zero anyOf, no tool-name casing errors, preserves usage_metadata)
    supervisor_chain = supervisor_prompt | llm.with_structured_output(
        Act, method="json_schema", include_raw=True
    )
    supervisor_final_chain = supervisor_prompt | llm.with_structured_output(
        FinalAct, method="json_schema", include_raw=True
    )
    supervisor_agent = functools.partial(
        supervisor_chain_node,
        chain=supervisor_chain,
        final_chain=supervisor_final_chain,
        name="Supervisor",
    )

    PAST_STEPS = []

    # DFT Agent
    dft_tools = [
        inspect_my_canvas,
        write_my_canvas,
        read_my_canvas,
        calculate_formation_E,
        generateSurface_and_getPossibleSite,
        generate_myAdsorbate,
        add_myAdsorbate,
        init_structure_data,
        find_pseudopotential,
        write_QE_script_w_ASE,
        calculate_lc,
        generate_convergence_test,
        get_kspacing_ecutwfc,
        generate_eos_test,
        read_energy_from_output,
        get_convergence_suggestions,
        analyze_BEEF_result,
    ]
    dft_agent = create_react_agent(
        workerllm.bind_tools(dft_tools, parallel_tool_calls=False),
        tools=SingleToolNode(dft_tools),
        state_modifier=dft_agent_prompt,
    )
    dft_node = functools.partial(worker_agent_node, agent=dft_agent, name="DFT_Agent", past_steps_list=PAST_STEPS)

    # HPC Agent
    hpc_tools = [
        inspect_my_canvas,
        write_my_canvas,
        read_my_canvas,
        read_job_input_file,
        add_resource_suggestion,
        submit_and_monitor_job,
    ]
    hpc_agent = create_react_agent(
        workerllm.bind_tools(hpc_tools, parallel_tool_calls=False),
        tools=SingleToolNode(hpc_tools),
        state_modifier=build_hpc_agent_prompt(config),
    )
    hpc_node = functools.partial(worker_agent_node, agent=hpc_agent, name="HPC_Agent", past_steps_list=PAST_STEPS)

    # Create the graph
    graph = StateGraph(PlanExecute)
    graph.add_node("DFT_Agent", dft_node)
    graph.add_node("HPC_Agent", hpc_node)
    graph.add_node("Supervisor", supervisor_agent)

    for member in members:
        # Workers always report back to the supervisor when done
        graph.add_edge(member, "Supervisor")

    conditional_map = {k: k for k in members}
    conditional_map["FINISH"] = END
    conditional_map["Supervisor"] = "Supervisor"
    graph.add_conditional_edges("Supervisor", whos_next, conditional_map)
    graph.add_edge(START, "Supervisor")
    return graph.compile()
