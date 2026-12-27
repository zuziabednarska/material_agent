"""LangGraph Plan-and-Execute multi-agent graph construction for DREAMS.

Graph topology::

    START -> Supervisor -> (DFT_Agent | HPC_Agent) -> Supervisor -> ... -> END
"""

import functools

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
    - Create initial structure of the system
    - Find pseudopotential
    - Write initial script
    - generate convergence test input files
    - determine the best parameters from convergence test result
    - generate EOS calculation input files using the best parameters
    - generate production run input files
    - generate BEEF input files from finished relax calculation
    - Read output file to get energy
    - Calculate lattice constant
    - Calculate formation energy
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
    ``DFT_Agent`` (17 tools) and ``HPC_Agent`` (6 tools), wires edges so workers
    always report back to ``Supervisor``, and compiles the graph.

    Args:
        config (dict): Configuration dictionary loaded via :func:`src.utils.load_config`.

    Returns:
        CompiledStateGraph: Executable LangGraph workflow ready for ``.stream()``.
    """
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    with open(f"{WORKING_DIRECTORY}/status.txt", "w") as f:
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

        !!! To calculate adsorption energy, you MUST first create ALL THREE distinct atomic structures using their dedicated tools — (1) clean slab via `generateSurface_and_getPossibleSite`, (2) isolated adsorbate via `generate_myAdsorbate`, and (3) combined slab+adsorbate via `add_myAdsorbate` (NEVER reuse the clean substrate `input.traj` as the slab+adsorbate or isolated adsorbate!) — and then run calculations with the SAME functional and SAME converged ecutwfc/kspacing for: relaxed adsorbate, relaxed clean slab, and relaxed slab with adsorbate. After `get_kspacing_ecutwfc`, generate ALL THREE relaxation `.pwi` input files first (clean slab, isolated adsorbate, and slab+adsorbate) so all three queue in `ready_to_run_job_list`, then assign `HPC_Agent` ONCE to submit and monitor all three relaxations in parallel across cluster nodes, and finally call `calculate_formation_E` and inspect `adsorption_energy.json` via `read_files` before returning `response`! !!!
        !!! If you are going to use BEEF-vdW functional later you need to use BEEF-vdW functional for all earlier calculations !!!
        !!! To calculate an equilibrium lattice constant for a crystal, ALWAYS use the full Equation-of-State (EOS) workflow: (a) create initial structure & find PBE pseudopotential, (b) generate a single-batch convergence test (covering e.g. kspacing=0.1,0.2,0.3 and ecutwfc=40,60,80,100,120 if unspecified) and run it via HPC_Agent, (c) select optimal kspacing and ecutwfc, (d) generate volume-scaled EOS inputs using `generate_eos_test` from the `.pwi` template with the optimal parameters, (e) submit and run ALL EOS jobs via HPC_Agent, (f) fit the EOS and compute the lattice constant with `calculate_lc`, and (g) inspect `lattice_constant.json` via `read_files` before returning `response`. NEVER use fixed-cell `calculation='relax'` to compute a lattice constant! !!!
        !!! When a task asks for optimal/appropriate `kspacing` and `ecutwfc` from a convergence test, ALWAYS keep and delegate the post-run analysis step to `DFT_Agent` (`get_kspacing_ecutwfc` on all converged job indices) so exact meV/atom errors and `convergence_test.csv` / `convergence_summary.json` are computed deterministically. NEVER convert Ry to eV/meV or select optimal parameters by hand from raw `.pwo` files! !!!
        In the plan, you need to be clear what pseudopotential to use when finding pseudopotentials and what functional to use when generating the input files.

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
