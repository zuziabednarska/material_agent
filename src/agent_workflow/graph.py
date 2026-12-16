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
from src.agent_workflow.worker import worker_agent_node
from src.llm import get_llm
from src.prompt import (
    build_hpc_agent_prompt,
    build_supervisor_prompt_template,
    dft_agent_prompt,
)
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
        config (dict): Configuration dictionary loaded via :func:`src.utils.config.load_config`.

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
        build_supervisor_prompt_template(members=members, options=OPTIONS)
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
        workerllm,
        tools=dft_tools,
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
        workerllm,
        tools=hpc_tools,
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
