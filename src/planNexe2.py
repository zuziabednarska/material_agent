"""LangGraph Plan-and-Execute multi-agent orchestration graph for DREAMS.

Graph topology::

    START -> Supervisor -> (DFT_Agent | HPC_Agent) -> Supervisor -> ... -> END

Key components:
    * ``Supervisor`` (:func:`supervisor_chain_node`): maintains and updates the
      step-by-step :class:`Plan` using structured output (:class:`Act`) with
      ``include_raw=True`` so its LLM token usage is tracked alongside workers.
      On every turn, ``Supervisor`` receives a live read-only snapshot of
      :data:`src.myCANVAS.CANVAS` and the working directory file list, and can
      inspect real artifact files (e.g., ``.pwi``, ``.pwo``, ``.xyz``) or full
      ``CANVAS`` entries via the bounded :class:`ReadFiles` action before
      updating the plan or emitting a grounded final :class:`Response`.
    * ``DFT_Agent`` & ``HPC_Agent`` (:func:`worker_agent_node`): LangGraph ReAct
      agents bound to domain-specific tools from :mod:`src.tools`.
    * Cooperative pause/resume via ``<WORKING_DIRECTORY>/status.txt`` (``run`` vs
      ``stop``) and optional transcript logging to ``<WORKING_DIRECTORY>/his.txt``.

Note:
    Model initialization inside :func:`create_planning_graph` delegates to
    :func:`src.llm.get_llm` (OpenAI-compatible API standard: Groq, Ollama, vLLM,
    OpenAI, or custom compatible endpoints).
"""

import functools
import time
from typing import List, TypedDict, Union

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from src import var
from src.llm import get_llm
from src.myCANVAS import CANVAS
from src.prompt import dft_agent_prompt, hpc_agent_prompt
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
    read_my_canvas,
    submit_and_monitor_job,
    write_QE_script_w_ASE,
    write_my_canvas,
)
from src.utils import (
    list_working_dir_files,
    parse_bool,
    read_working_file,
    record_token_usage,
)

members = ["DFT_Agent", "HPC_Agent"]
OPTIONS = members
MAX_SUPERVISOR_INSPECT_ROUNDS = 3


class myStep(BaseModel):
    """Step in the plan."""

    step: str = Field(description="Step to perform.")
    agent: str = Field(
        description=f"Agent to perform the step. Should be one of {members}."
    )


class PlanExecute(TypedDict):
    """Shared LangGraph state passed between ``Supervisor`` and worker nodes."""
    input: str
    plan: List[myStep]
    past_steps: List[myStep]
    response: str
    next: str


class Plan(BaseModel):
    """Plan to follow in future."""

    steps: List[myStep] = Field(
        description=(
            f"Steps to follow in future. Each step has (step, agent). "
            f"agent can only be chosen from {members}."
        )
    )


class ReadFiles(BaseModel):
    """Read real artifact files or full CANVAS entries before deciding Plan or Response."""

    filenames: List[str] = Field(
        default_factory=list,
        description=(
            "Relative file paths inside the working directory to read "
            "(e.g., ['Li_bcc_scfs.pwi'] or ['job.pwo'])."
        ),
    )
    canvas_keys: List[str] = Field(
        default_factory=list,
        description="Optional CANVAS keys to read in full if truncated in the snapshot.",
    )
    reason: str = Field(
        description="Brief reason why these files or CANVAS entries need to be inspected."
    )


class Response(BaseModel):
    """End everything and return a grounded final response to the user."""

    response: str = Field(
        description=(
            "Final response to the user, strictly grounded in verified CANVAS data, "
            "past_steps, and inspected files from disk."
        )
    )


class Act(BaseModel):
    """Action to perform."""

    action: Union[Plan, Response, ReadFiles] = Field(
        description=(
            "Action to perform. Use ReadFiles to inspect actual artifact files in the working "
            "directory (or truncated CANVAS entries) before planning, reflecting, or presenting "
            "file contents in the final Response. Use Plan if further worker steps are needed. "
            "Use Response only when all requested work is complete and verified."
        )
    )


class FinalAct(BaseModel):
    """Terminal decision schema used once the inspection round budget is exhausted."""

    action: Union[Plan, Response] = Field(
        description=(
            "Action to perform. Inspection budget for this turn is exhausted; choose Plan "
            "if further worker steps are needed, or Response to finish based on verified data."
        )
    )


teamCapability = """
<DFT Agent>:
    - Create intial structure of the system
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
    - find job list from the job list file
    - Add resource suggestion base on the DFT input file
    - Submit job to HPC and report back once all jobs are done
"""

teamRestriction = """
<DFT Agent>:
    - Cannot submit job to HPC
<HPC Agent>:
    - Cannot determine the best parameters from convergence test result
"""


def print_stream(s, agent_name: str = "Worker"):
    """Print a streamed agent/graph update, record token usage, and log to ``his.txt``.

    Delegates token accounting to :func:`src.utils.record_token_usage` (which
    deduplicates by message ID and logs to ``his.txt`` when
    :data:`src.var.my_SAVE_DIALOGUE` is True).

    Args:
        s (dict): Streamed state chunk emitted by a LangGraph agent or node.
        agent_name (str): Name of the agent producing this stream chunk.
    """
    if "messages" not in s:
        print("#################")
        if var.my_SAVE_DIALOGUE:
            with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                f.write("#################\n")
        print(s)
        if var.my_SAVE_DIALOGUE:
            with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                f.write(repr(s))
                f.write("\n")
    else:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
            if var.my_SAVE_DIALOGUE:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                    f.write(repr(message))
                    f.write("\n")
        else:
            record_token_usage(message, agent_name=agent_name, log_to_history=True)
            message.pretty_print()
            if var.my_SAVE_DIALOGUE:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                    f.write(message.pretty_repr())
                    f.write("\n")
    print()
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write("\n")


def _extract_supervisor_output(result, name: str):
    """Unpack a structured-output Supervisor result and record its LLM token usage."""
    if isinstance(result, dict) and "parsed" in result:
        raw_msg = result.get("raw")
        if raw_msg is not None:
            record_token_usage(raw_msg, agent_name=name, log_to_history=True)
        parsing_error = result.get("parsing_error")
        output = result.get("parsed")
        if parsing_error is not None or output is None:
            raise ValueError(f"Supervisor structured output parsing failed: {parsing_error}")
        return output
    return result


def supervisor_chain_node(state, chain, name, final_chain=None):
    """Execute the Supervisor node with live workspace grounding and bounded file inspection.

    Checks ``<WORKING_DIRECTORY>/status.txt`` before invoking ``chain``, pauses
    (polling every 5s) while its content equals ``"stop"``, injects a live
    read-only snapshot of :data:`src.myCANVAS.CANVAS` and the working directory
    file list, and executes any :class:`ReadFiles` requests locally (up to
    :data:`MAX_SUPERVISOR_INSPECT_ROUNDS` rounds) before returning a :class:`Plan`
    or grounded final :class:`Response`. Records token usage for every LLM call.

    Args:
        state (PlanExecute): Current graph state (``input``, ``plan``, ``past_steps``).
        chain: Runnable chain producing ``{"raw": AIMessage, "parsed": Act, "parsing_error": ...}``
            (or a direct :class:`Act` instance).
        name (str): Display name of the supervisor node.
        final_chain: Optional fallback runnable bound to :class:`FinalAct` (no ``ReadFiles``)
            used if the inspection round budget is reached.

    Returns:
        dict: State update with either ``{"response": ..., "next": "FINISH"}`` or
        ``{"plan": [...], "next": <first_step_agent>}``.
    """
    with open(f"{var.my_WORKING_DIRECTORY}/status.txt", "r") as f:
        status = f.read()
    while status == "stop":
        print(f"Calculation pause, supervisor is waiting. cwd: {var.my_WORKING_DIRECTORY}")
        time.sleep(5)
        with open(f"{var.my_WORKING_DIRECTORY}/status.txt", "r") as f:
            status = f.read()

    print("supervisor is processing!!!!!")
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write("supervisor is processing!!!!!\n")

    print(state)
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write(str(state))
            f.write("\n")

    canvas_state = CANVAS.snapshot()
    working_dir_files = list_working_dir_files(var.my_WORKING_DIRECTORY)
    inspected_sections: List[str] = []
    seen_files = set()
    seen_canvas_keys = set()

    for round_idx in range(MAX_SUPERVISOR_INSPECT_ROUNDS + 1):
        if inspected_sections:
            inspected_files_str = "\n\n".join(inspected_sections)
        else:
            inspected_files_str = "(none yet)"

        is_final_round = round_idx == MAX_SUPERVISOR_INSPECT_ROUNDS
        if is_final_round:
            inspected_files_str += (
                "\n\n[Note: Inspection round limit reached for this turn. "
                "You must now return either Plan or Response using the verified data above.]"
            )

        invoke_input = {
            **state,
            "canvas_state": canvas_state,
            "working_dir_files": working_dir_files,
            "inspected_files": inspected_files_str,
        }

        active_chain = final_chain if (is_final_round and final_chain is not None) else chain
        result = active_chain.invoke(invoke_input)
        output = _extract_supervisor_output(result, name=name)

        if isinstance(output.action, ReadFiles):
            if is_final_round:
                raise ValueError(
                    "Supervisor exceeded maximum file-inspection rounds without returning Plan or Response."
                )

            req_files = list(output.action.filenames or [])
            req_keys = list(output.action.canvas_keys or [])
            inspect_log = (
                f"[Supervisor ReadFiles round {round_idx + 1}/{MAX_SUPERVISOR_INSPECT_ROUNDS}] "
                f"reason={output.action.reason!r}, filenames={req_files}, canvas_keys={req_keys}"
            )
            print(inspect_log)
            if var.my_SAVE_DIALOGUE:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                    f.write(inspect_log + "\n")

            if not req_files and not req_keys:
                inspected_sections.append(
                    "[ReadFiles notice: No filenames or canvas_keys were provided. "
                    "Specify files from Working Directory Files or return Plan/Response.]"
                )
                continue

            for fname in req_files:
                if fname in seen_files:
                    inspected_sections.append(f"--- File: {fname} ---\n(already inspected above)")
                    continue
                seen_files.add(fname)
                content = read_working_file(fname, working_dir=var.my_WORKING_DIRECTORY)
                section = f"--- File: {fname} ---\n{content}\n--- End File: {fname} ---"
                inspected_sections.append(section)
                if var.my_SAVE_DIALOGUE:
                    with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                        f.write(section + "\n")

            for key in req_keys:
                if key in seen_canvas_keys:
                    inspected_sections.append(f"--- CANVAS['{key}'] ---\n(already inspected above)")
                    continue
                seen_canvas_keys.add(key)
                value = CANVAS.read(key)
                section = f"--- CANVAS['{key}'] ---\n{value}\n--- End CANVAS['{key}'] ---"
                inspected_sections.append(section)
                if var.my_SAVE_DIALOGUE:
                    with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                        f.write(section + "\n")
            continue

        if isinstance(output.action, Response):
            return {"response": output.action.response, "next": "FINISH"}

        if not output.action.steps:
            raise ValueError("Supervisor returned an empty Plan with no steps.")
        return {"plan": output.action.steps, "next": output.action.steps[0].agent}

    raise ValueError("Supervisor failed to produce a Plan or Response.")


def worker_agent_node(state, agent, name, past_steps_list):
    """Execute the first pending plan step using a ReAct worker agent.

    Honors the ``status.txt`` pause mechanism, formats the step prompt with
    ``past_steps_list`` and the overall objective, streams tool/LLM responses
    (logging each streamed chunk once), and appends a summary :class:`myStep`
    to ``past_steps_list``.

    Args:
        state (PlanExecute): Current graph state containing the remaining ``plan``.
        agent: Compiled LangGraph ReAct agent (``DFT_Agent`` or ``HPC_Agent``).
        name (str): Worker identifier recorded in ``past_steps`` and token metrics.
        past_steps_list (list[myStep]): Mutable history shared across graph iterations.

    Returns:
        dict: State update ``{"past_steps": past_steps_list}``.
    """
    with open(f"{var.my_WORKING_DIRECTORY}/status.txt", "r") as f:
        status = f.read()
    while status == "stop":
        print(f"Calculation pause, {name} Agent is waiting. cwd: {var.my_WORKING_DIRECTORY}")
        time.sleep(5)
        with open(f"{var.my_WORKING_DIRECTORY}/status.txt", "r") as f:
            status = f.read()

    print(f"Agent {name} is processing!!!!!")
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write(f"Agent {name} is processing!!!!!\n")

    plan = state["plan"]
    plan_str = "\n".join(f"{i+1}. {step.step}" for i, step in enumerate(plan))
    print(plan_str)
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write(plan_str)
            f.write("\n")
    task = plan[0]
    old_tasks_string = "\n".join(f"{i+1}. {step.agent}: {step.step}" for i, step in enumerate(past_steps_list))
    task_formatted = f"""
Here are what has been done so far:
{old_tasks_string}

Here is the overall objective:
{state["input"]}

Now, you are tasked with: {task}. Please only do this task! Do not do anything else!
"""

    print(task_formatted)
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write(task_formatted)
            f.write("\n")

    agent_response = None
    for agent_response in agent.stream(
        {"messages": [("user", task_formatted)]}, {"configurable": {"thread_id": "1"}, "recursion_limit": 1000}
    ):
        agent_response = next(iter(agent_response.values()))
        print_stream(agent_response, agent_name=name)

    past_steps_list.append(myStep(step=agent_response["messages"][-1].content, agent=name))

    return {
        "past_steps": past_steps_list,
    }


def whos_next(state):
    """Conditional edge router returning the next node name from ``state['next']``."""
    return state["next"]


def create_planning_graph(config: dict) -> StateGraph:
    """Build and compile the DREAMS Plan-and-Execute LangGraph workflow.

    Initializes ``status.txt`` to ``"run"``, instantiates the supervisor and worker
    LLMs, configures ``Supervisor`` with structured output (:class:`Act` /
    :class:`FinalAct`) plus live ``CANVAS``/file grounding and bounded
    :class:`ReadFiles` inspection, binds ``DFT_Agent`` (17 tools) and ``HPC_Agent``
    (5 tools), wires edges so workers always report back to ``Supervisor``, and
    compiles the graph.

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
    Given the user request and the current workspace state below, decide whether to inspect real files on disk (ReadFiles), assign/update the next worker steps (Plan), or return the final verified answer (Response).
<Instructions>:
    1.  If the plan is empty, come up with a simple, high-level plan based on the capability of the team listed here: {teamCapability} and the restrictions listed here: {teamRestriction}
        You don't have to use all the members, nor all the capabilities of the members.
        This plan should involve individual tasks that, if executed correctly, will yield the correct answer. Do not add any superfluous steps.
        The result of the final step should be the final answer. Make sure that each step has all the information needed - do not skip steps.

        Running ensemble calculation with BEEF-vdW functional and analyzing the result can give you uncertainty information.
        To run ensemble calculation, with the same functional you need to first relax the structure, and then with the relaxed structure, use the BEEF-vdW functional and ensemble calculation to get the distribution of energies.

        !!! To calculate adsorption energy, you need to run calculations with the SAME functional for: relaxed adsorbate, relaxed clean slab, and relaxed slab with adsorbate !!!
        !!! If you are going to use BEEF-vdW functional later you need to use BEEF-vdW functional for all earlier calculations !!!
        In the plan, you need to be clear what pseudopotential to use when finding pseudopotentials and what functional to use when generating the input files.

        If the plan is not empty, update the plan based on the objective, past steps, current CANVAS state, and generated files.
        Only include steps that still NEED to be done. Do not return previously completed steps as part of the plan.
    2.  Each step in Plan must assign agent strictly from: {OPTIONS}.
    3.  Use the live CANVAS State and Working Directory Files below to verify what the workers actually produced. When you need to check or report the exact contents of a generated file (such as a `.pwi` input script, `.xyz` structure, `.pwo` output, or data file), choose the `ReadFiles` action with the exact filename(s) from Working Directory Files.
    4.  If your end result is different from your expectation, reflect scientifically using the CANVAS state and by inspecting relevant `.pwi`/`.pwo` files via `ReadFiles`, list possible reasons, adjust your plan accordingly, and eliminate possible causes one by one.
        Do not stop until the end result is within the user-specified margin of error, or you have tried everything you can think of. Only if the user did not specify a margin of error can you judge by yourself.
<Requirements>:
    1.  Do not generate convergence test for all systems and all configurations.
    2.  Please only generate one batch of convergence test for the most complicated system using the most complicated configuration.
    3.  STRICT ANTI-HALLUCINATION RULE: NEVER fabricate, guess, or reconstruct from memory the contents of any generated file (`.pwi`, `.pwo`, `.xyz`, `.csv`, etc.) or any numerical parameter (`ibrav`, `celldm`, lattice vectors, k-points, pseudopotentials, energies).
    4.  Before issuing a final `Response` that presents, summarizes, or quotes any generated script, structure, or calculation output, ALWAYS call `ReadFiles` first to read the actual file(s) from disk (unless their exact content is already shown under `<Inspected Files>` below).
    5.  In your final `Response`, report only verified facts from `<CANVAS State>`, `<Past Steps>`, and `<Inspected Files>`, including the exact path(s) of the generated file(s) in the working directory.

<Current State>
User Objective:
{{input}}

Current Plan:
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

    # System Supervisor with structured output (include_raw=True preserves usage_metadata)
    supervisor_chain = supervisor_prompt | llm.with_structured_output(Act, include_raw=True)
    supervisor_final_chain = supervisor_prompt | llm.with_structured_output(FinalAct, include_raw=True)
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
        submit_and_monitor_job,
        add_resource_suggestion,
    ]
    hpc_agent = create_react_agent(
        workerllm,
        tools=hpc_tools,
        state_modifier=hpc_agent_prompt,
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
