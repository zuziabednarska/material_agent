"""LangGraph Plan-and-Execute multi-agent orchestration graph for DREAMS.

Graph topology::

    START -> Supervisor -> (DFT_Agent | HPC_Agent) -> Supervisor -> ... -> END

Key components:
    * ``Supervisor`` (:func:`supervisor_chain_node`): maintains and updates the
      step-by-step :class:`Plan` using structured output (:class:`Act`) with
      ``include_raw=True`` so its LLM token usage is tracked alongside workers.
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
from src.utils import parse_bool, record_token_usage

members = ["DFT_Agent", "HPC_Agent"]
OPTIONS = members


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
    """Plan to follow in future"""

    steps: List[myStep] = Field(
        description=f"""
        Steps to follow in future. Each step is a tuple of (step, agent). agent can only be chosen from {members}.
        """
    )


class Response(BaseModel):
    """End everything and response to the user."""

    response: str


class Act(BaseModel):
    """Action to perform."""

    action: Union[Plan, Response] = Field(
        description="Action to perform. If you need to further use tools to get the answer, use Plan."
        "If you want to end the conversation, use Response."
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


def supervisor_chain_node(state, chain, name):
    """Execute the Supervisor node to create/update the plan or finish execution.

    Checks ``<WORKING_DIRECTORY>/status.txt`` before invoking ``chain``, pauses
    (polling every 5s) while its content equals ``"stop"``, and records
    ``Supervisor`` token usage from the raw structured-output response.

    Args:
        state (PlanExecute): Current graph state (``input``, ``plan``, ``past_steps``).
        chain: Runnable chain producing ``{"raw": AIMessage, "parsed": Act, "parsing_error": ...}``
            (or a direct :class:`Act` instance).
        name (str): Display name of the supervisor node.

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

    result = chain.invoke(state)
    if isinstance(result, dict) and "parsed" in result:
        raw_msg = result.get("raw")
        if raw_msg is not None:
            record_token_usage(raw_msg, agent_name=name, log_to_history=True)
        parsing_error = result.get("parsing_error")
        output = result.get("parsed")
        if parsing_error is not None or output is None:
            raise ValueError(f"Supervisor structured output parsing failed: {parsing_error}")
    else:
        output = result

    if isinstance(output.action, Response):
        return {"response": output.action.response, "next": "FINISH"}
    else:
        return {"plan": output.action.steps, "next": output.action.steps[0].agent}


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
    LLMs, binds the respective tool subsets to ``Supervisor`` (2 tools),
    ``DFT_Agent`` (17 tools), and ``HPC_Agent`` (5 tools), wires edges so workers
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
    Given the following user request, decide which the member to act next, and do what
<Instructions>:
    1.  If the plan is empty, For the given objective, come up with a simple, high level plan based on the capability of the team listed here: {teamCapability} and the restrictions listed here: {teamRestriction} 
        You don't have to use all the members, nor all the capabilities of the members.
        This plan should involve individual tasks, that if executed correctly will yield the correct answer. Do not add any superfluous steps. 
        The result of the final step should be the final answer. Make sure that each step has all the information needed - do not skip steps.
        
        Runing ensemble calculation with BEEF-vdW functional and analyze the result can give you uncertainty information.
        To run ensemble calculation, with the same functional you need to first relax the structure, and then with the relaxed structure, use the BEEF-vdW functional and ensemble calculation to get the distribution of energies.
        
        !!! To calculate adsorption energy, you need to run calculations with the SAME functional for: relaxed adsorbate, relaxed clean slab, and relaxed slab with adsorbate !!!
        !!! If you are going to use BEEF-vdW functional later you need to use BEEF-vdW functional for all ealier calculations !!!
        In the plan, you need to be clear what pseudopotential to use when finding pseudopotentials, what functional to use when generating the input files.
        
        If the plan is not empty, update the plan:
        Your objective was this:
        {{input}}

        Your original plan was this:
        {{plan}}

        Your pass steps are:
        {{past_steps}}

        Update your plan accordingly, and fill out the plan. Only add steps to the plan that still NEED to be done. Do not return previously done steps as part of the plan. 
        choose plan if there are still steps to be done, or response if everything is done.
    2.  Given the conversation above, suggest who should act next. next could only be selected from: {OPTIONS}.
    3.  inspect the CANVAS, extract information needed, then base on what the agent just did, the info you extracted, and the plan, decide what to do next.
    4.  If your end result is different from your expectation, please reflect on what you have done by inspect and read through the canvas, scientificly, try to understand why the result is different, list out possible reasons, adjust your plan accordingly, and try to eliminate possible causes one by one.
        Do not stop until the end result is within user specified margin of error, or you have tried everything you can think of. Only if user did not specify a margin of error, you can judge by yourself.
<Requirements>:
    1.  Do not generate convergence test for all systems and all configurations.
    2.  Please only generate one batch of convergence test for the most complicated system using the most complicated configuration. 
    3.  Do not touch the canvas unless you are reflecting.
        """
    )

    # System Supervisor with structured output (include_raw=True preserves usage_metadata)
    supervisor_tools = [
        inspect_my_canvas,
        read_my_canvas,
    ]
    supervisor_chain = supervisor_prompt | llm.bind_tools(supervisor_tools).with_structured_output(
        Act, include_raw=True
    )
    supervisor_agent = functools.partial(supervisor_chain_node, chain=supervisor_chain, name="Supervisor")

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
