"""LangGraph Plan-and-Execute multi-agent orchestration graph for DREAMS.

Graph topology::

    START -> Supervisor -> (DFT_Agent | HPC_Agent) -> Supervisor -> ... -> END

Key components:
    * ``Supervisor`` (:func:`supervisor_chain_node`): maintains and updates the
      step-by-step plan using a flat, union-free structured-output schema
      (:class:`Act` / :class:`FinalAct`, bound via ``method="json_schema"``
      with ``include_raw=True``) so its LLM token usage is tracked alongside
      workers without JSON-schema ``anyOf`` ambiguity or function-name casing
      issues. On every turn,
      ``Supervisor`` receives a live read-only snapshot of
      :data:`src.myCANVAS.CANVAS` and the working directory file list, and can
      inspect real artifact files (e.g., ``.pwi``, ``.pwo``, ``.xyz``) or full
      ``CANVAS`` entries via ``action_type="read_files"`` before updating the
      plan or emitting a grounded final response.
    * ``DFT_Agent`` & ``HPC_Agent`` (:func:`worker_agent_node`): LangGraph ReAct
      agents bound to domain-specific tools from :mod:`src.tools`, strictly
      scoped to execute only the single assigned step per turn, with bounded
      retry on API tool-call rejections (:data:`MAX_WORKER_TOOL_RETRIES`) and
      programmatic plan-popping (``plan[1:]``) so completed steps are never
      accidentally re-executed by smaller models.
    * Grounding guard (:func:`_validate_supervisor_action`): blocks hallucinated
      artifact filenames in final responses and enforces ``read_files`` before
      citing ``.pwi``/``.pwo`` files.
    * Cooperative pause/resume via ``<WORKING_DIRECTORY>/status.txt`` (``run`` vs
      ``stop``) and optional transcript logging to ``<WORKING_DIRECTORY>/his.txt``.

Note:
    Model initialization inside :func:`create_planning_graph` delegates to
    :func:`src.llm.get_llm` (OpenAI-compatible API standard: Groq, Ollama, vLLM,
    OpenAI, or custom compatible endpoints).
"""

import functools
import os
import re
import time
from typing import List, Literal, Optional, Set, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    LengthFinishReasonError,
)
from pydantic import BaseModel, Field

from src import var
from src.llm import get_llm
from src.myCANVAS import CANVAS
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
from src.utils import (
    list_working_dir_files,
    parse_bool,
    read_working_file,
    record_token_usage,
    summarize_qe_pwo_text,
)

members = ["DFT_Agent", "HPC_Agent"]
OPTIONS = members
MAX_SUPERVISOR_INSPECT_ROUNDS = 3
MAX_SUPERVISOR_SCHEMA_RETRIES = 2
MAX_WORKER_TOOL_RETRIES = 2
MAX_SUPERVISOR_INSPECTED_CHARS = 12000
MAX_PAST_STEP_CHARS = 800
_ARTIFACT_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])([A-Za-z0-9][A-Za-z0-9_./-]*\.(?:pwi|pwo|xyz|traj))(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)


class myStep(BaseModel):
    """Single atomic step in the execution plan."""

    step: str = Field(description="Single atomic step to perform.")
    agent: Literal["DFT_Agent", "HPC_Agent"] = Field(
        description=f"Agent to perform the step. Must be one of {members}."
    )


class PlanExecute(TypedDict):
    """Shared LangGraph state passed between ``Supervisor`` and worker nodes."""
    input: str
    plan: List[myStep]
    past_steps: List[myStep]
    response: str
    next: str


class Act(BaseModel):
    """Flat Supervisor decision schema: inspect files/CANVAS, update the plan, or return the final response."""

    action_type: Literal["plan", "read_files", "response"] = Field(
        description=(
            "Action to perform: 'read_files' to inspect real artifact files in the working "
            "directory or truncated CANVAS entries, 'plan' to assign remaining worker steps, "
            "or 'response' to finish and return a grounded final answer."
        )
    )
    steps: List[myStep] = Field(
        default_factory=list,
        description="Remaining atomic (step, agent) tasks when action_type == 'plan'; otherwise pass [].",
    )
    filenames: List[str] = Field(
        default_factory=list,
        description=(
            "Relative artifact filenames inside the working directory to read "
            "(e.g., ['Li_bcc_scfs.pwi']) when action_type == 'read_files'; otherwise pass []."
        ),
    )
    canvas_keys: List[str] = Field(
        default_factory=list,
        description="Optional CANVAS keys to read in full when action_type == 'read_files'; otherwise pass [].",
    )
    reason: str = Field(
        default="",
        description="Concise 1-sentence reason (max 25 words) why files/CANVAS need inspection when action_type == 'read_files'; otherwise pass ''.",
    )
    response_text: str = Field(
        default="",
        description=(
            "Final user-facing response strictly grounded in CANVAS, past_steps, and "
            "inspected files from disk when action_type == 'response'; otherwise pass ''."
        ),
    )


class FinalAct(BaseModel):
    """Flat terminal decision schema used once the file-inspection budget is exhausted."""

    action_type: Literal["plan", "response"] = Field(
        description=(
            "Inspection budget for this turn is exhausted. Choose 'plan' if further "
            "worker steps are needed, or 'response' to finish using verified data."
        )
    )
    steps: List[myStep] = Field(
        default_factory=list,
        description="Remaining atomic (step, agent) tasks when action_type == 'plan'; otherwise pass [].",
    )
    response_text: str = Field(
        default="",
        description="Final grounded response to the user when action_type == 'response'; otherwise pass ''.",
    )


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


def _format_steps_for_prompt(
    steps: List[myStep],
    empty_label: str,
    max_step_chars: Optional[int] = None,
) -> str:
    """Render a list of :class:`myStep` objects as clean numbered lines for LLM prompts."""
    if not steps:
        return empty_label
    rendered = []
    for i, step in enumerate(steps):
        text = str(step.step)
        if max_step_chars is not None and len(text) > max_step_chars:
            omitted = len(text) - max_step_chars
            text = text[:max_step_chars] + f"... [truncated {omitted} chars]"
        rendered.append(f"{i + 1}. [{step.agent}] {text}")
    return "\n".join(rendered)


_LATTICE_CONSTANT_TASK_RE = re.compile(
    r"\b(?:calculate|compute|find|determine|obtain|predict|optimize|optimise|equilibrium)\b"
    r"[^.\n]{0,60}\blatti[ce]*\s+constant\b"
    r"|\blatti[ce]*\s+constant\b[^.\n]{0,40}\b(?:calculation|via\s+dft|through\s+dft|with\s+dft)\b",
    re.IGNORECASE,
)
_OPTIMAL_CONVERGENCE_TASK_RE = re.compile(
    r"\b(?:optimal|appropriate|converged|best)\b[^.\n]{0,80}\b(?:kspacing|k-?points?|ecutwfc)\b"
    r"|\b(?:kspacing|ecutwfc)\b[^.\n]{0,60}\b(?:optimal|appropriate|converged)\b",
    re.IGNORECASE,
)
_ADSORPTION_ENERGY_TASK_RE = re.compile(
    r"\b(?:adsor[bp]tion|binding|chemisorption)\s+energ(?:y|ies)\b",
    re.IGNORECASE,
)


def _has_completed_vcrelax_output(working_dir: str) -> bool:
    """Return True if ``working_dir`` contains a converged QE ``vc-relax`` ``.pwo`` output."""
    if not working_dir or not os.path.isdir(working_dir):
        return False
    for fname in os.listdir(working_dir):
        if not fname.lower().endswith(".pwo"):
            continue
        fpath = os.path.join(working_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        if "JOB DONE" in text and "Begin final coordinates" in text and "CELL_PARAMETERS" in text:
            return True
    return False


def _validate_supervisor_action(
    output,
    working_dir: Optional[str] = None,
    seen_files: Optional[Set[str]] = None,
    allow_read_files: bool = True,
    user_input: Optional[str] = None,
    pending_jobs: Optional[List[str]] = None,
) -> None:
    """Validate a parsed flat :class:`Act` or :class:`FinalAct` decision.

    Checks required fields for ``"plan"``, ``"read_files"``, and ``"response"``.
    When ``action_type == "response"`` and ``working_dir`` is provided:
    * Rejects finishing while ``ready_to_run_job_list`` still has unexecuted jobs.
    * Rejects finishing a lattice-constant task without either
      ``lattice_constant.json`` (from EOS ``calculate_lc``) or a completed
      ``vc-relax`` output on disk.
    * Rejects finishing an optimal convergence-parameter selection task without
      ``convergence_test.csv`` (from ``get_kspacing_ecutwfc``) on disk.
    * Scans ``response_text`` for artifact filenames (``.pwi``, ``.pwo``,
      ``.xyz``, ``.traj``) and rejects both hallucinated non-existent files and
      uninspected ``.pwi``/``.pwo`` files.

    Raises:
        ValueError: On missing fields, pending unexecuted jobs, missing required
            deliverables, hallucinated filenames, or uninspected files.
    """
    action_type = getattr(output, "action_type", None)
    if action_type == "plan":
        if not getattr(output, "steps", None):
            raise ValueError("action_type='plan' requires a non-empty 'steps' list.")
    elif action_type == "response":
        response_text = (getattr(output, "response_text", "") or "").strip()
        if not response_text:
            raise ValueError("action_type='response' requires a non-empty 'response_text' string.")
        if pending_jobs:
            raise ValueError(
                f"Grounding error: CANVAS 'ready_to_run_job_list' still contains unexecuted job(s) "
                f"{list(pending_jobs)}. You CANNOT return action_type='response' before these jobs are "
                "submitted and completed by HPC_Agent. Choose action_type='plan' and assign HPC_Agent "
                "to submit and monitor them first."
            )
        if working_dir and os.path.isdir(working_dir):
            if user_input and _LATTICE_CONSTANT_TASK_RE.search(user_input):
                lc_json_path = os.path.join(working_dir, "lattice_constant.json")
                if not os.path.isfile(lc_json_path) and not _has_completed_vcrelax_output(working_dir):
                    raise ValueError(
                        "Grounding error: the user requested a DFT lattice constant calculation, "
                        "but neither 'lattice_constant.json' (from the EOS pipeline: generate_eos_test -> "
                        "HPC_Agent -> calculate_lc) nor any completed 'vc-relax' .pwo output exists in "
                        "the working directory. Do NOT report the experimental/initial lattice constant "
                        "or a fixed-cell scf/relax value. Choose action_type='plan' to run the EOS "
                        "workflow (generate_eos_test -> HPC_Agent -> calculate_lc)."
                    )
            if user_input and _OPTIMAL_CONVERGENCE_TASK_RE.search(user_input):
                conv_csv_path = os.path.join(working_dir, "convergence_test.csv")
                if not os.path.isfile(conv_csv_path):
                    raise ValueError(
                        "Grounding error: the user requested selecting optimal kspacing and ecutwfc from "
                        "a convergence test, but 'convergence_test.csv' (produced by DFT_Agent's "
                        "get_kspacing_ecutwfc tool) does not exist in the working directory. Do NOT "
                        "convert Ry to eV/meV or choose optimal convergence parameters manually from raw "
                        ".pwo files. Choose action_type='plan' and assign DFT_Agent to run "
                        "get_kspacing_ecutwfc on all finished convergence job indices first."
                    )
            if user_input and _ADSORPTION_ENERGY_TASK_RE.search(user_input):
                ads_json_path = os.path.join(working_dir, "adsorption_energy.json")
                if not os.path.isfile(ads_json_path):
                    raise ValueError(
                        "Grounding error: the user requested an adsorption energy calculation, "
                        "but 'adsorption_energy.json' (produced by DFT_Agent's calculate_formation_E tool) "
                        "does not exist in the working directory. Do NOT compute E_ads manually from raw "
                        ".pwo files. Choose action_type='plan' and assign DFT_Agent to call "
                        "calculate_formation_E on the converged slab, adsorbate, and slab+adsorbate jobs first."
                    )
            mentioned = _ARTIFACT_FILENAME_RE.findall(response_text)
            missing = []
            uninspected = []
            seen_basenames = {os.path.basename(f) for f in (seen_files or set())}
            for raw_name in mentioned:
                norm_name = raw_name.lstrip("./")
                base_name = os.path.basename(norm_name)
                exists_direct = os.path.isfile(os.path.join(working_dir, norm_name))
                exists_base = os.path.isfile(os.path.join(working_dir, base_name))
                if not exists_direct and not exists_base:
                    if raw_name not in missing:
                        missing.append(raw_name)
                elif allow_read_files and base_name.lower().endswith((".pwi", ".pwo")):
                    if base_name not in seen_basenames and norm_name not in (seen_files or set()):
                        if base_name not in uninspected:
                            uninspected.append(base_name)
            if missing:
                actual_files = sorted(
                    f for f in os.listdir(working_dir)
                    if os.path.isfile(os.path.join(working_dir, f))
                    and f not in {"status.txt", "his.txt", "agent_stream.log", "run_metadata.json", "token_usage.json", "resource_suggestions.db", "canvas.pickle", "canvas.pickle.txt"}
                )
                raise ValueError(
                    f"Grounding error: response_text claims file(s) {missing} exist, "
                    f"but they are NOT present in the working directory (actual artifact files: {actual_files}). "
                    "Do NOT claim a file was created unless it exists in <Working Directory Files>; "
                    "choose action_type='plan' to have a worker create it."
                )
            if uninspected:
                raise ValueError(
                    f"Grounding error: response_text cites {uninspected}, which you have not inspected yet. "
                    f"Call action_type='read_files' with filenames={uninspected} before returning action_type='response'."
                )
    elif action_type == "read_files":
        if not getattr(output, "filenames", None) and not getattr(output, "canvas_keys", None):
            raise ValueError(
                "action_type='read_files' requires at least one entry in 'filenames' or 'canvas_keys'."
            )
    else:
        raise ValueError(f"Unsupported Supervisor action_type: {action_type!r}")


def _invoke_supervisor_with_retry(
    active_chain,
    invoke_input: dict,
    name: str,
    working_dir: Optional[str] = None,
    seen_files: Optional[Set[str]] = None,
    allow_read_files: bool = True,
    user_input: Optional[str] = None,
    pending_jobs: Optional[List[str]] = None,
):
    """Invoke ``active_chain`` with bounded retries on schema/grounding validation errors."""
    last_error = None
    current_input = dict(invoke_input)
    max_attempts = MAX_SUPERVISOR_SCHEMA_RETRIES + 1

    for attempt in range(max_attempts):
        try:
            result = active_chain.invoke(current_input)
            output = _extract_supervisor_output(result, name=name)
            _validate_supervisor_action(
                output,
                working_dir=working_dir,
                seen_files=seen_files,
                allow_read_files=allow_read_files,
                user_input=user_input,
                pending_jobs=pending_jobs,
            )
            return output
        except (
            BadRequestError,
            InternalServerError,
            APITimeoutError,
            APIConnectionError,
            LengthFinishReasonError,
            ValueError,
        ) as exc:
            last_error = exc
            retry_msg = (
                f"[Supervisor schema attempt {attempt + 1}/{max_attempts}] "
                f"Validation/API failed ({type(exc).__name__}): {exc}"
            )
            print(retry_msg)
            if var.my_SAVE_DIALOGUE and var.my_WORKING_DIRECTORY:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                    f.write(retry_msg + "\n")
            if attempt >= MAX_SUPERVISOR_SCHEMA_RETRIES:
                raise
            if isinstance(exc, LengthFinishReasonError):
                pending_hint = (
                    f" Note: ready_to_run_job_list still has unexecuted jobs {list(pending_jobs)} — "
                    "the FIRST step must assign HPC_Agent to submit & monitor them."
                    if pending_jobs
                    else ""
                )
                correction = (
                    "\n\n[Format Correction: Your previous response hit the token length limit "
                    "before finishing valid JSON. Reply immediately with a VERY SHORT, non-repetitive "
                    "flat JSON object (keep `reason` under 15 words and each step concise). "
                    "Do NOT drop required HPC_Agent execution steps before analysis."
                    f"{pending_hint} "
                    "Include all required keys (using [] or '' for unused fields).]"
                )
            else:
                correction = (
                    "\n\n[Format Correction: Your previous JSON output failed "
                    f"({type(exc).__name__}: {str(exc)[:200]}). Return a concise, non-repetitive flat JSON object "
                    "including all required keys (using [] or '' for unused fields) with "
                    "action_type='plan' (non-empty steps), "
                    "action_type='read_files' (non-empty filenames or canvas_keys), or "
                    "action_type='response' (non-empty response_text).]"
                )
            current_input = {
                **current_input,
                "inspected_files": current_input["inspected_files"] + correction,
            }

    raise ValueError(f"Supervisor failed after retries: {last_error}")


def supervisor_chain_node(state, chain, name, final_chain=None):
    """Execute the Supervisor node with live workspace grounding and bounded file inspection.

    Checks ``<WORKING_DIRECTORY>/status.txt`` before invoking ``chain``, pauses
    (polling every 5s) while its content equals ``"stop"``, injects a live
    read-only snapshot of :data:`src.myCANVAS.CANVAS` and the working directory
    file list, and executes any ``action_type="read_files"`` requests locally
    (up to :data:`MAX_SUPERVISOR_INSPECT_ROUNDS` rounds) before returning a plan
    or grounded final response. Records token usage for every LLM call and
    retries transient schema errors up to :data:`MAX_SUPERVISOR_SCHEMA_RETRIES`
    times, enforcing workspace file grounding via
    :func:`_validate_supervisor_action`.

    Args:
        state (PlanExecute): Current graph state (``input``, ``plan``, ``past_steps``).
        chain: Runnable chain producing ``{"raw": AIMessage, "parsed": Act, "parsing_error": ...}``
            (or a direct :class:`Act` instance).
        name (str): Display name of the supervisor node.
        final_chain: Optional fallback runnable bound to :class:`FinalAct` (no ``read_files``)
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
    pending_jobs = list(CANVAS.canvas.get("ready_to_run_job_list") or [])
    if pending_jobs:
        canvas_state += (
            f"\n[ALERT: ready_to_run_job_list has {len(pending_jobs)} UNEXECUTED job(s): {pending_jobs}. "
            "Once all independent .pwi inputs for the current stage are generated, you MUST delegate to "
            "HPC_Agent to submit & monitor them before reading their outputs or finishing!]"
        )
    conv_jobs_map = CANVAS.canvas.get("jobs_K_and_ecut") or {}
    finished_jobs_list = list(CANVAS.canvas.get("finished_job_list") or [])
    if (
        isinstance(conv_jobs_map, dict)
        and len(conv_jobs_map) >= 2
        and not CANVAS.canvas.get("optimal_convergence_params")
        and all(j in finished_jobs_list for j in conv_jobs_map.keys())
    ):
        conv_indices = [finished_jobs_list.index(j) for j in conv_jobs_map.keys()]
        canvas_state += (
            f"\n[ALERT: All {len(conv_jobs_map)} convergence-test jobs have completed "
            f"(finished_job_list indices {conv_indices}), but optimal_convergence_params has NOT "
            "been determined yet! Your next step MUST delegate to DFT_Agent to call "
            f"get_kspacing_ecutwfc(jobFileIdx={conv_indices}, threshold=1.0) BEFORE generating "
            "any production relaxation or EOS inputs.]"
        )
    working_dir_files = list_working_dir_files(var.my_WORKING_DIRECTORY)
    inspected_sections: List[str] = []
    seen_files = set()
    seen_canvas_keys = set()

    formatted_plan = _format_steps_for_prompt(
        state.get("plan", []),
        empty_label="(none — either initial turn or all planned steps have been executed)",
    )
    formatted_past_steps = _format_steps_for_prompt(
        state.get("past_steps", []),
        empty_label="(none yet)",
        max_step_chars=MAX_PAST_STEP_CHARS,
    )

    for round_idx in range(MAX_SUPERVISOR_INSPECT_ROUNDS + 1):
        if inspected_sections:
            inspected_files_str = "\n\n".join(inspected_sections)
            if len(inspected_files_str) > MAX_SUPERVISOR_INSPECTED_CHARS:
                omitted_total = len(inspected_files_str) - MAX_SUPERVISOR_INSPECTED_CHARS
                inspected_files_str = (
                    inspected_files_str[:MAX_SUPERVISOR_INSPECTED_CHARS]
                    + f"\n... [total inspected files truncated by {omitted_total} chars to stay within context budget]"
                )
        else:
            inspected_files_str = "(none yet)"

        is_final_round = round_idx == MAX_SUPERVISOR_INSPECT_ROUNDS
        if is_final_round:
            inspected_files_str += (
                "\n\n[Note: Inspection round limit reached for this turn. "
                "You must now choose action_type='plan' or action_type='response' using the verified data above.]"
            )

        invoke_input = {
            **state,
            "plan": formatted_plan,
            "past_steps": formatted_past_steps,
            "canvas_state": canvas_state,
            "working_dir_files": working_dir_files,
            "inspected_files": inspected_files_str,
        }

        active_chain = final_chain if (is_final_round and final_chain is not None) else chain
        output = _invoke_supervisor_with_retry(
            active_chain,
            invoke_input,
            name=name,
            working_dir=var.my_WORKING_DIRECTORY,
            seen_files=seen_files,
            allow_read_files=not is_final_round,
            user_input=state.get("input"),
            pending_jobs=pending_jobs,
        )

        if output.action_type == "read_files":
            if is_final_round:
                raise ValueError(
                    "Supervisor exceeded maximum file-inspection rounds without returning plan or response."
                )

            req_files = list(output.filenames or [])
            req_keys = list(output.canvas_keys or [])
            inspect_log = (
                f"[Supervisor ReadFiles round {round_idx + 1}/{MAX_SUPERVISOR_INSPECT_ROUNDS}] "
                f"reason={output.reason!r}, filenames={req_files}, canvas_keys={req_keys}"
            )
            print(inspect_log)
            if var.my_SAVE_DIALOGUE:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                    f.write(inspect_log + "\n")

            used_chars = sum(len(s) for s in inspected_sections)
            remaining_budget = max(1200, MAX_SUPERVISOR_INSPECTED_CHARS - used_chars)
            new_item_count = (
                sum(1 for f in req_files if f not in seen_files)
                + sum(1 for k in req_keys if k not in seen_canvas_keys)
            )
            per_item_budget = max(
                450,
                min(6000, remaining_budget // max(1, new_item_count)),
            )

            for fname in req_files:
                resolved_fname = fname
                if (
                    fname.strip().lower().endswith(".pwo")
                    and not fname.strip().lower().endswith(".pwi.pwo")
                    and var.my_WORKING_DIRECTORY
                    and not os.path.isfile(os.path.join(var.my_WORKING_DIRECTORY, fname))
                ):
                    alt_pwo = fname[:-4] + ".pwi.pwo"
                    if os.path.isfile(os.path.join(var.my_WORKING_DIRECTORY, alt_pwo)):
                        resolved_fname = alt_pwo

                if resolved_fname in seen_files or fname in seen_files:
                    inspected_sections.append(f"--- File: {resolved_fname} ---\n(already inspected above)")
                    continue
                seen_files.add(fname)
                seen_files.add(resolved_fname)
                if resolved_fname.strip().lower().endswith(".pwo"):
                    raw_content = read_working_file(
                        resolved_fname,
                        working_dir=var.my_WORKING_DIRECTORY,
                        max_chars=200000,
                    )
                    if raw_content.startswith("Error:"):
                        content = raw_content
                    else:
                        content = summarize_qe_pwo_text(
                            raw_content,
                            max_chars=min(1200, per_item_budget),
                        )
                else:
                    content = read_working_file(
                        resolved_fname,
                        working_dir=var.my_WORKING_DIRECTORY,
                        max_chars=per_item_budget,
                    )
                section = f"--- File: {resolved_fname} ---\n{content}\n--- End File: {resolved_fname} ---"
                inspected_sections.append(section)
                if var.my_SAVE_DIALOGUE:
                    with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                        f.write(section + "\n")

            for key in req_keys:
                if key in seen_canvas_keys:
                    inspected_sections.append(f"--- CANVAS['{key}'] ---\n(already inspected above)")
                    continue
                seen_canvas_keys.add(key)
                value = str(CANVAS.read(key))
                if len(value) > per_item_budget:
                    value = value[:per_item_budget] + f"\n... [truncated {len(value) - per_item_budget} chars]"
                section = f"--- CANVAS['{key}'] ---\n{value}\n--- End CANVAS['{key}'] ---"
                inspected_sections.append(section)
                if var.my_SAVE_DIALOGUE:
                    with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                        f.write(section + "\n")
            continue

        if output.action_type == "response":
            return {"response": output.response_text, "next": "FINISH"}

        return {"plan": output.steps, "next": output.steps[0].agent}

    raise ValueError("Supervisor failed to produce a plan or response.")


def worker_agent_node(state, agent, name, past_steps_list):
    """Execute ONLY the first pending plan step using a ReAct worker agent.

    Honors the ``status.txt`` pause mechanism, formats a tightly scoped single-step
    prompt (explicitly listing deferred future steps that must NOT be started in
    this turn), streams tool/LLM responses (logging each streamed chunk once),
    retries rejected tool-call API errors up to :data:`MAX_WORKER_TOOL_RETRIES`
    times, appends a summary :class:`myStep` to ``past_steps_list``, and pops
    the completed head step from ``plan`` (``plan[1:]``).

    Args:
        state (PlanExecute): Current graph state containing the remaining ``plan``.
        agent: Compiled LangGraph ReAct agent (``DFT_Agent`` or ``HPC_Agent``).
        name (str): Worker identifier recorded in ``past_steps`` and token metrics.
        past_steps_list (list[myStep]): Mutable history shared across graph iterations.

    Returns:
        dict: State update ``{"past_steps": past_steps_list, "plan": plan[1:]}``.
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
    future_steps = plan[1:]
    old_tasks_string = _format_steps_for_prompt(
        past_steps_list,
        empty_label="(none yet)",
        max_step_chars=MAX_PAST_STEP_CHARS,
    )
    future_steps_string = (
        "\n".join(f"- {step.agent}: {step.step}" for step in future_steps)
        or "(none — this is the final planned step)"
    )
    canvas_snapshot = CANVAS.snapshot()
    task_formatted = f"""Completed steps so far:
{old_tasks_string}

Current CANVAS snapshot (read-only reference — use exact filenames and list indices shown here):
{canvas_snapshot}

YOUR SINGLE ASSIGNED STEP FOR THIS TURN:
{task.step}

Deferred future steps reserved for LATER turns (DO NOT perform any of these now):
{future_steps_string}

Background user request (reference only — do NOT complete the whole request in this turn):
{state["input"].strip()}

STRICT SCOPE RULE:
- Perform ONLY the single assigned step above ("{task.step}").
- Do NOT perform any of the deferred future steps listed above.
- NEVER fabricate or copy an experimental/initial number onto CANVAS without a real tool output; if a required DFT/HPC calculation output (.pwo) has not been executed yet, report that it must be submitted by HPC_Agent first.
- If your assigned step asks to generate input files (e.g., convergence or EOS sweeps) and a prerequisite `.pwi` template is not on CANVAS yet, create that template yourself in this turn with `write_QE_script_w_ASE(..., ready_to_run_job=False)` before calling `generate_convergence_test` / `generate_eos_test` — NEVER ask HPC_Agent to generate `.pwi` files.
- Record the output of this single step on CANVAS if applicable, then STOP immediately and reply with a single sentence starting with "Intermediate Answer: ...".
"""

    print(task_formatted)
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
            f.write(task_formatted)
            f.write("\n")

    agent_response = None
    current_task_prompt = task_formatted
    max_attempts = MAX_WORKER_TOOL_RETRIES + 1

    for attempt in range(max_attempts):
        thread_id = f"{name}_{len(past_steps_list)}_{attempt}"
        try:
            for chunk in agent.stream(
                {"messages": [("user", current_task_prompt)]},
                {"configurable": {"thread_id": thread_id}, "recursion_limit": 1000},
            ):
                agent_response = next(iter(chunk.values()))
                print_stream(agent_response, agent_name=name)
            break
        except (
            BadRequestError,
            InternalServerError,
            APITimeoutError,
            APIConnectionError,
            LengthFinishReasonError,
        ) as exc:
            err_preview = str(exc)[:260]
            retry_msg = (
                f"[{name} tool-call attempt {attempt + 1}/{max_attempts}] "
                f"API/tool-call error ({type(exc).__name__}): {err_preview}"
            )
            print(retry_msg)
            if var.my_SAVE_DIALOGUE and var.my_WORKING_DIRECTORY:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
                    f.write(retry_msg + "\n")
            if attempt >= MAX_WORKER_TOOL_RETRIES:
                raise
            current_task_prompt = (
                task_formatted
                + f"\n\n[Tool-Call Format Correction: Your previous tool call failed ({type(exc).__name__}: {err_preview}). "
                "Do NOT emit runaway/repetitive argument lists. Check exact filenames and valid list indices in the "
                "CANVAS snapshot above (or via read_my_canvas), then retry with a concise, valid tool call.]"
            )

    if agent_response is None or "messages" not in agent_response or not agent_response["messages"]:
        raise RuntimeError(f"Worker {name} finished without producing any response messages.")

    past_steps_list.append(myStep(step=agent_response["messages"][-1].content, agent=name))

    return {
        "past_steps": past_steps_list,
        "plan": plan[1:],
    }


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
    - action_type="plan" (with non-empty `steps`) to assign or update the remaining worker steps,
    - action_type="response" (with non-empty `response_text`) to end the workflow and return the final verified answer.
<Instructions>:
    1.  If both Past Steps and Remaining Unexecuted Plan are empty (initial turn), come up with a simple, high-level plan based on the capability of the team listed here: {teamCapability} and the restrictions listed here: {teamRestriction}
        You don't have to use all the members, nor all the capabilities of the members.
        This plan should involve individual atomic tasks that, if executed correctly, will yield the correct answer. Do not add any superfluous steps.
        The result of the final step should be the final answer. Make sure that each step has all the information needed - do not skip steps.
        Before any step that writes a Quantum ESPRESSO input script, always include an explicit step to create or locate the atomic structure file (e.g., `.xyz` or `.traj`) if no structure file exists yet in `<Working Directory Files>` or `<CANVAS State>`.

        Running ensemble calculation with BEEF-vdW functional and analyzing the result can give you uncertainty information.
        To run ensemble calculation, with the same functional you need to first relax the structure, and then with the relaxed structure, use the BEEF-vdW functional and ensemble calculation to get the distribution of energies.

        !!! To calculate adsorption energy, you need to run calculations with the SAME functional and SAME converged ecutwfc/kspacing for: relaxed adsorbate, relaxed clean slab, and relaxed slab with adsorbate. After `get_kspacing_ecutwfc`, generate ALL THREE relaxation `.pwi` input files first (clean slab, isolated adsorbate, and slab+adsorbate) so all three queue in `ready_to_run_job_list`, then assign `HPC_Agent` ONCE to submit and monitor all three relaxations in parallel across cluster nodes, and finally call `calculate_formation_E` and inspect `adsorption_energy.json` via `read_files` before returning `response`! !!!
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
