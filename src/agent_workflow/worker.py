"""Single-step ReAct worker execution, deterministic single-tool enforcement, and disk verification.

Provides :class:`SingleToolNode` (strictly executes at most one tool call per
ReAct step on the main thread), :func:`print_stream` (deduplicated token
logging), and :func:`worker_agent_node` (tightly scoped single-step prompts,
API/leaked-``<tool_call>`` retries, and post-turn verification against
``CANVAS`` and disk files with ``mtime_ns`` tracking).
"""

import os
import re
import time
from typing import Any, Set, Union

from langchain_core.messages import AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from pydantic import BaseModel

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    LengthFinishReasonError,
)

from src import var
from src.agent_workflow.schemas import myStep
from src.agent_workflow.supervisor import MAX_PAST_STEP_CHARS, _format_steps_for_prompt
from src.myCANVAS import CANVAS
from src.utils.tokens import record_token_usage

MAX_WORKER_TOOL_RETRIES = 2
MAX_WORKER_RECURSION_LIMIT = 80
_HPC_SUBMIT_STEP_RE = re.compile(r"\b(?:submit|run|execute|launch|monitor)\b", re.IGNORECASE)
_DFT_CLAIMED_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])([A-Za-z0-9][A-Za-z0-9_./-]*\.(?:traj|xyz|pwi|json|csv))(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)
_DFT_CREATE_PWI_STEP_RE = re.compile(
    r"\b(?:generate|write|create)\b[^.\n]{0,140}(?:\.pwi\b|\b(?:pwi|qe\s+input|relax(?:ation)?\s+input|scf\s+input|input\s+(?:file|files|script|scripts)|convergence\s+test\s+input|eos\s+input)\b)",
    re.IGNORECASE,
)

def _scan_artifact_files_with_mtimes(working_dir: str) -> tuple[Set[str], Set[str], dict]:
    """Return ``(relative_paths_lower, basenames_lower, {basename_lower: mtime_ns})``."""
    rel_paths: Set[str] = set()
    basenames: Set[str] = set()
    mtimes: dict = {}
    if not working_dir or not os.path.isdir(working_dir):
        return rel_paths, basenames, mtimes
    for root, dirs, files in os.walk(working_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "out"]
        for fn in files:
            fpath = os.path.join(root, fn)
            try:
                st = os.stat(fpath)
                if st.st_size <= 0:
                    continue
            except OSError:
                continue
            rel = os.path.relpath(fpath, working_dir).replace("\\", "/").lower()
            rel_paths.add(rel)
            b_low = fn.lower()
            basenames.add(b_low)
            mtimes[b_low] = max(mtimes.get(b_low, 0), getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    return rel_paths, basenames, mtimes


class SingleToolNode(ToolNode):
    '''Deterministic scientific ToolNode that executes AT MOST ONE tool per ReAct iteration.

    Prevents parallel tool-calling race conditions (e.g., calling ``add_resource_suggestion``
    and ``submit_and_monitor_job`` concurrently) and ensures the worker inspects each tool's
    real observation before deciding the next action. If a model emits multiple tool calls in
    one message despite ``parallel_tool_calls=False``, only ``tool_calls[0]`` executes on the
    main thread and every subsequent call receives a schema-valid deferred ``ToolMessage``.
    '''

    def _func(
        self,
        input: Union[list[AnyMessage], dict[str, Any], BaseModel],
        config: RunnableConfig,
        *,
        store: BaseStore,
    ) -> Any:
        tool_calls, output_type = self._parse_input(input, store)
        if not tool_calls:
            return [] if output_type == "list" else {self.messages_key: []}

        first_call = tool_calls[0]
        first_output = self._run_one(first_call, config)
        outputs = [first_output]

        if len(tool_calls) > 1:
            deferred_names = [tc.get("name", "unknown") for tc in tool_calls[1:]]
            notice = (
                f"[SingleToolNode] Executed only tool_calls[0]={first_call.get('name')!r} "
                f"and deferred {len(deferred_names)} parallel call(s): {deferred_names}"
            )
            print(notice)
            if var.my_SAVE_DIALOGUE and var.my_WORKING_DIRECTORY:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                    f.write(notice + "\n")
            for tc in tool_calls[1:]:
                outputs.append(
                    ToolMessage(
                        content=(
                            "Deferred (not executed): scientific single-tool execution mode runs "
                            f"ONE tool per step so you inspect the result of '{first_call.get('name')}' first. "
                            f"Review the output above, then call '{tc.get('name')}' next if still needed."
                        ),
                        name=tc.get("name", ""),
                        tool_call_id=tc["id"],
                    )
                )

        return outputs if output_type == "list" else {self.messages_key: outputs}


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
            with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                f.write("#################\n")
        print(s)
        if var.my_SAVE_DIALOGUE:
            with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                f.write(repr(s))
                f.write("\n")
    else:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
            if var.my_SAVE_DIALOGUE:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                    f.write(repr(message))
                    f.write("\n")
        else:
            record_token_usage(message, agent_name=agent_name, log_to_history=True)
            message.pretty_print()
            if var.my_SAVE_DIALOGUE:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                    f.write(message.pretty_repr())
                    f.write("\n")
    print()
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
            f.write("\n")


def worker_agent_node(state, agent, name, past_steps_list):
    """Execute ONLY the first pending plan step using a ReAct worker agent.

    Honors the ``status.txt`` pause mechanism, formats a tightly scoped single-step
    prompt (explicitly listing deferred future steps that must NOT be started in
    this turn and injecting a live ``CANVAS.snapshot()``), streams tool/LLM
    responses with :data:`MAX_WORKER_RECURSION_LIMIT`, retries API errors and
    leaked raw ``<tool_call>`` JSON blocks up to :data:`MAX_WORKER_TOOL_RETRIES`
    times, verifies post-turn ``HPC_Agent`` job submission and ``DFT_Agent``
    artifact creation/modification on disk (attaching ``[SYSTEM FILE PATH NOTE]``
    or ``[SYSTEM VERIFICATION WARNING]`` when needed), appends the summary
    :class:`myStep` to ``past_steps_list``, and pops the completed head step
    from ``plan`` (``plan[1:]``).

    Args:
        state (PlanExecute): Current graph state containing the remaining ``plan``.
        agent: Compiled LangGraph ReAct agent (``DFT_Agent`` or ``HPC_Agent``).
        name (str): Worker identifier recorded in ``past_steps`` and token metrics.
        past_steps_list (list[myStep]): Mutable history shared across graph iterations.

    Returns:
        dict: State update ``{"past_steps": past_steps_list, "plan": plan[1:]}``.
    """
    def _read_status_flag() -> str:
        try:
            with open(f"{var.my_WORKING_DIRECTORY}/status.txt", "r", encoding="utf-8") as f:
                return f.read().strip().lower()
        except OSError:
            return "run"

    status = _read_status_flag()
    while status == "stop":
        print(f"Calculation pause, {name} Agent is waiting. cwd: {var.my_WORKING_DIRECTORY}")
        time.sleep(5)
        status = _read_status_flag()

    print(f"Agent {name} is processing!!!!!")
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
            f.write(f"Agent {name} is processing!!!!!\n")

    plan = state["plan"]
    plan_str = "\n".join(f"{i+1}. {step.step}" for i, step in enumerate(plan))
    print(plan_str)
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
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
- Call AT MOST ONE tool per response, inspect its returned output carefully, and only then decide your next tool call or Intermediate Answer.
- NEVER fabricate or copy an experimental/initial number onto CANVAS without a real tool output; if a required DFT/HPC calculation output (.pwo) has not been executed yet, report that it must be submitted by HPC_Agent first.
- If your assigned step asks to generate input files (e.g., convergence or EOS sweeps) and a prerequisite `.pwi` template is not on CANVAS yet, create that template yourself in this turn with `write_QE_script_w_ASE(..., ready_to_run_job=False)` before calling `generate_convergence_test` / `generate_eos_test` — NEVER ask HPC_Agent to generate `.pwi` files.
- Record the output of this single step on CANVAS if applicable, then STOP immediately and reply with a single sentence starting with "Intermediate Answer: ...".
"""

    print(task_formatted)
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
            f.write(task_formatted)
            f.write("\n")

    pre_rel_files, pre_base_files, pre_mtimes = _scan_artifact_files_with_mtimes(var.my_WORKING_DIRECTORY or "")
    pre_ready_jobs = list(CANVAS.canvas.get("ready_to_run_job_list") or [])

    agent_response = None
    current_task_prompt = task_formatted
    max_attempts = MAX_WORKER_TOOL_RETRIES + 1

    for attempt in range(max_attempts):
        thread_id = f"{name}_{len(past_steps_list)}_{attempt}"
        try:
            for chunk in agent.stream(
                {"messages": [("user", current_task_prompt)]},
                {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_WORKER_RECURSION_LIMIT},
            ):
                agent_response = next(iter(chunk.values()))
                print_stream(agent_response, agent_name=name)
            _raw_txt = (
                str(agent_response["messages"][-1].content or "")
                if agent_response and agent_response.get("messages")
                else ""
            )
            if "<tool_call>" in _raw_txt and attempt < MAX_WORKER_TOOL_RETRIES:
                _warn = (
                    f"[{name} tool-call attempt {attempt + 1}/{max_attempts}] "
                    "Unparsed raw <tool_call> detected in model text (likely invalid JSON such as single quotes); retrying."
                )
                print(_warn)
                if var.my_SAVE_DIALOGUE and var.my_WORKING_DIRECTORY:
                    with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                        f.write(_warn + "\n")
                current_task_prompt = (
                    task_formatted
                    + "\n\n[Tool-Call Format Correction: Your previous response leaked raw `<tool_call>` text "
                    "because the JSON arguments were invalid (for example, single quotes like 'x' or 'y' "
                    'instead of valid JSON double quotes "x" or "y", e.g. `rotations=[[180.0, "x"]]`). '
                    "Emit a valid structured tool call using strictly DOUBLE quotes in JSON arguments!]"
                )
                continue
            break
        except GraphRecursionError as rec_exc:
            rec_msg = (
                f"Job failed: {name} exceeded its single-step recursion limit "
                f"({MAX_WORKER_RECURSION_LIMIT}) while executing '{task.step}' ({rec_exc}). "
                "Inspect CANVAS and working directory files before re-planning this step."
            )
            print(f"[{name}] {rec_msg}")
            if var.my_SAVE_DIALOGUE and var.my_WORKING_DIRECTORY:
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                    f.write(f"[{name}] {rec_msg}\n")
            past_steps_list.append(myStep(step=rec_msg, agent=name))
            return {
                "past_steps": past_steps_list,
                "plan": plan[1:],
            }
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
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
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

    final_worker_text = str(agent_response["messages"][-1].content or "")
    if name == "HPC_Agent" and _HPC_SUBMIT_STEP_RE.search(str(task.step or "")):
        remaining_ready = list(CANVAS.canvas.get("ready_to_run_job_list") or [])
        _hpc_low = final_worker_text.lower()
        _hpc_reported_failure = any(
            tok in _hpc_low
            for tok in ("job failed:", "did not converge", "not converge", "all jobs failed", "failed (", "regenerate")
        )
        if remaining_ready and not _hpc_reported_failure:
            final_worker_text += (
                f" [SYSTEM VERIFICATION WARNING: CANVAS['ready_to_run_job_list'] still contains "
                f"{len(remaining_ready)} UNEXECUTED job(s): {remaining_ready}. "
                "Do NOT treat these jobs as completed — re-assign HPC_Agent to submit and monitor them!]"
            )
    elif name == "DFT_Agent" and "job failed:" not in final_worker_text.lower() and "cannot complete" not in final_worker_text.lower():
        post_rel_files, post_base_files, post_mtimes = _scan_artifact_files_with_mtimes(var.my_WORKING_DIRECTORY or "")
        claimed_files = _DFT_CLAIMED_FILE_RE.findall(final_worker_text)
        missing_claimed = []
        for cf in claimed_files:
            cf_norm = cf.lstrip("./").replace("\\", "/").lower()
            cf_base = os.path.basename(cf_norm)
            if cf_norm not in post_rel_files and cf_base not in post_base_files:
                if cf not in missing_claimed:
                    missing_claimed.append(cf)
        new_rel_files = sorted(post_rel_files - pre_rel_files)
        new_files = sorted(post_base_files - pre_base_files)
        warnings_list = []
        notes_list = []
        if missing_claimed:
            # If the worker genuinely created new artifact file(s) of the matching extension
            # this turn and merely misstated the filename in prose (e.g., calling input.traj
            # Pt_fcc111_slab.traj), emit a path correction note rather than telling Supervisor
            # to re-run (which would clash with the redundant-surface guard).
            claimed_exts = {os.path.splitext(cf)[1].lower() for cf in missing_claimed}
            matching_new = [nf for nf in new_rel_files if os.path.splitext(nf)[1].lower() in claimed_exts]
            if matching_new:
                notes_list.append(
                    f"[SYSTEM FILE PATH NOTE: The file(s) actually created on disk this turn are {matching_new} "
                    f"(NOT {missing_claimed}). Do NOT re-create them — use the exact disk path(s) {matching_new} in subsequent steps.]"
                )
            else:
                warnings_list.append(
                    f"DFT_Agent claimed {missing_claimed} were created/saved, but they DO NOT EXIST on disk! "
                    f"(Actual files on disk matching .traj/.xyz/.pwi: {sorted(f for f in post_rel_files if f.endswith(('.traj', '.xyz', '.pwi')))})"
                )
        step_str = str(task.step or "")
        # Verify that any explicitly named target .traj/.pwi output file(s) requested
        # in the assigned step actually exist on disk (prevents DFT_Agent from calling
        # generate_myAdsorbate on CO_isolated.traj instead of add_myAdsorbate for
        # Pt_CO_ontop_0deg.traj and silently skipping configurations).
        if re.search(r"\b(?:add|create|generate|write|save|build|place|produce)\b", step_str, re.IGNORECASE):
            requested_targets = _DFT_CLAIMED_FILE_RE.findall(step_str)
            missing_targets = []
            for rf in requested_targets:
                rf_low = rf.lstrip("./").replace("\\", "/").lower()
                rf_base = os.path.basename(rf_low)
                if "<" in rf_low or ">" in rf_low or "*" in rf_low:
                    continue
                if rf_low.endswith((".traj", ".xyz", ".pwi")):
                    if rf_low not in post_rel_files and rf_base not in post_base_files:
                        if rf not in missing_targets and rf not in missing_claimed:
                            missing_targets.append(rf)
            if missing_targets:
                warnings_list.append(
                    f"Assigned step requested creating {missing_targets}, but those file(s) STILL DO NOT EXIST on disk! "
                    "Do NOT treat this step as completed — call add_myAdsorbate / write_QE_script_w_ASE to create them."
                )
        updated_files = {
            fn for fn, mt in post_mtimes.items()
            if mt > pre_mtimes.get(fn, 0)
        }
        cur_ready_jobs = list(CANVAS.canvas.get("ready_to_run_job_list") or [])
        if (
            not missing_claimed
            and _DFT_CREATE_PWI_STEP_RE.search(step_str)
            and "template" not in step_str.lower()
            and not any(f.endswith((".pwi", ".traj", ".xyz")) for f in new_files)
            and not any(f.endswith((".pwi", ".traj", ".xyz")) for f in updated_files)
            and cur_ready_jobs == pre_ready_jobs
            and not cur_ready_jobs
        ):
            warnings_list.append(
                "Step asked to generate .pwi input file(s), but NO new .pwi file was created on disk and ready_to_run_job_list did not change."
            )
        if notes_list:
            final_worker_text += " " + " ".join(notes_list)
        if warnings_list:
            final_worker_text += " [SYSTEM VERIFICATION WARNING: " + " | ".join(warnings_list) + " Re-assign DFT_Agent to fix this step using exact existing paths from CANVAS/Working Directory Files!]" 
    past_steps_list.append(myStep(step=final_worker_text, agent=name))

    return {
        "past_steps": past_steps_list,
        "plan": plan[1:],
    }
