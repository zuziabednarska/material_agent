"""Single-step ReAct worker execution, streamed token telemetry, and tool-call retries."""

import re
import time
from typing import Any, Union

from langchain_core.messages import AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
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
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a") as f:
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
- Call AT MOST ONE tool per response, inspect its returned output carefully, and only then decide your next tool call or Intermediate Answer.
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
                {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_WORKER_RECURSION_LIMIT},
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

    final_worker_text = str(agent_response["messages"][-1].content or "")
    if name == "HPC_Agent" and _HPC_SUBMIT_STEP_RE.search(str(task.step or "")):
        remaining_ready = list(CANVAS.canvas.get("ready_to_run_job_list") or [])
        if remaining_ready and "job failed:" not in final_worker_text.lower():
            final_worker_text += (
                f" [SYSTEM VERIFICATION WARNING: CANVAS['ready_to_run_job_list'] still contains "
                f"{len(remaining_ready)} UNEXECUTED job(s): {remaining_ready}. "
                "Do NOT treat these jobs as completed — re-assign HPC_Agent to submit and monitor them!]"
            )
    past_steps_list.append(myStep(step=final_worker_text, agent=name))

    return {
        "past_steps": past_steps_list,
        "plan": plan[1:],
    }
