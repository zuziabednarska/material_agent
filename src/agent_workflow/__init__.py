"""DREAMS Plan-and-Execute multi-agent workflow package.

Organizes the LangGraph orchestration into focused submodules:

* :mod:`src.agent_workflow.schemas` — Worker roster, shared ``PlanExecute``
  graph state, and flat ``Act`` / ``FinalAct`` decision schemas.
* :mod:`src.agent_workflow.supervisor` — ``Supervisor`` node execution,
  file-grounding guard, ``read_files`` inspection loop, and schema retries.
* :mod:`src.agent_workflow.worker` — Single-step ReAct worker execution,
  streaming telemetry, and tool-call retries.
* :mod:`src.agent_workflow.graph` — Agent instantiation and LangGraph
  ``StateGraph`` wiring (:func:`create_planning_graph`, :func:`whos_next`).
"""

from src.agent_workflow.graph import (
    create_planning_graph,
    teamCapability,
    teamRestriction,
    whos_next,
)
from src.agent_workflow.schemas import Act, FinalAct, OPTIONS, PlanExecute, members, myStep
from src.agent_workflow.supervisor import (
    MAX_PAST_STEP_CHARS,
    MAX_SUPERVISOR_INSPECTED_CHARS,
    MAX_SUPERVISOR_INSPECT_ROUNDS,
    MAX_SUPERVISOR_SCHEMA_RETRIES,
    _ADSORPTION_ENERGY_TASK_RE,
    _ARTIFACT_FILENAME_RE,
    _BEEF_UNCERTAINTY_TASK_RE,
    _CONVERGENCE_DEBUG_TASK_RE,
    _LATTICE_CONSTANT_TASK_RE,
    _OPTIMAL_CONVERGENCE_TASK_RE,
    _extract_requested_lattice_systems,
    _extract_supervisor_output,
    _format_steps_for_prompt,
    _get_completed_lattice_elements,
    _has_completed_vcrelax_output,
    _has_converged_pwo_in_dir,
    _invoke_supervisor_with_retry,
    _is_convergence_debug_task,
    _sanitize_supervisor_plan,
    _validate_supervisor_action,
    supervisor_chain_node,
)
from src.agent_workflow.worker import (
    MAX_WORKER_RECURSION_LIMIT,
    MAX_WORKER_TOOL_RETRIES,
    SingleToolNode,
    print_stream,
    worker_agent_node,
)

__all__ = [
    "create_planning_graph",
    "whos_next",
    "teamCapability",
    "teamRestriction",
    "members",
    "OPTIONS",
    "myStep",
    "PlanExecute",
    "Act",
    "FinalAct",
    "MAX_SUPERVISOR_INSPECT_ROUNDS",
    "MAX_SUPERVISOR_SCHEMA_RETRIES",
    "MAX_SUPERVISOR_INSPECTED_CHARS",
    "MAX_PAST_STEP_CHARS",
    "_ARTIFACT_FILENAME_RE",
    "_LATTICE_CONSTANT_TASK_RE",
    "_OPTIMAL_CONVERGENCE_TASK_RE",
    "_ADSORPTION_ENERGY_TASK_RE",
    "_BEEF_UNCERTAINTY_TASK_RE",
    "_CONVERGENCE_DEBUG_TASK_RE",
    "_extract_requested_lattice_systems",
    "_get_completed_lattice_elements",
    "_is_convergence_debug_task",
    "_has_converged_pwo_in_dir",
    "_sanitize_supervisor_plan",
    "_extract_supervisor_output",
    "_format_steps_for_prompt",
    "_has_completed_vcrelax_output",
    "_validate_supervisor_action",
    "_invoke_supervisor_with_retry",
    "supervisor_chain_node",
    "MAX_WORKER_TOOL_RETRIES",
    "MAX_WORKER_RECURSION_LIMIT",
    "SingleToolNode",
    "print_stream",
    "worker_agent_node",
]
