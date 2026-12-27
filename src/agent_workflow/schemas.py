"""Shared LangGraph state and structured-output decision schemas for ``agent_workflow``.

Responsibilities:
    * Defining the worker roster constants (:data:`members`, :data:`OPTIONS`).
    * Defining the atomic plan step (:class:`myStep`) and shared graph state
      (:class:`PlanExecute`) passed between ``Supervisor`` and worker nodes.
    * Defining the flat, union-free Pydantic structured-output schemas
      (:class:`Act` and :class:`FinalAct`) used by ``Supervisor`` to choose
      between ``read_files``, ``plan``, and ``response``.
"""

from typing import List, Literal, TypedDict

from pydantic import BaseModel, Field

members = ["DFT_Agent", "HPC_Agent"]
OPTIONS = members


class myStep(BaseModel):
    """Single atomic step in the execution plan."""

    step: str = Field(
        description=(
            "Clear, self-contained English description of this single atomic step "
            "(never a bare number like '1', and do not prefix with '[DFT_Agent]' or step numbers)."
        )
    )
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
