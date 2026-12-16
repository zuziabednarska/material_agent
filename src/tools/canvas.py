"""Shared ``CANVAS`` blackboard tools bound to ``DFT_Agent`` and ``HPC_Agent``."""

from typing import Annotated, Any

from langchain_core.tools import tool

from src.myCANVAS import CANVAS


@tool
def inspect_my_canvas():
    """Inspect the working canvas to get available keys"""
    # Return string repr so strict OpenAI-compatible APIs (Groq/vLLM) accept empty canvas "[]"
    return str(CANVAS.inspect())


@tool
def read_my_canvas(key: Annotated[str, "key"]):
    """Read a value from the working canvas"""
    return CANVAS.read(key)


@tool
def write_my_canvas(key: Annotated[str, "key"],
                    value: Annotated[Any, "value"],
                    overwrite: Annotated[bool, "True to overwrite if key already exist. only set to True if you are certain you want to overwrite the existing value"] = False):
    """Write a value to the working canvas. If the key already exists, it will not overwrite unless specified."""
    return CANVAS.write(key, value, overwrite)
