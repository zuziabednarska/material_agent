"""Centralized deduplicated LLM token usage tracking and summary formatting."""

from typing import Any, Dict, Optional

from src import var


def reset_token_usage() -> None:
    """Reset accumulated token usage records and seen message IDs for a new session."""
    var.TOKEN_USAGE.clear()
    var.SEEN_USAGE_MESSAGE_IDS.clear()


def extract_token_usage(message: Any) -> Optional[Dict[str, int]]:
    """Extract normalized token counts from a LangChain message object.

    Checks ``message.usage_metadata`` first (standard LangChain 0.3 format) and
    falls back to ``message.response_metadata['token_usage']`` (OpenAI-compatible
    servers that only populate ``prompt_tokens`` / ``completion_tokens``).

    Args:
        message (Any): LangChain message (typically ``AIMessage``).

    Returns:
        dict[str, int] | None: Dictionary with ``input_tokens``, ``output_tokens``,
        and ``total_tokens``, or ``None`` if no usage metadata is present.
    """
    usage_meta = getattr(message, "usage_metadata", None)
    if isinstance(usage_meta, dict) and ("input_tokens" in usage_meta or "output_tokens" in usage_meta):
        input_tokens = int(usage_meta.get("input_tokens", 0) or 0)
        output_tokens = int(usage_meta.get("output_tokens", 0) or 0)
        total_tokens = int(usage_meta.get("total_tokens", input_tokens + output_tokens) or (input_tokens + output_tokens))
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict) and ("prompt_tokens" in token_usage or "completion_tokens" in token_usage):
            input_tokens = int(token_usage.get("prompt_tokens", 0) or 0)
            output_tokens = int(token_usage.get("completion_tokens", 0) or 0)
            total_tokens = int(token_usage.get("total_tokens", input_tokens + output_tokens) or (input_tokens + output_tokens))
            return {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            }

    return None


def record_token_usage(message: Any, agent_name: str, log_to_history: bool = True) -> Optional[Dict[str, Any]]:
    """Record token usage for a single LLM response without double counting.

    Deduplicates by ``message.id`` (when present) via :data:`src.var.SEEN_USAGE_MESSAGE_IDS`,
    appends the normalized entry to :data:`src.var.TOKEN_USAGE`, prints a formatted
    usage line, and optionally appends it to ``<WORKING_DIRECTORY>/his.txt``.

    Args:
        message (Any): LangChain message returned by an LLM call.
        agent_name (str): Logical agent/caller identifier (e.g. ``"Supervisor"``,
            ``"DFT_Agent"``, ``"HPC_Agent"``, ``"Convergence_Helper"``).
        log_to_history (bool): Whether to append the token line to ``his.txt``
            when ``var.my_SAVE_DIALOGUE`` is enabled. Defaults to True.

    Returns:
        dict | None: Recorded usage entry, or ``None`` if the message has no
        usage metadata or was already counted.
    """
    message_id = getattr(message, "id", None)
    if message_id and message_id in var.SEEN_USAGE_MESSAGE_IDS:
        return None

    usage = extract_token_usage(message)
    if usage is None:
        return None

    if message_id:
        var.SEEN_USAGE_MESSAGE_IDS.add(message_id)

    entry = {
        "agent": agent_name,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
        "message_id": message_id,
    }
    var.TOKEN_USAGE.append(entry)

    line = (
        f"[{agent_name}] input_tokens: {entry['input_tokens']}, "
        f"output_tokens: {entry['output_tokens']}, "
        f"total_tokens: {entry['total_tokens']}"
    )
    print(line)
    if log_to_history and var.my_SAVE_DIALOGUE and var.my_WORKING_DIRECTORY:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    return entry


def summarize_token_usage() -> Dict[str, Any]:
    """Aggregate :data:`src.var.TOKEN_USAGE` globally and per agent.

    Returns:
        dict: Dictionary with keys ``"total"`` (overall counts), ``"by_agent"``
        (per-agent breakdown), and ``"calls"`` (chronological list of all calls).
    """
    by_agent: Dict[str, Dict[str, int]] = {}
    total = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    for entry in var.TOKEN_USAGE:
        agent = entry.get("agent", "Unknown")
        in_tok = int(entry.get("input_tokens", 0))
        out_tok = int(entry.get("output_tokens", 0))
        tot_tok = int(entry.get("total_tokens", in_tok + out_tok))

        if agent not in by_agent:
            by_agent[agent] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        by_agent[agent]["calls"] += 1
        by_agent[agent]["input_tokens"] += in_tok
        by_agent[agent]["output_tokens"] += out_tok
        by_agent[agent]["total_tokens"] += tot_tok

        total["calls"] += 1
        total["input_tokens"] += in_tok
        total["output_tokens"] += out_tok
        total["total_tokens"] += tot_tok

    return {
        "total": total,
        "by_agent": by_agent,
        "calls": list(var.TOKEN_USAGE),
    }


def format_token_usage_summary(summary: Dict[str, Any], duration_seconds: Optional[float] = None) -> str:
    """Format an aggregated token usage summary into a human-readable report block."""
    lines = ["=== Token Usage Summary ==="]
    if duration_seconds is not None:
        lines.append(f"Wall-clock duration: {duration_seconds:.2f} s")
    for agent, stats in summary["by_agent"].items():
        lines.append(
            f"  - {agent}: {stats['calls']} calls | "
            f"input={stats['input_tokens']}, output={stats['output_tokens']}, total={stats['total_tokens']}"
        )
    tot = summary["total"]
    lines.append(
        f"  TOTAL: {tot['calls']} calls | "
        f"input={tot['input_tokens']}, output={tot['output_tokens']}, total={tot['total_tokens']}"
    )
    lines.append("===========================")
    return "\n".join(lines)
