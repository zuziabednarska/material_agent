"""Supervisor node orchestration, grounding guards, auto-advance, file inspection, and retries.

Implements the central ``Supervisor`` LangGraph node (:func:`supervisor_chain_node`)
together with:
    * Live read-only grounding of ``CANVAS``, working directory files, and
      stage-specific progress alerts (bulk ``a_DFT`` Step 0, adsorption Stage 2/3,
      multi-crystal Sol27LC progress, ready EOS / convergence batches, and
      convergence-debug workflow guidance).
    * Bounded ``read_files`` inspection loop (up to :data:`MAX_SUPERVISOR_INSPECT_ROUNDS`)
      with compact ``.pwo`` summaries and total character budgeting.
    * Scientific grounding & completeness guards (:func:`_validate_supervisor_action`)
      covering pending HPC jobs, lattice constants (single & multi-crystal with
      strict ``bcc``/``fcc``/``diamond`` lattice matching), convergence selection,
      adsorption energy / 6-configuration completeness & cutoff consistency,
      BEEF-vdW uncertainty artifacts, and verified SCF convergence on debug tasks.
    * Automatic removal of redundant leading ``Verify`` / duplicate / satisfied
      prerequisite plan steps (:func:`_sanitize_supervisor_plan`).
"""

import json
import os
import re
import time
from typing import List, Optional, Set

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    LengthFinishReasonError,
)

from src import var
from src.agent_workflow.schemas import myStep
from src.myCANVAS import CANVAS
from src.utils.tokens import record_token_usage
from src.utils.workspace import (
    list_working_dir_files,
    read_working_file,
    summarize_qe_pwo_text,
)

MAX_SUPERVISOR_INSPECT_ROUNDS = 3
MAX_SUPERVISOR_SCHEMA_RETRIES = 4
MAX_SUPERVISOR_INSPECTED_CHARS = 12000
MAX_PAST_STEP_CHARS = 800
_LAST_DISPATCHED_STEP: dict = {}


def _step_word_jaccard(text_a: str, text_b: str) -> float:
    """Return word-level Jaccard similarity in ``[0.0, 1.0]`` between two step descriptions."""
    words_a = set(re.findall(r"[a-z0-9_.-]+", (text_a or "").lower()))
    words_b = set(re.findall(r"[a-z0-9_.-]+", (text_b or "").lower()))
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


_VALID_ELEMENT_SYMBOLS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
    "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu",
}
_ELEMENT_SYMBOL_RE = re.compile(
    r"\b(" + "|".join(sorted(_VALID_ELEMENT_SYMBOLS, key=len, reverse=True)) + r")\b"
)
_CONFIG_SITE_RE = re.compile(
    r"(?:^|[^a-z])(fcc|hcp|ontop|on-top|top|bridge|shortbridge|longbridge|hollow)(?:$|[^a-z])",
    re.IGNORECASE,
)
_CONFIG_ORIENT_RE = re.compile(
    r"(?:(?<![0-9])(0|90|180|270)(?:deg|°|\b|(?=[_.-]))|(?:^|[^a-z])(up|upright|down|inverted|horizontal|vertical|c-down|c_down|o-down|o_down|flat|tilted)(?:$|[^a-z]))",
    re.IGNORECASE,
)


def _steps_differ_in_config_target(text_a: str, text_b: str) -> bool:
    """Return True when two superficially similar steps target different adsorption
    sites, orientations/angles, or explicit artifact filenames (e.g., fcc 0 vs 90 deg)."""
    def _norm_tokens(pattern, txt):
        out = set()
        for m in pattern.findall(txt or ""):
            tok = (next((g for g in m if g), "") if isinstance(m, tuple) else m).lower()
            tok = tok.replace("on-top", "ontop").replace("_", "-")
            if tok:
                out.add(tok)
        return out

    sites_a, sites_b = _norm_tokens(_CONFIG_SITE_RE, text_a), _norm_tokens(_CONFIG_SITE_RE, text_b)
    if (sites_a or sites_b) and sites_a != sites_b:
        return True
    ori_a, ori_b = _norm_tokens(_CONFIG_ORIENT_RE, text_a), _norm_tokens(_CONFIG_ORIENT_RE, text_b)
    if (ori_a or ori_b) and ori_a != ori_b:
        return True
    files_a = {m.lower() for m in _ARTIFACT_FILENAME_RE.findall(text_a or "")}
    files_b = {m.lower() for m in _ARTIFACT_FILENAME_RE.findall(text_b or "")}
    if (files_a or files_b) and files_a != files_b:
        return True
    els_a = set(_ELEMENT_SYMBOL_RE.findall(text_a or ""))
    els_b = set(_ELEMENT_SYMBOL_RE.findall(text_b or ""))
    if (els_a or els_b) and els_a != els_b:
        return True
    return False
_ARTIFACT_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])([A-Za-z0-9][A-Za-z0-9_./-]*\.(?:pwi|pwo|xyz|traj))(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)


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
    compact_older: bool = False,
    recent_full_count: int = 12,
    older_step_chars: int = 180,
) -> str:
    """Render a list of :class:`myStep` objects as clean numbered lines for LLM prompts.

    When ``compact_older=True`` and ``len(steps) > recent_full_count + 2``,
    keeps the latest ``recent_full_count`` steps in full (up to ``max_step_chars``)
    while compacting older steps to concise 1-line summaries (and eliding the
    middle of very long histories > 28 steps) so multi-stage runs never saturate
    the LLM context window; authoritative state always remains in ``<CANVAS State>``
    and ``<Working Directory Files>``.
    """
    if not steps:
        return empty_label

    total = len(steps)
    def _render_one(idx: int, step: myStep, limit: Optional[int], one_line: bool = False) -> str:
        s_txt = str(step.step)
        if one_line:
            s_txt = " ".join(s_txt.split())
        if limit is not None and len(s_txt) > limit:
            omitted = len(s_txt) - limit
            s_txt = s_txt[:limit] + f"... [+{omitted} chars]"
        return f"{idx + 1}. [{step.agent}] {s_txt}"

    if not compact_older or total <= recent_full_count + 2:
        return "\n".join(_render_one(i, s, max_step_chars, one_line=False) for i, s in enumerate(steps))

    cutoff = total - recent_full_count
    older_indices = list(range(cutoff))
    rendered: List[str] = []
    if len(older_indices) > 16:
        head_idx = older_indices[:4]
        tail_idx = older_indices[-12:]
        omitted_count = len(older_indices) - len(head_idx) - len(tail_idx)
        for idx in head_idx:
            rendered.append(_render_one(idx, steps[idx], older_step_chars, one_line=True))
        rendered.append(
            f"... [{omitted_count} earlier completed steps compacted — "
            "authoritative artifacts & job lists are in <CANVAS State> and <Working Directory Files>] ..."
        )
        for idx in tail_idx:
            rendered.append(_render_one(idx, steps[idx], older_step_chars, one_line=True))
    else:
        for idx in older_indices:
            rendered.append(_render_one(idx, steps[idx], older_step_chars, one_line=True))

    for idx in range(cutoff, total):
        rendered.append(_render_one(idx, steps[idx], max_step_chars, one_line=False))
    return "\n".join(rendered)


_LATTICE_CONSTANT_TASK_RE = re.compile(
    r"\b(?:calculate|compute|find|determine|obtain|predict|optimize|optimise|equilibrium)\b"
    r"[^.\n]{0,60}\blatti[ce]*\s+(?:constants?|parameters?)\b"
    r"|\blatti[ce]*\s+(?:constants?|parameters?)\b[^.\n]{0,40}\b(?:calculation|via\s+dft|through\s+dft|with\s+dft)\b",
    re.IGNORECASE,
)
_OPTIMAL_CONVERGENCE_TASK_RE = re.compile(
    r"\b(?:optimal|appropriate|converged|best)\b[^.\n]{0,80}\b(?:kspacing|k-?points?|ecutwfc)\b"
    r"|\b(?:kspacing|ecutwfc)\b[^.\n]{0,60}\b(?:optimal|appropriate|converged)\b",
    re.IGNORECASE,
)
_ADSORPTION_ENERGY_TASK_RE = re.compile(
    r"\b(?:adsor[bp]tion|binding|chemisorption)\s+energ(?:y|ies)\b"
    r"|\b(?:prefer\w*|perfer\w*|favor\w*|favour\w*|stable|stability|optimal|best)\b"
    r"[^.\n]{0,80}\badsor[bp](?:tion|ate)\s+(?:site|config\w*|orientation|geometry)\b"
    r"|\badsor[bp]tion\s+(?:site|orientation)\b"
    r"[^.\n]{0,80}\b(?:prefer\w*|perfer\w*|favor\w*|favour\w*|stable|optimal|best)\b",
    re.IGNORECASE,
)
_BEEF_UNCERTAINTY_TASK_RE = re.compile(
    r"\b(?:beef(?:-vdw)?|bayesian\s+error|uncertaint(?:y|ies))\b",
    re.IGNORECASE,
)
_SCRIPT_GENERATION_RE = re.compile(
    r"\b(?:generate|write|create)\b[^.\n]{0,80}\b(?:input\s+script|input\s+file|script|\.pwi)\b",
    re.IGNORECASE,
)
_EXECUTION_OR_ANALYSIS_TASK_RE = re.compile(
    r"\b(?:run|submit|slurm|calculat\w*|comput\w*|converg\w*|eos|latti[ce]*\s+constant|"
    r"adsor[bp]tion|energ(?:y|ies)|find|determine|relax\w*|resolve|beef|uncertainty)\b",
    re.IGNORECASE,
)
_REDUNDANT_STRUCTURE_VERIFY_RE = re.compile(
    r"\b(?:verify|confirm|ensure|check|locate)\b[^.\n]{0,120}\b(?:structure|\.xyz|\.traj)\b"
    r"|\b(?:create|build|generate|init(?:ialize)?)\b[^.\n]{0,120}\b(?:initial|bulk|crystal|fcc|bcc|hcp)\b[^.\n]{0,80}\b(?:structure|\.xyz|\.traj)\b"
    r"|\b(?:create|build|generate)\b[^.\n]{0,120}\b(?:structure|\.xyz|\.traj)\b[^.\n]{0,60}\bif\s+not\s+already\b",
    re.IGNORECASE,
)
_REDUNDANT_INPUT_VERIFY_RE = re.compile(
    r"\b(?:verify|confirm|check|ensure)\b[^.\n]{0,120}\b(?:input\s+files?|ready\s+for\s+submission|\.pwi)\b",
    re.IGNORECASE,
)
_PWO_OUTPUT_VERIFY_RE = re.compile(
    r"\b(?:verify|confirm|check|ensure|inspect|read)\b[^.\n]{0,120}\b(?:output\s+files?|\.pwo|completed\s+successfully|energy\s+data)\b",
    re.IGNORECASE,
)
_PURE_FILE_VERIFY_RE = re.compile(
    r"^\s*(?:verify|confirm|check|ensure)\b[^\n]{0,160}\b(?:exist(?:s|ence)?|present|complete(?:d)?|generated|accessible|integrity|output\s+files?|\.pwo|adsorption_energ(?:y|ies)\.json|beef_analysis\.json|relaxation\s+output)\b"
    r"|^\s*(?:read_files|verify_energies|validate_output|analyze_convergence)\s*$",
    re.IGNORECASE,
)
_CONCRETE_DFT_ACTION_RE = re.compile(
    r"\b(?:calculate_formation_e|calculate_lc|get_kspacing_ecutwfc|analyze_beef_result|write_qe_script|add_myadsorbate|generate_myadsorbate|generate_convergence_test|generate_eos_test|find_pseudopotential|init_structure_data|generateSurface|submit_and_monitor|add_resource_suggestion|compute\s+the\s+adsorption|calculate\s+the\s+adsorption)\b",
    re.IGNORECASE,
)



_CONVERGENCE_DEBUG_TASK_RE = re.compile(
    r"(?:did\s+not\s+converge|not\s+converg\w*|convergence\s+(?:issue|problem|failure|error)|resolve\s+(?:the\s+)?convergence)",
    re.IGNORECASE,
)


def _is_convergence_debug_task(user_input: Optional[str]) -> bool:
    """Return True when the user asks to diagnose and fix an existing non-converging QE job."""
    return bool(user_input and _CONVERGENCE_DEBUG_TASK_RE.search(user_input))


def _has_converged_pwo_in_dir(working_dir: Optional[str]) -> bool:
    """Return True when at least one .pwo file in working_dir has JOB DONE + converged SCF."""
    if not working_dir or not os.path.isdir(working_dir):
        return False
    for fn in os.listdir(working_dir):
        if not fn.lower().endswith(".pwo"):
            continue
        try:
            with open(os.path.join(working_dir, fn), "r", encoding="utf-8", errors="ignore") as _fh:
                txt = _fh.read()
        except OSError:
            continue
        if "JOB DONE." in txt and "convergence has been achieved" in txt and "convergence NOT achieved" not in txt:
            return True
    return False


_NO_SUBMIT_RE = re.compile(
    r"\b(?:do\s+not|don't|without|never|skip)\s+(?:submit\w*|run\w*|execut\w*)\b"
    r"|\bno\s+slurm\b",
    re.IGNORECASE,
)


def _is_script_only_task(user_input: Optional[str]) -> bool:
    """Return True when the user asked only to generate input script(s) without running HPC jobs."""
    if not user_input:
        return False
    if _SCRIPT_GENERATION_RE.search(user_input) and _NO_SUBMIT_RE.search(user_input):
        if not (
            _LATTICE_CONSTANT_TASK_RE.search(user_input)
            or _OPTIMAL_CONVERGENCE_TASK_RE.search(user_input)
            or _ADSORPTION_ENERGY_TASK_RE.search(user_input)
            or _BEEF_UNCERTAINTY_TASK_RE.search(user_input)
            or _is_convergence_debug_task(user_input)
        ):
            return True
    return bool(
        _SCRIPT_GENERATION_RE.search(user_input)
        and not _EXECUTION_OR_ANALYSIS_TASK_RE.search(user_input)
    )



_MULTI_CRYSTAL_LINE_RE = re.compile(
    r"(?:^|\n)\s*([A-Z][a-z]?)\s*\(\s*(?i:bcc|fcc|hcp|sc|dia|diamond|bct|cubic)\s*\)(?:\s+([0-9]+(?:\.[0-9]+)?))?"
)


def _extract_requested_lattice_systems(user_input: Optional[str]) -> List[tuple]:
    """Extract requested ``(element, lattice, initial_a_str)`` tuples from multi-crystal prompts."""
    if not user_input:
        return []
    found: List[tuple] = []
    seen = set()
    for m in _MULTI_CRYSTAL_LINE_RE.finditer(user_input):
        el = m.group(1)
        if el not in _VALID_ELEMENT_SYMBOLS:
            continue
        m_lat = re.search(r"\(\s*(bcc|fcc|hcp|sc|dia|diamond|bct|cubic)\s*\)", m.group(0), re.IGNORECASE)
        if not m_lat:
            continue
        lat = m_lat.group(1).lower()
        if lat == "dia":
            lat = "diamond"
        a_val = m.group(2) or ""
        key = (el, lat)
        if key not in seen:
            seen.add(key)
            found.append((el, lat, a_val))
    return found


_EXPECTED_CUBIC_NAT = {
    "sc": 1, "bcc": 2, "fcc": 4, "diamond": 8,
    "hcp": 2, "bct": 2, "wurtzite": 4, "rocksalt": 8,
    "zincblende": 8, "cesiumchloride": 2, "fluorite": 12,
}


def _get_completed_lattice_elements(
    working_dir: Optional[str],
    expected_lattices: Optional[dict] = None,
) -> Set[str]:
    """Return set of normalized element symbols properly recorded in ``lattice_constant.json``.

    When ``expected_lattices`` maps ``element -> lattice`` (e.g. ``{"Ca": "fcc"}``),
    verifies that the recorded formula atom count matches the conventional cubic cell
    for that lattice (``bcc`` -> 2, ``fcc`` -> 4, ``diamond`` -> 8) so a wrong-lattice
    entry (e.g. ``Ca2`` instead of ``Ca4``) cannot falsely count as completed.
    """
    completed: Set[str] = set()
    if not working_dir:
        return completed
    lc_path = os.path.join(working_dir, "lattice_constant.json")
    if not os.path.isfile(lc_path):
        return completed
    try:
        with open(lc_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            for formula_key in data.keys():
                m_el = re.match(r"^([A-Z][a-z]?)([0-9]*)$", str(formula_key).strip())
                if not m_el:
                    continue
                el = m_el.group(1)
                nat = int(m_el.group(2)) if m_el.group(2) else 1
                if expected_lattices and el in expected_lattices:
                    exp_nat = _EXPECTED_CUBIC_NAT.get(expected_lattices[el])
                    if exp_nat is not None and nat != exp_nat:
                        continue
                completed.add(el)
    except Exception:
        pass
    return completed


_MULTI_SPECIES_SLAB_RE = re.compile(
    r"\b(?:multi-?element|multi-?species|alloy|oxide|nitride|carbide|sulfide|chalcogenide|perovskite|"
    r"provided\s+in\s+the\s+working\s+directory|existing\s+slab)\b",
    re.IGNORECASE,
)


def _is_multi_species_or_prebuilt_slab_task(user_input: Optional[str], working_dir: Optional[str]) -> bool:
    """Return True if the adsorption task targets a multi-species compound/alloy/oxide or pre-provided slab."""
    if user_input and _MULTI_SPECIES_SLAB_RE.search(user_input):
        return True
    if working_dir and os.path.isdir(working_dir):
        # Physically detect an existing clean slab with >= 2 chemical species (e.g. clean_slab_relax.pwi)
        for fn in os.listdir(working_dir):
            if "clean" in fn.lower() and fn.lower().endswith(".pwi"):
                fpath = os.path.join(working_dir, fn)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                        m_ntyp = re.search(r"\bntyp\s*=\s*(\d+)", fh.read(), re.IGNORECASE)
                    if m_ntyp and int(m_ntyp.group(1)) >= 2:
                        return True
                except OSError:
                    pass
    return False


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
    finished_jobs: Optional[List[str]] = None,
    last_dispatched: Optional[tuple] = None,
    last_past_step: Optional[str] = None,
) -> None:
    """Validate a parsed flat :class:`Act` or :class:`FinalAct` decision.

    Checks required fields for ``"plan"``, ``"read_files"``, and ``"response"``.
    When ``action_type == "plan"``, blocks non-descriptive steps, lattice-type
    mismatches or already-completed crystals in multi-crystal runs, duplicate
    consecutive step loops, idle ``HPC_Agent`` delegations, verification-only
    stub steps, and redundant structure/surface re-creation.

    When ``action_type == "response"`` and ``working_dir`` is provided:
    * Rejects finishing while ``ready_to_run_job_list`` still has unexecuted jobs.
    * Rejects finishing a convergence-debug task without a converged ``.pwo``
      (``JOB DONE.`` + ``convergence has been achieved``) on disk.
    * Rejects finishing an adsorption task without ``adsorption_energy(ies).json``,
      bulk ``lattice_constant.json`` (first-principles ``a_DFT``), consistent
      cutoffs, and all requested site/orientation configurations (e.g. 6 configs
      for ``fcc``/``ontop`` × ``0/90/180``).
    * Rejects finishing a lattice-constant task without ``lattice_constant.json``
      (all requested crystals in multi-crystal prompts) or a completed ``vc-relax``.
    * Rejects finishing an optimal convergence-parameter selection task without
      ``convergence_test.csv``, or a BEEF-vdW uncertainty task without
      ``beef_analysis.json``.
    * Scans ``response_text`` for artifact filenames (``.pwi``, ``.pwo``,
      ``.xyz``, ``.traj``) and rejects both hallucinated non-existent files and
      uninspected ``.pwi``/``.pwo`` files.

    Raises:
        ValueError: On missing fields, pending unexecuted jobs, missing required
            deliverables, hallucinated filenames, or uninspected files.
    """
    action_type = getattr(output, "action_type", None)
    if action_type == "plan":
        steps = getattr(output, "steps", None)
        if not steps:
            raise ValueError("action_type='plan' requires a non-empty 'steps' list.")
        short_steps = [s.step for s in steps if len(str(getattr(s, "step", "") or "").strip()) < 5]
        if short_steps:
            raise ValueError(
                f"action_type='plan' contains non-descriptive step(s) {short_steps}. "
                "Write a clear, actionable English description for every step (not bare numbers like '1')."
            )
        first_step_text = str(getattr(steps[0], "step", "") or "").strip()
        first_step_agent = getattr(steps[0], "agent", None)
        if user_input and first_step_agent == "DFT_Agent":
            _req_lat_list = _extract_requested_lattice_systems(user_input)
            if len(_req_lat_list) > 1:
                _req_lat_map = {el: (lat, a_v) for el, lat, a_v in _req_lat_list}
                _mentioned_els = [
                    el for el in _req_lat_map.keys()
                    if re.search(rf"\b{re.escape(el)}(?:\b|[-_](?:bcc|fcc|hcp|sc|dia|diamond))", first_step_text)
                ]
                if len(_mentioned_els) == 1:
                    _el = _mentioned_els[0]
                    _exp_lat, _exp_a = _req_lat_map[_el]
                    if working_dir:
                        _done_map_els = _get_completed_lattice_elements(working_dir, {e: l for e, l, _ in _req_lat_list})
                        _rem_sys = [s for s in _req_lat_list if s[0] not in _done_map_els]
                        if _el in _done_map_els and _rem_sys:
                            _nxt_el, _nxt_lat, _nxt_a = _rem_sys[0]
                            raise ValueError(
                                f"Already-completed crystal rejected: '{_el}' is ALREADY computed and recorded in "
                                f"lattice_constant.json ({len(_done_map_els)}/{len(_req_lat_list)} done). Do NOT re-compute '{_el}'! "
                                f"Start the NEXT remaining crystal instead: {_nxt_el} ({_nxt_lat}"
                                + (f", initial a={_nxt_a} A" if _nxt_a else "")
                                + f") — call init_structure_data('{_nxt_el}', '{_nxt_lat}', {_nxt_a or 4.0})."
                            )
                    _wrong_lats = [
                        wl for wl in ("bcc", "fcc", "diamond", "hcp", "sc", "bct")
                        if wl != _exp_lat and re.search(rf"(?:\b|[-_]){wl}(?:\b|[-_.])", first_step_text, re.IGNORECASE)
                    ]
                    if _wrong_lats and not re.search(rf"(?:\b|[-_]){_exp_lat}(?:\b|[-_.])", first_step_text, re.IGNORECASE):
                        raise ValueError(
                            f"Lattice-type mismatch rejected: the user requested {_el} ({_exp_lat}"
                            + (f", initial a={_exp_a} A" if _exp_a else "")
                            + f"), NOT {_wrong_lats[0]}! Rewrite steps[0] to use lattice='{_exp_lat}' "
                            f"(filename '{_el}-{_exp_lat}.xyz') instead of {_wrong_lats[0]}."
                        )
        if last_dispatched and last_past_step is not None:
            prev_agent, prev_step_text = last_dispatched
            prev_reply_lower = str(last_past_step).lower()
            prev_failed = (
                "job failed:" in prev_reply_lower
                or "cannot complete" in prev_reply_lower
                or "system verification warning" in prev_reply_lower
            )
            if (
                not prev_failed
                and first_step_agent == prev_agent
                and not (first_step_agent == "HPC_Agent" and pending_jobs)
                and _step_word_jaccard(first_step_text, prev_step_text) >= 0.72
                and not _steps_differ_in_config_target(first_step_text, prev_step_text)
            ):
                raise ValueError(
                    f"Duplicate-step loop rejected: you JUST assigned this same step to {first_step_agent} "
                    "on the previous turn and it already succeeded (see the latest entry in Past Steps). "
                    "Do NOT repeat completed steps — advance directly to the NEXT unexecuted step "
                    "(e.g., call generate_convergence_test on the existing template .pwi, submit pending jobs via "
                    "HPC_Agent, call get_kspacing_ecutwfc, generate_eos_test, calculate_lc, add_myAdsorbate, or calculate_formation_E)."
                )
        if first_step_agent == "HPC_Agent" and not pending_jobs and (
            finished_jobs or _PWO_OUTPUT_VERIFY_RE.search(first_step_text)
        ):
            raise ValueError(
                "Invalid HPC_Agent delegation: CANVAS 'ready_to_run_job_list' is EMPTY "
                "(all submitted jobs are already in 'finished_job_list' with completed .pwo outputs on disk), "
                "and HPC_Agent has no tool to read .pwo files or perform DFT analysis. "
                "Assign DFT_Agent directly to the next analysis/input-generation step "
                "(e.g., get_kspacing_ecutwfc, generate_eos_test, calculate_lc, calculate_formation_E) "
                "or use action_type='read_files' yourself."
            )
        if (
            _is_convergence_debug_task(user_input)
            and first_step_agent == "DFT_Agent"
            and re.search(r"^\s*(?:read|inspect|examine|check|open|review)\b[^\n]{0,120}\.(?:pwi|pwo)\b", first_step_text, re.IGNORECASE)
            and not _CONCRETE_DFT_ACTION_RE.search(first_step_text)
            and "get_convergence_suggestions" not in first_step_text.lower()
        ):
            raise ValueError(
                "DFT_Agent has NO general file-reading tool (read_energy_from_output only works on CANVAS finished_job_list!). "
                "Read the .pwi/.pwo file YOURSELF via action_type='read_files', OR assign DFT_Agent to call "
                "get_convergence_suggestions(filename='<file>.pwi', question='Why did this job not converge?') "
                "or write_QE_script_w_ASE(..., inputAtomsDir='<failed>.pwi', occupations='smearing', "
                "smearing='methfessel-paxton', degauss=0.02, electron_maxstep=150, ready_to_run_job=True)."
            )
        if (
            _PURE_FILE_VERIFY_RE.search(first_step_text)
            and not _CONCRETE_DFT_ACTION_RE.search(first_step_text)
        ):
            if pending_jobs:
                raise ValueError(
                    f"Invalid verification-only delegation to {first_step_agent}: CANVAS['ready_to_run_job_list'] "
                    f"ALREADY has {len(pending_jobs)} unexecuted job(s) ready to run ({list(pending_jobs)[:6]}). "
                    "Do NOT verify files with DFT_Agent — set steps[0] to agent='HPC_Agent' to submit and monitor "
                    "all pending jobs in ready_to_run_job_list NOW!"
                )
            raise ValueError(
                f"Invalid verification-only delegation to {first_step_agent}: '<Working Directory Files>' "
                "and '<CANVAS State>' ALREADY list every file on disk and every finished job. "
                "Workers have NO file-existence verification tool. Do NOT assign steps starting with "
                "'Verify/Check/Confirm existence of ...' or bare tool-stub names. Instead, either use "
                "action_type='read_files' yourself to inspect existing JSON/output files, or assign "
                "DFT_Agent a concrete calculation/creation tool directly (e.g., call calculate_lc on "
                "completed EOS job indices, get_kspacing_ecutwfc, generate_eos_test, init_structure_data, "
                "calculate_formation_E, add_myAdsorbate + write_QE_script_w_ASE, or analyze_BEEF_result)."
            )
        if (
            pending_jobs
            and _REDUNDANT_INPUT_VERIFY_RE.search(first_step_text)
            and not re.search(r"\b(?:submit|run|execute|monitor)\b", first_step_text, re.IGNORECASE)
        ):
            raise ValueError(
                f"Do NOT verify input files: {len(pending_jobs)} pending job(s) are ALREADY in "
                "CANVAS['ready_to_run_job_list']. Make steps[0] assign HPC_Agent directly to "
                "'Submit and monitor all pending jobs in ready_to_run_job_list via SLURM'."
            )
        if working_dir and os.path.isdir(working_dir):
            existing_structs = []
            for _root, _dirs, _files in os.walk(working_dir):
                _dirs[:] = sorted(d for d in _dirs if not d.startswith(".") and d != "out")
                for _fn in sorted(_files):
                    if _fn.lower().endswith((".xyz", ".traj")):
                        existing_structs.append(os.path.relpath(os.path.join(_root, _fn), working_dir))
            existing_structs.sort()
            existing_surface_structs = [
                f for f in existing_structs
                if "substrate" in f.lower() or "surface" in f.lower() or "slab" in f.lower()
            ]
            _surf_facet_m = re.search(r"\b([A-Z][a-z]?)\s*\(\s*(\d{3,4})\s*\)", first_step_text)
            _creating_distinct_surface = False
            if _surf_facet_m:
                _req_surf_el = _surf_facet_m.group(1).lower()
                _req_surf_fac = _surf_facet_m.group(2)
                if not any(
                    (_req_surf_el in f.lower() and _req_surf_fac in f.lower())
                    for f in existing_surface_structs
                ):
                    _creating_distinct_surface = True
            if (
                existing_surface_structs
                and not _creating_distinct_surface
                and re.search(
                    r"\b(?:create|build|generate|init(?:ialize)?|verify|confirm|ensure|check|locate)\b[^.\n]{0,120}\b(?:surface|slab|supercell|substrate)\b",
                    first_step_text,
                    re.IGNORECASE,
                )
                and not re.search(r"\b(?:pseudopotential|submit|pwi|pwo|adsorbate|adsorb|adsorption|molecule|convergence|eos|relax|ontop|on-top|bridge|hcp|sites?|rotat\w*|orient\w*|config\w*|place\w*|combine\w*|add_myadsorbate|co|up|down|upright|inverted|angle|deg)\b", first_step_text, re.IGNORECASE)
            ):
                raise ValueError(
                    f"Redundant surface-creation step rejected: surface structure file(s) {existing_surface_structs} "
                    "ALREADY exist in the working directory and on CANVAS. Do NOT re-create or rename the surface; "
                    f"use the exact existing path ({existing_surface_structs[0]}) and proceed directly to the next "
                    "unexecuted step (e.g., find pseudopotential or generate .pwi inputs)."
                )
            _existing_stems_lower = {
                os.path.splitext(os.path.basename(f))[0].lower()
                for f in existing_structs
            }
            _existing_el_prefixes = {
                re.split(r"[-_.]", os.path.basename(f))[0]
                for f in existing_structs
            }
            _step_els = set(_ELEMENT_SYMBOL_RE.findall(first_step_text))
            _step_lat_m = re.search(r"\b(bcc|fcc|diamond|hcp|sc|bct)\b", first_step_text, re.IGNORECASE)
            _creating_new_lattice = False
            if _step_lat_m and len(_step_els) == 1:
                _el_only = next(iter(_step_els))
                _expected_stem = f"{_el_only}-{_step_lat_m.group(1).lower()}".lower()
                if _expected_stem not in _existing_stems_lower:
                    _creating_new_lattice = True
            _creating_new_element = bool(_step_els - _existing_el_prefixes) or _creating_new_lattice
            _is_multi_crystal_task = len(_extract_requested_lattice_systems(user_input)) > 1
            if (
                existing_structs
                and not _is_multi_crystal_task
                and not _creating_new_element
                and _REDUNDANT_STRUCTURE_VERIFY_RE.search(first_step_text)
                and not re.search(r"\b(?:pseudopotential|submit|pwi|pwo|adsorbate|surface|slab|supercell|eos|molecule|convergence|template|script|input|kspacing|ecutwfc|calculate_lc|get_kspacing|relax|scf|ensemble)\b", first_step_text, re.IGNORECASE)
            ):
                raise ValueError(
                    f"Redundant structure-verification step rejected: structure file(s) {existing_structs} "
                    "ALREADY exist in the working directory and on CANVAS. Do NOT add a step to verify/confirm/ensure "
                    f"or re-create the structure file; use the existing structure filename (e.g., {existing_structs[-1]}) and proceed directly "
                    "to the next unexecuted step (e.g., find pseudopotential or generate .pwi inputs)."
                )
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
            if user_input and _is_convergence_debug_task(user_input):
                if not _has_converged_pwo_in_dir(working_dir):
                    raise ValueError(
                        "Convergence-debug grounding error: no converged .pwo output (JOB DONE. + "
                        "convergence has been achieved) exists in the working directory yet! "
                        "You MUST diagnose the failure (read_files / get_convergence_suggestions), "
                        "rewrite a fixed .pwi via DFT_Agent (write_QE_script_w_ASE with ready_to_run_job=True), "
                        "and run it to verified SCF convergence via HPC_Agent before returning action_type='response'."
                    )
            if user_input and not _is_convergence_debug_task(user_input) and re.search(r"\badsor[bp]", user_input, re.IGNORECASE):
                has_ads_json = (
                    os.path.isfile(os.path.join(working_dir, "adsorption_energy.json"))
                    or os.path.isfile(os.path.join(working_dir, "adsorption_energies.json"))
                )
                if not has_ads_json:
                    raise ValueError(
                        "Grounding error: the user requested an adsorption calculation, but neither "
                        "'adsorption_energy.json' nor 'adsorption_energies.json' exists in the working "
                        "directory yet. You MUST complete the required relaxations and call "
                        "calculate_formation_E (via DFT_Agent) before returning action_type='response'."
                    )
                # First-principles accuracy gate: ensure elemental adsorption slabs used DFT-computed
                # bulk a_DFT (skip when studying a multi-species alloy/oxide/compound slab or pre-provided slab).
                _is_prebuilt_multi_slab = _is_multi_species_or_prebuilt_slab_task(user_input, working_dir)
                if not _is_prebuilt_multi_slab and not os.path.isfile(os.path.join(working_dir, "lattice_constant.json")):
                    raise ValueError(
                        "First-principles self-consistency error: 'lattice_constant.json' is missing, "
                        "meaning the substrate slab was NOT built from a DFT-computed equilibrium bulk lattice constant a_DFT! "
                        "Compute the substrate bulk equilibrium lattice constant via EOS first, rebuild the surface with a_DFT, "
                        "and relax the adsorption configurations so there is zero artificial lattice strain."
                    )
                if re.search(r"\bfcc\b", user_input, re.IGNORECASE) and re.search(r"\bon[-\s]?top\b", user_input, re.IGNORECASE):
                    multi_json_path = os.path.join(working_dir, "adsorption_energies.json")
                    if os.path.isfile(multi_json_path):
                        try:
                            with open(multi_json_path, "r", encoding="utf-8") as _mjf:
                                ads_data = json.load(_mjf)
                            configs = ads_data.get("configurations") or []
                            inconsistent = [c.get("system_output") for c in configs if c.get("cutoffs_consistent") is False]
                            if inconsistent:
                                raise ValueError(
                                    f"Scientific consistency error: adsorption_energies.json contains configuration(s) "
                                    f"with inconsistent ecutwfc/ecutrho cutoffs ({inconsistent}). Re-run relaxations with identical cutoffs."
                                )
                            sys_names = [str(c.get("system_output", "")).lower() for c in configs]
                            has_fcc = any("fcc" in n for n in sys_names)
                            has_ontop = any("ontop" in n or "on_top" in n or "on-top" in n for n in sys_names)
                            missing_sites = []
                            if not has_fcc:
                                missing_sites.append("fcc")
                            if not has_ontop:
                                missing_sites.append("ontop")
                            if missing_sites:
                                existing_pwos = sorted(
                                    fn for fn in os.listdir(working_dir)
                                    if fn.lower().endswith(".pwo") and any(s in fn.lower() for s in missing_sites)
                                )
                                hint = (
                                    f" Converged .pwo file(s) already on disk for {missing_sites}: {existing_pwos} — "
                                    "assign DFT_Agent to call calculate_formation_E on them directly!"
                                    if existing_pwos
                                    else f" Assign DFT_Agent to create and relax the missing {missing_sites} configuration(s) via add_myAdsorbate -> write_QE_script_w_ASE -> HPC_Agent -> calculate_formation_E."
                                )
                                raise ValueError(
                                    f"Grounding error: the user requested comparing both 'fcc' and 'ontop' adsorption sites, "
                                    f"but 'adsorption_energies.json' currently has {len(configs)} entry/entries ({sys_names}) "
                                    f"and is MISSING site(s) {missing_sites}.{hint}"
                                )
                            # When orientations 0, 90, 180 are explicitly requested for both fcc and ontop,
                            # verify all 6 site x orientation configurations were evaluated.
                            asks_0_90_180 = (
                                bool(re.search(r"\b0\b", user_input))
                                and bool(re.search(r"\b90\b", user_input))
                                and bool(re.search(r"\b180\b", user_input))
                            )
                            if asks_0_90_180:
                                missing_cfgs = []
                                for site_lbl in ("fcc", "ontop"):
                                    for ang in ("0", "90", "180"):
                                        pat = re.compile(
                                            rf"(?:{site_lbl}|on[_-]?top)" if site_lbl == "ontop" else r"fcc"
                                        )
                                        ang_pat = re.compile(rf"(?:^|[_-]){ang}(?:deg)?(?:[_.-]|$)")
                                        if not any(pat.search(n) and ang_pat.search(n) for n in sys_names):
                                            missing_cfgs.append(f"{site_lbl}_{ang}deg")
                                if missing_cfgs:
                                    raise ValueError(
                                        f"Completeness error: user requested orientations (0, 90, 180) at both fcc and ontop, "
                                        f"but 'adsorption_energies.json' is missing {missing_cfgs} (present: {sys_names}). "
                                        f"Generate, relax, and evaluate the missing configuration(s) via add_myAdsorbate -> "
                                        f"write_QE_script_w_ASE -> HPC_Agent -> calculate_formation_E before finishing."
                                    )
                        except ValueError:
                            raise
                        except Exception:
                            pass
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
                req_systems = _extract_requested_lattice_systems(user_input)
                if len(req_systems) > 1:
                    done_els = _get_completed_lattice_elements(working_dir, {e: l for e, l, _ in req_systems})
                    missing_sys = [s for s in req_systems if s[0] not in done_els]
                    if missing_sys:
                        nxt = missing_sys[0]
                        nxt_desc = f"{nxt[0]} ({nxt[1]}" + (f", initial a={nxt[2]} A)" if nxt[2] else ")")
                        miss_preview = ", ".join(f"{e}({l})" for e, l, _ in missing_sys[:10])
                        if len(missing_sys) > 10:
                            miss_preview += f", ... (+{len(missing_sys) - 10} more)"
                        raise ValueError(
                            f"Multi-crystal completeness error: the user requested {len(req_systems)} crystal systems, "
                            f"but 'lattice_constant.json' currently has ONLY {len(req_systems) - len(missing_sys)}/{len(req_systems)} "
                            f"completed ({sorted(done_els)}). Missing {len(missing_sys)} crystal(s): [{miss_preview}]. "
                            f"You MUST NOT return action_type='response' until ALL {len(req_systems)} crystals are calculated! "
                            f"Choose action_type='plan' and start the NEXT missing crystal: {nxt_desc} "
                            "(init_structure_data -> find_pseudopotential -> write_QE_script_w_ASE -> "
                            "generate_convergence_test -> HPC_Agent -> get_kspacing_ecutwfc -> "
                            "generate_eos_test -> HPC_Agent -> calculate_lc)."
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
            if user_input and not _is_convergence_debug_task(user_input) and _ADSORPTION_ENERGY_TASK_RE.search(user_input):
                ads_json_path = os.path.join(working_dir, "adsorption_energy.json")
                if not os.path.isfile(ads_json_path):
                    raise ValueError(
                        "Grounding error: the user requested an adsorption energy calculation, "
                        "but 'adsorption_energy.json' (produced by DFT_Agent's calculate_formation_E tool) "
                        "does not exist in the working directory. Do NOT compute E_ads manually from raw "
                        ".pwo files. Choose action_type='plan' and assign DFT_Agent to call "
                        "calculate_formation_E on the converged slab, adsorbate, and slab+adsorbate jobs first."
                    )
            if user_input and _BEEF_UNCERTAINTY_TASK_RE.search(user_input):
                beef_json_path = os.path.join(working_dir, "beef_analysis.json")
                if not os.path.isfile(beef_json_path):
                    raise ValueError(
                        "Grounding error: the user requested BEEF-vdW uncertainty analysis, "
                        "but 'beef_analysis.json' (produced by DFT_Agent's analyze_BEEF_result tool) "
                        "does not exist in the working directory yet. You MUST run the 4 BEEF-vdW "
                        "calculation='ensemble' jobs (relaxed clean slab, relaxed adsorbate, most favorable "
                        "relaxed fcc, most favorable relaxed ontop) via HPC_Agent and then call "
                        "analyze_BEEF_result via DFT_Agent before returning action_type='response'."
                    )
            mentioned = _ARTIFACT_FILENAME_RE.findall(response_text)
            missing = []
            uninspected = []
            seen_basenames = {os.path.basename(f) for f in (seen_files or set())}
            walk_rel_lower = set()
            walk_base_lower = set()
            for _r, _ds, _fs in os.walk(working_dir):
                _ds[:] = [d for d in _ds if not d.startswith(".") and d not in {"out", "__pycache__"}]
                for _fn in _fs:
                    _rel = os.path.relpath(os.path.join(_r, _fn), working_dir).replace("\\", "/").lower()
                    walk_rel_lower.add(_rel)
                    walk_base_lower.add(_fn.lower())
            for raw_name in mentioned:
                norm_name = raw_name.lstrip("./").replace("\\", "/")
                base_name = os.path.basename(norm_name)
                exists_any = (
                    os.path.isfile(os.path.join(working_dir, norm_name))
                    or os.path.isfile(os.path.join(working_dir, base_name))
                    or norm_name.lower() in walk_rel_lower
                    or base_name.lower() in walk_base_lower
                )
                if not exists_any:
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



_HEAVY_DFT_ACTION_RE = re.compile(
    r"\b(?:convergence|eos|equation[- ]of[- ]state|surface|slab|adsorb|write_qe|generate_convergence|generate_eos|calculate_lc|calculate_formation|get_kspacing|analyze_beef|beef|relax|scf|\.pwi)\b",
    re.IGNORECASE,
)


def _canvas_has_pseudo_for_element(canvas_dict: Optional[dict], element: str) -> bool:
    """Return True if a ``.UPF`` pseudopotential for ``element`` is already recorded on CANVAS."""
    if not canvas_dict or not element:
        return False
    el_low = element.lower()
    upf_pat = re.compile(rf"(?:^|[^a-z0-9]){re.escape(el_low)}[_.-][a-z0-9_.-]*\.upf\b", re.IGNORECASE)
    for k, v in canvas_dict.items():
        ks = str(k or "")
        if ks.lower() == f"pseudopotential_{el_low}" and isinstance(v, str) and v.lower().endswith(".upf"):
            return True
        if upf_pat.search(ks):
            return True
        if isinstance(v, str) and upf_pat.search(v):
            return True
    return False


def _canvas_has_valid_structure_for_element(
    canvas_dict: Optional[dict],
    working_dir: Optional[str],
    element: str,
    lattice: Optional[str] = None,
) -> bool:
    """Return True if an ``.xyz`` structure for ``element`` (matching expected cubic atom count) exists on CANVAS and disk."""
    if not canvas_dict or not working_dir or not element:
        return False
    el_low = element.lower()
    expected_nat = _EXPECTED_CUBIC_NAT.get((lattice or "").lower())
    for k, v in canvas_dict.items():
        if not isinstance(v, str) or not v.lower().endswith(".xyz"):
            continue
        base = os.path.basename(v)
        if not re.match(rf"^{re.escape(el_low)}[-_.]", base, re.IGNORECASE):
            continue
        if lattice and lattice.lower() not in base.lower() and lattice.lower() not in str(k).lower():
            # Only require lattice substring if filename explicitly encodes another lattice
            if any(other in base.lower() for other in ("bcc", "fcc", "dia", "diamond", "hcp", "bct", "sc")):
                continue
        fpath = v if os.path.isabs(v) else os.path.join(working_dir, v)
        if not os.path.isfile(fpath):
            continue
        if expected_nat is not None:
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as _xf:
                    first_line = _xf.readline().strip()
                if int(first_line) != expected_nat:
                    continue
            except (OSError, ValueError):
                continue
        return True
    return False


def _is_satisfied_prereq_step(
    st_txt: str,
    st_ag: Optional[str],
    user_input: Optional[str],
    working_dir: Optional[str],
    canvas_dict: Optional[dict],
) -> bool:
    """Return True if a leading DFT_Agent prerequisite step is already satisfied on CANVAS/disk."""
    if st_ag != "DFT_Agent" or not st_txt:
        return False
    if _HEAVY_DFT_ACTION_RE.search(st_txt):
        return False
    requested = _extract_requested_lattice_systems(user_input)
    if not requested:
        return False
    mentioned = []
    for el, lat, _ in requested:
        flags = 0 if len(el) == 1 else re.IGNORECASE
        if re.search(rf"\b{re.escape(el)}\b", st_txt, flags):
            mentioned.append((el, lat))
    if not mentioned:
        return False
    # 1) Already-completed crystal in lattice_constant.json (multi-crystal resume)
    if len(requested) >= 2 and working_dir:
        completed = _get_completed_lattice_elements(working_dir, {e: l for e, l, _ in requested})
        if all(el in completed for el, _ in mentioned):
            return True
    # 2) Initial bulk structure already created on CANVAS + disk with matching atom count
    if re.search(r"\b(?:create|build|initialize|init_structure_data|generate|verify|check|confirm)\b[^\n]{0,90}\b(?:initial\b|structure|crystal|bulk|\.xyz)\b", st_txt, re.IGNORECASE):
        if all(_canvas_has_valid_structure_for_element(canvas_dict, working_dir, el, lat) for el, lat in mentioned):
            return True
    # 3) Pseudopotential already found and recorded on CANVAS
    if re.search(r"\b(?:find|search|identify|locate|fetch|get|confirm|check|verify|register|find_pseudopotential)\b[^\n]{0,100}\bpseudopotential", st_txt, re.IGNORECASE):
        if all(_canvas_has_pseudo_for_element(canvas_dict, el) for el, _ in mentioned):
            return True
    return False


def _sanitize_supervisor_plan(
    output,
    user_input: Optional[str] = None,
    pending_jobs: Optional[List[str]] = None,
    last_dispatched: Optional[tuple] = None,
    last_past_step: Optional[str] = None,
    working_dir: Optional[str] = None,
    canvas_dict: Optional[dict] = None,
) -> None:
    """Auto-advance past redundant leading Verify/Read-file/Duplicate/Satisfied-Prereq steps when a multi-step plan follows."""
    if getattr(output, "action_type", None) != "plan":
        return
    steps = getattr(output, "steps", None)
    if not steps or len(steps) < 2:
        return
    prev_failed = False
    if last_past_step is not None:
        pl = str(last_past_step).lower()
        prev_failed = ("job failed:" in pl or "cannot complete" in pl or "system verification warning" in pl)
    dropped = []
    while len(steps) > 1:
        st_txt = str(getattr(steps[0], "step", "") or "").strip()
        st_ag = getattr(steps[0], "agent", None)
        is_verify_stub = bool(
            (_PURE_FILE_VERIFY_RE.search(st_txt) or re.search(r"^\s*(?:check|verify|inspect|confirm)\s+the\s+canvas\b", st_txt, re.IGNORECASE))
            and not _CONCRETE_DFT_ACTION_RE.search(st_txt)
        )
        is_dft_read_stub = bool(
            _is_convergence_debug_task(user_input)
            and st_ag == "DFT_Agent"
            and re.search(r"^\s*(?:read|inspect|examine|check|open|review)\b[^\n]{0,120}\.(?:pwi|pwo)\b", st_txt, re.IGNORECASE)
            and not _CONCRETE_DFT_ACTION_RE.search(st_txt)
            and "get_convergence_suggestions" not in st_txt.lower()
        )
        is_done_dup = bool(
            last_dispatched
            and not prev_failed
            and st_ag == last_dispatched[0]
            and not (st_ag == "HPC_Agent" and pending_jobs)
            and _step_word_jaccard(st_txt, last_dispatched[1]) >= 0.72
            and not _steps_differ_in_config_target(st_txt, last_dispatched[1])
        )
        is_satisfied_prereq = _is_satisfied_prereq_step(
            st_txt, st_ag, user_input=user_input, working_dir=working_dir, canvas_dict=canvas_dict
        )
        if is_verify_stub or is_dft_read_stub or is_done_dup or is_satisfied_prereq:
            dropped.append(st_txt[:90])
            steps.pop(0)
        else:
            break
    if dropped:
        print(f"[Supervisor Auto-Advance] Dropped {len(dropped)} redundant leading step(s) {dropped}; advancing to: {steps[0].step[:120]}")


def _invoke_supervisor_with_retry(
    active_chain,
    invoke_input: dict,
    name: str,
    working_dir: Optional[str] = None,
    seen_files: Optional[Set[str]] = None,
    allow_read_files: bool = True,
    user_input: Optional[str] = None,
    pending_jobs: Optional[List[str]] = None,
    finished_jobs: Optional[List[str]] = None,
    last_dispatched: Optional[tuple] = None,
    last_past_step: Optional[str] = None,
):
    """Invoke ``active_chain`` with bounded retries on schema/grounding validation errors."""
    last_error = None
    current_input = dict(invoke_input)
    max_attempts = MAX_SUPERVISOR_SCHEMA_RETRIES + 1

    for attempt in range(max_attempts):
        try:
            result = active_chain.invoke(current_input)
            output = _extract_supervisor_output(result, name=name)
            _sanitize_supervisor_plan(
                output,
                user_input=user_input,
                pending_jobs=pending_jobs,
                last_dispatched=last_dispatched,
                last_past_step=last_past_step,
                working_dir=working_dir,
                canvas_dict=CANVAS.canvas,
            )
            _validate_supervisor_action(
                output,
                working_dir=working_dir,
                seen_files=seen_files,
                allow_read_files=allow_read_files,
                user_input=user_input,
                pending_jobs=pending_jobs,
                finished_jobs=finished_jobs,
                last_dispatched=last_dispatched,
                last_past_step=last_past_step,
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
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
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
                    f"({type(exc).__name__}: {str(exc)[:600]}). Return a concise, non-repetitive flat JSON object "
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
    def _read_sup_status_flag() -> str:
        try:
            with open(f"{var.my_WORKING_DIRECTORY}/status.txt", "r", encoding="utf-8") as f:
                return f.read().strip().lower()
        except OSError:
            return "run"

    status = _read_sup_status_flag()
    while status == "stop":
        print(f"Calculation pause, supervisor is waiting. cwd: {var.my_WORKING_DIRECTORY}")
        time.sleep(5)
        status = _read_sup_status_flag()

    print("supervisor is processing!!!!!")
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
            f.write("supervisor is processing!!!!!\n")

    print(state)
    if var.my_SAVE_DIALOGUE:
        with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
            f.write(str(state))
            f.write("\n")

    canvas_state = CANVAS.snapshot()
    raw_pending_jobs = list(CANVAS.canvas.get("ready_to_run_job_list") or [])
    pending_jobs = [] if _is_script_only_task(state.get("input")) else raw_pending_jobs
    user_in_live = state.get("input") or ""
    if _is_convergence_debug_task(user_in_live) and not _has_converged_pwo_in_dir(var.my_WORKING_DIRECTORY):
        canvas_state += (
            "\n[CONVERGENCE DEBUG WORKFLOW: (1) Inspect the failed .pwi and .pwo YOURSELF using action_type='read_files' "
            "(NEVER assign DFT_Agent to read raw files!). (2) Optionally call DFT_Agent's get_convergence_suggestions(filename='<file>.pwi', question='Why did it not converge?'). "
            "(3) Assign DFT_Agent to rewrite a fixed input via write_QE_script_w_ASE(listofElements=[...], ppfiles=[...], "
            "filename='<stem>_fixed.pwi', inputAtomsDir='<failed>.pwi', calculation='scf', ecutwfc=<same>, kspacing=<same>, "
            "occupations='smearing', smearing='methfessel-paxton', degauss=0.02, electron_maxstep=150, ready_to_run_job=True) — "
            "write_QE_script_w_ASE automatically sets local-TF mixing & mixing_beta=0.3 for metallic slabs! "
            "NEVER pass invalid QE parameters like gpu=false or mixing_mode='rmm-diis'! "
            "(4) Submit via HPC_Agent, then inspect the converged .pwo via action_type='read_files' before FINISH.]"
        )
    _is_prebuilt_multi_live = _is_multi_species_or_prebuilt_slab_task(user_in_live, var.my_WORKING_DIRECTORY)
    if (
        not _is_convergence_debug_task(user_in_live)
        and not _is_prebuilt_multi_live
        and re.search(r"\badsor[bp]", user_in_live, re.IGNORECASE)
        and var.my_WORKING_DIRECTORY
        and not os.path.isfile(os.path.join(var.my_WORKING_DIRECTORY, "lattice_constant.json"))
    ):
        fin_live = list(CANVAS.canvas.get("finished_job_list") or [])
        bulk_eos_idxs = [
            i for i, jn in enumerate(fin_live)
            if isinstance(jn, str) and re.search(r"_(?:0\.[89][0-9]*|1\.[012][0-9]*)\.pwi$", os.path.basename(jn), re.IGNORECASE)
        ]
        if len(bulk_eos_idxs) >= 3:
            canvas_state += (
                f"\n[FIRST-PRINCIPLES STEP 0 ALERT: Bulk EOS jobs are COMPLETED at finished_job_list indices {bulk_eos_idxs}! "
                f"Assign DFT_Agent to call calculate_lc(jobFileIdx={bulk_eos_idxs}) now to record a_DFT in lattice_constant.json "
                "before calling generateSurface_and_getPossibleSite.]"
            )
        else:
            canvas_state += (
                "\n[FIRST-PRINCIPLES STEP 0 (REQUIRED): 'lattice_constant.json' does not exist yet! "
                "Before building any surface slab via generateSurface_and_getPossibleSite, compute the substrate metal's "
                "equilibrium bulk lattice constant a_DFT via EOS using the SAME XC functional and pseudopotential "
                "(init_structure_data -> find_pseudopotential -> write_QE_script_w_ASE(ecutwfc=100, kspacing=0.15, ready_to_run_job=False) "
                "-> generate_eos_test(kspacing=0.15, ecutwfc=100) -> HPC_Agent -> calculate_lc).]"
            )
    elif (
        not _is_convergence_debug_task(user_in_live)
        and re.search(r"\badsor[bp]", user_in_live, re.IGNORECASE)
        and var.my_WORKING_DIRECTORY
        and os.path.isfile(os.path.join(var.my_WORKING_DIRECTORY, "lattice_constant.json"))
    ):
        clean_surf = CANVAS.canvas.get("clean_surface_path")
        ads_dir = os.path.join(var.my_WORKING_DIRECTORY, "adsorbates")
        ads_trajs = (
            sorted(
                (f for f in os.listdir(ads_dir) if f.lower().endswith(".traj")),
                key=lambda fn: os.path.getmtime(os.path.join(ads_dir, fn)),
                reverse=True,
            )
            if os.path.isdir(ads_dir)
            else []
        )
        canvas_ads_paths = [
            str(v).strip()
            for k, v in CANVAS.canvas.items()
            if str(k).startswith("adsorbate_") and isinstance(v, str) and v.strip().lower().endswith(".traj")
        ]
        ads_rel = (
            canvas_ads_paths[-1]
            if canvas_ads_paths
            else (f"adsorbates/{ads_trajs[0]}" if ads_trajs else None)
        )
        if clean_surf and ads_rel:
            asks_6 = (
                bool(re.search(r"\bfcc\b", user_in_live, re.IGNORECASE))
                and bool(re.search(r"\bon[-\s]?top\b", user_in_live, re.IGNORECASE))
                and bool(re.search(r"\b0\b", user_in_live))
                and bool(re.search(r"\b90\b", user_in_live))
                and bool(re.search(r"\b180\b", user_in_live))
            )
            if asks_6:
                surf_el = os.path.normpath(clean_surf).split(os.sep)[0] if clean_surf else "slab"
                ads_stem = os.path.splitext(os.path.basename(ads_rel))[0].replace("_isolated", "")
                prefix_lbl = f"{surf_el}_{ads_stem}"
                # Scan all existing combined .traj files on disk (root or surface subdir)
                existing_comb_basenames = set()
                for _r, _ds, _fs in os.walk(var.my_WORKING_DIRECTORY):
                    _ds[:] = [d for d in _ds if not d.startswith(".") and d not in {"out", "adsorbates"}]
                    for _fn in _fs:
                        if _fn.lower().endswith(".traj") and _fn.lower() != "input.traj":
                            existing_comb_basenames.add(_fn.lower())
                expected_trajs = [
                    f"{prefix_lbl}_fcc_0deg.traj", f"{prefix_lbl}_fcc_90deg.traj", f"{prefix_lbl}_fcc_180deg.traj",
                    f"{prefix_lbl}_ontop_0deg.traj", f"{prefix_lbl}_ontop_90deg.traj", f"{prefix_lbl}_ontop_180deg.traj",
                ]
                missing_trajs = [tf for tf in expected_trajs if tf.lower() not in existing_comb_basenames]
                if missing_trajs:
                    canvas_state += (
                        f"\n[ADSORPTION STAGE 2: Clean slab ('{clean_surf}', built with a_DFT) and '{ads_rel}' "
                        f"ALREADY exist on disk! Do NOT verify or recreate them. Missing combined .traj structure(s): {missing_trajs}. "
                        f"Your VERY NEXT step MUST assign DFT_Agent to call add_myAdsorbate(mySurfacePath='{clean_surf}', "
                        f"adsorbatePath='{ads_rel}', ...) to create '{missing_trajs[0]}'.]"
                    )
                elif not os.path.isfile(os.path.join(var.my_WORKING_DIRECTORY, "convergence_test.csv")) and not pending_jobs:
                    canvas_state += (
                        f"\n[ADSORPTION STAGE 3: All 6 combined .traj structures exist on disk, but the slab convergence test "
                        f"has NOT been analyzed yet! Assign DFT_Agent to create a template .pwi for {expected_trajs[0]} "
                        "and call generate_convergence_test(kspacing=[0.1, 0.2, 0.3], ecutwfc=[40, 60, 80, 100, 120]), "
                        "then submit via HPC_Agent and run get_kspacing_ecutwfc.]"
                    )
    req_systems_live = _extract_requested_lattice_systems(state.get("input"))
    if len(req_systems_live) > 1:
        done_els_live = _get_completed_lattice_elements(var.my_WORKING_DIRECTORY, {e: l for e, l, _ in req_systems_live})
        missing_live = [s for s in req_systems_live if s[0] not in done_els_live]
        if missing_live:
            nxt_el, nxt_lat, nxt_a = missing_live[0]
            nxt_str = f"{nxt_el} ({nxt_lat}" + (f", initial a={nxt_a} A)" if nxt_a else ")")
            rem_list = ", ".join(f"{e}({l})" for e, l, _ in missing_live[:8])
            if len(missing_live) > 8:
                rem_list += f", ... (+{len(missing_live) - 8} more)"
            finished_for_eos = list(CANVAS.canvas.get("finished_job_list") or [])
            eos_ready_alert = ""
            for m_el, m_lat, _ in missing_live:
                el_re = re.compile(rf"^{re.escape(m_el)}(?:[_-]|$).*_(?:0\.[89][0-9]*|1\.[012][0-9]*)\.pwi$", re.IGNORECASE)
                eos_idxs = [i for i, jn in enumerate(finished_for_eos) if isinstance(jn, str) and el_re.search(os.path.basename(jn))]
                if len(eos_idxs) >= 3:
                    eos_ready_alert = (
                        f"\n[ALERT: Completed EOS jobs for {m_el} ({m_lat}) are ALREADY in finished_job_list at indices {eos_idxs}! "
                        f"Your VERY NEXT step MUST assign DFT_Agent to call calculate_lc(jobFileIdx={eos_idxs}) directly — "
                        f"do NOT verify files, re-run EOS, or move to another crystal first!]"
                    )
                    break
            canvas_state += (
                f"\n[MULTI-CRYSTAL PROGRESS: {len(req_systems_live) - len(missing_live)}/{len(req_systems_live)} "
                f"crystals completed in lattice_constant.json ({sorted(done_els_live)}). "
                f"Remaining ({len(missing_live)}): {rem_list}. "
                f"NEXT crystal to work on: {nxt_str}. "
                f"Do NOT return FINISH until ALL {len(req_systems_live)}/{len(req_systems_live)} crystals are in lattice_constant.json!]"
                + eos_ready_alert
            )
    conv_jobs_map = CANVAS.canvas.get("current_convergence_jobs") or CANVAS.canvas.get("jobs_K_and_ecut") or {}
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
    if pending_jobs:
        # Check if an adsorption relaxation batch is missing clean_slab_relax.pwi or isolated adsorbate relax
        has_ads_relax = any(
            re.search(r"(?:fcc|ontop|on_top|bridge|shortbridge|longbridge|hollow|hcp).*relax\.pwi$", str(j), re.IGNORECASE)
            for j in pending_jobs
        )
        all_known_jobs = set(pending_jobs) | set(finished_jobs_list)
        missing_refs = []
        if has_ads_relax and var.my_WORKING_DIRECTORY:
            if not any("clean_slab" in str(j).lower() for j in all_known_jobs):
                missing_refs.append("clean_slab_relax.pwi")
            _ads_stem_ref = None
            _canvas_ads_vals = [
                str(v).strip()
                for k, v in CANVAS.canvas.items()
                if str(k).startswith("adsorbate_") and isinstance(v, str) and v.strip()
            ]
            if _canvas_ads_vals:
                _ads_stem_ref = os.path.splitext(os.path.basename(_canvas_ads_vals[-1]))[0].replace("_isolated", "")
            else:
                _ads_dir_ref = os.path.join(var.my_WORKING_DIRECTORY, "adsorbates")
                if os.path.isdir(_ads_dir_ref):
                    _ads_files_ref = sorted(
                        (f for f in os.listdir(_ads_dir_ref) if f.lower().endswith(".traj")),
                        key=lambda fn: os.path.getmtime(os.path.join(_ads_dir_ref, fn)),
                        reverse=True,
                    )
                    if _ads_files_ref:
                        _ads_stem_ref = os.path.splitext(_ads_files_ref[0])[0].replace("_isolated", "")
            _ads_stem_label = _ads_stem_ref or "adsorbate"
            _has_isolated_ref = any(
                (
                    "isolated" in str(j).lower()
                    or (
                        _ads_stem_ref
                        and re.search(rf"^{re.escape(_ads_stem_ref)}[_-](?:isolated|gas|mol|relax)", os.path.basename(str(j)), re.IGNORECASE)
                    )
                )
                for j in all_known_jobs
            )
            if not _has_isolated_ref:
                missing_refs.append(f"{_ads_stem_label}_isolated_relax.pwi")
        if missing_refs:
            canvas_state += (
                f"\n[ALERT: ready_to_run_job_list has {len(pending_jobs)} adsorbate relaxation(s), but reference "
                f"relaxation input(s) {missing_refs} are NOT generated yet! Generate {missing_refs} via DFT_Agent "
                "(with the SAME converged kspacing & ecutwfc) BEFORE submitting HPC_Agent so ALL relaxations run in ONE parallel batch!]"
            )
        else:
            canvas_state += (
                f"\n[ALERT: ready_to_run_job_list has {len(pending_jobs)} UNEXECUTED job(s): {pending_jobs}. "
                "Once all independent .pwi inputs for the current stage are generated, you MUST delegate to "
                "HPC_Agent to submit & monitor them before reading their outputs, generating more files, or finishing!]"
            )
    working_dir_files = list_working_dir_files(var.my_WORKING_DIRECTORY)
    inspected_sections: List[str] = []
    seen_files = set()
    seen_canvas_keys = set()

    raw_plan = list(state.get("plan", []) or [])
    _last_disp_live = _LAST_DISPATCHED_STEP.get(var.my_WORKING_DIRECTORY)
    _last_past_live = str(state["past_steps"][-1].step) if state.get("past_steps") else ""
    _last_failed_live = (
        "job failed:" in _last_past_live.lower()
        or "cannot complete" in _last_past_live.lower()
        or "system verification warning" in _last_past_live.lower()
    )
    while raw_plan:
        _head_txt = str(getattr(raw_plan[0], "step", "") or "").strip()
        _head_ag = getattr(raw_plan[0], "agent", None)
        _is_stale_verify = bool(_PURE_FILE_VERIFY_RE.search(_head_txt) and not _CONCRETE_DFT_ACTION_RE.search(_head_txt))
        _is_done_dup = bool(
            _last_disp_live
            and not _last_failed_live
            and _head_ag == _last_disp_live[0]
            and not (_head_ag == "HPC_Agent" and pending_jobs)
            and _step_word_jaccard(_head_txt, _last_disp_live[1]) >= 0.72
            and not _steps_differ_in_config_target(_head_txt, _last_disp_live[1])
        )
        _is_satisfied_head = _is_satisfied_prereq_step(
            _head_txt, _head_ag, user_input=user_in_live, working_dir=var.my_WORKING_DIRECTORY, canvas_dict=CANVAS.canvas
        )
        if _is_stale_verify or _is_done_dup or _is_satisfied_head:
            raw_plan.pop(0)
        else:
            break
    formatted_plan = _format_steps_for_prompt(
        raw_plan,
        empty_label="(none — either initial turn or all planned steps have been executed)",
    )
    formatted_past_steps = _format_steps_for_prompt(
        state.get("past_steps", []),
        empty_label="(none yet)",
        max_step_chars=MAX_PAST_STEP_CHARS,
        compact_older=True,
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
            finished_jobs=finished_jobs_list,
            last_dispatched=_LAST_DISPATCHED_STEP.get(var.my_WORKING_DIRECTORY),
            last_past_step=(state.get("past_steps")[-1].step if state.get("past_steps") else None),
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
                with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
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
                    with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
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
                    with open(f"{var.my_WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                        f.write(section + "\n")
            continue

        if output.action_type == "response":
            return {"response": output.response_text, "next": "FINISH"}

        _LAST_DISPATCHED_STEP[var.my_WORKING_DIRECTORY] = (
            output.steps[0].agent,
            str(output.steps[0].step or "").strip(),
        )
        return {"plan": output.steps, "next": output.steps[0].agent}

    raise ValueError("Supervisor failed to produce a plan or response.")
