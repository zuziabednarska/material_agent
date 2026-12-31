"""Entry point for running the DREAMS (`material_agent`) multi-agent workflow.

Execution flow:
    1. Parses CLI arguments — a task prompt is REQUIRED (passed either
       positionally or via ``-p``/``--prompt``) — together with optional
       ``--config`` and ``--working-dir`` flags.
    2. Loads YAML configuration from ``--config`` / ``DREAMS_CONFIG``,
       ``config/local.yaml`` (if present), or ``config/default.yaml`` into
       ``src.var``.
    3. Ensures ``PSEUDO_DIR`` contains real ``.UPF`` pseudopotential files
       (automatically downloading SSSP PBE Efficiency v1.3.0 on first run when
       ``AUTO_DOWNLOAD_PSEUDOS`` is enabled).
    4. Creates a fresh, unique timestamped run folder inside ``RUNS_DIR``
       (or legacy ``WORKING_DIR``) without deleting previous experiments
       (or reuses ``--working-dir`` when provided, preloading any existing
       ``lattice_constant.json`` and converged ``*.pwi.pwo`` jobs into
       ``CANVAS['finished_job_list']`` for clean resume and follow-up runs without
       carrying over stale ``canvas.pickle`` queues), and initializes
       ``resource_suggestions.db``, ``run_metadata.json``, ``CANVAS``, and
       token usage counters inside that folder.
    5. Compiles the LangGraph Plan-and-Execute workflow via
       :func:`src.agent_workflow.create_planning_graph` and streams the prompt
       through the graph, saving all logs and artifacts inside the run folder
       (``agent_stream.log``, ``his.txt``, ``token_usage.json``,
       ``run_metadata.json``, ``CANVAS`` files, and generated DFT inputs/outputs).

CLI examples:
    * Positional prompt: ``python invoke.py "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40"``
    * Prompt flag with config: ``python invoke.py --config rysy.local.yaml -p "You are going to calculate the lattice constant for BCC Li through DFT, the experiment value is 3.451, use this to create the initial structure."``
    * Resume/debug in existing folder: ``python invoke.py --config rysy.local.yaml --working-dir ./runs/my_job -p "Job foo.pwi did not converge, please figure out why and resolve the convergence issue."``
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Optional, Sequence, Tuple

from src import var
from src.myCANVAS import CANVAS
from src.agent_workflow import create_planning_graph as create_graph
from src.utils import (
    create_run_directory,
    ensure_pseudopotentials,
    format_token_usage_summary,
    get_git_metadata,
    initialize_database,
    load_config,
    parse_bool,
    reset_token_usage,
    summarize_token_usage,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for ``invoke.py``.

    Requires a task prompt supplied either positionally or via ``-p``/``--prompt``,
    with optional YAML config selection (``-c``/``--config``) and existing
    working-directory reuse (``-w``/``--working-dir``).
    """
    parser = argparse.ArgumentParser(
        description="Run the DREAMS multi-agent DFT workflow from a CLI prompt.",
        epilog=(
            "Examples:\n"
            '  python invoke.py "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40"\n'
            '  python invoke.py --config ollama.yaml --prompt "calculate lattice constant for BCC Li"\n'
            '  python invoke.py --config rysy.local.yaml -w ./runs/my_job -p "resolve convergence issue"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Task prompt string to execute (required unless --prompt/-p is provided).",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        dest="prompt_flag",
        metavar="PROMPT",
        default=None,
        help="Task prompt string to execute (alternative to positional prompt).",
    )
    parser.add_argument(
        "-c",
        "--config",
        dest="config",
        metavar="FILE",
        default=None,
        help="YAML config filename inside ./config or path to a YAML file.",
    )
    parser.add_argument(
        "-w",
        "--working-dir",
        dest="working_dir",
        metavar="DIR",
        default=None,
        help="Optional existing working directory to reuse (e.g., for debugging an existing failed QE job or resuming a multi-crystal run).",
    )
    return parser.parse_args(argv)


def resolve_prompt(args: argparse.Namespace) -> Tuple[str, str, str]:
    """Validate and return ``(task_name, selected_prompt, prompt_source)`` from CLI args.

    Raises:
        ValueError: If both positional and ``--prompt`` are supplied, if no
            prompt is provided, or if the prompt is empty/whitespace-only.
    """
    if args.prompt is not None and args.prompt_flag is not None:
        raise ValueError("Provide the task prompt either positionally or via --prompt, not both.")

    selected_prompt = args.prompt if args.prompt is not None else args.prompt_flag
    if selected_prompt is None:
        raise ValueError("A task prompt is required. Pass it positionally or via -p/--prompt.")
    if not selected_prompt.strip():
        raise ValueError("Task prompt cannot be empty or whitespace-only.")

    return "custom_prompt", selected_prompt, "cli_prompt"


if __name__ == "__main__":
    args = parse_args()
    try:
        task_name, selected_task, prompt_source = resolve_prompt(args)
    except ValueError as exc:
        print(f"Error: {exc}\nRun 'python invoke.py --help' for usage examples.", file=sys.stderr)
        sys.exit(2)

    config_selector = args.config or os.environ.get("DREAMS_CONFIG")
    if config_selector:
        config_path = (
            config_selector
            if os.path.exists(config_selector)
            else os.path.join("./config", config_selector)
        )
        config_file = os.path.basename(config_path)
    else:
        config_file = "local.yaml" if os.path.exists(os.path.join("./config", "local.yaml")) else "default.yaml"
        config_path = os.path.join("./config", config_file)
    config = load_config(config_path)

    save_dialogue = parse_bool(config.get("SAVE_DIALOGUE", True), default=True)
    pseudo_dir_cfg = config.get("PSEUDO_DIR") or "./pseudos"
    auto_download_pseudos = parse_bool(config.get("AUTO_DOWNLOAD_PSEUDOS", True), default=True)
    resolved_pseudo_dir = ensure_pseudopotentials(
        pseudo_dir_cfg,
        auto_download=auto_download_pseudos,
    )
    config["PSEUDO_DIR"] = resolved_pseudo_dir
    var.OTHER_GLOBAL_VARIABLES["PSEUDO_DIR"] = resolved_pseudo_dir
    provider = config.get("LLM_PROVIDER", "openai_compatible")
    model_name = config.get("LLM_MODEL")
    print(f"Selected task: {task_name} (source={prompt_source}, provider={provider}, model={model_name})")

    if getattr(args, "working_dir", None):
        WORKING_DIRECTORY = os.path.abspath(os.path.expanduser(args.working_dir))
        os.makedirs(WORKING_DIRECTORY, exist_ok=True)
        status_file = os.path.join(WORKING_DIRECTORY, "status.txt")
        if not os.path.isfile(status_file):
            with open(status_file, "w", encoding="utf-8") as sf:
                sf.write("run")
    else:
        runs_base_dir = config.get("RUNS_DIR") or config.get("WORKING_DIR") or "./runs"
        WORKING_DIRECTORY = create_run_directory(
            base_dir=runs_base_dir,
            task_name=task_name,
            model_name=model_name,
            run_name=config.get("RUN_NAME"),
        )
    var.my_WORKING_DIRECTORY = WORKING_DIRECTORY
    var.OTHER_GLOBAL_VARIABLES["WORKING_DIR"] = WORKING_DIRECTORY
    var.CURRENT_USER_PROMPT = selected_task

    banner = "##  Working directory: " + WORKING_DIRECTORY + " ##"
    print("#" * len(banner))
    print(banner)
    print("#" * len(banner))

    CANVAS.set_working_directory(WORKING_DIRECTORY)
    if getattr(args, "working_dir", None):
        try:
            from src.agent_workflow.supervisor import (
                _extract_requested_lattice_systems as _resume_extract_systems,
                _is_convergence_debug_task as _resume_is_debug,
            )
            _resume_is_multi = len(_resume_extract_systems(selected_task)) >= 2
            _resume_is_dbg = _resume_is_debug(selected_task)
        except Exception:
            _resume_is_multi = False
            _resume_is_dbg = False

        _existing_lc = os.path.join(WORKING_DIRECTORY, "lattice_constant.json")
        if os.path.isfile(_existing_lc):
            try:
                with open(_existing_lc, "r", encoding="utf-8") as _lcf:
                    _lc_data = json.load(_lcf)
                if isinstance(_lc_data, dict) and _lc_data:
                    CANVAS.write("lattice_constants", _lc_data, overwrite=True)
                    print(f"[Resume] Preloaded {len(_lc_data)} completed crystal(s) from lattice_constant.json")
            except Exception as _exc:
                print(f"[Resume] Warning: could not preload lattice_constant.json: {_exc}")

        _existing_conv_sum = os.path.join(WORKING_DIRECTORY, "convergence_summary.json")
        if not _resume_is_multi and not _resume_is_dbg and os.path.isfile(_existing_conv_sum):
            try:
                with open(_existing_conv_sum, "r", encoding="utf-8") as _csf:
                    _cs_data = json.load(_csf)
                if (
                    isinstance(_cs_data, dict)
                    and _cs_data.get("optimal_kspacing") is not None
                    and _cs_data.get("optimal_ecutwfc") is not None
                    and not (
                        (_cs_data.get("finner_ecut") and float(_cs_data["optimal_ecutwfc"]) < 120)
                        or (_cs_data.get("finner_kspacing") and float(_cs_data["optimal_kspacing"]) > 0.1)
                    )
                ):
                    CANVAS.write(
                        "optimal_convergence_params",
                        {
                            "kspacing": _cs_data["optimal_kspacing"],
                            "ecutwfc": _cs_data["optimal_ecutwfc"],
                            "threshold_meV_per_atom": _cs_data.get("threshold_meV_per_atom", 1.0),
                            "nat": _cs_data.get("nat"),
                            "summary_file": "convergence_summary.json",
                        },
                        overwrite=True,
                    )
                    print(
                        f"[Resume] Preloaded optimal_convergence_params from convergence_summary.json "
                        f"(kspacing={_cs_data['optimal_kspacing']}, ecutwfc={_cs_data['optimal_ecutwfc']})"
                    )
            except Exception as _exc:
                print(f"[Resume] Warning: could not preload convergence_summary.json: {_exc}")

        _existing_ads = os.path.join(WORKING_DIRECTORY, "adsorption_energies.json")
        if os.path.isfile(_existing_ads):
            try:
                with open(_existing_ads, "r", encoding="utf-8") as _aef:
                    _ae_data = json.load(_aef)
                if isinstance(_ae_data, dict) and _ae_data.get("configurations"):
                    CANVAS.write("adsorption_energies", _ae_data, overwrite=True)
                    print(f"[Resume] Preloaded {len(_ae_data['configurations'])} adsorption config(s) from adsorption_energies.json")
            except Exception as _exc:
                print(f"[Resume] Warning: could not preload adsorption_energies.json: {_exc}")

        _existing_beef = os.path.join(WORKING_DIRECTORY, "beef_analysis.json")
        if os.path.isfile(_existing_beef):
            try:
                with open(_existing_beef, "r", encoding="utf-8") as _bf:
                    _b_data = json.load(_bf)
                if isinstance(_b_data, dict) and _b_data:
                    CANVAS.write("beef_analysis", _b_data, overwrite=True)
                    print("[Resume] Preloaded beef_analysis.json")
            except Exception as _exc:
                print(f"[Resume] Warning: could not preload beef_analysis.json: {_exc}")

        # Preload clean_surface_path if a generated substrate input.traj exists
        for _r_res, _ds_res, _fs_res in os.walk(WORKING_DIRECTORY):
            _ds_res[:] = sorted(d for d in _ds_res if not d.startswith(".") and d != "out")
            if "input.traj" in _fs_res and "substrate" in os.path.basename(_r_res).lower():
                _clean_rel = os.path.relpath(os.path.join(_r_res, "input.traj"), WORKING_DIRECTORY)
                CANVAS.write("clean_surface_path", _clean_rel, overwrite=True)
                print(f"[Resume] Preloaded clean_surface_path='{_clean_rel}'")
                break

        # Preload already-converged .pwi.pwo outputs into CANVAS['finished_job_list'] so
        # follow-up prompts (e.g. get_kspacing_ecutwfc or calculate_lc in a resumed directory)
        # work seamlessly with --working-dir while excluding unconverged/failed debug jobs.
        try:
            from src.tools.hpc import _verify_qe_job_output
            from src.agent_workflow.supervisor import (
                _extract_requested_lattice_systems,
                _is_convergence_debug_task,
            )

            _preloaded_finished = []
            for _fname in sorted(os.listdir(WORKING_DIRECTORY)):
                if not _fname.endswith(".pwi.pwo"):
                    continue
                _pwi_name = _fname[:-4]
                _pwo_path = os.path.join(WORKING_DIRECTORY, _fname)
                _pwi_path = os.path.join(WORKING_DIRECTORY, _pwi_name)
                if not os.path.isfile(_pwi_path):
                    continue
                _ok, _, _ = _verify_qe_job_output(_pwo_path, _pwi_path)
                if _ok:
                    _preloaded_finished.append(_pwi_name)
            if _preloaded_finished:
                # finished_job_list is read-only in CANVAS.write() (to prevent LLM tampering),
                # so update CANVAS.canvas directly and persist via CANVAS.write() below.
                CANVAS.canvas["finished_job_list"] = _preloaded_finished
                CANVAS.write(
                    "ready_to_run_job_list",
                    list(CANVAS.canvas.get("ready_to_run_job_list", [])),
                    overwrite=True,
                )
                print(
                    f"[Resume] Preloaded {len(_preloaded_finished)} converged job(s) "
                    f"into CANVAS['finished_job_list']"
                )
                # Also restore jobs_K_and_ecut for single-material follow-up convergence analysis
                # (only if convergence_test.csv has not been written yet and not multi-crystal/debug).
                _is_multi = len(_extract_requested_lattice_systems(selected_task)) >= 2
                _is_dbg = _is_convergence_debug_task(selected_task)
                _conv_csv = os.path.join(WORKING_DIRECTORY, "convergence_test.csv")
                if not _is_multi and not _is_dbg and not os.path.isfile(_conv_csv):
                    _k_ecut_re = re.compile(
                        r"_k_(?P<k>[0-9]+(?:\.[0-9]+)?)_ecutwfc_(?P<ecut>[0-9]+(?:\.[0-9]+)?)"
                    )
                    _preloaded_conv = {}
                    for _jname in _preloaded_finished:
                        _km = _k_ecut_re.search(_jname)
                        if _km:
                            _preloaded_conv[_jname] = {
                                "k": float(_km.group("k")),
                                "ecutwfc": float(_km.group("ecut")),
                            }
                    if len(_preloaded_conv) >= 2:
                        CANVAS.write("jobs_K_and_ecut", _preloaded_conv, overwrite=True)
                        CANVAS.write("current_convergence_jobs", dict(_preloaded_conv), overwrite=True)
                        print(
                            f"[Resume] Preloaded {len(_preloaded_conv)} convergence job(s) "
                            f"into CANVAS['jobs_K_and_ecut']"
                        )
        except Exception as _exc:
            print(f"[Resume] Warning: could not preload converged jobs: {_exc}")
    reset_token_usage()
    os.environ["OMP_NUM_THREADS"] = "1"

    db_file = os.path.join(WORKING_DIRECTORY, "resource_suggestions.db")
    initialize_database(db_file)

    run_metadata = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **get_git_metadata(),
        "config_file": config_file,
        "task_name": task_name,
        "prompt_source": prompt_source,
        "prompt": selected_task.strip(),
        "provider": provider,
        "model": model_name,
        "supervisor_model": config.get("SUPERVISOR_MODEL") or model_name,
        "worker_model": config.get("WORKER_MODEL") or model_name,
        "temperature": config.get("LLM_TEMPERATURE"),
        "seed": config.get("LLM_SEED", 42 if float(config.get("LLM_TEMPERATURE") if config.get("LLM_TEMPERATURE") is not None else 0.0) == 0.0 else None),
        "single_tool_execution": True,
        "reasoning_effort": config.get("LLM_REASONING_EFFORT"),
        "pseudo_dir": config.get("PSEUDO_DIR"),
        "working_dir": WORKING_DIRECTORY,
        "save_dialogue": save_dialogue,
    }
    with open(os.path.join(WORKING_DIRECTORY, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    graph = create_graph(config)
    llm_config = {"thread_id": "1", "recursion_limit": 1000}

    log_filename = os.path.join(WORKING_DIRECTORY, "agent_stream.log")
    print(f"Start, saving all run logs and artifacts to: {WORKING_DIRECTORY}")
    session_start = time.time()

    with open(log_filename, "a", encoding="utf-8") as log_file:
        log_file.write(f"=== Session started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")
        if save_dialogue:
            with open(f"{WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                f.write(f"=== Session started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")

        try:
            for s in graph.stream(
                {
                    "input": f"{selected_task}",
                    "plan": [],
                    "past_steps": []
                }, llm_config):

                if "__end__" not in s:
                    print(s)
                    print("----")
                    if save_dialogue:
                        with open(f"{WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                            f.write(repr(s) + "\n")
                            f.write("----\n")

                    log_file.write(f"{s}\n")
                    log_file.write("----\n")
                    log_file.flush()
        finally:
            duration_seconds = time.time() - session_start
            usage_summary = summarize_token_usage()
            summary_text = format_token_usage_summary(usage_summary, duration_seconds=duration_seconds)

            print(summary_text)
            log_file.write(summary_text + "\n")
            log_file.write(f"=== Session ended at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")
            log_file.flush()

            if save_dialogue:
                with open(f"{WORKING_DIRECTORY}/his.txt", "a", encoding="utf-8") as f:
                    f.write(summary_text + "\n")
                    f.write(f"=== Session ended at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")

            token_report = {
                "task_name": task_name,
                "prompt_source": prompt_source,
                "provider": provider,
                "model": model_name,
                "supervisor_model": config.get("SUPERVISOR_MODEL") or model_name,
                "worker_model": config.get("WORKER_MODEL") or model_name,
                "duration_seconds": round(duration_seconds, 2),
                **usage_summary,
            }
            with open(os.path.join(WORKING_DIRECTORY, "token_usage.json"), "w", encoding="utf-8") as f:
                json.dump(token_report, f, indent=2)

    print(f"End, all run logs and artifacts saved in: {WORKING_DIRECTORY}")
