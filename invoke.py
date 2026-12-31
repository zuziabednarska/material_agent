"""Entry point for running the DREAMS (`material_agent`) multi-agent workflow.

Execution flow:
    1. Parses optional CLI arguments (``prompt`` / ``--prompt``, ``--task``,
       ``--config``) and loads YAML configuration from ``--config`` /
       ``DREAMS_CONFIG``, ``config/local.yaml`` (if present), or
       ``config/default.yaml`` into ``src.var``.
    2. Resolves the prompt to execute: a custom CLI prompt string takes
       precedence over ``--task <name>``, which in turn overrides ``TASK_NAME``
       from config (defaulting to ``testMessage`` when unspecified).
    3. Ensures ``PSEUDO_DIR`` contains real ``.UPF`` pseudopotential files
       (automatically downloading SSSP PBE Efficiency v1.3.0 on first run when
       ``AUTO_DOWNLOAD_PSEUDOS`` is enabled).
    4. Creates a fresh, unique timestamped run folder inside ``RUNS_DIR``
       (or legacy ``WORKING_DIR``) without deleting previous experiments, and
       initializes ``resource_suggestions.db``, ``run_metadata.json``,
       ``CANVAS``, and token usage counters inside that folder.
    5. Compiles the LangGraph Plan-and-Execute workflow via
       :func:`src.agent_workflow.create_planning_graph` and streams the prompt
       through the graph, saving all logs and artifacts inside the run folder
       (``agent_stream.log``, ``his.txt``, ``token_usage.json``,
       ``run_metadata.json``, ``CANVAS`` files, and generated DFT inputs/outputs).

CLI examples:
    * Default task from config (``testMessage``): ``python invoke.py``
    * Custom prompt (positional): ``python invoke.py "generate a QE script for Li BCC"``
    * Custom prompt with config: ``python invoke.py --config ollama.yaml -p "generate a QE script for Li BCC"``
    * Built-in benchmark task: ``python invoke.py --config ollama.yaml --task userMessage_6``
"""

import argparse
import json
import os
import time
from typing import Any, Dict, Optional, Sequence, Tuple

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

structure = 'Li (bcc)'

# Convergence Test
userMessage_1 = f'''
    You are going to do cenvergence test for {structure} structure, use initial lattice constant 3.451. Compute the the total energy for different kpoints based on kspacing 0.1,0.15,0.2,0.25 ,0.3 and 40,60,80,100,120 ecutwfc. Run the calculation through slurm and report the result.
    '''

userMessage_2 = '''
    Based on previous result, Choose appropriate kpoints and ecutwfc, generate input script with different scale factor and Submit the job through slurm
    '''

userMessage_3 = f'''
    Now we have all the result, please calculate the lattice constant of {structure} structure and report the result.
    '''

userMessage_4 = '''
    You are going to calculate the lattic constant for FCC Ca through DFT, the experiment value is 5.556. 
    1. Compute the the total energy for different kpoints based on kspacing 0.1,0.2 ,0.3 and 40,60,80,100,120 ecutwfc. Run the calculation through slurm and report the result.
    2. After the first batch calculation, choose appropriate kpoints and ecutwfc. Then generate input script for EOS and submit the job.
    3. When the calculation is done, calculate the lattice constant
    '''

userMessage_5 = '''
    through DFT, please calculate the lattic constant for for following system listed in the following format: Lattice_structure Species (experimental_value)
    Li (bcc)\t3.451
    Na (bcc)\t4.209
    K (bcc)\t5.212
    Rb (bcc)\t5.577
    Ca (fcc)\t5.556
    Sr (fcc)\t6.04
    Ba (bcc)\t5.002
    V (bcc)\t3.024
    Nb (bcc)\t3.294
    Ta (bcc)\t3.299
    Mo (bcc)\t3.141
    W (bcc)\t3.16
    Fe (bcc)\t2.853
    Rh (fcc)\t3.793
    Ir (fcc)\t3.831
    Ni (fcc)\t3.508
    Pd (fcc)\t3.876
    Pt (fcc)\t3.913
    Cu (fcc)\t3.596
    Ag (fcc)\t4.062
    Au (fcc)\t4.062
    Al (fcc)\t4.019
    Pb (fcc)\t4.912
    C (dia)\t3.544
    Si (dia)\t5.415
    Ge (dia)\t5.639
    Sn (dia)\t6.474
    '''

userMessage_6 = "You are going to calculate the lattice constant for BCC Li through DFT, the experiment value is 3.451, use this to create the initial structure."
userMessage_7 = "You are going to generat a Pt surface structure with 2x2x4 supercell, then do a convergence test, use maximum ecutwfc = 160. Get the optimal kspacing and ecutwfc."
userMessage_8 = """Please generate intial structures required to calculate CO adsorbtion on Pt(111) surface with 1/4 coverage (2x2x4 supercell), and calculate the adsorbtion energy."""
userMessage_9 = """
    Please find out the most perfered adsorbtion site and adsorbate orientation (up or down) for CO adsorbtion on Pt(111) surface with 1/4 coverage (2x2x4 supercell).
    """
userMessage_10 = """please find the adsorption energy difference between the most favorable configurations (different adsorbate orientations 0, 90, 180) at fcc site and
    most favorable configuration (different adsorbate orientations 0, 90, 180) at ontop site for CO on Pt(111) surface with p(2x2) adsorbate overlayer (1/4 coverage). 
    Please use PBE pseudopotential and PBE exchange correlation function.
    Literatures suggest that ontop site is 0.108 eV less stable than fcc site when using PBE xc. 
    If your result is not within 10 percent of the literature, please find out possible reasons and resolve it."""

userMessage_11 = "I am trying to study adsorption of CO on Pt111 surface at fcc site. Job CO_Pt111_fcc_upright_k_0.3_ecutwfc_60.pwi did not converge, please figure out why and resolve the convergence issue."

userMessage_12 = """please find the adsorption energy difference between the most favorable configurations (different adsorbate orientations 0, 90, 180) at fcc site and most favorable configuration (different adsorbate orientations 0, 90, 180) at ontop site for CO on Pt(111) surface with p(2x2) adsorbate overlayer (1/4 coverage), and analyze the uncertainty.
    Please use PBE pseudopotential and Bayesian Error Estimation Functional (BEEF) exchange correlation function.
    Literatures suggest that ontop site is 0.18 eV less stable than fcc site when using PBE xc.
    If your result is not within 10 percent of the literature, please find out possible reasons and resolve it."""

testMessage = '''
    please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40
    '''

TASKS: Dict[str, str] = {
    "testMessage": testMessage,
    "userMessage_1": userMessage_1,
    "userMessage_2": userMessage_2,
    "userMessage_3": userMessage_3,
    "userMessage_4": userMessage_4,
    "userMessage_5": userMessage_5,
    "userMessage_6": userMessage_6,
    "userMessage_7": userMessage_7,
    "userMessage_8": userMessage_8,
    "userMessage_9": userMessage_9,
    "userMessage_10": userMessage_10,
    "userMessage_11": userMessage_11,
    "userMessage_12": userMessage_12,
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for ``invoke.py``.

    Supports passing a custom task prompt either positionally or via
    ``-p``/``--prompt``, choosing a built-in benchmark task via ``-t``/``--task``,
    and selecting a YAML config file via ``-c``/``--config``.
    """
    parser = argparse.ArgumentParser(
        description="Run the DREAMS multi-agent DFT workflow.",
        epilog=(
            "Examples:\n"
            "  python invoke.py\n"
            '  python invoke.py "please generate a single input script for Li BCC structure"\n'
            '  python invoke.py --config ollama.yaml --prompt "calculate lattice constant for BCC Li"\n'
            "  python invoke.py --config ollama.yaml --task userMessage_6"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Optional custom task prompt string (overrides TASK_NAME from config).",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        dest="prompt_flag",
        metavar="PROMPT",
        default=None,
        help="Optional custom task prompt string (alternative to positional prompt).",
    )
    parser.add_argument(
        "-t",
        "--task",
        dest="task",
        metavar="NAME",
        default=None,
        help=f"Built-in task preset name (overrides TASK_NAME in config). Choices: {', '.join(TASKS.keys())}",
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
        help="Optional existing working directory to reuse (e.g., for debugging an existing failed QE job).",
    )
    return parser.parse_args(argv)


def resolve_task(
    args: argparse.Namespace,
    config: Dict[str, Any],
    tasks: Dict[str, str] = TASKS,
) -> Tuple[str, str, str]:
    """Determine ``(task_name, selected_prompt, prompt_source)`` from CLI args and config.

    Priority order:
        1. Custom CLI prompt (positional ``prompt`` or ``--prompt``).
        2. Built-in preset name passed via ``--task``.
        3. ``TASK_NAME`` from YAML config (falling back to ``"testMessage"``).

    Raises:
        ValueError: If conflicting options are supplied, the custom prompt is
            blank, or an unknown built-in task name is requested.
    """
    if args.prompt is not None and args.prompt_flag is not None:
        raise ValueError("Provide the custom prompt either positionally or via --prompt, not both.")

    custom_prompt = args.prompt if args.prompt is not None else args.prompt_flag
    if custom_prompt is not None and args.task is not None:
        raise ValueError("Cannot combine a custom CLI prompt with --task.")

    if custom_prompt is not None:
        if not custom_prompt.strip():
            raise ValueError("Custom CLI prompt cannot be empty or whitespace-only.")
        return "custom_prompt", custom_prompt, "cli_prompt"

    if args.task is not None:
        task_name = args.task
        prompt_source = "cli_task"
    else:
        task_name = config.get("TASK_NAME") or "testMessage"
        prompt_source = "config"

    if task_name not in tasks:
        raise ValueError(f"Unknown TASK_NAME '{task_name}'. Available tasks: {list(tasks.keys())}")
    return task_name, tasks[task_name], prompt_source


if __name__ == "__main__":
    args = parse_args()

    config_selector = args.config or os.environ.get("DREAMS_CONFIG")
    if config_selector:
        config_path = (
            config_selector
            if os.path.exists(config_selector)
            else os.path.join("./config", config_selector)
        )
        config_file = os.path.basename(config_path)
    else:
        config_file = "local.yaml" if os.path.exists(os.path.join('./config', "local.yaml")) else "default.yaml"
        config_path = os.path.join('./config', config_file)
    config = load_config(config_path)

    task_name, selected_task, prompt_source = resolve_task(args, config, TASKS)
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

    banner = "##  Working directory: " + WORKING_DIRECTORY + " ##"
    print("#" * len(banner))
    print(banner)
    print("#" * len(banner))

    CANVAS.set_working_directory(WORKING_DIRECTORY)
    if getattr(args, "working_dir", None):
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
    reset_token_usage()
    os.environ["OMP_NUM_THREADS"] = "1"

    db_file = os.path.join(WORKING_DIRECTORY, 'resource_suggestions.db')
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
        "seed": config.get("LLM_SEED", 42 if float(config.get("LLM_TEMPERATURE", 0.0)) == 0.0 else None),
        "single_tool_execution": True,
        "reasoning_effort": config.get("LLM_REASONING_EFFORT"),
        "pseudo_dir": config.get("PSEUDO_DIR"),
        "working_dir": WORKING_DIRECTORY,
        "save_dialogue": save_dialogue,
    }
    with open(os.path.join(WORKING_DIRECTORY, "run_metadata.json"), "w") as f:
        json.dump(run_metadata, f, indent=2)

    graph = create_graph(config)
    llm_config = {"thread_id": "1", 'recursion_limit': 1000}

    log_filename = os.path.join(WORKING_DIRECTORY, "agent_stream.log")
    print(f"Start, saving all run logs and artifacts to: {WORKING_DIRECTORY}")
    session_start = time.time()

    with open(log_filename, "a") as log_file:
        log_file.write(f"=== Session started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")
        if save_dialogue:
            with open(f"{WORKING_DIRECTORY}/his.txt", "a") as f:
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
                        with open(f"{WORKING_DIRECTORY}/his.txt", "a") as f:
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
                with open(f"{WORKING_DIRECTORY}/his.txt", "a") as f:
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
            with open(os.path.join(WORKING_DIRECTORY, "token_usage.json"), "w") as f:
                json.dump(token_report, f, indent=2)

    print(f"End, all run logs and artifacts saved in: {WORKING_DIRECTORY}")
