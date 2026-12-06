# Experiment 08 — Unlocking Deterministic 14B Local Execution (`qwen3:14b`, `temperature=0.0`, `reasoning_effort='none'`) via Plan-Popping & Grounding Guard

* **Run timestamp:** 2026-12-06, `22:41:34` – `22:43:06` (wall-clock duration: **91.82 s** / 1 min 32 s — **fastest passing run to date!**)
* **Git branch & commit:** `tests-14B-models` (based on `f34b688` + deterministic orchestration fixes in `src/planNexe2.py` and `src/tools.py`)
* **Hardware & Environment:** **Apple M5 Pro, 24 GB Unified Memory**, **Ollama `v0.40.21`** (`llamacpp` Metal runner, **100% GPU**, **11 GB** active GPU VRAM), Conda `dreams` (`Python 3.11.9`, `langchain==0.3.27`, `langgraph==0.2.53`, `langchain-openai==0.3.35`, `ase==3.30.0`)
* **LLM provider & model:** **Local Ollama** (`http://localhost:11434/v1`), model **`qwen3-14b-16k`** (`14.8B` dense `Q4_K_M`, `num_ctx=16384`, **`temperature = 0.0`**, **`reasoning_effort = 'none'`**, shared by all agents)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical baseline prompt & `./pseudos_dummy/Li_pbe.UPF` setup to [Experiment 01](01_dry_run_groq.md)–[Experiment 07](07_local_ollama_qwen3_14b.md))
* **Run output folder:** `runs/2026-12-06_22-41-34_testMessage_qwen3-14b-16k/`
* **Final status:** **FULL PASS (`exit code 0`, ASE-VERIFIED `.pwi` & `.xyz`!)** — Keeping strictly deterministic **`temperature = 0.0`** (scientific reproducibility requirement) and `reasoning_effort = 'none'`, the exact same 14.8B model that failed completely in [Experiment 07](07_local_ollama_qwen3_14b.md) now completed the entire workflow in **91.82 s** with **only 12 LLM calls and 38,388 tokens** — outperforming both Cloud 120B (`145.71 s`, `54,168` tok) and Local 20B (`183.37 s`, `49,790` tok) on latency and token efficiency!

---

## 1. Objective & Summary of Code Changes Tested Since Experiment 07

To preserve strict scientific determinism (**`temperature = 0.0`** — never raising temperature to mask reasoning loops), we fixed the three orchestration weaknesses uncovered in [Experiment 07](07_local_ollama_qwen3_14b.md) directly in Python code:

1. **Programmatic plan-step popping in `worker_agent_node` (`src/planNexe2.py`):**
   * `worker_agent_node` now returns `{"past_steps": past_steps_list, "plan": plan[1:]}` instead of leaving the already-executed `plan[0]` inside `state["plan"]`.
   * Formatted `Remaining Unexecuted Plan` and `Past Steps` as clean numbered text (`_format_steps_for_prompt`) rather than raw Python `myStep(...)` object lists, and updated `supervisor_prompt` `<Instructions>` #1 to explain that completed steps have already been removed from `Remaining Unexecuted Plan`.
   * Result: smaller/non-thinking models no longer get trapped re-copying Step 1 forever.
2. **Programmatic anti-hallucination grounding guard in `_validate_supervisor_action` (`src/planNexe2.py`):**
   * Before accepting `action_type="response"`, extracts any cited workspace artifact filenames (`.pwi`, `.pwo`, `.xyz`, `.traj`) and verifies against `var.my_WORKING_DIRECTORY`:
     * If a cited file **does not exist on disk**, raises `ValueError("Grounding error: ...")` inside `_invoke_supervisor_with_retry`, steering `Supervisor` back to `action_type="plan"`.
     * If a cited `.pwi`/`.pwo` file **exists on disk but was not yet read via `ReadFiles`** in this turn (while inspection budget remains), raises `ValueError("Grounding error: ... Call action_type='read_files' ...")`, programmatically enforcing file inspection before final output.
3. **Auto-recording created structures on `CANVAS` in `init_structure_data` (`src/tools.py`):**
   * Mirrors `write_QE_script_w_ASE`'s existing auto-CANVAS pattern by recording `CANVAS.write(f"{element}_{lattice}_structure", filename, overwrite=True)` directly inside `init_structure_data`, preventing empty-CANVAS errors when a 14B worker omits an extra `write_my_canvas` call.

---

## 2. Run Configuration (`run_metadata.json`)

```json
{
  "started_at": "2026-12-06 22:41:34",
  "git_branch": "tests-14B-models",
  "git_commit": "f34b688",
  "config_file": "ollama.yaml",
  "task_name": "testMessage",
  "prompt": "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40",
  "provider": "ollama",
  "model": "qwen3-14b-16k",
  "supervisor_model": "qwen3-14b-16k",
  "worker_model": "qwen3-14b-16k",
  "temperature": 0.0,
  "reasoning_effort": "none",
  "pseudo_dir": "./pseudos_dummy",
  "working_dir": "./runs/2026-12-06_22-41-34_testMessage_qwen3-14b-16k",
  "save_dialogue": true
}
```

---

## 3. Step-by-Step Execution Trace

Reconstructed verbatim from `runs/2026-12-06_22-41-34_testMessage_qwen3-14b-16k/his.txt`, `agent_stream.log`, `token_usage.json`, `canvas.pickle.txt`, and `Li-bcc.pwi`.

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>Plan: 3 atomic steps<br/>1,435 in / 148 out"]
    S1 -->|Step 1| D1["DFT_Agent Turn 1<br/>init_structure_data -> Li-bcc.xyz<br/>(auto-CANVAS + popped plan[0])<br/>2 calls | 9,228 tok"]
    D1 -->|plan[1:] = 2 steps| S2["Supervisor Turn 2<br/>Kept Steps 2-3 cleanly!<br/>1,522 in / 118 out"]
    S2 -->|Step 2| D2["DFT_Agent Turn 2<br/>find_pseudopotential -> Li_pbe.UPF<br/>(popped plan[0])<br/>2 calls | 9,202 tok"]
    D2 -->|plan[1:] = 1 step| S3["Supervisor Turn 3<br/>Kept Step 3 cleanly!<br/>1,534 in / 83 out"]
    S3 -->|Step 3| D3["DFT_Agent Turn 3<br/>write_QE_script_w_ASE (6 args, 1st try!)<br/>(popped plan[0] -> [])<br/>2 calls | 9,370 tok"]
    D3 -->|plan = []| S4G["Supervisor Turn 4<br/>Attempt 1 blocked by Grounding Guard!<br/>Attempt 2 -> ReadFiles(['Li-bcc.pwi'])<br/>Round 2 -> Grounded Response"]
    S4G --> FINISH([END / exit code 0])
```

### Turn 1 — `Supervisor` & `DFT_Agent` (Create Structure)
* **`Supervisor` Turn 1** (`1,435` in / `148` out): generated a 3-step plan (`Create initial structure` → `Find pseudopotential` → `Write initial script`).
* **`DFT_Agent` Turn 1** (2 calls, `9,164` in / `64` out): called ONLY `init_structure_data(element='Li', lattice='bcc', a=3.5)` → created `Li-bcc.xyz` and **auto-recorded `CANVAS['Li_bcc_structure'] = 'Li-bcc.xyz'`**, popped `plan[0]`, and stopped cleanly!

### Turn 2 — `Supervisor` & `DFT_Agent` (Find Pseudopotential)
* **`Supervisor` Turn 2** (`1,522` in / `118` out): received `Remaining Unexecuted Plan` with ONLY Steps 2–3 and cleanly dispatched Step 2 (**plan-pruning bug 100% eliminated!**).
* **`DFT_Agent` Turn 2** (2 calls, `9,150` in / `52` out): called ONLY `find_pseudopotential(element='Li')` → `Li_pbe.UPF under ./pseudos_dummy`, popped `plan[0]`, and stopped cleanly!

### Turn 3 — `Supervisor` & `DFT_Agent` (Write QE Script — 6 Clean Args, First-Try Success!)
* **`Supervisor` Turn 3** (`1,534` in / `83` out): received `Remaining Unexecuted Plan` with ONLY Step 3 and dispatched it.
* **`DFT_Agent` Turn 3** (2 calls, `9,248` in / `122` out): invoked `write_QE_script_w_ASE` on its **1st call** passing **only 6 clean arguments** (relying on our Krok 15 defaults & auto-computation for `ibrav=0`, `nat=2`, `ntyp=1`, `ecutrho=160.0`, `disk_io='low'`, `conv_thr=1e-6`, `input_dft='PBE'`, `smearing='methfessel-paxton'`!):
  ```python
  write_QE_script_w_ASE(
      inputAtomsDir='Li-bcc.xyz',
      kspacing=0.1,
      ecutwfc=40,
      listofElements=['Li'],
      ppfiles=['Li_pbe.UPF'],
      filename='Li-bcc.pwi',
  )
  ```
  → **`Quantum Espresso input script is written to Li-bcc.pwi`**, popped `plan[0]` (`plan = []`), and stopped cleanly!

### Turn 4 — `Supervisor` (Programmatic Grounding Guard Fired → Forced `ReadFiles` → Verified Response!)
* **Round 1, Attempt 1** (`1,592` in / `95` out): `qwen3-14b-16k` tried to return `action_type='response'` directly without inspecting `Li-bcc.pwi`.
  **Our new `_validate_supervisor_action` grounding guard immediately intercepted it:**
  ```text
  [Supervisor schema attempt 1/3] Validation failed: Grounding error: response_text cites ['Li-bcc.pwi'],
  which you have not inspected yet. Call action_type='read_files' with filenames=['Li-bcc.pwi'] before returning action_type='response'.
  ```
* **Round 1, Attempt 2** (`1,705` in / `102` out): `Supervisor` immediately complied and emitted `action_type='read_files'`, `filenames=['Li-bcc.pwi']`, reading the real file from disk!
* **Round 2** (`2,088` in / `166` out): `Supervisor` returned a **100% grounded, accurate final answer** citing real on-disk values (`Li-bcc.pwi`, `Li-bcc.xyz`, `PBE`, `Li_pbe.UPF`, `lattice constant 3.5 Å`, `k-point grid 19x19x19`) and transitioned to `FINISH`!

---

## 4. Generated Script & Independent ASE Verification

`Li-bcc.pwi` generated by `qwen3-14b-16k` (parsed cleanly back via `ase.io.read(..., format="espresso-in")`):

```fortran
&CONTROL
   calculation      = 'scf'
   restart_mode     = 'from_scratch'
   outdir           = './out'
   prefix           = 'qe'
   disk_io          = 'low'
   pseudo_dir       = './pseudos_dummy'
/
&SYSTEM
   ibrav            = 0
   nat              = 2
   ntyp             = 1
   ecutwfc          = 40.0
   ecutrho          = 160.0
   occupations      = 'smearing'
   degauss          = 0.02
   smearing         = 'methfessel-paxton'
   input_dft        = 'PBE'
/
&ELECTRONS
   electron_maxstep = 100
   conv_thr         = 1e-06
/
&IONS
/
&CELL
/
&FCP
/
&RISM
/
ATOMIC_SPECIES
Li 6.94 Li_pbe.UPF

K_POINTS automatic
19 19 19  0 0 0

CELL_PARAMETERS angstrom
3.50000000000000 0.00000000000000 0.00000000000000
0.00000000000000 3.50000000000000 0.00000000000000
0.00000000000000 0.00000000000000 3.50000000000000

ATOMIC_POSITIONS angstrom
Li 0.0000000000 0.0000000000 0.0000000000
Li 1.7500000000 1.7500000000 1.7500000000
```

Independent round-trip verification (`ase.io.read`):
* `Li-bcc.xyz` → `Li2`, cell `[3.5, 3.5, 3.5] Å`, positions `(0, 0, 0)` and `(1.75, 1.75, 1.75) Å`.
* `Li-bcc.pwi` → `Li2`, cell `[3.5, 3.5, 3.5] Å`, `ibrav=0`, `nat=2`, `ntyp=1`, `ecutwfc=40.0 Ry`, `ecutrho=160.0 Ry`, `K_POINTS 19 19 19`, `disk_io='low'`, `conv_thr=1e-06`, `input_dft='PBE'`.

---

## 5. Before vs After Comparison (14B) & Full Model Ladder (Exp 05–08)

| Metric | Exp 05 — Cloud `gpt-oss-120b` | Exp 06 — Local `gpt-oss-20b-16k` | Exp 07b — Local `qwen3-14b-16k` *(before fix)* | **Exp 08 — Local `qwen3-14b-16k` *(after fix)*** |
| :--- | :--- | :--- | :--- | :--- |
| **Params / Memory** | `120B` MoE (Cloud) | `20.9B` MoE (`12 GB` GPU) | `14.8B` dense (`11 GB` GPU) | **`14.8B` dense (`11 GB` GPU)** |
| **Temperature / Reasoning** | `0.0` / default | `0.0` / medium | `0.0` / `none` | **`0.0` / `none`** |
| **Wall-clock duration** | `145.71 s` | `183.37 s` | `82.58 s` *(failed)* | **`91.82 s` (FASTEST PASS!)** |
| **LLM calls (Sup + DFT)** | `15` (`5 + 10`) | `15` (`6 + 9`) | `13` (`8 + 5`) | **`12` (`6 + 6`) — LOWEST!** |
| **Total tokens** | `54,168` | `49,790` | `35,957` | **`38,388` — LOWEST PASS!** |
| **Plan pruning** | Yes | Yes | **Failed (0/4)** | **Yes (3/3, programmatic)** |
| **Valid `.pwi` (ASE-verified)** | **Yes (`Li_bcc.pwi`)** | **Yes (`Li-bcc.pwi`)** | **No (hallucinated)** | **Yes (`Li-bcc.pwi`)** |
| **Final Verdict** | **FULL PASS** | **FULL PASS** | **FAIL (False Positive)** | **FULL PASS!** |

---

## 6. Minor Notes & Next Steps

1. **Minor non-blocking observation:** On Turn 2, `DFT_Agent` skipped calling `write_my_canvas` for `Li_pbe.UPF` (passing it via `past_steps` instead), and `Supervisor` initially phrased Step 2 as `"using the BEEF-vdW functional"` due to the BEEF-vdW note in `supervisor_prompt` — however, `find_pseudopotential` returned `Li_pbe.UPF`, `write_QE_script_w_ASE` used `PBE`, and `Supervisor` verified and accurately reported `PBE` after reading `Li-bcc.pwi`.
2. **Next downward step:** With deterministic `14B` (`qwen3-14b-16k`, `temperature=0.0`, `reasoning_effort='none'`) now passing cleanly in **91.82 s**, the codebase is ready to test the **8B tier (`qwen3:8b`, ~5.2 GB)** to find the true lower bound of parameter count for DREAMS!

---

## 7. Appendix — Raw Logs & Artifacts Reference

All artifacts are preserved in `runs/2026-12-06_22-41-34_testMessage_qwen3-14b-16k/`:
* `run_metadata.json`, `agent_stream.log`, `his.txt`, `token_usage.json`, `Li-bcc.xyz`, `Li-bcc.pwi`, `canvas.pickle`, `canvas.pickle.txt`.
