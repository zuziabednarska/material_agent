# Experiment 05 — End-to-End Clean Run: Hardened `write_QE_script_w_ASE`, Worker Retry Guard & Rate-Limit Resilience (Groq, `openai/gpt-oss-120b`)

* **Run timestamp:** 2026-12-06, `21:28:29` – `21:30:55` (wall-clock duration: **145.71 s** / 2 min 26 s)
  *(Note: an initial verification run at `21:25:01`–`21:27:37` already validated every planning/tool fix cleanly through `Li_bcc.scf.pwi` generation before hitting Groq Free Tier's `429 RateLimitError` under default `max_retries=2`; adding `LLM_MAX_RETRIES=8` in `src/llm.py` produced this complete `exit code 0` run.)*
* **Git branch & commit:** `test-changes` (based on `4875a43` + fixes in `src/tools.py`, `src/planNexe2.py`, and `src/llm.py`)
* **Environment:** Conda `dreams` (`Python 3.11.9`, `langchain==0.3.27`, `langgraph==0.2.53`, `langchain-openai==0.3.35`, `ase==3.30.0`), macOS Apple Silicon (local execution, no HPC cluster and no Quantum ESPRESSO)
* **LLM provider & model:** **Groq Cloud** (`https://api.groq.com/openai/v1`), model **`openai/gpt-oss-120b`** (`temperature = 0.0`, `max_retries = 8`, used for both `Supervisor` and `DFT_Agent`)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical baseline prompt & `./pseudos_dummy/Li_pbe.UPF` setup to [Experiment 01](01_dry_run_groq.md)–[Experiment 04](04_json_schema_flat_act_groq.md))
* **Run output folder:** `runs/2026-12-06_21-28-29_testMessage_gpt-oss-120b/` *(pre-retry run also preserved in `runs/2026-12-06_21-25-01_testMessage_gpt-oss-120b/`)*
* **Final status:** **FULL PASS (`exit code 0`)** — **0 schema errors, 0 tool errors, 0 retries, 0 hallucinations!** `Supervisor` generated a complete 3-step plan, `DFT_Agent` strictly obeyed single-step scoping across all 3 turns, `write_QE_script_w_ASE` succeeded on its 1st call producing a physically valid `Li_bcc.pwi` (preserving `disk_io='low'`), and `Supervisor` verified `Li_bcc.pwi` via `ReadFiles` before issuing a grounded final answer.

---

## 1. Pre-Fix Audit Against Upstream `main`

Before editing any tools or prompts, we audited upstream `main` (`git show main:src/tools.py`, `main:src/prompt.py`, `main:src/planNexe2.py`) to verify whether our earlier refactors had accidentally removed working logic:

| File / Component | Upstream `main` | Verdict |
| :--- | :--- | :--- |
| `src/tools.py` (`write_QE_script_w_ASE`) | Required all **21** parameters (`ibrav`, `nat`, `ntyp`, `ecutrho`, etc. with no defaults); used `if os.path.exists(inputAtomsDir): raise ValueError("Job ... failed or did not converge")` (which matched `WORKING_DIRECTORY` when `inputAtomsDir=""`); hardcoded `disk_io = 'none'`. | **All Experiment 04 tool bugs were inherited verbatim from upstream `main`** — none were introduced by our refactors. |
| `src/prompt.py` (`dft_agent_prompt`) | Already stated `"Always generate conventional cell with ibrav=0"`, `"conv_thr should be 1e-6"`, and `"follow the tasks given"`. | Our Krok 12 single-step scoping refinement preserved all upstream rules and fixed scope creep cleanly; no further prompt change needed. |
| `src/planNexe2.py` (`supervisor_prompt`, `worker_agent_node`) | Had no prerequisite rule requiring structure creation before writing `.pwi` scripts, and no `BadRequestError` retry guard in `worker_agent_node`. | Adding a general structure-creation prerequisite line in `supervisor_prompt` and a bounded retry guard in `worker_agent_node` strictly improves upon upstream `main`. |

---

## 2. Summary of Code & Prompt Fixes Tested Since Experiment 04

1. **Hardened `write_QE_script_w_ASE` in `src/tools.py`:**
   * Reduced required JSON-schema arguments from **21 down to 4** truly mandatory inputs (`listofElements`, `ppfiles`, `filename`, `inputAtomsDir`) while keeping all 19 remaining parameters backward-compatible with safe concrete-type defaults (`ibrav=0`, `nat=0`, `ntyp=0`, `ecutwfc=50.0`, `ecutrho=0.0`, `calculation='scf'`, `restart_mode='from_scratch'`, `prefix='qe'`, `disk_io='low'`, `occupations='smearing'`, `smearing='methfessel-paxton'`, `degauss=0.02`, `conv_thr=1e-6`, `electron_maxstep=100`, `kspacing=0.2`, `input_dft='PBE'`, `ensembleCalculation=False`, `ready_to_run_job=False`, `additional_input={}`).
   * Used concrete defaults (`0` / `0.0`) rather than `Optional[...]` so `convert_to_openai_tool(write_QE_script_w_ASE)` contains **0 `anyOf`** entries.
   * Auto-derived `nat = len(atoms)` and `ntyp = len(set(atoms.get_chemical_symbols()))` directly from the loaded ASE `Atoms` object, and defaulted `ecutrho = ecutwfc * 4.0` when `ecutrho <= 0`.
   * Validated `ibrav != 0`, empty `inputAtomsDir`, directory `inputAtomsDir`, and missing files upfront with clear, actionable return strings instead of raising misleading `ValueError("Job  failed or did not converge")`.
2. **Bounded worker retry guard & planning prerequisite in `src/planNexe2.py`:**
   * Wrapped `agent.stream(...)` inside `worker_agent_node` in a bounded retry loop (`MAX_WORKER_TOOL_RETRIES = 2`) catching `openai.BadRequestError` (`tool_use_failed`), logging retry events to stdout/`his.txt`, injecting a `[Tool-Call Format Correction]` hint, using unique `thread_id`s per attempt, and guarding `agent_response is None`.
   * Added a single general prerequisite sentence to `supervisor_prompt` (`<Instructions>` #1): *before any step that writes a Quantum ESPRESSO input script, always include an explicit step to create or locate the atomic structure file (`.xyz`/`.traj`) if none exists yet in `<Working Directory Files>` or `<CANVAS State>`*.
3. **Configurable API retry resilience in `src/llm.py`:**
   * Exposed `LLM_MAX_RETRIES` in `get_llm()` (default **`8`**, up from OpenAI SDK's default `2`), allowing transient `429 RateLimitError` TPM windows on Groq Free Tier (observed in our `21:25:01` run right after `Li_bcc.scf.pwi` was written) to back off cleanly without aborting mid-workflow.

---

## 3. Run Configuration (`run_metadata.json`)

```json
{
  "started_at": "2026-12-06 21:28:29",
  "git_branch": "test-changes",
  "git_commit": "4875a43",
  "config_file": "local.yaml",
  "task_name": "testMessage",
  "prompt": "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40",
  "provider": "groq",
  "model": "openai/gpt-oss-120b",
  "supervisor_model": "openai/gpt-oss-120b",
  "worker_model": "openai/gpt-oss-120b",
  "temperature": 0.0,
  "pseudo_dir": "./pseudos_dummy",
  "working_dir": "./runs/2026-12-06_21-28-29_testMessage_gpt-oss-120b",
  "save_dialogue": true
}
```

*(Note: `git_commit` reflects `HEAD` prior to committing this experiment's patches and report.)*

---

## 4. Step-by-Step Execution Trace

Reconstructed verbatim from `runs/2026-12-06_21-28-29_testMessage_gpt-oss-120b/agent_stream.log`, `his.txt`, `token_usage.json`, `canvas.pickle.txt`, and `Li_bcc.pwi`.

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>Plan: 3 atomic steps<br/>1,849 in / 506 out | 0 retries"]
    S1 -->|Step 1: Create Li BCC| D1["DFT_Agent Turn 1<br/>init_structure_data + canvas<br/>3 calls | 12,401 tok"]
    D1 -->|Li-bcc.xyz| S2["Supervisor Turn 2<br/>Plan: 2 remaining steps<br/>2,023 in / 508 out | 0 retries"]
    S2 -->|Step 2: Find Li PP| D2["DFT_Agent Turn 2<br/>find_pseudopotential + canvas<br/>3 calls | 12,260 tok"]
    D2 -->|Li_pbe.UPF| S3["Supervisor Turn 3<br/>Plan: 1 remaining step<br/>2,039 in / 396 out | 0 retries"]
    S3 -->|Step 3: Write Li_bcc.pwi| D3["DFT_Agent Turn 3<br/>write_QE_script_w_ASE (1st try!)<br/>4 calls | 16,944 tok"]
    D3 -->|Li_bcc.pwi| S4R["Supervisor Turn 4 (Round 1)<br/>ReadFiles: ['Li_bcc.pwi']<br/>2,055 in / 308 out"]
    S4R -->|Verified file content| S4F["Supervisor Turn 4 (Round 2)<br/>Grounded Final Response<br/>2,423 in / 456 out"]
    S4F --> FINISH([END / exit code 0])
```

### Turn 1 — `Supervisor` (Initial 3-Step Plan)
* **Tokens:** `1,849` in / `506` out (`2,355` total), **0 errors, 0 retries**.
* **Decision (`action_type='plan'`):**
  1. `Create Li BCC crystal structure file (e.g., Li_bcc.xyz) in the working directory.` (`DFT_Agent`)
  2. `Locate or download an appropriate Li pseudopotential compatible with the chosen functional and place it in the working directory.` (`DFT_Agent`)
  3. `Write a Quantum ESPRESSO input script (Li_bcc.pwi) using the created Li BCC structure, the found pseudopotential, kspacing 0.1 Å⁻¹, and ecutwfc 40 Ry.` (`DFT_Agent`)

### Turn 1 — `DFT_Agent` (Step 1 Only: Create Li BCC Structure)
* **Calls (3 LLM calls, `12,087` in / `314` out / `12,401` total):**
  1. `init_structure_data(element='Li', lattice='bcc', a=3.49)` → saved `./runs/2026-12-06_21-28-29_testMessage_gpt-oss-120b/Li-bcc.xyz`.
  2. `write_my_canvas(key='Li_bcc_structure_file', value='Li-bcc.xyz')` → added.
  3. **Stopped cleanly:** `Intermediate Answer: Li BCC structure file created and recorded on the CANVAS.`

### Turn 2 — `Supervisor` (Plan Update)
* **Tokens:** `2,023` in / `508` out (`2,531` total), **0 errors, 0 retries**.
* **Decision (`action_type='plan'`):** trimmed Step 1 and kept Steps 2–3.

### Turn 2 — `DFT_Agent` (Step 2 Only: Find Pseudopotential)
* **Calls (3 LLM calls, `12,060` in / `200` out / `12,260` total):**
  1. `find_pseudopotential(element='Li')` → `Li_pbe.UPF under ./pseudos_dummy`.
  2. `write_my_canvas(key='Li_pseudopotential', value='Li_pbe.UPF', overwrite=True)` → added.
  3. **Stopped cleanly:** `Intermediate Answer: Li pseudopotential (Li_pbe.UPF) located and recorded on the CANVAS.`

### Turn 3 — `Supervisor` (Plan Update)
* **Tokens:** `2,039` in / `396` out (`2,435` total), **0 errors, 0 retries**.
* **Decision (`action_type='plan'`):** trimmed Step 2 and assigned Step 3 (`Write a Quantum ESPRESSO input script (Li_bcc.pwi) for the Li BCC structure using the located pseudopotential (Li_pbe.UPF), with kspacing 0.1 Å⁻¹ and ecutwfc 40 Ry.`).

### Turn 3 — `DFT_Agent` (Step 3 Only: Write QE Script — First-Try Success!)
* **Calls (4 LLM calls, `16,318` in / `626` out / `16,944` total):**
  1. `inspect_my_canvas()` → `['Li_bcc_structure_file', 'Li_pseudopotential']`.
  2. `read_my_canvas(key='Li_bcc_structure_file')` → `Li-bcc.xyz`.
  3. `write_QE_script_w_ASE` called with **only 10 clean arguments** (omitting `nat`, `ntyp`, `ecutrho`, `disk_io`, `prefix`, `restart_mode`, `electron_maxstep`, `ensembleCalculation`, `calculation`, `degauss`, `input_dft`, `ready_to_run_job` — all cleanly populated by our new defaults/auto-computation!):
     ```python
     write_QE_script_w_ASE(
         conv_thr=1e-06,
         ecutwfc=40,
         filename='Li_bcc.pwi',
         ibrav=0,
         inputAtomsDir='Li-bcc.xyz',
         kspacing=0.1,
         listofElements=['Li'],
         occupations='smearing',
         ppfiles=['Li_pbe.UPF'],
         smearing='methfessel-paxton',
     )
     ```
     → **`Quantum Espresso input script is written to Li_bcc.pwi`** (1st call, 0 errors!).
  4. **Stopped cleanly:** `Intermediate Answer: Li_bcc.pwi input script created and recorded on the CANVAS.`

### Turn 4 — `Supervisor` (`ReadFiles` Verification + Grounded Final Response)
* **Round 1 (`action_type='read_files'`, `2,055` in / `308` out):**
  * Requested `filenames=['Li_bcc.pwi']`, reason: *"Verify the generated Quantum ESPRESSO input script matches the requested parameters (kspacing 0.1 Å⁻¹, ecutwfc 40 Ry) before providing final response."*
  * Sandbox helper `read_working_file()` injected the exact on-disk contents of `Li_bcc.pwi` into `<Inspected Files>`.
* **Round 2 (`action_type='response'`, `2,423` in / `456` out):**
  * Returned verified, hallucination-free response and transitioned to `FINISH`:
    > *The requested Quantum ESPRESSO input script for the Li BCC structure with kspacing 0.1 Å⁻¹ and ecutwfc 40 Ry has been generated and saved as Li_bcc.pwi in the working directory. The script uses the Li pseudopotential Li_pbe.UPF and includes the specified parameters (kspacing 0.1 Å⁻¹, ecutwfc 40 Ry, PBE functional).*

---

## 5. Generated Quantum ESPRESSO Script (`Li_bcc.pwi`)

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
3.49000000000000 0.00000000000000 0.00000000000000
0.00000000000000 3.49000000000000 0.00000000000000
0.00000000000000 0.00000000000000 3.49000000000000

ATOMIC_POSITIONS angstrom
Li 0.0000000000 0.0000000000 0.0000000000
Li 1.7450000000 1.7450000000 1.7450000000
```

Physical & technical verification of `Li_bcc.pwi`:
* **Conventional 2-atom BCC Li cell:** $a = 3.49\text{ Å}$, fractional positions $(0,0,0)$ and $(0.5, 0.5, 0.5)$ → `nat = 2`, `ntyp = 1`, `ibrav = 0`, explicit `CELL_PARAMETERS angstrom`.
* **Cutoffs:** `ecutwfc = 40.0 Ry` (user-requested), `ecutrho = 160.0 Ry` (auto-computed $4 \times \text{ecutwfc}$).
* **K-point mesh:** `19 19 19 0 0 0` (correctly computed from `kspacing = 0.1 Å⁻¹` on $a = 3.49\text{ Å}$).
* **Metallic smearing & SCF convergence:** `occupations = 'smearing'`, `smearing = 'methfessel-paxton'`, `degauss = 0.02`, `conv_thr = 1e-06`, `input_dft = 'PBE'`.
* **Disk I/O bug fixed:** `disk_io = 'low'` preserved (no longer silently overwritten to `'none'`).

---

## 6. Comparison Across Experiments 01–05

| Metric / Aspect | Exp 01 (`59763f5`) | Exp 02 (`72b6f36`) | Exp 03 (`412b4f6`) | Exp 04 (`4875a43`) | **Exp 05 (this run)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exit code & outcome** | `0` *(hallucinated final script)* | `1` (`400 json_validate_failed`) | `1` (`400 tool_use_failed`) | `1` (`400 tool_use_failed`) | **`0` (FULL CLEAN PASS)** |
| **`Supervisor` schema & method** | Nested 2-way `Union` (`json_schema`) | Nested 3-way `Union` (`json_schema`) | Flat (`function_calling`) | Flat (`json_schema`) | **Flat (`json_schema`)** |
| **`Supervisor` errors / retries** | 0 *(ungrounded)* | 1 fatal (`anyOf`) | 3 (`'act'` ≠ `'Act'`) | 0 | **0 (across all 5 calls)** |
| **`Supervisor` `ReadFiles` grounding** | No *(hallucinated `.pwi`)* | Yes *(read real `.pwi`)* | Not reached | Not reached | **Yes (`Li_bcc.pwi` verified)** |
| **`DFT_Agent` single-step obedience** | Yes (3 turns) | No (scope creep) | Yes | Yes | **Yes (all 3 turns)** |
| **`write_QE_script_w_ASE` errors** | 0 | 0 | Not reached | 4 (3 runtime + 1 HTTP 400) | **0 (succeeded on 1st call!)** |
| **Total LLM calls** | 12 DFT *(Sup unlogged)* | 8 (2 Sup + 6 DFT) | 4 (1 Sup + 3 DFT) | 13 (2 Sup + 11 DFT) | **15 (5 Sup + 10 DFT)** |
| **Total tokens (in / out / total)** | `46,345` *(DFT only)* | `27,980` | `13,932` | `53,019` | **`54,168` (`50,854` / `3,314`)** |
| **Wall-clock duration** | `183 s` | `174.53 s` | `98.75 s` | `239.69 s` | **`145.71 s`** |

---

## 7. Remaining Minor Observations (Non-Blocking)

1. **Cosmetic `PydanticSerializationUnexpectedValue` warning:** `langchain-openai` emits a harmless serializer `UserWarning` when `method="json_schema"` + `include_raw=True` serializes `ParsedChatCompletion.parsed` (`Act`). It has zero impact on parsing, token tracking, or execution.
2. **Pre-retry Free Tier `429` observation (`21:25:01` run):** Under Groq Free Tier's 8,000 TPM cap, OpenAI SDK's default `max_retries=2` was insufficient for a 15-call session (~54k tokens). Increasing `LLM_MAX_RETRIES` to `8` in `src/llm.py` resolved this completely and even cut total wall-clock time to **145.71 s** (faster than Exp 01, 02, and 04).
3. **Ready for local model & HPC benchmarking:** With the end-to-end orchestration, flat zero-`anyOf` schemas, 4-required-argument `write_QE_script_w_ASE`, worker retry guard, and grounded `ReadFiles` loop all verified on `testMessage`, the codebase is now ready to benchmark open-weight local models (Ollama/vLLM) and more complex multi-step DFT tasks (convergence tests / EOS).

---

## 8. Appendix — Raw Logs & Artifacts Reference

* **Final passing run:** `runs/2026-12-06_21-28-29_testMessage_gpt-oss-120b/`
  * `run_metadata.json` — sanitized configuration (`test-changes`, `openai/gpt-oss-120b`).
  * `agent_stream.log` — complete graph state transitions (`Supervisor` ×4 turns, `DFT_Agent` ×3 turns) + `Token Usage Summary`.
  * `his.txt` — complete deduplicated transcript of all 15 LLM calls including `ReadFiles` inspection of `Li_bcc.pwi`.
  * `token_usage.json` — exact per-call and per-agent token accounting (`15` calls: `5` Supervisor + `10` DFT_Agent, `50,854` in / `3,314` out / `54,168` total, `145.71 s`).
  * `Li-bcc.xyz`, `Li_bcc.pwi`, `canvas.pickle`, `canvas.pickle.txt` — generated crystal structure, Quantum ESPRESSO input script, and final `CANVAS` state.
* **Initial pre-`LLM_MAX_RETRIES` verification run (preserved):** `runs/2026-12-06_21-25-01_testMessage_gpt-oss-120b/` (`13` calls, `48,991` tokens, `155.24 s`, cleanly generated `Li-bcc.xyz` + `Li_bcc.scf.pwi` before hitting Groq `429` under `max_retries=2`).
