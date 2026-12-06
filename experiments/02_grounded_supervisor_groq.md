# Experiment 02 — Post-Refactor Verification: Grounded `Supervisor`, Full Token Telemetry & Isolated Run Folders (Groq, `openai/gpt-oss-120b`)

* **Run timestamp:** 2026-12-06, `20:42:58` – `20:45:53` (wall-clock duration: **174.53 s** / 2 min 55 s)
* **Git branch & commit:** `test-changes` (`72b6f36`, branched from `cleanup-and-logic-fixes`)
* **Environment:** Conda `dreams` (`Python 3.11.9`, `langchain==0.3.27`, `langgraph==0.2.53`, `langchain-openai==0.3.35`, `ase==3.30.0`), macOS Apple Silicon (local execution, no HPC cluster and no Quantum ESPRESSO)
* **LLM provider & model:** **Groq Cloud** (`https://api.groq.com/openai/v1`), model **`openai/gpt-oss-120b`** (`temperature = 0.0`, used for both `Supervisor` and `DFT_Agent`)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical prompt & dummy pseudopotential setup to [Experiment 01](01_dry_run_groq.md))
* **Run output folder:** `runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/` (preserved alongside Experiment 01)
* **Final status:** **PARTIAL PASS / SCHEMA ERROR ON FINAL STEP (`exit code 1`)** — all artifacts (`Li-bcc.xyz`, `Li_bcc_scfs.pwi`), full deduplicated token telemetry (`Supervisor` + `DFT_Agent`), isolated run folder + metadata, and **hallucination-free `Supervisor` file inspection (`ReadFiles`)** all succeeded, but the very last `Supervisor` call failed with HTTP `400 BadRequestError` (`json_validate_failed`) due to nested `anyOf` JSON-schema ambiguity (`{"action": {"response": {"response": "..."}}}`).

---

## 1. Objective & Summary of Code Changes Tested Since Experiment 01

This experiment repeats the exact baseline task from [Experiment 01](01_dry_run_groq.md) (`testMessage` on Groq `openai/gpt-oss-120b`) to empirically verify four major engineering milestones implemented on `cleanup-and-logic-fixes` (`ed32457` → `72b6f36`):

1. **Dead-code removal & OpenAI-compatible unification (`ed32457`, Krok 7):**
   * Removed **1,133 net lines** of unused/legacy code (Anthropic provider branch, LAMMPS/MD remnants, 12 unused tools/functions, 7 unused prompts, dangling prompt items, `eval(...)`, `import *`).
   * Unified `src/llm.py` strictly to `ChatOpenAI` and replaced `eval` with `parse_bool`.
2. **Centralized, deduplicated token accounting (`de97314`, Krok 8):**
   * Removed the duplicate `print_stream(agent_response)` call after `agent.stream(...)` in `worker_agent_node` (`src/planNexe2.py`), eliminating double logging in `his.txt` and double counting in `var.TOKEN_USAGE`.
   * Switched `Supervisor` to `.with_structured_output(..., include_raw=True)` and added `record_token_usage` in `src/utils.py` (with `message.id` deduplication via `var.SEEN_USAGE_MESSAGE_IDS` and `response_metadata["token_usage"]` fallback).
   * Added tracking for `Convergence_Helper` (`get_convergence_suggestions` in `src/tools.py`) and wrapped `graph.stream(...)` in `invoke.py` with `try ... finally` to always print/save the summary and export `token_usage.json`.
3. **Grounded `Supervisor` with live workspace visibility & `ReadFiles` loop (`d6b7e1f`, Krok 9):**
   * Removed the broken `.bind_tools(supervisor_tools)` chain on `Supervisor`.
   * Fixed `CANVAS.read("finished_job_list")` `KeyError` and added `CANVAS.snapshot()` (`src/myCANVAS.py`).
   * Added `list_working_dir_files()` and sandboxed `read_working_file()` (`src/utils.py`, strict realpath sandboxing inside `WORKING_DIRECTORY`, binary detection, 60%/40% head+tail truncation).
   * Extended `Act` with `ReadFiles(filenames, canvas_keys, reason)` + `FinalAct` fallback and implemented a bounded inspection loop (`MAX_SUPERVISOR_INSPECT_ROUNDS = 3`) in `supervisor_chain_node`.
   * Added explicit anti-hallucination instructions to `supervisor_prompt` requiring `ReadFiles` before quoting/summarizing generated files.
4. **Non-destructive, self-contained per-run experiment folders (`72b6f36`, Krok 10):**
   * Replaced fixed `WORKING_DIR` + `shutil.rmtree` with `RUNS_DIR: './runs'` and `create_run_directory()` (`YYYY-MM-DD_HH-MM-SS_<task>_<model>`).
   * Consolidated all outputs (`agent_stream.log`, `his.txt`, `token_usage.json`, `run_metadata.json`, `canvas.pickle*`, `resource_suggestions.db`, and DFT files) inside the run's own folder.

---

## 2. Run Configuration (`run_metadata.json`)

Unlike Experiment 01 (where configuration had to be reconstructed manually), `invoke.py` now automatically writes a secret-free `run_metadata.json` into the run folder:

```json
{
  "started_at": "2026-12-06 20:42:58",
  "git_branch": "test-changes",
  "git_commit": "72b6f36",
  "config_file": "local.yaml",
  "task_name": "testMessage",
  "prompt": "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40",
  "provider": "groq",
  "model": "openai/gpt-oss-120b",
  "supervisor_model": "openai/gpt-oss-120b",
  "worker_model": "openai/gpt-oss-120b",
  "temperature": 0.0,
  "pseudo_dir": "./pseudos_dummy",
  "working_dir": "./runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b",
  "save_dialogue": true
}
```

---

## 3. Step-by-Step Execution Trace

Reconstructed verbatim from `runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/his.txt`, `agent_stream.log`, `token_usage.json`, and stdout.

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>Act → Plan (3 steps)<br/>1,783 in / 479 out"]
    S1 -->|next = DFT_Agent<br/>assigned Step 1 only| D1["DFT_Agent Turn 1<br/>6 LLM calls / 5 tools<br/>22,328 in / 1,094 out<br/>(completed all 3 steps)"]
    D1 -->|CANVAS + Li_bcc_scfs.pwi<br/>on disk| S2["Supervisor Turn 2 (Round 1)<br/>Act → ReadFiles('Li_bcc_scfs.pwi')<br/>1,961 in / 335 out"]
    S2 -->|read_working_file()<br/>real .pwi injected| S3["Supervisor Turn 2 (Round 2)<br/>Drafted 100% verbatim Response<br/>HTTP 400 json_validate_failed"]
    S3 -->|finally block| SAVE["Saved token_usage.json,<br/>agent_stream.log, his.txt"]
```

### Turn 1 — `Supervisor` (Initial Planning)
* **Input:** `input = testMessage`, `plan = []`, `past_steps = []`, `<CANVAS State> = (empty)`, `<Working Directory Files> = (no artifact files generated yet)`, `<Inspected Files> = (none yet)`.
* **Token usage (now tracked!):** **`1,783` input / `479` output / `2,262` total**.
* **Decision (`Act -> Plan`):** produced a clean 3-step plan for `DFT_Agent`:
  1. `Create Li BCC structure` (`DFT_Agent`)
  2. `Find appropriate Li pseudopotential` (`DFT_Agent`)
  3. `Write input script for Li BCC with kspacing 0.1 and ecutwfc 40` (`DFT_Agent`)
* Set `next = 'DFT_Agent'`.

### Turn 1 — `DFT_Agent` (Executed All 3 Steps in One Turn)
* **Assigned task:** `step='Create Li BCC structure' agent='DFT_Agent'` with instruction `"Please only do this task! Do not do anything else!"` (while also showing the full overall objective).
* **Tool calls (6 LLM calls, `22,328` input tokens, `1,094` output tokens, zero duplicate logs):**
  1. `inspect_my_canvas()` → returned `"[]"` *(3,555 in / 106 out)*.
  2. `init_structure_data(element='Li', lattice='bcc', a=3.49)` → returned `Created atoms saved in ./runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/Li-bcc.xyz` *(3,579 in / 334 out)*.
  3. `write_my_canvas(key='Li_bcc_structure', value='./runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/Li-bcc.xyz')` → returned `Key 'Li_bcc_structure' successfully added.` *(3,655 in / 94 out)*.
  4. `find_pseudopotential(element='Li')` → returned `Li_pbe.UPF under ./pseudos_dummy` *(3,729 in / 68 out)*.
  5. `write_QE_script_w_ASE(...)` with valid parameters (`calculation='scf'`, `ibrav=0`, `nat=2`, `ntyp=1`, `ecutwfc=40`, `ecutrho=160`, `kspacing=0.1`, `input_dft='PBE'`, `ppfiles=['Li_pbe.UPF']`, `filename='Li_bcc_scfs.pwi'`, `disk_io='low'` [overridden to `'none'`], `ready_to_run_job` omitted → defaulted to `False`) → wrote `Li_bcc_scfs.pwi` and recorded `'scratch_job_list': ['Li_bcc_scfs.pwi']` on `CANVAS` *(3,781 in / 454 out)*.
  6. **Report to `Supervisor`:** `Intermediate Answer: Created Li BCC structure, located pseudopotential, and generated QE input script Li_bcc_scfs.pwi; details recorded on the CANVAS.` *(4,029 in / 38 out)* — logged **exactly once** in `his.txt`.

### Turn 2, Round 1 — `Supervisor` (Live Workspace Verification via `ReadFiles`)
* **Input:** `Supervisor` received the live `<CANVAS State>` (`Li_bcc_structure`, `scratch_job_list`), live `<Working Directory Files>` (`Li-bcc.xyz`, `Li_bcc_scfs.pwi`), and `past_steps`.
* Because it could see directly on disk and on `CANVAS` that `Li_bcc_scfs.pwi` had already been generated, `Supervisor` **did not waste Turns 2 and 3** re-dispatching `DFT_Agent`.
* **Token usage:** **`1,961` input / `335` output / `2,296` total**.
* **Decision (`Act -> ReadFiles`):** obeyed Requirement #4 and requested real file inspection:
  ```text
  [Supervisor ReadFiles round 1/3] reason='Verify the generated QE input script before providing final response.', filenames=['Li_bcc_scfs.pwi'], canvas_keys=[]
  ```
* `supervisor_chain_node` executed `read_working_file('Li_bcc_scfs.pwi')` inside the working-directory sandbox, logged the full contents to `his.txt`, and injected the real file into `<Inspected Files>`.

### Turn 2, Round 2 — `Supervisor` (Grounded `Response` Drafted, Rejected by Groq Schema Validator)
* `Supervisor` invoked `active_chain` with the real `Li_bcc_scfs.pwi` in `<Inspected Files>`.
* The model generated a **100% physically accurate, verbatim final response** quoting the exact ASE-generated file (see Section 5.1), **with zero hallucinations**.
* However, the JSON wrapper emitted by the model was:
  ```json
  {
    "action": {
      "response": {
        "response": "The requested Quantum ESPRESSO input script..."
      }
    }
  }
  ```
  instead of `{"action": {"response": "..."}}`.
* Groq's server-side JSON Schema validator rejected the completion with HTTP `400 BadRequestError` (`code: 'json_validate_failed'`), terminating the run with `exit code 1`.
* **Graceful cleanup (`try ... finally`):** despite the exception, `invoke.py` still computed and saved the full `Token Usage Summary` to stdout, `agent_stream.log`, `his.txt`, and `token_usage.json`.

---

## 4. Comparison: Experiment 01 vs. Experiment 02

| Metric / Aspect | Experiment 01 (`59763f5`) | Experiment 02 (`72b6f36`) | Delta / Verdict |
| :--- | :--- | :--- | :--- |
| **Run folder isolation** | Fixed `./runs/test_dry_run` (deleted on rerun) + separate `./log/` | Unique `./runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/` with all logs & metadata | **Fixed & Verified** — Exp 01 untouched |
| **Generated `.xyz` & `.pwi`** | Valid ASE `Li-bcc.xyz` + `Li_bcc_scfs.pwi` (`ibrav=0`, `nat=2`, `19×19×19`) | Identical valid ASE `Li-bcc.xyz` + `Li_bcc_scfs.pwi` | **Preserved** |
| **`Supervisor` file access** | Blind to disk & `CANVAS`; `.bind_tools()` silently overridden | Live `<CANVAS State>` + `<Working Directory Files>` + working `ReadFiles` loop | **Fixed & Verified** |
| **`Supervisor` hallucination** | **Severe:** fabricated `ibrav=1`, `celldm(1)=3.51` (Bohr/Å error), `K_POINTS 8 8 8` | **Eliminated:** drafted verbatim ASE script (`ibrav=0`, `nat=2`, `3.49 Å`, `19×19×19`, `Li_pbe.UPF`) | **Hallucination eliminated** |
| **`Supervisor` token tracking** | Not logged (0 visibility) | **Tracked:** 2 calls (`3,744` in / `814` out / `4,558` total)* | **Fixed & Verified** |
| **Duplicate logging in `his.txt`** | Yes (final worker message & tokens written 2× per turn) | **0 duplicates** (`message.id` deduplication + duplicate `print_stream` removed) | **Fixed & Verified** |
| **`DFT_Agent` LLM calls** | 12 calls (across 3 turns) | **6 calls** (1 turn — worker completed all 3 steps) | **−50% calls** *(see Scope Creep caveat)* |
| **`DFT_Agent` input tokens** | `44,356` | **`22,328`** | **−49.7% input tokens** |
| **Total logged tokens** | `46,345` *(DFT only; Supervisor missing)* | **`27,980`** *(Supervisor + DFT combined; `token_usage.json` exported)* | **Complete telemetry** |
| **Wall-clock duration** | `183 s` (3 min 3 s) | `174.53 s` (2 min 55 s) | Still dominated by Groq Free Tier TPM backoff |
| **Exit status** | `exit code 0` *(with hallucinated answer)* | `exit code 1` *(HTTP 400 `json_validate_failed` on final `Act` union)* | **New schema bug identified** |

*\*Note: the rejected 3rd `Supervisor` call returned HTTP 400 before completion, so Groq returned no token usage metadata for that failed request.*

---

## 5. Detailed Evaluation: What Worked vs. Errors & Root Causes

### 5.1. Proof That `Supervisor` Hallucination Is Eliminated

Comparing the actual disk file `runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/Li_bcc_scfs.pwi` against the text drafted by `Supervisor` in the `failed_generation` payload after `ReadFiles`:

| Parameter | Actual Disk File (`Li_bcc_scfs.pwi`) | Experiment 01 `Supervisor` (Hallucinated) | Experiment 02 `Supervisor` (After `ReadFiles`) |
| :--- | :--- | :--- | :--- |
| `ibrav` / `nat` | `ibrav = 0`, `nat = 2` | `ibrav = 1`, `nat = 1` *(wrong)* | `ibrav = 0`, `nat = 2` **(exact match)** |
| Cell / units | `CELL_PARAMETERS angstrom`, `a = 3.49 Å` | `celldm(1) = 3.51` *(Bohr/Å confusion)* | `CELL_PARAMETERS angstrom`, `3.49000000000000` **(exact match)** |
| `K_POINTS` | `19 19 19 0 0 0` | `8 8 8 0 0 0` *(wrong)* | `19 19 19 0 0 0` **(exact match)** |
| `pseudo_dir` / PP | `'./pseudos_dummy'`, `Li 6.94 Li_pbe.UPF` | `'./pseudo'` *(invented)* | `'./pseudos_dummy'`, `Li 6.94 Li_pbe.UPF` **(exact match)** |
| `ecutwfc` / `ecutrho` / `input_dft` | `40.0`, `160.0`, `'PBE'` | `ecutrho` & `input_dft` omitted | `40.0`, `160.0`, `'PBE'` **(exact match)** |
| `smearing` / `degauss` / `conv_thr` | `'methfessel-paxton'`, `0.02`, `1e-06` | `'marzari-vanderbilt'`, `0.01`, `1.0d-8` | `'methfessel-paxton'`, `0.02`, `1e-06` **(exact match)** |

### 5.2. Error 1 (Blocking): HTTP 400 `json_validate_failed` Caused by Nested `anyOf` Union Schema

* **Symptom:**
  ```text
  openai.BadRequestError: Error code: 400 - {'error': {'message':
  "Generated JSON does not match the expected schema. ...
  Error: jsonschema: '/action' does not validate with /properties/action/anyOf/0/$ref/required:
  missing properties: 'steps'", 'code': 'json_validate_failed',
  'failed_generation': '{"action": {"response": {"response": "..."}}}'}}
  ```
* **Root cause (code-level, reproducible and easy to fix):**
  1. In `src/planNexe2.py`, `Act` defines `action: Union[Plan, Response, ReadFiles]`, which Pydantic serializes into an **untagged 3-way `anyOf` JSON Schema**.
  2. Inside `Response`, the single field is also named **`response`** (`class Response: response: str`), colliding semantically with the variant name `Response`.
  3. Under `langchain-openai==0.3.35`, `llm.with_structured_output(Act, include_raw=True)` defaults to `method="json_schema"` (strict server-side JSON-schema validation via `chat.completions.parse()`). With 3 union branches and no explicit discriminator field, the model tried to disambiguate the branch by wrapping `"response": {"response": "..."}` inside `"action"`.
  4. Groq rejected the response immediately with HTTP 400 instead of letting LangChain parse/retry it.
* **Recommended fix (for the next commit on `test-changes`):**
  * Replace the nested `Union[Plan, Response, ReadFiles]` (`anyOf`) in `Act` with a **flat, single-object discriminated schema** (`action_type: Literal["plan", "read_files", "response"]`, `steps: Optional[List[myStep]] = None`, `filenames: Optional[List[str]] = None`, `canvas_keys: Optional[List[str]] = None`, `reason: Optional[str] = None`, `response_text: Optional[str] = None`).
  * Eliminating `anyOf` and renaming `response` → `response_text` removes the nesting ambiguity completely and dramatically improves reliability on **smaller local open-weight models** (Ollama/vLLM 7B–27B) as well.
  * Additionally, adding a single bounded retry on `openai.BadRequestError` (`json_validate_failed`) in `supervisor_chain_node` protects long multi-hour HPC runs from crashing on transient formatting slips.

### 5.3. Secondary Findings & Observations

1. **`PydanticSerializationUnexpectedValue` Warning Still Appears (Root Cause Clarified):**
   * In Experiment 01 we hypothesized this warning came from `.bind_tools(supervisor_tools)`. Experiment 02 **disproved that** — even after removing `.bind_tools()`, `pydantic/main.py:520` still emitted:
     `PydanticSerializationUnexpectedValue(Expected 'none' - serialized value may not be as expected [field_name='parsed', input_value=Act(...), input_type=Act])`.
   * **True cause:** inside `langchain-openai==0.3.35`, `with_structured_output(..., include_raw=True)` calls `openai`'s `completions.parse()`, returning a `ParsedChatCompletion` object whose generic `parsed` field is serialized when LangChain builds `AIMessage.response_metadata`. It is purely cosmetic/non-blocking (and switching to `method="function_calling"` or a flat schema/custom parsing eliminates it).
2. **`DFT_Agent` Scope Creep (Ignoring `"Please only do this task!"`):**
   * `Supervisor` assigned only Step 1 (`Create Li BCC structure`), yet `DFT_Agent` completed Steps 1, 2, and 3 in one turn because `worker_agent_node` still injects `Here is the overall objective: {state["input"]}`.
   * On `testMessage` this cut `DFT_Agent` tokens in half (and `Supervisor`'s new `<Working Directory Files>` visibility gracefully recognized the finished file), **but** on multi-stage HPC workflows (`userMessage_4`–`userMessage_12`), unchecked worker scope creep could bypass `Supervisor` decision gates.
3. **`scratch_job_list` vs. `ready_to_run_job_list` on `CANVAS`:**
   * `DFT_Agent` omitted `ready_to_run_job=True` in `write_QE_script_w_ASE`, so the script landed under `scratch_job_list` rather than `ready_to_run_job_list`. This is benign for `testMessage` (no HPC submission requested), but worth watching in HPC tasks where `HPC_Agent` reads `ready_to_run_job_list`.
4. **Groq Free Tier TPM Bottleneck Remains the Wall-Clock Limiter:**
   * Even with 50% fewer calls (8 vs 16), the run still took `174.53 s` because each `DFT_Agent` call sends `3,555–4,029` input tokens (system prompt + 17 tool schemas), hitting Groq's Free Tier TPM window between tool calls. Compressing tool schemas/prompts or running locally via Ollama/vLLM remains high priority (Etap 5).

---

## 6. Next Action Item

1. Refactor `Act` / `FinalAct` in `src/planNexe2.py` from nested `Union[Plan, Response, ReadFiles]` (`anyOf`) to a **flat discriminated schema** (`action_type: Literal["plan", "read_files", "response"]`, `response_text`, etc.) and add a clean retry guard on `json_validate_failed`.
2. Re-run `testMessage` on Groq (`Experiment 03`) to verify a clean **`exit code 0`** with verified verbatim `Supervisor` response and complete token telemetry.

---

## 7. Appendix — Raw Logs & Artifacts Reference

All raw artifacts from this run are preserved locally in `runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/`:
* `run_metadata.json` — sanitized run configuration, Git branch (`test-changes`), commit (`72b6f36`).
* `agent_stream.log` — high-level graph transitions (`Supervisor` ↔ `DFT_Agent`) + final `Token Usage Summary`.
* `his.txt` — complete deduplicated transcript including `[Supervisor ReadFiles round 1/3]` and verbatim `Li_bcc_scfs.pwi` injection.
* `token_usage.json` — per-call and per-agent token breakdown (8 calls, `26,072` in / `1,908` out / `27,980` total, `174.53 s`).
* `Li-bcc.xyz`, `Li_bcc_scfs.pwi`, `canvas.pickle`, `canvas.pickle.txt` — generated ASE/QE and blackboard artifacts.
