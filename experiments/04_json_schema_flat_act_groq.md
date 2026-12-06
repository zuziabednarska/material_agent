# Experiment 04 — Flat `Act` with `json_schema`: `Supervisor` Verified, Exposing `write_QE_script_w_ASE` 22-Parameter Bottleneck (Groq, `openai/gpt-oss-120b`)

* **Run timestamp:** 2026-12-06, `21:12:47` – `21:16:47` (wall-clock duration: **239.69 s** / 4 min 0 s)
* **Git branch & commit:** `test-changes` (based on `7b772b3` + `method="json_schema"` flat-schema patch in `src/planNexe2.py`)
* **Environment:** Conda `dreams` (`Python 3.11.9`, `langchain==0.3.27`, `langgraph==0.2.53`, `langchain-openai==0.3.35`, `ase==3.30.0`), macOS Apple Silicon (local execution, no HPC cluster and no Quantum ESPRESSO)
* **LLM provider & model:** **Groq Cloud** (`https://api.groq.com/openai/v1`), model **`openai/gpt-oss-120b`** (`temperature = 0.0`, used for both `Supervisor` and `DFT_Agent`)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical baseline prompt & `./pseudos_dummy/Li_pbe.UPF` setup to [Experiment 01](01_dry_run_groq.md)–[Experiment 03](03_flat_schema_single_step_groq.md))
* **Run output folder:** `runs/2026-12-06_21-12-47_testMessage_gpt-oss-120b/` (preserved alongside Experiments 01–03)
* **Final status:** **PARTIAL PASS / WORKER TOOL-CALL ERROR (`exit code 1`)** — **`Supervisor` succeeded 100% cleanly on both turns** (0 schema errors, 0 retries needed!) and **`DFT_Agent` obeyed single-step scoping on Turn 1**, but the run failed inside `DFT_Agent` Turn 2 with HTTP `400 BadRequestError` (`tool_use_failed`) after `write_QE_script_w_ASE`'s 22-parameter schema tripped over redundant required fields (`ibrav`, `nat`, `ntyp`).

---

## 1. Objective & Summary of Code Changes Tested Since Experiment 03

Following the tool-name casing failure (`'act'` vs `'Act'`) in [Experiment 03](03_flat_schema_single_step_groq.md), we made three targeted fixes in `src/planNexe2.py`:

1. **Switched flat `Act` / `FinalAct` to `method="json_schema"` (`include_raw=True`):**
   * Verified locally via `openai.lib._pydantic.to_strict_json_schema(Act)` that both `Act` and `FinalAct` contain **0 `anyOf`** entries and require all flat keys (`action_type`, `steps`, `filenames`, `canvas_keys`, `reason`, `response_text`).
   * Because `json_schema` does not invoke a named function tool, case-sensitive tool-name errors (`'act'` vs `'Act'`) are structurally impossible.
2. **Aligned field descriptions and `supervisor_prompt` with strict JSON Schema:**
   * Explicitly instructed the model to pass `[]` or `""` for unused fields so all required keys are always present.
3. **Fixed retry counter display in `_invoke_supervisor_with_retry`:**
   * Updated log label from `retry {attempt + 1}/{MAX_RETRIES}` (which printed `3/2`) to `attempt {attempt + 1}/{max_attempts}`.

---

## 2. Run Configuration (`run_metadata.json`)

```json
{
  "started_at": "2026-12-06 21:12:47",
  "git_branch": "test-changes",
  "git_commit": "7b772b3",
  "config_file": "local.yaml",
  "task_name": "testMessage",
  "prompt": "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40",
  "provider": "groq",
  "model": "openai/gpt-oss-120b",
  "supervisor_model": "openai/gpt-oss-120b",
  "worker_model": "openai/gpt-oss-120b",
  "temperature": 0.0,
  "pseudo_dir": "./pseudos_dummy",
  "working_dir": "./runs/2026-12-06_21-12-47_testMessage_gpt-oss-120b",
  "save_dialogue": true
}
```

*(Note: `git_commit` reflects `HEAD` prior to committing this run's `src/planNexe2.py` patch and report).*

---

## 3. Step-by-Step Execution Trace

Reconstructed verbatim from `runs/2026-12-06_21-12-47_testMessage_gpt-oss-120b/agent_stream.log`, `token_usage.json`, `his.txt`, and stdout.

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>flat json_schema: Plan (2 steps)<br/>1,792 in / 607 out | 0 retries"]
    S1 -->|Step 1: Find Li PP| D1["DFT_Agent Turn 1<br/>3 calls / 2 tools<br/>11,509 in / 153 out<br/>(stopped cleanly after Step 1!)"]
    D1 -->|CANVAS: Li_pbe.UPF| S2["Supervisor Turn 2<br/>flat json_schema: Plan (Step 2)<br/>1,931 in / 342 out | 0 retries"]
    S2 -->|Step 2: Write QE script| D2["DFT_Agent Turn 2<br/>8 calls / 7 tools (3 errors)<br/>33,615 in / 3,070 out<br/>HTTP 400: missing nat, ntyp"]
    D2 -->|finally block| SAVE["Saved token_usage.json,<br/>agent_stream.log, his.txt"]
```

### Turn 1 — `Supervisor` (Initial Planning — Clean First-Try Success!)
* **Token usage:** **`1,792` input / `607` output / `2,399` total** (**0 retries, 0 schema errors**).
* **Decision (`Act`, `action_type='plan'`):** generated a 2-step plan for `DFT_Agent` *(notably omitting a separate `Create Li BCC structure` step)*:
  1. `Find appropriate Li pseudopotential (e.g., Li.pbe-n-rrkjus_psl.1.0.0.UPF)` (`DFT_Agent`)
  2. `Write a Quantum ESPRESSO input script for Li BCC structure with kspacing 0.1 Å⁻¹ and ecutwfc 40 Ry, using the found pseudopotential` (`DFT_Agent`)

### Turn 1 — `DFT_Agent` (Step 1: Find Pseudopotential — Strict Single-Step Verified!)
* **Tool calls (3 LLM calls, `11,509` input tokens, `153` output tokens, zero duplicates):**
  1. `find_pseudopotential(element='Li')` → `Li_pbe.UPF under ./pseudos_dummy` *(3,784 in / 64 out)*.
  2. `write_my_canvas(key='Li_pseudopotential', value='Li_pbe.UPF')` → added *(3,836 in / 62 out)*.
  3. **Report to `Supervisor`:** `Intermediate Answer: The Li pseudopotential (Li_pbe.UPF) has been recorded on the CANVAS.` *(3,889 in / 27 out)*.
* **Result:** strictly obeyed `STRICT SCOPE RULE` and stopped immediately after Step 1.

### Turn 2 — `Supervisor` (Plan Update — Clean First-Try Success!)
* **Token usage:** **`1,931` input / `342` output / `2,273` total** (**0 retries, 0 schema errors**).
* **Decision (`Act`, `action_type='plan'`):** read `Li_pbe.UPF` from `<CANVAS State>`, dropped Step 1, and updated Step 2 to:
  `Write a Quantum ESPRESSO input script for Li BCC structure with kspacing 0.1 Å⁻¹ and ecutwfc 40 Ry using the Li_pbe.UPF pseudopotential`.

### Turn 2 — `DFT_Agent` (Step 2: Write QE Script — Hit Upstream `write_QE_script_w_ASE` Traps)
Because `Supervisor`'s 2-step plan had not created `Li-bcc.xyz` beforehand, `DFT_Agent` had to recover inside Step 2 (8 LLM calls, `33,615` input tokens, `3,070` output tokens):

1. `inspect_my_canvas()` → `['Li_pseudopotential']` *(3,801 in / 391 out)*.
2. `read_my_canvas(key='Li_pseudopotential')` → `Li_pbe.UPF` *(3,831 in / 369 out)*.
3. `write_QE_script_w_ASE(..., inputAtomsDir='', ibrav=3, disk_io='low', ...)` → **Error 1 (misleading upstream bug):** `ValueError('Job  failed or did not converge. Please only use converged jobs.')` *(3,868 in / 567 out)*.
4. `write_QE_script_w_ASE(..., inputAtomsDir='Li_BCC.traj', ibrav=3, ...)` → **Error 2:** `ValueError("Invalid input atoms directory: Li_BCC.traj...")` *(4,106 in / 666 out)*.
5. `init_structure_data(element='Li', lattice='bcc', a=3.49)` → **Self-recovered!** Created `./runs/2026-12-06_21-12-47_testMessage_gpt-oss-120b/Li-bcc.xyz` *(4,392 in / 221 out)*.
6. `write_my_canvas(key='Li_BCC_structure_path', value='./runs/.../Li-bcc.xyz')` → added *(4,468 in / 329 out)*.
7. `read_my_canvas(key='Li_BCC_structure_path')` → returned path *(4,544 in / 60 out)*.
8. `write_QE_script_w_ASE(..., inputAtomsDir='./runs/.../Li-bcc.xyz', ibrav=3, nat=2, ntyp=1, disk_io='low', ...)` → **Error 3 (ASE restriction):** `ValueError('ASE does not support ibrav != 0...')` *(4,605 in / 467 out)*.
9. **Call 9 (Rejected by Groq with HTTP 400 `tool_use_failed`):** while fixing `ibrav=3` → `ibrav=0` across the 22-parameter call, `DFT_Agent` accidentally omitted required properties `'nat'` and `'ntyp'` (and truncated `inputAtomsDir` to the folder path):
   ```text
   openai.BadRequestError: Error code: 400 -
   "Tool call validation failed: parameters for tool write_QE_script_w_ASE
    did not match schema: errors: [missing properties: 'nat', 'ntyp']"
   ```
* **Graceful cleanup (`try ... finally`):** saved complete `Token Usage Summary` (`13` calls, `48,847` in / `4,172` out / `53,019` total, `239.69 s`) to stdout, `agent_stream.log`, `his.txt`, and `token_usage.json`.

---

## 4. Comparison Across Experiments 01–04

| Metric / Aspect | Exp 01 (`59763f5`) | Exp 02 (`72b6f36`) | Exp 03 (`412b4f6`) | Exp 04 (flat `json_schema`) |
| :--- | :--- | :--- | :--- | :--- |
| **`Supervisor` schema & method** | Nested 2-way `Union` (`json_schema`) | Nested 3-way `Union` (`json_schema`) | Flat zero-`anyOf` (`function_calling`) | **Flat zero-`anyOf` (`json_schema`)** |
| **`Supervisor` errors / retries** | 0 *(but hallucinated `.pwi`)* | `400 json_validate_failed` (`anyOf`) | `400 tool_use_failed` (`'act'` ≠ `'Act'`) | **0 errors, 0 retries (100% clean!)** |
| **`DFT_Agent` single-step obedience** | Yes (3 turns) | No (scope creep) | **Yes** | **Yes** |
| **Where failure occurred** | None *(hallucination)* | `Supervisor` Turn 2 | `Supervisor` Turn 2 | **`DFT_Agent` Turn 2** (`write_QE_script_w_ASE`) |
| **Logged calls / total tokens** | 12 DFT (`46,345` tok; Sup missing) | 8 (`27,980` tok) | 4 (`13,932` tok) | 13 (`53,019` tok: 2 Sup + 11 DFT) |
| **Wall-clock duration** | `183 s` | `174.53 s` | `98.75 s` | `239.69 s` |

---

## 5. Root-Cause Analysis of Errors Observed in Experiment 04

This experiment **confirmed our `Supervisor` flat `json_schema` fix works cleanly** and shifted the spotlight onto **four concrete upstream flaws** in `src/tools.py` and `worker_agent_node`:

### 5.1. Error 1 (Blocking): 22-Parameter Tool Bloat in `write_QE_script_w_ASE` (`nat`, `ntyp`, `ibrav`)
* **Symptom:** On its 4th call to `write_QE_script_w_ASE`, even a **120B** model dropped `'nat'` and `'ntyp'` while fixing `ibrav=3` → `ibrav=0`, triggering an unrecoverable HTTP `400 tool_use_failed` from Groq.
* **Root cause:** `write_QE_script_w_ASE` forces the LLM to supply **3 redundant/trap parameters** that ASE already computes deterministically from the loaded `Atoms` file:
  * `nat` is **always** `len(atoms)` — asking the LLM to count atoms and pass it every time wastes tokens and invites errors.
  * `ntyp` is **always** `len(set(atoms.get_chemical_symbols()))`.
  * `ibrav` is **always `0`** in ASE's `espresso-in` writer (any non-zero value raises `ValueError: ASE does not support ibrav != 0`). Exposing `ibrav: int` without defaulting to `0` caused a wasted 4,600-token round-trip when the model passed `ibrav=3` (BCC).
* **Fix:** Make `ibrav: int = 0` (and validate/default to `0`), `nat: Optional[int] = None` (auto-computed as `len(atoms)`), and `ntyp: Optional[int] = None` (auto-computed as `len(set(atoms.get_chemical_symbols()))`), plus give sensible defaults to standard parameters (`restart_mode='from_scratch'`, `disk_io='low'`, `conv_thr=1e-6`, `electron_maxstep=100`, `ensembleCalculation=False`) — shrinking required tool arguments from **21 down to ~10**! This directly helps **small local models (7B–27B)** too.

### 5.2. Error 2: Misleading Error Message on Empty `inputAtomsDir=""` in `write_QE_script_w_ASE`
* **Symptom:** Passing `inputAtomsDir=""` caused `os.path.join(WORKING_DIRECTORY, "")` to resolve to `WORKING_DIRECTORY` itself, where `os.path.exists(...)` is `True` (it's a directory, not a file!), so `write_QE_script_w_ASE` raised:
  `ValueError('Job  failed or did not converge. Please only use converged jobs.')`
* **Fix:** Check `os.path.isfile(inputAtomsDir)` (and reject empty string / directories upfront with a clear message: *"No structure file exists yet — call `init_structure_data` first and pass its `.xyz` path"*).

### 5.3. Error 3: No `BadRequestError` Retry Guard in `worker_agent_node`
* **Symptom:** Unlike `supervisor_chain_node` (which has `_invoke_supervisor_with_retry`), `worker_agent_node` crashes the entire workflow immediately if Groq rejects a single malformed tool call with HTTP `400 tool_use_failed`.
* **Fix:** Add a bounded retry guard in `worker_agent_node` (or wrap the worker LLM invocation) so a transient `tool_use_failed` feeds the schema validation error back to the worker instead of crashing a long run.

### 5.4. Secondary Note: Cosmetic `PydanticSerializationUnexpectedValue` Warning Returned
* Switching back to `method="json_schema"` re-introduced the purely cosmetic `PydanticSerializationUnexpectedValue` warning from `langchain-openai`'s internal `ParsedChatCompletion` serializer (zero functional impact; easily silenced if desired).

---

## 6. Next Action Items

1. **Harden `write_QE_script_w_ASE` in `src/tools.py`:** auto-compute `nat`/`ntyp` from `atoms`, default `ibrav=0`, reject empty/directory `inputAtomsDir` with an explicit hint to create the structure first, and provide safe defaults for standard QE parameters.
2. **Add a bounded `BadRequestError` recovery guard in `worker_agent_node`** (`src/planNexe2.py`) and ensure `Supervisor` explicitly plans structure creation before writing `.pwi` scripts when no structure file exists on disk.
3. Run **Experiment 05** (`testMessage` on Groq) to achieve a clean **`exit code 0`** end-to-end with verified `Supervisor` `read_files`, hallucination-free verbatim response, preserved `disk_io='low'`, and complete token accounting.

---

## 7. Appendix — Raw Logs & Artifacts Reference

All raw artifacts from this run are preserved locally in `runs/2026-12-06_21-12-47_testMessage_gpt-oss-120b/`:
* `run_metadata.json` — sanitized run configuration (`test-changes`).
* `agent_stream.log` — high-level graph transitions (`Supervisor` Turn 1 → `DFT_Agent` Turn 1 → `Supervisor` Turn 2) + final `Token Usage Summary`.
* `his.txt` — full deduplicated transcript of all 13 LLM calls.
* `token_usage.json` — per-call and per-agent token breakdown (`13` calls: `2` Supervisor + `11` DFT_Agent, `48,847` in / `4,172` out / `53,019` total, `239.69 s`).
* `Li-bcc.xyz`, `canvas.pickle`, `canvas.pickle.txt` — generated structure & `CANVAS` state.
