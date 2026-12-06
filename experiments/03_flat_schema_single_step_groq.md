# Experiment 03 — Verification of Flat `Act` Schema, Retry Guard & Single-Step `DFT_Agent` Scoping (Groq, `openai/gpt-oss-120b`)

* **Run timestamp:** 2026-12-06, `21:03:15` – `21:04:54` (wall-clock duration: **98.75 s** / 1 min 39 s)
* **Git branch & commit:** `test-changes` (`412b4f6`)
* **Environment:** Conda `dreams` (`Python 3.11.9`, `langchain==0.3.27`, `langgraph==0.2.53`, `langchain-openai==0.3.35`, `ase==3.30.0`), macOS Apple Silicon (local execution, no HPC cluster and no Quantum ESPRESSO)
* **LLM provider & model:** **Groq Cloud** (`https://api.groq.com/openai/v1`), model **`openai/gpt-oss-120b`** (`temperature = 0.0`, used for both `Supervisor` and `DFT_Agent`)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical baseline task & `./pseudos_dummy/Li_pbe.UPF` setup to [Experiment 01](01_dry_run_groq.md) and [Experiment 02](02_grounded_supervisor_groq.md))
* **Run output folder:** `runs/2026-12-06_21-03-15_testMessage_gpt-oss-120b/` (preserved alongside Experiments 01 and 02)
* **Final status:** **PARTIAL PASS / TOOL-NAME CASE ERROR ON TURN 2 (`exit code 1`)** — strict single-step `DFT_Agent` scoping, zero Pydantic warnings, flat `Act` payload generation, retry guard, full token telemetry, and isolated run storage all worked cleanly, but Groq rejected `Supervisor` Turn 2 with HTTP `400 BadRequestError` (`tool_use_failed`) because under `method="function_calling"` the model emitted lowercase tool name **`"act"`** instead of case-sensitive Pydantic class name **`"Act"`**.

---

## 1. Objective & Summary of Code Changes Tested Since Experiment 02

This experiment tested commit `412b4f6` (Krok 12), which addressed every issue uncovered during [Experiment 02](02_grounded_supervisor_groq.md):

1. **Flat, union-free `Act` & `FinalAct` schemas (`src/planNexe2.py`):**
   * Replaced `Union[Plan, Response, ReadFiles]` (`anyOf`) and `Response.response` with a flat object (`action_type: Literal["plan", "read_files", "response"]`, `steps`, `filenames`, `canvas_keys`, `reason`, `response_text`) containing **0 `anyOf`** entries.
   * Switched `Supervisor` structured output from default `method="json_schema"` to `method="function_calling"` (`include_raw=True`) to avoid `completions.parse()` and eliminate `PydanticSerializationUnexpectedValue` warnings.
2. **Bounded schema retry & semantic validation (`src/planNexe2.py`):**
   * Added `_validate_supervisor_action` and `_invoke_supervisor_with_retry` (`MAX_SUPERVISOR_SCHEMA_RETRIES = 2`) catching `openai.BadRequestError` and empty-field validation errors.
3. **Strict single-step worker scoping (`src/planNexe2.py`, `src/prompt.py`):**
   * Rewrote `worker_agent_node` to present a clean `YOUR SINGLE ASSIGNED STEP FOR THIS TURN`, explicitly enumerate `Deferred future steps reserved for LATER turns (DO NOT perform any of these now)`, and demote `state["input"]` to parameter-reference background only.
   * Updated `dft_agent_prompt` (`<Objective>`, `<Role>`, Requirements #4, #7, #8) so `DFT_Agent` stops immediately after completing its single assigned step instead of jumping ahead to `.pwi` script generation.
4. **Respecting caller's `disk_io` (`src/tools.py`):**
   * Replaced unconditional `disk_io = 'none'` in `write_QE_script_w_ASE` with `disk_io = disk_io or 'none'` *(not reached in this run because Turn 2 halted before Step 3)*.

---

## 2. Run Configuration (`run_metadata.json`)

```json
{
  "started_at": "2026-12-06 21:03:15",
  "git_branch": "test-changes",
  "git_commit": "412b4f6",
  "config_file": "local.yaml",
  "task_name": "testMessage",
  "prompt": "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40",
  "provider": "groq",
  "model": "openai/gpt-oss-120b",
  "supervisor_model": "openai/gpt-oss-120b",
  "worker_model": "openai/gpt-oss-120b",
  "temperature": 0.0,
  "pseudo_dir": "./pseudos_dummy",
  "working_dir": "./runs/2026-12-06_21-03-15_testMessage_gpt-oss-120b",
  "save_dialogue": true
}
```

---

## 3. Step-by-Step Execution Trace

Reconstructed verbatim from `runs/2026-12-06_21-03-15_testMessage_gpt-oss-120b/his.txt`, `agent_stream.log`, `token_usage.json`, and stdout.

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>Act(action_type='plan', 3 steps)<br/>1,599 in / 379 out | 0 warnings"]
    S1 -->|next = DFT_Agent<br/>Step 1 ONLY + deferred list| D1["DFT_Agent Turn 1<br/>3 LLM calls / 2 tools<br/>11,703 in / 251 out<br/>(stopped cleanly after Step 1!)"]
    D1 -->|Li-bcc.xyz + CANVAS updated| S2["Supervisor Turn 2<br/>Drafted valid flat 2-step plan<br/>emitted tool name 'act' != 'Act'<br/>HTTP 400 × 3 attempts"]
    S2 -->|finally block| SAVE["Saved token_usage.json,<br/>agent_stream.log, his.txt"]
```

### Turn 1 — `Supervisor` (Initial Planning)
* **Input:** `input = testMessage`, `plan = []`, `past_steps = []`, `<CANVAS State> = (empty)`, `<Working Directory Files> = (no artifact files generated yet)`.
* **Token usage:** **`1,599` input / `379` output / `1,978` total** *(184 fewer input tokens than Exp 02 Turn 1, and **zero** `PydanticSerializationUnexpectedValue` warnings)*.
* **Decision (`Act` with `action_type='plan'`):** generated a clean 3-step plan for `DFT_Agent`:
  1. `Create Li BCC crystal structure file (e.g., Li_bcc.xyz) with appropriate lattice parameter.` (`DFT_Agent`)
  2. `Find suitable Li pseudopotential (e.g., Li.pbe-n-rrkjus.UPF) and note its filename.` (`DFT_Agent`)
  3. `Write a Quantum ESPRESSO input script (e.g., li_bcc_k0.1_ecut40.pwi) for a self-consistent calculation using the BCC structure, kspacing 0.1 Å⁻¹, ecutwfc 40 Ry, the found pseudopotential, and a standard functional (e.g., PBE).` (`DFT_Agent`)
* Set `next = 'DFT_Agent'`.

### Turn 1 — `DFT_Agent` (Strict Single-Step Execution — Verified!)
* **Assigned prompt:** clearly isolated Step 1 (`YOUR SINGLE ASSIGNED STEP FOR THIS TURN`) and listed Steps 2 and 3 under `Deferred future steps reserved for LATER turns (DO NOT perform any of these now)`.
* **Tool calls (3 LLM calls, `11,703` input tokens, `251` output tokens, zero duplicates):**
  1. `init_structure_data(element='Li', lattice='bcc', a=3.49)` → saved `Li-bcc.xyz` *(3,833 in / 164 out)*.
  2. `write_my_canvas(key='Li_bcc_structure_file', value='Li-bcc.xyz')` → `Key 'Li_bcc_structure_file' successfully added.` *(3,909 in / 64 out)*.
  3. **Report to `Supervisor`:** `Intermediate Answer: Created Li BCC crystal structure file and recorded its name on the CANVAS.` *(3,961 in / 23 out)*.
* **Key result:** `DFT_Agent` obeyed `STRICT SCOPE RULE` **100%** — it did **not** call `find_pseudopotential` or `write_QE_script_w_ASE`, stopping cleanly after Step 1 and handing control back to `Supervisor`.

### Turn 2 — `Supervisor` (Valid Flat Plan Arguments, Rejected for Tool Name `'act'` vs `'Act'`)
* **Input:** live `<CANVAS State>` (`Li_bcc_structure_file: 'Li-bcc.xyz'`), live `<Working Directory Files>` (`Li-bcc.xyz (202 bytes)`), 3-step `plan`, and Step 1 in `past_steps`.
* **What the model generated:**
  ```json
  {
    "name": "act",
    "arguments": {
      "action_type": "plan",
      "steps": [
        {
          "agent": "DFT_Agent",
          "step": "Find suitable Li pseudopotential (e.g., Li.pbe-n-rrkjus.UPF) compatible with the PBE functional and note its filename."
        },
        {
          "agent": "DFT_Agent",
          "step": "Write a Quantum ESPRESSO input script (e.g., li_bcc_k0.1_ecut40.pwi) for a self-consistent calculation using the Li BCC structure file (Li-bcc.xyz), the found pseudopotential, kspacing 0.1 Å⁻¹, ecutwfc 40 Ry, and PBE functional."
        }
      ]
    }
  }
  ```
* Notice that **both** the scientific planning (correctly dropping Step 1 and injecting the real filename `Li-bcc.xyz` from `CANVAS`/disk into Step 3!) **and** the flat `arguments` JSON were **100% valid**.
* However, Groq's server-side tool validator rejected all 3 attempts (`initial + 2 retries`) with HTTP `400 BadRequestError`:
  ```text
  Tool call validation failed: attempted to call tool 'act' which was not in request.tools
  ```
* **Graceful cleanup (`try ... finally`):** despite the crash, `invoke.py` still wrote the complete `Token Usage Summary` (`4` calls, `13,302` in / `630` out / `13,932` total, `98.75 s`) to stdout, `agent_stream.log`, `his.txt`, and `token_usage.json`.

---

## 4. Comparison Across Experiments 01, 02, and 03

| Metric / Aspect | Experiment 01 (`59763f5`) | Experiment 02 (`72b6f36`) | Experiment 03 (`412b4f6`) |
| :--- | :--- | :--- | :--- |
| **`Supervisor` schema & method** | Nested 2-way `Union` (`json_schema`) | Nested 3-way `Union` (`json_schema`) | Flat zero-`anyOf` (`function_calling`) |
| **`PydanticSerializationUnexpectedValue` warning** | Yes | Yes | **Eliminated (0 warnings)** |
| **`DFT_Agent` single-step obedience** | Yes (3 turns) | No (scope creep: all 3 steps in 1 turn) | **Fixed — stopped cleanly after Step 1** |
| **Flat `Act` payload correctness** | N/A | Failed (`response.response` nesting) | **100% valid `arguments` on Turn 1 & Turn 2** |
| **Retry mechanism active** | No | No | **Yes** (ran 2 retries + logged to `his.txt`) |
| **Logged calls / tokens** | 12 DFT calls (`46,345` tok; Sup missing) | 8 calls (`27,980` tok; Sup + DFT) | 4 calls (`13,932` tok; Sup + DFT, halted Turn 2) |
| **Blocking error** | None (`exit 0`, but hallucinated `.pwi`) | `400 json_validate_failed` (`anyOf` union) | `400 tool_use_failed` (tool name `'act'` ≠ `'Act'`) |

---

## 5. Error Analysis & Root Causes

### 5.1. Error 1 (Blocking): Case-Sensitive Tool Name Mismatch (`'act'` vs `'Act'`) Under `method="function_calling"`

* **Root cause:**
  1. In `langchain-openai`, `llm.with_structured_output(Act, method="function_calling")` registers an OpenAI function tool whose exact name is the Python class name **`"Act"`** (capitalized `A`).
  2. Unlike standard Python tools in `src/tools.py` (which are all `snake_case` lowercase like `init_structure_data`, `write_my_canvas`), `"Act"` is PascalCase. On Turn 2, `openai/gpt-oss-120b` normalized the function name to lowercase **`"act"`**.
  3. Groq performs strict case-sensitive tool-name validation (`'act' not in ['Act']`) and rejects the completion with HTTP `400 tool_use_failed`.
  4. Because `LLM_TEMPERATURE = 0.0` (greedy decoding) and the retry message did not explicitly warn about the tool-name casing, the model deterministically repeated `"name": "act"` on both retries.
* **Cleanest, permanent fix (two complementary improvements):**
  1. **Switch `Supervisor` structured output back to `method="json_schema"` while keeping the new flat zero-`anyOf` `Act`/`FinalAct` schema:**
     * `method="json_schema"` outputs a direct JSON object without invoking a named function tool at all — so **tool-name hallucinations (`'act'` vs `'Act'`) become structurally impossible**.
     * Because our new `Act` and `FinalAct` schemas have **0 `anyOf`** and use `response_text` instead of `Response.response`, Experiment 02's `anyOf` nesting error is also structurally eliminated.
     * *(Bonus: if we want zero console noise from `langchain-openai`'s internal `ParsedChatCompletion` serializer, we can filter that specific benign `PydanticSerializationUnexpectedValue` warning or keep it documented, since it is purely cosmetic).*
  2. **Alternatively (if `function_calling` is ever selected via config for servers lacking `json_schema`):** always give Pydantic structured-output schemas lowercase `snake_case` tool names (e.g., `supervisor_action`), never PascalCase `Act`.

### 5.2. Minor Observations Noted in Experiment 03

1. **Retry log counter off-by-one:** `_invoke_supervisor_with_retry` logged `[Supervisor schema retry 1/2]`, `[2/2]`, `[3/2]` because `attempt + 1` was printed on all 3 iterations (`attempt = 0, 1, 2`) including the initial attempt. Fixing the label to `Attempt {attempt + 1}/{MAX_SUPERVISOR_SCHEMA_RETRIES + 1}` makes the log unambiguous.
2. **Requirement #0 skipped on Turn 1:** `DFT_Agent` skipped calling `inspect_my_canvas()` before `init_structure_data()` because `Completed steps so far: (none yet)` already told it nothing had been done yet — actually saving 1 redundant LLM call (~3,800 input tokens) with zero downside.
3. **`write_QE_script_w_ASE` (`disk_io` fix) still awaits live verification:** because Turn 2 failed before Step 3, `disk_io='low'` and `ReadFiles` + grounded `Response` under the flat schema will be verified end-to-end in Experiment 04.

---

## 6. Next Action Item

1. Switch `supervisor_chain` and `supervisor_final_chain` in `src/planNexe2.py` to `method="json_schema"` with the existing flat zero-`anyOf` `Act` / `FinalAct` schema (eliminating the `'act'` vs `'Act'` tool-name error permanently) and fix the retry attempt counter log (`Attempt {attempt + 1}/{max_attempts}`).
2. Run **Experiment 04** (`testMessage` on Groq) to confirm a clean **`exit code 0`** with 3 sequential single-step `DFT_Agent` turns, `disk_io='low'` preserved, `Supervisor` `read_files` verification, hallucination-free verbatim `response_text`, and complete token accounting.

---

## 7. Appendix — Raw Logs & Artifacts Reference

All raw artifacts from this run are preserved locally in `runs/2026-12-06_21-03-15_testMessage_gpt-oss-120b/`:
* `run_metadata.json` — sanitized run configuration, Git branch (`test-changes`), commit (`412b4f6`).
* `agent_stream.log` — high-level graph transitions + final `Token Usage Summary`.
* `his.txt` — complete deduplicated transcript showing strict single-step `DFT_Agent` execution and all 3 `Supervisor` validation attempts.
* `token_usage.json` — per-call and per-agent token breakdown (4 successful calls, `13,302` in / `630` out / `13,932` total, `98.75 s`).
* `Li-bcc.xyz`, `canvas.pickle`, `canvas.pickle.txt` — Step 1 artifacts produced before Turn 2 halted.
