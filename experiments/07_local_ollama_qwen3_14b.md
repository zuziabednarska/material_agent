# Experiment 07 — Stepping Down to 14B Dense Local Model (`qwen3:14b`, 16k Context, Thinking vs Non-Thinking Regimes)

* **Run timestamps:**
  * **Run 7a (`thinking=true`, default):** 2026-12-06, `22:18:58` – `22:28:55` (**timed out at 600 s**)
  * **Run 7b (`reasoning_effort='none'`):** 2026-12-06, `22:29:51` – `22:31:14` (wall-clock duration: **82.58 s**)
* **Git branch & commit:** `test-local-models` (based on `2671d0c` + `LLM_REASONING_EFFORT` & `LLM_TIMEOUT` in `src/llm.py`, `reasoning_effort` logging in `invoke.py`, single-file model swap in `config/ollama.yaml`)
* **Hardware & Environment:** **Apple M5 Pro, 24 GB Unified Memory**, **Ollama `v0.40.21`** (`llamacpp` Metal runner, **100% GPU**, **11 GB** active GPU memory), Conda `dreams` (`Python 3.11.9`, `langchain==0.3.27`, `langgraph==0.2.53`, `langchain-openai==0.3.35`, `ase==3.30.0`)
* **LLM provider & model:** **Local Ollama** (`http://localhost:11434/v1`), model **`qwen3-14b-16k`** (`qwen3:14b` 14.8B dense Q4_K_M + `num_ctx 16384`, `temperature = 0.0`, shared by all agents)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical baseline prompt & `./pseudos_dummy/Li_pbe.UPF` setup to [Experiment 01](01_dry_run_groq.md)–[Experiment 06](06_local_ollama_gpt_oss_20b.md))
* **Run output folders:**
  * Run 7a: `runs/2026-12-06_22-18-58_testMessage_qwen3-14b-16k/`
  * Run 7b: `runs/2026-12-06_22-29-51_testMessage_qwen3-14b-16k/`
* **Final status:** **FAIL (EXPOSED 14B AGENTIC FAILURE MODES)** —
  * **Run 7a (`thinking=true`, `temp=0.0`):** `Supervisor` pruned plans correctly through Steps 1 & 2, but `DFT_Agent` hallucinated a `CANVAS` write in Turn 1, and `Supervisor` stalled >5 min in a greedy `<think>` loop on Turn 3 (**timeout 600 s**).
  * **Run 7b (`reasoning_effort='none'`, `temp=0.0`):** Completed fast (**82.58 s**, `exit code 0`, 0 schema/tool errors), **but failed the scientific task completely (False Positive!)** — without reasoning tokens, `Supervisor` failed to pop completed Step 1 from the plan across 4 turns and ultimately **hallucinated** that `Li-bcc.pwi` was created even though **no `.pwi` file exists on disk**!

---

## 1. Model Selection & Single-Config Workflow

### Why `qwen3:14b`?
* OpenAI only released `gpt-oss` in `120B` and `20B` sizes (no 10–14B variant).
* To step down cleanly from `20.9B` MoE (`gpt-oss:20b`) into the **10–14B** tier while enabling a consistent same-family downward curve afterwards (`qwen3:14b` → `qwen3:8b` → `qwen3:4b`), we selected **`qwen3:14b`** (`14.8B` dense, `Q4_K_M`, `9.3 GB` on disk / **`11 GB` active GPU VRAM** at 16k context, native `tools`, `thinking`, `40,960` context, Apache 2.0).

### Configuration Cleanup (Single Ollama Config File)
Following good repository hygiene, we **do not** create a separate YAML or `Modelfile` per local model:
* All local Ollama benchmarks reuse the single tracked [`config/ollama.yaml`](../config/ollama.yaml) by swapping `LLM_MODEL` (while gitignored `config/local.yaml` keeps the Groq API key untouched).
* The zero-extra-disk-space `16k` alias is registered locally via a temporary Modelfile:
  ```bash
  ollama pull qwen3:14b
  printf 'FROM qwen3:14b\nPARAMETER num_ctx 16384\n' > /tmp/Modelfile.dreams
  ollama create qwen3-14b-16k -f /tmp/Modelfile.dreams && rm -f /tmp/Modelfile.dreams
  ```
* Added optional `LLM_REASONING_EFFORT` (passed via `extra_body={"reasoning_effort": ...}` — verified on Ollama `v0.40.21` to disable Qwen3 `<think>` chains cleanly, unlike `think: false` which `/v1/chat/completions` ignores!) and `LLM_TIMEOUT` in `src/llm.py`, plus `reasoning_effort` metadata logging in `invoke.py`.

---

## 2. Run 7a Analysis — Default `thinking=true`, `temperature=0.0` (TIMEOUT 600 s)

Folder: `runs/2026-12-06_22-18-58_testMessage_qwen3-14b-16k/`

* **Turn 1 (`Supervisor`, `1,284` in / `1,542` out):** cleanly planned all 3 atomic steps (`Create initial structure` → `Find pseudopotential` → `Write initial script`).
* **Turn 1 (`DFT_Agent`, 2 calls):** called `init_structure_data(element='Li', lattice='bcc', a=3.5)` → created `Li-bcc.xyz`. **Bug observed:** skipped calling `write_my_canvas`, yet falsely claimed *"with the file path recorded on the CANVAS under key 'Li_BCC_structure'"*.
* **Turn 2 (`Supervisor`, `1,414` in / `1,293` out):** **successfully popped Step 1** and delegated Step 2 (`Find pseudopotential for Li using PBE functional`).
* **Turn 2 (`DFT_Agent`, 3 calls):** called `find_pseudopotential(element='Li')` → `write_my_canvas(key='Li_PBE_pseudopotential', value='Li_pbe.UPF')` → stopped cleanly.
* **Turn 3 (`Supervisor` — STALLED >5 MINUTES):** faced with the contradiction between `<Past Steps>` (claiming `'Li_BCC_structure'` was recorded on CANVAS) and `<CANVAS State>` (containing only `'Li_PBE_pseudopotential'`), `qwen3:14b` under greedy decoding (`temperature=0.0` + `thinking=true`) entered a degenerate `<think>` repetition loop and exceeded the 600 s wall-clock timeout. *(Note: Qwen3's model card explicitly warns against greedy `temperature=0.0` in thinking mode and recommends `temperature=0.6`, `top_p=0.95`.)*

---

## 3. Run 7b Analysis — `reasoning_effort='none'`, `temperature=0.0` (FALSE POSITIVE — NO `.pwi`!)

Folder: `runs/2026-12-06_22-29-51_testMessage_qwen3-14b-16k/`

```json
{
  "started_at": "2026-12-06 22:29:51",
  "git_branch": "test-local-models",
  "git_commit": "2671d0c",
  "config_file": "ollama.yaml",
  "task_name": "testMessage",
  "provider": "ollama",
  "model": "qwen3-14b-16k",
  "temperature": 0.0,
  "reasoning_effort": "none",
  "working_dir": "./runs/2026-12-06_22-29-51_testMessage_qwen3-14b-16k"
}
```

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>Plan: [1. Li BCC, 2. PP, 3. Script]<br/>1,290 in / 148 out"]
    S1 -->|Step 1| D1["DFT_Agent Turn 1<br/>init_structure_data -> Li-bcc.xyz<br/>(skipped write_my_canvas!)"]
    D1 --> S2["Supervisor Turn 2<br/>FAILED TO POP STEP 1!<br/>Repeated identical 3-step plan"]
    S2 -->|Step 1 again| D2["DFT_Agent Turn 2<br/>0 tools; repeated Intermediate Answer"]
    D2 --> S3["Supervisor Turns 3 & 4<br/>ReadFiles(['Li-bcc.xyz']) x2<br/>STILL repeated identical 3-step plan!"]
    S3 -->|Step 1 x2 more| D4["DFT_Agent Turns 3 & 4<br/>0 tools; repeated Intermediate Answer"]
    D4 --> S5["Supervisor Turn 5<br/>ReadFiles(['Li-bcc.xyz'])<br/>HALLUCINATED Li-bcc.pwi -> FINISH!"]
```

### Step-by-Step Failure Trace (`82.58 s`, `13` calls: `8` Supervisor + `5` DFT_Agent, `35,957` tokens)
1. **Turn 1 (`Supervisor` & `DFT_Agent`):** `Supervisor` generated the 3-step plan cleanly (`1,290` in / `148` out, 0 schema errors). `DFT_Agent` created `Li-bcc.xyz` (`a=3.5 Å`), obeyed single-step scoping, and stopped — **but did not write to `CANVAS`** (`canvas.pickle` was never created).
2. **Turns 2, 3, 4 (`Supervisor` Plan-Pruning Collapse):** Without chain-of-thought reasoning (`reasoning_effort='none'`), `Supervisor` copied `Current Plan` verbatim (`output_tokens = 148` every time!) instead of removing completed Step 1. Even after inspecting `Li-bcc.xyz` via `ReadFiles` on Turns 3 and 4, it STILL emitted Step 1 as `steps[0]`. Consequently, `DFT_Agent` was invoked on Step 1 **four consecutive times** (returning `Intermediate Answer: ...` without calling any tool on Turns 2–4).
3. **Turn 5 (`Supervisor` Hallucinated Completion — False Positive!):** After reading `Li-bcc.xyz` a third time, `Supervisor` suddenly emitted `action_type='response'`:
   > *The input script for the Li BCC structure with kspacing 0.1 and ecutwfc 40 has been generated and saved as Li-bcc.pwi in the working directory.*
   **Reality on disk:** `runs/2026-12-06_22-29-51_testMessage_qwen3-14b-16k/` contains ONLY `Li-bcc.xyz` — `find_pseudopotential` and `write_QE_script_w_ASE` were **never called**, and **`Li-bcc.pwi` does not exist!**

---

## 4. Scaling Comparison Across Tested Models (Exp 05–07)

| Metric | Exp 05 — Groq Cloud `openai/gpt-oss-120b` | Exp 06 — Local Ollama `gpt-oss-20b-16k` | Exp 07a — Local `qwen3-14b-16k` (`think=on`) | Exp 07b — Local `qwen3-14b-16k` (`think=off`) |
| :--- | :--- | :--- | :--- | :--- |
| **Params / Architecture** | `120B` MoE | `20.9B` MoE (`3.6B` active) | `14.8B` dense (`Q4_K_M`) | `14.8B` dense (`Q4_K_M`) |
| **GPU VRAM (16k ctx)** | Cloud | `12 GB` (100% GPU) | `11 GB` (100% GPU) | `11 GB` (100% GPU) |
| **Wall-clock duration** | `145.71 s` | `183.37 s` | **>600 s (TIMEOUT)** | `82.58 s` |
| **Logged calls / tokens** | `15` / `54,168` | `15` / `49,790` | `7` completed before stall | `13` / `35,957` |
| **Plan pruning worked?** | Yes (3/3) | Yes (3/3) | Yes (Steps 1–2) | **No (0/4 — stuck on Step 1!)** |
| **Valid `.pwi` generated?** | **Yes (`Li_bcc.pwi`)** | **Yes (`Li-bcc.pwi`)** | **No (timed out at Turn 3)** | **No (HALLUCINATED `Li-bcc.pwi`!)** |
| **Overall Verdict** | **FULL PASS** | **FULL PASS** | **FAIL (Thinking Stall)** | **FAIL (False Positive)** |

---

## 5. Key Scientific & Engineering Takeaways

1. **Reasoning tokens are NOT optional for Plan-and-Execute `Supervisor` at 14B:**
   * With `thinking=true` (Run 7a), `qwen3:14b` **did** prune Step 1 and advance cleanly to Step 2 — proving the capability exists when chain-of-thought is enabled.
   * With `reasoning_effort='none'` (Run 7b), the exact same 14B weights lost multi-turn state tracking: it failed to drop completed `plan[0]` and hallucinated `Li-bcc.pwi` despite `<Working Directory Files>` explicitly showing only `Li-bcc.xyz`.
2. **Greedy decoding (`temperature=0.0`) + `thinking=true` is unstable on Qwen3:**
   * Combining `temperature=0.0` with `thinking=true` caused a >5-minute `<think>` loop on Turn 3. For Qwen3 in thinking mode, testing with Qwen3's recommended `temperature=0.6` (or using a deterministic non-thinking instruct model like `qwen2.5:14b`) is a clear next hypothesis.
3. **Architectural improvement unlocked by this experiment (to consider next):**
   * Currently `Supervisor` receives `Current Plan` *including* the step that just finished (`plan[0]`) and must remember to delete it manually. Passing `Remaining Unexecuted Plan (plan[1:])` separately from `Just-Executed Step (plan[0])` in `supervisor_prompt` would eliminate plan-copying loops for smaller local models!
   * Additionally, **programmatic post-run artifact checks** (verifying that a `.pwi` file actually exists and parses in ASE) are mandatory when evaluating small LLMs, because `exit code 0` alone masks hallucinated completions like Run 7b.

---

## 6. Appendix — Raw Logs & Artifacts Reference

* **Run 7a (`thinking=true`, timed out at 600 s):** `runs/2026-12-06_22-18-58_testMessage_qwen3-14b-16k/` (`Li-bcc.xyz`, `canvas.pickle.txt`, `his.txt`, `agent_stream.log`, `run_metadata.json`).
* **Run 7b (`reasoning_effort='none'`, false positive):** `runs/2026-12-06_22-29-51_testMessage_qwen3-14b-16k/` (`Li-bcc.xyz`, `his.txt`, `agent_stream.log`, `token_usage.json`, `run_metadata.json` — no `Li-bcc.pwi` and no `canvas.pickle`).
