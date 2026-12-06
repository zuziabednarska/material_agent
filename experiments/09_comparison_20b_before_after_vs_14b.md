# Experiment 09 — Comparative Benchmark: Local 20B Before vs After Code Fixes vs Local 14B (`temperature = 0.0`)

* **New runs documented:**
  * **Exp 09a (`gpt-oss-20b-16k`, `reasoning_effort=''` / default `'medium'`):** `2026-12-06`, `22:48:16` – `22:56:00` (`runs/2026-12-06_22-48-16_testMessage_gpt-oss-20b-16k/`) — Turns 1–3 completed in `~115 s` with ASE-verified `Li_BCC.pwi`, then **Turn 4 stalled in a greedy `temp=0.0` Harmony reasoning loop (`>5,150` tokens / `180 s` timeout)**.
  * **Exp 09b (`gpt-oss-20b-16k`, `reasoning_effort='low'`):** `2026-12-06`, `22:56:20` – `22:57:24` (`runs/2026-12-06_22-56-20_testMessage_gpt-oss-20b-16k/`) — **FULL PASS (`exit code 0`, ASE-VERIFIED `Li_bcc.scf.pwi`) in `63.68 s`, `11` calls, `35,465` tokens, `0` retries — NEW ALL-TIME PROJECT RECORD!**
* **Baselines compared against:**
  * **Exp 06 (20B Before Fixes):** [06_local_ollama_gpt_oss_20b.md](06_local_ollama_gpt_oss_20b.md) (`runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k/`, commit `6e2001c` + Ollama config)
  * **Exp 08 (14B After Fixes):** [08_local_ollama_qwen3_14b_fixed.md](08_local_ollama_qwen3_14b_fixed.md) (`runs/2026-12-06_22-41-34_testMessage_qwen3-14b-16k/`, commit `ac17333`)
  * *(Reference context: [Exp 05 Cloud 120B](05_end_to_end_clean_run_groq.md) and [Exp 07 14B Before Fixes](07_local_ollama_qwen3_14b.md))*
* **Git branch & commit:** `tests-14B-models` (`ac17333` + `config/ollama.yaml` tuned to `gpt-oss-20b-16k`, `LLM_REASONING_EFFORT: 'low'`, `LLM_TEMPERATURE: 0.0`)
* **Hardware & Environment:** **Apple M5 Pro, 24 GB Unified Memory**, **Ollama `v0.40.21`** (`llamacpp` Metal runner, **100% GPU**, `CONTEXT = 16384`), Conda `dreams` (`Python 3.11.9`, `ase==3.30.0`)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical prompt & `./pseudos_dummy/Li_pbe.UPF` across all experiments; strictly **`temperature = 0.0`** throughout)

---

## 1. Master Quantitative Comparison

| Metric | Exp 06 — **20B Before Fixes** (`medium`) | Exp 09a — **20B After Fixes** (`medium`) | **Exp 09b — 20B After Fixes (`low`)** | Exp 08 — **14B After Fixes** (`none`) | *(Ref) Exp 05 — Cloud 120B* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model & Architecture** | `gpt-oss-20b-16k` (20.9B MoE / 3.6B active, MXFP4) | `gpt-oss-20b-16k` (20.9B MoE / 3.6B active, MXFP4) | **`gpt-oss-20b-16k` (20.9B MoE / 3.6B active, MXFP4)** | `qwen3-14b-16k` (14.8B dense, Q4_K_M) | `openai/gpt-oss-120b` (Cloud) |
| **VRAM / Processor** | `12 GB` (100% GPU) | `12 GB` (100% GPU) | **`12 GB` (100% GPU)** | `11 GB` (100% GPU) | Cloud API |
| **Temperature / Reasoning** | `0.0` / `medium` (default) | `0.0` / `medium` (default) | **`0.0` / `low`** | `0.0` / `none` | `0.0` / default |
| **Final Status (`exit code`)** | **PASS (`0`)** | **TIMEOUT in Turn 4** *(valid `.pwi` on disk)* | **FULL PASS (`0`)** | **FULL PASS (`0`)** | **FULL PASS (`0`)** |
| **Wall-clock duration** | `183.37 s` | `~115 s` *(Turns 1–3)* + `180 s` timeout | **`63.68 s` (-65.3% vs Exp 06!)** | `91.82 s` | `145.71 s` |
| **Total LLM calls (Sup + DFT)** | `15` logged (`6 + 9`) *(+1 unlogged retry)* | `12` logged (`3 + 9`) *(before Turn 4 hang)* | **`11` (`4 + 7`) — LOWEST!** | `12` (`6 + 6`) | `15` (`5 + 10`) |
| **Planned steps / Sup turns** | `3` steps / `4` Sup turns | `3` steps / `4` Sup turns | **`2` steps / `3` Sup turns** | `3` steps / `4` Sup turns | `3` steps / `4` Sup turns |
| **Input tokens (total)** | `44,382` (`9,808` Sup / `34,574` DFT) | `39,755` (`4,641` Sup / `35,114` DFT) | **`33,686` (`6,682` Sup / `27,004` DFT)** | `37,438` (`9,876` Sup / `27,562` DFT) | `50,854` |
| **Output tokens (total)** | `5,408` (`4,134` Sup / `1,274` DFT) | `3,230` (`1,180` Sup / `2,050` DFT) | **`1,779` (`625` Sup / `1,154` DFT)** | **`950`** (`712` Sup / `238` DFT) | `3,314` |
| **Total tokens** | `49,790` | `42,985` *(incomplete Turn 4)* | **`35,465` (-28.8% vs Exp 06!)** | `38,388` | `54,168` |
| **Supervisor schema / guard retries** | `2` (schema slips in Turn 4) | `0` *(Turns 1–3)*; loop in Turn 4 | **`0` (clean 1st try!)** | `1` (Grounding Guard forced `ReadFiles`) | `0` |
| **DFT_Agent tool errors** | `0` | `1` (`Li_BCC.xyz` not found — self-fixed) | `1` (`Li_bcc_structure` key vs file — self-fixed) | **`0` (6 minimal args, 1st try!)** | `0` |
| **Proactive `ReadFiles` inspection** | Yes (`Li-bcc.pwi`) | N/A (hung in Turn 4) | **Yes — BOTH `Li-bcc.xyz` & `Li_bcc.scf.pwi`** | Forced by Guard (`Li-bcc.pwi`) | Yes (`Li_bcc.pwi`) |
| **ASE-verified `.pwi` quality** | Valid (`Li-bcc.pwi`, $a=3.51\text{ Å}$, `Li-bcc`) | Valid (`Li_BCC.pwi`, $a=3.51\text{ Å}$, `Li_BCC`) | **Valid (`Li_bcc.scf.pwi`, $a=3.51\text{ Å}$, `Li_bcc`)** | Valid (`Li-bcc.pwi`, $a=3.50\text{ Å}$, `qe`) | Valid (`Li_bcc.pwi`, $a=3.49\text{ Å}$) |

---

## 2. What Changed: 20B Before Code Fixes (Exp 06) vs 20B After Code Fixes (Exp 09a & 09b)

Our commit `ac17333` introduced three deterministic orchestration changes (originally motivated by 14B in [Experiment 07](07_local_ollama_qwen3_14b.md)):
1. **Programmatic step-popping (`worker_agent_node` returns `"plan": plan[1:]`)** + clean numbered `_format_steps_for_prompt`.
2. **Programmatic file grounding guard (`_validate_supervisor_action`)** verifying cited `.pwi`/`.pwo`/`.xyz`/`.traj` files on disk and enforcing `ReadFiles`.
3. **Auto-recording on `CANVAS` inside `init_structure_data`**, matching `write_QE_script_w_ASE`.

Re-running `gpt-oss-20b-16k` against this updated codebase revealed **four major effects**:

### A. Massive Reduction in `Supervisor` Reasoning Overhead (Turns 1–3)
Even under the exact same `reasoning_effort='medium'` setting (Exp 06 vs Exp 09a), giving `Supervisor` a cleanly formatted `Remaining Unexecuted Plan` with completed steps already popped **cut `Supervisor` Turns 1–3 output tokens by 63.4%**:
* **Turn 1:** `1,655` out (Exp 06) → `426` out (Exp 09a, **-74.3%**) → `149` out (Exp 09b `low`, **-91.0%**)
* **Turn 2:** `881` out (Exp 06) → `446` out (Exp 09a, **-49.4%**) → `137` out (Exp 09b `low`, **-84.4%**)
* **Turn 3:** `684` out (Exp 06) → `308` out (Exp 09a, **-55.0%**) → `75` out (`ReadFiles` in Exp 09b `low`)

Because `Supervisor` no longer had to reason about parsing raw Python `myStep(...)` lists and manually pruning `plan[0]`, its planning latency plummeted.

### B. `init_structure_data` Auto-CANVAS Eliminated an Entire Worker LLM Call
In Exp 06, creating `Li-bcc.xyz` required **3 `DFT_Agent` calls** (`init_structure_data` → `write_my_canvas` → `Intermediate Answer`, `11,625` tokens). After our fix in `src/tools.py`, both Exp 09a and Exp 09b completed structure creation in **2 `DFT_Agent` calls** (`init_structure_data` → `Intermediate Answer`, `7,550` tokens in Exp 09b) — saving **~4,000 input tokens and ~5–8 seconds** on that turn alone.

### C. Why Exp 09a (`medium`) Stalled on Turn 4 — A Universal `temperature = 0.0` Pathology
In Exp 09a (`reasoning_effort=''` / default `'medium'`, `temperature = 0.0`), Turns 1–3 ran cleanly and generated an ASE-verified `Li_BCC.pwi` in **~115 s**. However, on Turn 4 — when `Remaining Unexecuted Plan` became `(none — all previously planned steps have been executed)` — `gpt-oss-20b-16k` entered an **unbounded greedy reasoning loop**:
* Ollama's server log (`~/.ollama/logs/server.log`) confirmed continuous token generation at `32.85 t/s` surpassing **`n_gen = 5,150+` tokens** on a single Turn-4 call and hitting the **`180 s` (`HTTP 500`) timeout** (`22:53:11`), after which the SDK retried the exact same deterministic `temp=0.0` prompt into the exact same loop.
* **Crucial scientific insight:** This is the **exact same failure mode** observed on `qwen3-14b-16k` with `thinking=true` at `temperature = 0.0` in [Experiment 07a](07_local_ollama_qwen3_14b.md)! Under greedy decoding (`temperature = 0.0`), *any* reasoning model with an unconstrained thinking budget can lock onto a repetitive self-verification cycle inside its hidden reasoning channel.
* **The deterministic fix (zero compromise on `temperature = 0.0`):** Setting **`LLM_REASONING_EFFORT: 'low'`** (Harmony's native low-budget reasoning mode) completely eliminated the Turn-4 loop in Exp 09b while keeping `temperature = 0.0` intact!

### D. Krok 15 Tool Hardening Rescued Real Mistakes Silently in Exp 09a & 09b
Two subtle worker mistakes occurred in Exp 09a/09b that would have crashed or corrupted the original upstream `main` codebase:
1. **Filename validation (`inputAtomsDir`):** In Exp 09a, `DFT_Agent` first passed `inputAtomsDir='Li_BCC.xyz'` (echoing a typo from `past_steps`); in Exp 09b, `DFT_Agent` passed the `CANVAS` key `'Li_bcc_structure'` instead of the filename `'Li-bcc.xyz'`. In both runs, our Krok 15 validation in `write_QE_script_w_ASE` returned an informative error message and `DFT_Agent` self-corrected cleanly on the next call.
2. **Physics safety (`nat` auto-computation):** In Exp 09b, `gpt-oss-20b-16k` (`low`) explicitly passed **`nat = 8`** (wrong for a 2-atom conventional BCC unit cell!) alongside all 23 parameters. Because our Krok 15 `write_QE_script_w_ASE` computes `nat = len(atoms)` directly from `Li-bcc.xyz`, it **automatically overrode `nat = 8` → `nat = 2`**, producing a 100% physically valid `Li_bcc.scf.pwi`!

---

## 3. Execution Trace & Verified Output of Record-Setting Run (Exp 09b: `gpt-oss-20b-16k`, `low`)

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>Compact 2-step plan<br/>1,474 in / 149 out | 0 retries"]
    S1 -->|Step 1| D1["DFT_Agent Turn 1<br/>init_structure_data -> Li-bcc.xyz<br/>(auto-CANVAS + popped plan[0])<br/>2 calls | 7,550 tok"]
    D1 -->|plan[1:] = 1 step| S2["Supervisor Turn 2<br/>Confirmed Step 2 cleanly<br/>1,535 in / 137 out | 0 retries"]
    S2 -->|Step 2| D2["DFT_Agent Turn 2<br/>inspect_canvas -> find_pp -> write_QE<br/>(self-fixed key->file; auto nat=2!)<br/>5 calls | 20,608 tok"]
    D2 -->|plan = []| S3R["Supervisor Turn 3 (Round 1)<br/>Proactive ReadFiles(['Li-bcc.xyz', 'Li_bcc.scf.pwi'])<br/>1,588 in / 75 out | 0 retries"]
    S3R -->|Both files verified| S3F["Supervisor Turn 3 (Round 2)<br/>Grounded Final Response<br/>2,085 in / 264 out | 0 retries"]
    S3F --> FINISH(["END / exit code 0<br/>63.68 s | 11 calls | 35,465 tok"])
```

### Generated `Li_bcc.scf.pwi` (ASE Round-Trip Verified)
```fortran
&CONTROL
   calculation      = 'scf'
   restart_mode     = 'from_scratch'
   outdir           = './out'
   prefix           = 'Li_bcc'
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
3.51000000000000 0.00000000000000 0.00000000000000
0.00000000000000 3.51000000000000 0.00000000000000
0.00000000000000 0.00000000000000 3.51000000000000

ATOMIC_POSITIONS angstrom
Li 0.0000000000 0.0000000000 0.0000000000
Li 1.7550000000 1.7550000000 1.7550000000
```

Independent `ase.io.read(..., format="espresso-in")` confirmed: `Li2`, cell `[3.51, 3.51, 3.51] Å`, positions `(0, 0, 0)` and `(1.755, 1.755, 1.755) Å` — identical physics to Exp 06 (`Li-bcc.pwi`) and Exp 09a (`Li_BCC.pwi`).

---

## 4. Explaining the Differences: Local 20B (`low`, Exp 09b) vs Local 14B (`none`, Exp 08)

At first glance, the headline result looks counterintuitive: **a 20.9B model (`63.68 s`, `35,465` tokens) beat a 14.8B model (`91.82 s`, `38,388` tokens) on BOTH speed (-30.6%) AND total tokens (-7.6%)!** Four concrete architectural and behavioral mechanisms explain why:

### 1. The Speed Paradox: Sparse MoE (`3.6B` active) vs Dense (`14.8B` active)
* Local LLM inference on Apple Silicon Unified Memory is **memory-bandwidth bound**: every generated token requires streaming all *active* model weights from unified RAM through the GPU cores.
* **`gpt-oss:20b`** is a **Mixture-of-Experts (MoE)** model with `20.9B` total parameters, but only **`~3.6B` active parameters per token** in compact **MXFP4** (4-bit floating point). That lets Ollama generate at **~33–45 tokens/sec** and run fast prompt prefill.
* **`qwen3:14b`** is a **dense** model (`Q4_K_M`) where **all `14.8B` parameters** are read on every single token — roughly **4× more memory traffic per token** than `gpt-oss:20b`!
* In Exp 06, `gpt-oss:20b` *appeared* slow (`183.37 s`) only because default `reasoning_effort='medium'` generated `5,408` thinking tokens (`3×` more output than Exp 09b). Once `reasoning_effort='low'` trimmed output to `1,779` tokens, MoE's raw hardware speed advantage completely dominated dense 14B (`63.68 s` vs `91.82 s`).

### 2. The Token Paradox: Tokenizer Efficiency & Plan Compactness
* **Per-call input tokens (`DFT_Agent`):** `gpt-oss:20b` (`o200k_harmony` tokenizer + native Harmony tool schema) encodes the `DFT_Agent` system prompt + tool definitions in **`~3,661` tokens** (Turn 1), whereas `qwen3:14b` encodes the exact same prompt + tools in **`~4,529` tokens** — **+868 extra input tokens on EVERY `DFT_Agent` call** (+23.7% overhead per call!).
* **Output tokens:** `qwen3:14b` (`reasoning_effort='none'`) produces **46.6% fewer output tokens** (`950` vs `1,779`) because it emits zero reasoning scratchpad tokens — pure JSON and tool calls.
* **Total tokens:** `gpt-oss:20b` (`low`) planned **2 steps** (only **4 `Supervisor` calls** vs **6** for `qwen3:14b`) and paid lower per-call input cost, resulting in fewer total tokens (`35,465` vs `38,388`) even with one self-corrected tool call in Turn 2!

### 3. Role Asymmetry: Stronger `Supervisor` (20B `low`) vs Cleaner `DFT_Agent` (14B `none`)
Comparing the two agents side by side exposes a striking specialization difference:
* **As `Supervisor` (planning & scientific verification), `gpt-oss-20b-16k` (`low`) is clearly stronger:**
  * Generated a concise, logical **2-step plan** (`Create Li BCC structure` → `Generate QE script`) with **0 schema retries** and **0 grounding-guard interventions**.
  * **Proactively called `ReadFiles` on BOTH `Li-bcc.xyz` and `Li_bcc.scf.pwi`** before answering, producing a rich, verified summary without being forced.
  * By contrast, `qwen3-14b-16k` (`none`) tried to skip file verification on Turn 4 and relied on our new `_validate_supervisor_action` grounding guard to force `ReadFiles(['Li-bcc.pwi'])`.
* **As `DFT_Agent` (strict tool-argument discipline), `qwen3-14b-16k` (`none`) was actually cleaner:**
  * Made **0 tool errors** across all 3 turns (`6` calls total, strictly `2` calls/turn).
  * Called `write_QE_script_w_ASE` on its **1st try with only 6 clean arguments**, trusting the tool's defaults cleanly.
  * By contrast, `gpt-oss-20b-16k` (`low`) emitted all **23 arguments** explicitly, passed a `CANVAS` key (`Li_bcc_structure`) instead of a filename on its first attempt (self-fixed via our error message), and guessed **`nat = 8`** (silently corrected to `nat = 2` by our ASE auto-computation).

### 4. Subtle Physics / Style Differences in Generated `.pwi`
* Both produced 100% valid Quantum ESPRESSO SCF inputs parsed cleanly by ASE (`ibrav=0`, `nat=2`, `ntyp=1`, `ecutwfc=40.0 Ry`, `ecutrho=160.0 Ry`, `K_POINTS 19 19 19`, `methfessel-paxton`, `conv_thr=1e-6`, `PBE`, `Li_pbe.UPF`).
* `gpt-oss-20b-16k` consistently picked the textbook experimental BCC Li lattice constant **$a = 3.51\text{ Å}$** and a descriptive **`prefix = 'Li_bcc'`** (`Li-bcc` in Exp 06), whereas `qwen3-14b-16k` picked **$a = 3.50\text{ Å}$** and left the default **`prefix = 'qe'`**.

---

## 5. Pros & Cons Summary

| Configuration | Key Advantages (Pros) | Key Disadvantages / Risks (Cons) |
| :--- | :--- | :--- |
| **20B Before Fixes** (`Exp 06`, `medium`) | - Passed 100% locally without code fixes.<br>- 0 `DFT_Agent` tool errors.<br>- Valid `Li-bcc.pwi` ($a=3.51\text{ Å}$). | - Slowest local passing run (`183.37 s`) and highest token usage (`49,790` tok, `5,408` out).<br>- Required **2 Supervisor schema retries** in Turn 4.<br>- Wasted an extra worker call on `write_my_canvas`. |
| **20B After Fixes — `medium`** (`Exp 09a`) | - Slashed Supervisor Turns 1–3 output tokens by **63.4%** and created valid `Li_BCC.pwi` in `~115 s`.<br>- Saved 1 worker call via `init_structure_data` auto-CANVAS. | - **Failed to finish (Turn 4 timeout at `180 s`)**: unconstrained `medium` reasoning at strict `temperature = 0.0` triggers a greedy infinite analysis loop (>5,150 tokens).<br>- **Not recommended** at `temperature = 0.0`. |
| **20B After Fixes — `low`** (`Exp 09b`) ⭐ **Best Overall** | - **Fastest passing run in entire project (`63.68 s`)** — 2.9× faster than Exp 06 and 2.3× faster than Cloud 120B!<br>- **Lowest calls (`11`) and lowest total tokens (`35,465`).**<br>- **0 schema/guard retries**; proactively verified BOTH `.xyz` & `.pwi`.<br>- Keeps strict `temperature = 0.0` + `12 GB` VRAM (50% RAM free). | - Uses `1 GB` more GPU RAM (`12 GB` vs `11 GB`) and `3.7 GB` more disk (`13 GB` vs `9.3 GB`) than 14B.<br>- Verbose tool calls (fills all 23 args; slipped on `nat=8` and canvas key — depends on our Krok 15 tool hardening to stay safe!). |
| **14B After Fixes — `none`** (`Exp 08`) | - **Smallest footprint (`9.3 GB` disk, `11 GB` VRAM)** and **lowest output tokens (`950`)**.<br>- **Zero `DFT_Agent` tool errors** (6 clean minimal args, 1st try!).<br>- Zero risk of `<think>` loops (reasoning completely disabled at `temp=0.0`).<br>- Fast (`91.82 s`), clean 12-call pass. | - **Cannot run reliably without our Krok 18 code guards** (failed completely in Exp 07a/07b before fixes).<br>- Weaker `Supervisor` autonomy (attempted to skip `ReadFiles` until forced by grounding guard).<br>- ~31% slower than MoE 20B (`low`) due to dense 14.8B memory-bandwidth bottleneck; +868 input tokens/DFT call. |

---

## 6. Conclusions & Engineering Recommendations

1. **Code fixes benefited BOTH 14B and 20B dramatically:** Deterministic plan-popping (`plan[1:]`), clean prompt formatting, `init_structure_data` auto-CANVAS, and Krok 15 `write_QE_script_w_ASE` hardening cut 20B's wall-clock time from **`183.37 s` → `63.68 s` (-65.3%)** and tokens from **`49,790` → `35,465` (-28.8%)**, while turning 14B from a total failure into a **`91.82 s`** full pass.
2. **Scientific rule for `temperature = 0.0` on local reasoning models:** Never run greedy `temperature = 0.0` with unconstrained thinking (`thinking=true` on Qwen3 or `reasoning_effort='medium'/'high'` on `gpt-oss`). Bounding the reasoning budget (**`'low'` for `gpt-oss:20b`**, **`'none'` for `qwen3:14b`**) eliminates infinite reasoning loops while preserving 100% scientific determinism.
3. **Current recommended local configuration (`config/ollama.yaml`):** `gpt-oss-20b-16k` with `LLM_TEMPERATURE: 0.0` and `LLM_REASONING_EFFORT: 'low'` is our strongest single-model local configuration on 24 GB Apple Silicon (`63.68 s`, `12 GB` VRAM, `0` retries).
4. **Future optimization (hybrid multi-agent option):** Because DREAMS supports separate `SUPERVISOR_MODEL` and `WORKER_MODEL`, combining `gpt-oss-20b-16k` (`low`) as `Supervisor` with a compact dense model as `DFT_Agent` is an interesting future test — though on a single 24 GB laptop, keeping one shared model avoids model-swapping overhead in Ollama VRAM.
5. **Next ladder benchmark:** Test **`qwen3:8b`** (~5.2 GB) at `temperature = 0.0`, `reasoning_effort = 'none'` to measure whether our deterministic orchestration guards extend all the way down to the 8B tier.

---

## 7. Appendix — Raw Logs & Artifacts Reference

* **Exp 09a (20B after fixes, `medium`, Turn-4 timeout):** `runs/2026-12-06_22-48-16_testMessage_gpt-oss-20b-16k/` (`Li-bcc.xyz`, ASE-verified `Li_BCC.pwi`, `his.txt`, `agent_stream.log`, `run_metadata.json`, `canvas.pickle.txt`).
* **Exp 09b (20B after fixes, `low`, FULL PASS `63.68 s`):** `runs/2026-12-06_22-56-20_testMessage_gpt-oss-20b-16k/` (`Li-bcc.xyz`, ASE-verified `Li_bcc.scf.pwi`, `token_usage.json`, `his.txt`, `agent_stream.log`, `run_metadata.json`, `canvas.pickle.txt`).
* **Exp 06 (20B before fixes, `medium`, FULL PASS `183.37 s`):** `runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k/`.
* **Exp 08 (14B after fixes, `none`, FULL PASS `91.82 s`):** `runs/2026-12-06_22-41-34_testMessage_qwen3-14b-16k/`.
