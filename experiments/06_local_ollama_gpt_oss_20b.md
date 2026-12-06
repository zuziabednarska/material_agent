# Experiment 06 — First Local Open-Weight Run on Ollama (`gpt-oss:20b`, 16k Context, Apple M5 Pro 24 GB)

* **Run timestamp:** 2026-12-06, `22:00:16` – `22:03:19` (wall-clock duration: **183.37 s** / 3 min 3 s)
  *(Note: an initial probe at `21:57:08`–`21:59:29` using the default `gpt-oss:20b` tag exposed Ollama's default `4096`-token context cap under `/v1/chat/completions`, leading directly to the zero-overhead `gpt-oss-20b-16k` Modelfile alias used in this full passing run.)*
* **Git branch & commit:** `test-local-models` (based on `6e2001c` + `config/ollama.yaml`, `config/Modelfile.gpt-oss-20b-16k`, and `--config`/`DREAMS_CONFIG` support in `invoke.py`)
* **Hardware & Environment:** **Apple M5 Pro, 24 GB Unified Memory** (macOS Apple Silicon), **Ollama `v0.40.21`** (`llamacpp` Metal runner, **100% GPU**, **12 GB** active memory footprint), Conda `dreams` (`Python 3.11.9`, `langchain==0.3.27`, `langgraph==0.2.53`, `langchain-openai==0.3.35`, `ase==3.30.0`)
* **LLM provider & model:** **Local Ollama** (`http://localhost:11434/v1`), model **`gpt-oss-20b-16k`** (`gpt-oss:20b` + `PARAMETER num_ctx 16384`, `temperature = 0.0`, shared by all agents: `Supervisor`, `DFT_Agent`, `HPC_Agent`, `Convergence_Helper`)
* **Selected task:** `TASK_NAME = 'testMessage'` (identical baseline prompt & `./pseudos_dummy/Li_pbe.UPF` setup to [Experiment 01](01_dry_run_groq.md)–[Experiment 05](05_end_to_end_clean_run_groq.md))
* **Run output folder:** `runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k/` *(initial 4k-context diagnostic run also preserved in `runs/2026-12-06_21-57-08_testMessage_gpt-oss_20b/`)*
* **Final status:** **FULL PASS (`exit code 0`)** — First **100% offline, zero-API-cost** end-to-end completion of DREAMS! `Supervisor` planned 3 atomic steps, `DFT_Agent` strictly executed 1 step per turn (and succeeded on its 1st `write_QE_script_w_ASE` call), `_invoke_supervisor_with_retry` automatically recovered from two transient local-model schema hiccups in Turn 4, and `Supervisor` verified `Li-bcc.pwi` via `ReadFiles` before returning a grounded final answer.

---

## 1. Model Selection & Local Setup (Ollama)

### Why `gpt-oss:20b` as the Starting Local Benchmark?
To follow a top-down local benchmarking strategy on a **24 GB Unified Memory Mac (Apple M5 Pro)** without triggering macOS memory swap:
* **Architecture & Footprint:** OpenAI open-weight **Mixture-of-Experts (`gpt-oss`, Apache 2.0)** with **20.9B total parameters (~3.6B active per token)**, natively post-trained in **MXFP4** (`13 GB` on disk, **`12 GB` active in GPU memory** even at `16,384` context — leaving ~12 GB completely free for macOS and IDE!).
* **Capabilities:** Native `tools` (function calling), `thinking` (`low`/`medium`/`high`, default `medium`), `131,072`-token native context window, and OpenAI-compatible `json_schema` support on Ollama `v0.40.21`.
* **Direct Scientific Baseline:** Exact smaller sibling of `openai/gpt-oss-120b` used on Groq Cloud in Experiments 01–05, enabling a clean **120B cloud vs 20B local** comparison.

### Storage & Reproducibility Instructions
Ollama stores downloaded weights globally in `~/.ollama/models` (outside the Git repository; models persist permanently until removed with `ollama rm <model>`). Because Ollama's OpenAI-compatible `/v1/chat/completions` endpoint ignores per-request `options.num_ctx` and defaults to `4096` tokens, we register a zero-extra-disk-space Modelfile alias (`config/Modelfile.gpt-oss-20b-16k`) that reuses the exact same SHA-256 weight layers with `num_ctx 16384`:

```bash
# 1. Start the Ollama desktop app (serves http://localhost:11434) and pull the base model (~13 GB)
ollama pull gpt-oss:20b

# 2. Create the 16k-context alias (0 additional disk space — reuses existing blobs)
ollama create gpt-oss-20b-16k -f config/Modelfile.gpt-oss-20b-16k

# 3. Run DREAMS locally using the dedicated Ollama config (preserves config/local.yaml for Groq)
python invoke.py --config ollama.yaml
```

### Code / Configuration Changes Added on `test-local-models`
1. **`config/Modelfile.gpt-oss-20b-16k`:** sets `FROM gpt-oss:20b` and `PARAMETER num_ctx 16384`.
2. **`config/ollama.yaml`:** configures `LLM_PROVIDER: 'ollama'`, `LLM_MODEL: 'gpt-oss-20b-16k'`, `LLM_BASE_URL: 'http://localhost:11434/v1'`, `LLM_TEMPERATURE: 0.0` (inherited uniformly by all agents).
3. **`invoke.py`:** added `--config <file>` CLI flag and `DREAMS_CONFIG` environment variable so local Ollama and cloud Groq configs can be switched without overwriting `config/local.yaml`.

---

## 2. Diagnostic Probe Finding: Ollama Default `4096` Context Limit (`21:57:08` Run)

In the initial run against raw `gpt-oss:20b` (`runs/2026-12-06_21-57-08_testMessage_gpt-oss_20b/`):
* `Supervisor` Turn 1 (`1,327` in / `1,655` out) and `DFT_Agent` Turn 1 (`3` calls, creating `Li-bcc.xyz` and obeying strict single-step scoping) **succeeded cleanly**.
* In `Supervisor` Turn 2, `1,474` prompt tokens + `2,622` thinking/completion tokens hit **`total_tokens = 4096`**, raising `openai.LengthFinishReasonError`.
* Running `ollama ps` confirmed `CONTEXT = 4096` despite `extra_body={"options": {"num_ctx": 16384}}` — proving empirically that Ollama's OpenAI-compatible `/v1/chat/completions` ignores `options.num_ctx` and requires `PARAMETER num_ctx` in a `Modelfile` (or server-wide `OLLAMA_CONTEXT_LENGTH`).
* After creating `gpt-oss-20b-16k`, `ollama ps` confirmed **`SIZE: 12 GB | PROCESSOR: 100% GPU | CONTEXT: 16384`**, resolving the issue completely.

---

## 3. Run Configuration (`run_metadata.json`)

```json
{
  "started_at": "2026-12-06 22:00:16",
  "git_branch": "test-local-models",
  "git_commit": "6e2001c",
  "config_file": "ollama.yaml",
  "task_name": "testMessage",
  "prompt": "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40",
  "provider": "ollama",
  "model": "gpt-oss-20b-16k",
  "supervisor_model": "gpt-oss-20b-16k",
  "worker_model": "gpt-oss-20b-16k",
  "temperature": 0.0,
  "pseudo_dir": "./pseudos_dummy",
  "working_dir": "./runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k",
  "save_dialogue": true
}
```

---

## 4. Step-by-Step Execution Trace (`22:00:16` Run)

Reconstructed verbatim from `runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k/his.txt`, `agent_stream.log`, `token_usage.json`, and `Li-bcc.pwi`.

```mermaid
flowchart LR
    START([START]) --> S1["Supervisor Turn 1<br/>Plan: 3 atomic steps<br/>1,327 in / 1,655 out"]
    S1 -->|Step 1: Create Li BCC| D1["DFT_Agent Turn 1<br/>init_structure_data + canvas<br/>3 calls | 11,625 tok"]
    D1 -->|Li-bcc.xyz| S2["Supervisor Turn 2<br/>Plan: 2 remaining steps<br/>1,477 in / 881 out"]
    S2 -->|Step 2: Find Li PP| D2["DFT_Agent Turn 2<br/>find_pseudopotential + canvas<br/>3 calls | 11,441 tok"]
    D2 -->|Li_pbe.UPF| S3["Supervisor Turn 3<br/>Plan: Step 3 (with paths!)<br/>1,505 in / 684 out"]
    S3 -->|Step 3: Write Li-bcc.pwi| D3["DFT_Agent Turn 3<br/>write_QE_script_w_ASE (1st try!)<br/>3 calls | 12,782 tok"]
    D3 -->|Li-bcc.pwi| S4R["Supervisor Turn 4 (Round 1)<br/>Retry 1/3 -> ReadFiles(['Li-bcc.pwi'])<br/>2 calls | 3,794 tok"]
    S4R -->|Verified file| S4F["Supervisor Turn 4 (Round 2)<br/>Retry 1/3 -> Grounded Response<br/>2,141 in / 478 out"]
    S4F --> FINISH([END / exit code 0])
```

### Turn 1 — `Supervisor` & `DFT_Agent` (Create Structure)
* **`Supervisor` Turn 1** (`1,327` in / `1,655` out, 0 retries): generated a clean 3-step plan (`Create Li BCC structure file` → `Find pseudopotential for Li` → `Generate Quantum ESPRESSO input script...`).
* **`DFT_Agent` Turn 1** (3 calls, `11,285` in / `340` out): called ONLY `init_structure_data(element='Li', lattice='bcc', a=3.51, b=3.51, c=3.51)` → `write_my_canvas(key='Li_bcc_structure', value='./runs/.../Li-bcc.xyz')` → stopped cleanly with `Intermediate Answer: Li BCC structure file created and recorded on the canvas.`

### Turn 2 — `Supervisor` & `DFT_Agent` (Find Pseudopotential)
* **`Supervisor` Turn 2** (`1,477` in / `881` out, 0 retries): trimmed Step 1 and delegated Steps 2–3.
* **`DFT_Agent` Turn 2** (3 calls, `11,207` in / `234` out): called ONLY `find_pseudopotential(element='Li')` → `write_my_canvas(key='Li_pseudopotential', value='Li_pbe.UPF')` → stopped cleanly with `Intermediate Answer: Pseudopotential for Li (Li_pbe.UPF) recorded on the canvas.`

### Turn 3 — `Supervisor` & `DFT_Agent` (Write QE Script — First-Try Success!)
* **`Supervisor` Turn 3** (`1,505` in / `684` out, 0 retries): embedded the verified paths from `<CANVAS State>` directly into Step 3 (`'./runs/.../Li-bcc.xyz'` and `'Li_pbe.UPF'`).
* **`DFT_Agent` Turn 3** (3 calls, `12,082` in / `700` out): because the exact file paths were already in the step instruction, `DFT_Agent` called `write_QE_script_w_ASE` immediately on its **1st call** (with `ibrav=0`, `nat=2`, `ntyp=1`, `ecutwfc=40`, `ecutrho=160`, `kspacing=0.1`, `disk_io='low'`, `prefix='Li-bcc'`, `conv_thr=1e-6`, `input_dft='PBE'`, `smearing='methfessel-paxton'`) → **`Quantum Espresso input script is written to Li-bcc.pwi`**, recorded on `CANVAS`, and stopped cleanly!

### Turn 4 — `Supervisor` (`ReadFiles` + Retry Guard Proof-in-Action + Grounded Response)
* **Round 1 (`ReadFiles`):**
  * *Attempt 1* (`1,641` in / `127` out): Ollama's Harmony parser returned `parsed=None` → **`_invoke_supervisor_with_retry` caught it and injected `[Format Correction]`**.
  * *Attempt 2* (`1,717` in / `309` out): succeeded cleanly with `action_type='read_files'`, `filenames=['Li-bcc.pwi']`. Sandbox helper `read_working_file` loaded the exact contents of `Li-bcc.pwi` into `<Inspected Files>`.
* **Round 2 (`Final Response`):**
  * *Attempt 1*: model emitted `{"response_text": "..."}` omitting `"action_type"` (Pydantic validation error) → **`_invoke_supervisor_with_retry` caught it and injected `[Format Correction]`**.
  * *Attempt 2* (`2,141` in / `478` out): succeeded cleanly with `action_type='response'` and grounded final answer, transitioning to `FINISH`:
    > *The Quantum ESPRESSO input script for the Li BCC structure with kspacing = 0.1 and ecutwfc = 40 has been generated and saved to the file `./Li-bcc.pwi`. The script uses the Li_bcc_structure file `./runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k/Li-bcc.xyz` and the pseudopotential `Li_pbe.UPF` (PBE functional).*

---

## 5. Generated Quantum ESPRESSO Script (`Li-bcc.pwi`)

```fortran
&CONTROL
   calculation      = 'scf'
   restart_mode     = 'from_scratch'
   outdir           = './out'
   prefix           = 'Li-bcc'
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

Physical quality check: **100% valid conventional 2-atom BCC Li cell** ($a = 3.51\text{ Å}$), `ibrav = 0`, `ecutwfc = 40.0 Ry`, `ecutrho = 160.0 Ry`, `K_POINTS automatic 19 19 19 0 0 0`, `methfessel-paxton` metallic smearing, `conv_thr = 1e-06`, `input_dft = 'PBE'`, `disk_io = 'low'`, and descriptive `prefix = 'Li-bcc'`.

---

## 6. Head-to-Head Comparison: Cloud 120B (Exp 05) vs Local 20B (Exp 06)

| Metric | Exp 05 — Cloud Groq (`openai/gpt-oss-120b`) | **Exp 06 — Local Ollama (`gpt-oss-20b-16k`)** |
| :--- | :--- | :--- |
| **Execution mode & API cost** | Cloud API (8,000 TPM Free Tier cap) | **100% local / offline, \$0, zero rate limits** |
| **Memory / Hardware footprint** | Cloud hosted | **12 GB GPU VRAM (100% Metal GPU on 24 GB M5 Pro)** |
| **Exit code & final `.pwi` validity** | `0` — Valid (`Li_bcc.pwi`, $a = 3.49\text{ Å}$) | **`0` — Valid (`Li-bcc.pwi`, $a = 3.51\text{ Å}$)** |
| **Wall-clock duration** | `145.71 s` | **`183.37 s`** *(only +37.7 s slower locally!)* |
| **Logged LLM calls** | `15` (`5` Sup + `10` DFT) | **`15` logged** (`6` Sup + `9` DFT; +1 unlogged Pydantic retry) |
| **Total tokens (in / out / total)** | `50,854` / `3,314` / `54,168` | **`44,382` / `5,408` / `49,790`** |
| **`DFT_Agent` single-step obedience** | 100% (3/3 turns) | **100% (3/3 turns, 0 tool errors)** |
| **`Supervisor` schema retries needed** | `0` | **`2` (both auto-recovered cleanly by `_invoke_supervisor_with_retry`!)** |
| **`Supervisor` `ReadFiles` grounding** | Yes (`Li_bcc.pwi`) | **Yes (`Li-bcc.pwi`)** |

---

## 7. Key Takeaways & Next Steps

1. **Local 20B matches Cloud 120B on `testMessage`:** `gpt-oss-20b-16k` achieved the same scientific result in just ~3 minutes on a laptop GPU using only 12 GB of 24 GB unified memory.
2. **Our Krok 12 retry guard is essential for smaller/local models:** Without `_invoke_supervisor_with_retry`, the 20B Harmony model's two transient Turn-4 schema slips would have crashed the workflow; with it, both recovered on the very next attempt.
3. **Minor accounting note:** When `langchain-openai`'s internal Pydantic validation fails inside `.parse()` (Turn 4 Round 2 Attempt 1), the exception is raised before `raw` is returned to `_extract_supervisor_output`, so that single failed attempt's tokens are not included in `token_usage.json`.
4. **Next benchmark step:** Step down the model size ladder (e.g., `qwen3:14b` or `qwen2.5:14b` → `qwen3:8b` / `llama3.1:8b`) to determine the minimum parameter count that still reliably passes DREAMS `testMessage`.

---

## 8. Appendix — Raw Logs & Artifacts Reference

* **Final passing local run:** `runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k/`
  * `run_metadata.json`, `agent_stream.log`, `his.txt`, `token_usage.json`, `Li-bcc.xyz`, `Li-bcc.pwi`, `canvas.pickle`, `canvas.pickle.txt`.
* **Initial 4k-context diagnostic run (preserved):** `runs/2026-12-06_21-57-08_testMessage_gpt-oss_20b/` (`4` calls, `14,595` tokens, `141.10 s`, cleanly executed Turn 1 before hitting Ollama's default `4096` context limit).
