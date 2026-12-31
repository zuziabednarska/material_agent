# DREAMS (`material_agent`) — instrukcja konfiguracji i uruchamiania na klastrze HPC

## 1. Opis projektu

**DREAMS** (*Density Functional Theory Based Research Engine for Agentic Materials Simulation*) to autonomiczny system wieloagentowy wspierany przez duże modele językowe (LLM), który automatyzuje obliczenia kwantowomechaniczne DFT w programie **Quantum ESPRESSO**.

Zamiast ręcznie tworzyć struktury atomowe, pisać pliki wejściowe `.pwi`, ręcznie wysyłać zadania do kolejki SLURM i przeliczać wyniki, badacz podaje **cel naukowy w języku naturalnym** (np. wyznaczenie stałej sieciowej kryształu, test zbieżności powierzchni metalu lub obliczenie energii adsorpcji cząsteczki). Nad realizacją zadania czuwa zespół trzech współpracujących agentów (LangGraph):

* **`Supervisor`** — planuje kolejne kroki, kontroluje stan plików na dysku oraz weryfikuje końcową odpowiedź,
* **`DFT_Agent`** — buduje struktury atomowe (ASE, `autocat`), dobiera pseudopotencjały, generuje pliki wejściowe Quantum ESPRESSO i analizuje wyniki,
* **`HPC_Agent`** — dobiera zasoby superkomputera (rdzenie, RAM, czas), wysyła obliczenia do kolejki **SLURM** (`pysqa`) i monitoruje ich zakończenie.

Niniejsza wersja (gałąź `dev`) została uniezależniona od płatnych modeli komercyjnych (obsługuje dowolne modele przez **standard API OpenAI**: Ollama, vLLM, Groq, OpenAI), uporządkowana w czytelne pakiety tematyczne i dostosowana do działania bezpośrednio na klastrze obliczeniowym **ICM UW Topola** z prawdziwą biblioteką pseudopotencjałów SSSP oraz Quantum ESPRESSO 7.5.

### Struktura projektu

```text
material_agent/
├── invoke.py                    # główny punkt wejścia (obsługa CLI, konfiguracji i uruchomienia grafu)
├── environment.yml              # definicja środowiska Conda 'dreams' (Python 3.11.9)
├── config/
│   ├── default.yaml             # szablon konfiguracji chmurowej (Groq / OpenAI-compatible)
│   └── ollama.yaml              # szablon konfiguracji lokalnej Ollamy (szablony bez sekretów)
├── pseudos/                     # katalog na bibliotekę .UPF (SSSP PBE Efficiency v1.3.0 pobierane automatycznie)
├── src/
│   ├── llm.py                   # fabryka połączeń z modelami AI (standard API OpenAI)
│   ├── myCANVAS.py              # współdzielona tablica stanu CANVAS z zapisem na dysk
│   ├── prompt.py                # prompty DFT_Agent oraz dynamiczny generator promptu HPC_Agent
│   ├── var.py                   # współdzielony stan uruchomienia i liczniki tokenów
│   ├── agent_workflow/          # orkiestracja LangGraph (schemas.py, supervisor.py, worker.py, graph.py)
│   ├── tools/                   # 20 narzędzi agentów (canvas.py, dft_structure.py, dft_analysis.py, hpc.py)
│   └── utils/                   # moduły pomocnicze (config.py, workspace.py, tokens.py, physics.py, hpc.py)
├── runs/                        # nieusuwane, datowane foldery wyników poszczególnych eksperymentów (poza Gitem)
├── slurm_logs/                  # logi kolejki SLURM z uruchomień na klastrze (poza Gitem)
└── notatki/                     # opcjonalny katalog na lokalne notatki i raporty (poza Gitem)
```

---

## 2. Wymagania

### Po stronie klastra HPC (np. ICM UW Topola)
* Konto z dostępem SSH do węzła logowania i aktywny numer grantu SLURM.
* **Conda / Anaconda** (na Topoli moduł `apps/anaconda/2024-10`).
* **Quantum ESPRESSO** (na Topoli moduł `apps/quantum-espresso/7.5`).
* Wychodzący dostęp węzłów obliczeniowych do internetu (do komunikacji z API modelu LLM oraz jednorazowego automatycznego pobrania paczki 103 pseudopotencjałów SSSP; w trybie całkowicie offline można wskazać lokalny katalog z plikami `.UPF`).

### Po stronie komputera lokalnego *(tylko gdy używasz lokalnego modelu AI przez tunelowanie)*
> Jeśli masz dostęp do modelu postawionego na serwerze z GPU (API kompatybilne z OpenAI, np. vLLM, Ollama na klastrze GPU lub Groq), poniższe wymagania dla laptopa nie są potrzebne — wystarczy wpisać adres API i klucz w konfiguracji.

* Komputer z układem GPU (dla rekomendowanego modelu `gpt-oss-20b-16k` w `100% GPU`: min. **24 GB** pamięci zunifikowanej, np. MacBook Apple Silicon, lub karta z min. **16 GB VRAM**; dla mniejszego `qwen3-14b-16k`: ok. **11–12 GB VRAM**).
* Zainstalowana aplikacja **Ollama** oraz narzędzie **`cloudflared`** (Cloudflare Tunnel).
* **Wymagania wobec samego modelu AI:**
  * natywna obsługa wywoływania narzędzi (**`tools`**) i ścisłego formatu JSON,
  * brak wymuszonego trybu długiego „myślenia” (*non-thinking* lub możliwość ustawienia niskiego `reasoning_effort`, aby uniknąć pętli przy `temperature = 0.0`),
  * okno kontekstu co najmniej **`16 384` tokenów** (`num_ctx 16384`).

---

## 3. Krok 1 — Logowanie na klaster i pobranie repozytorium

> **Ważne założenie:** cały program DREAMS musi znajdować się i uruchamiać **bezpośrednio na klastrze HPC** (ponieważ narzędzia agentów potrzebują bezpośredniego dostępu do systemu plików klastra, modułów Quantum ESPRESSO i lokalnych poleceń kolejki SLURM `sbatch`/`squeue`).

1. Zaloguj się przez SSH na węzeł logowania klastra (dla ICM UW Topola):
   ```bash
   ssh <twoj_login>@login2.hpc.icm.edu.pl
   ```
2. Utwórz katalog roboczy na projekt (np. w katalogu domowym) i wejdź do niego:
   ```bash
   mkdir -p ~/projekty
   cd ~/projekty
   ```
3. Sklonuj repozytorium z gałęzi roboczej `dev` (zawierającej wszystkie poprawki pod Topolę i modele otwarte):
   ```bash
   git clone -b dev https://github.com/zuziabednarska/material_agent.git
   cd material_agent
   ```
   *(Jeśli masz skonfigurowany klucz SSH na GitHubie, możesz użyć: `git clone -b dev git@github.com:zuziabednarska/material_agent.git`.)*
4. Utwórz katalog na logi kolejki SLURM:
   ```bash
   mkdir -p slurm_logs
   ```

---

## 4. Krok 2 — Utworzenie środowiska Conda i instalacja bibliotek

Wszystkie wymagane biblioteki Pythona (`Python 3.11.9`, `langchain`, `langgraph`, `langchain-openai`, `ase`, `autocat`, `pysqa`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `h5py`, `executorlib`, z przypiętym `setuptools<81` wymaganym przez `autocat`) są zdefiniowane w pliku `environment.yml`.

1. Załaduj moduł Anacondy i utwórz środowisko `dreams`:
   ```bash
   module load apps/anaconda/2024-10
   source "$(conda info --base)/etc/profile.d/conda.sh"
   conda env create -f environment.yml
   ```
   *(Instalacja trwa zwykle 3–7 minut i wykonuje się ją tylko raz.)*
2. Aktywuj środowisko i zweryfikuj poprawność instalacji:
   ```bash
   conda activate dreams
   pip check
   python -m compileall -q invoke.py src
   ```
   Jeśli `pip check` wypisze `No broken requirements found.` i `compileall` zakończy się bez komunikatów błędów, środowisko i wszystkie moduły w `src/` są gotowe.

> **Pseudopotencjały (`.UPF`):** nie musisz ich pobierać ręcznie. Przy pierwszym uruchomieniu DREAMS automatycznie sprawdzi folder `./pseudos/`, pobierze oficjalną bibliotekę **SSSP PBE Efficiency v1.3.0** (`103` pliki `.UPF`), zweryfikuje jej sumę kontrolną MD5 i rozpakuje pliki. Jeśli pracujesz na klastrze bez internetu, wskaż własny katalog w `PSEUDO_DIR` i ustaw `AUTO_DOWNLOAD_PSEUDOS: false`.

---

## 5. Krok 3 — Podpięcie lokalnego modelu z Ollamy przez tunelowanie

Ponieważ klaster Topola posiada wyłącznie procesory CPU (bez kart GPU), lokalny model AI można uruchomić na prywatnym komputerze w programie **Ollama**, a następnie udostępnić go węzłom Topoli bezpiecznym, szyfrowanym tunelem HTTPS (**Cloudflare Quick Tunnel**).

### 5.1. Na komputerze lokalnym (np. MacBook Apple Silicon)

1. **Zainstaluj i uruchom Ollamę**, a następnie pobierz rekomendowany model `gpt-oss:20b` (~13 GB, zapisuje się globalnie w `~/.ollama/models`):
   ```bash
   ollama pull gpt-oss:20b
   ```
2. **Utwórz profil z oknem kontekstu `16 384` tokenów** *(nie zajmuje dodatkowego miejsca na dysku — współdzieli wagi)*:
   ```bash
   printf 'FROM gpt-oss:20b\nPARAMETER num_ctx 16384\n' > /tmp/Modelfile.dreams
   ollama create gpt-oss-20b-16k -f /tmp/Modelfile.dreams
   rm /tmp/Modelfile.dreams
   ```
   Sprawdź poleceniem `ollama list`, czy `gpt-oss-20b-16k` jest widoczny na liście.
3. **Jednorazowo zainstaluj `cloudflared`** (przykład dla macOS Apple Silicon bez Homebrew i bez `sudo`):
   ```bash
   mkdir -p ~/bin
   curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64.tgz | tar -xz -C ~/bin
   chmod +x ~/bin/cloudflared
   ```
   *(Na Linuxie można pobrać binarkę `cloudflared-linux-amd64`, a z Homebrew na macOS wystarczy `brew install cloudflared`.)*
4. **Uruchom tunel** (w osobnym oknie terminala — zostaw je otwarte na cały czas obliczeń):
   ```bash
   ~/bin/cloudflared tunnel --url http://127.0.0.1:11434 --http-host-header localhost:11434
   ```
   > Flaga `--http-host-header localhost:11434` jest ważna — bez niej Ollama może odrzucać zapytania przychodzące z domeny `*.trycloudflare.com`.

   Po kilku sekundach w terminalu pojawi się tymczasowy adres tunelu, np.:
   ```text
   https://przykladowy-losowy-adres.trycloudflare.com
   ```
   **Pamiętaj:**
   * komputer lokalny musi pozostać **włączony i nieuśpiony** przez cały czas trwania zadania na klastrze;
   * po każdym restarcie tunelu adres zmienia się na nowy i trzeba go zaktualizować w konfiguracji na klastrze;
   * po zakończeniu eksperymentów **zamknij tunel (`Ctrl+C`)**, ponieważ tymczasowy adres nie jest chroniony hasłem.

### 5.2. Na klastrze Topola — plik konfiguracyjny `config/ollama.local.yaml`

Pliki pasujące do wzorca `config/*.local.yaml` są wykluczone z Gita (`.gitignore`), dzięki czemu Twój numer grantu ani adres tunelu nigdy nie trafią do repozytorium.

1. Skopiuj gotowy szablon i otwórz go do edycji:
   ```bash
   cp config/ollama.yaml config/ollama.local.yaml
   ```
2. Wpisz w `config/ollama.local.yaml` swój aktualny adres tunelu (z końcówką `/v1`) oraz swój numer grantu SLURM:
   ```yaml
   LLM_PROVIDER: 'ollama'
   LLM_MODEL: 'gpt-oss-20b-16k'
   LLM_BASE_URL: 'https://<TWOJ-ADRES-TUNELU>.trycloudflare.com/v1'
   LLM_API_KEY: ''
   LLM_TEMPERATURE: 0.0
   LLM_MAX_RETRIES: 2
   LLM_REASONING_EFFORT: 'low'   # 'low' dla gpt-oss:20b, 'none' dla qwen3:14b
   LLM_TIMEOUT: 120
   LLM_MAX_TOKENS: 2048

   PSEUDO_DIR: './pseudos'
   AUTO_DOWNLOAD_PSEUDOS: true
   RUNS_DIR: './runs'
   RUN_NAME: ''
   SAVE_DIALOGUE: true

   # Parametry klastra ICM UW Topola (dostosuj, jeśli używasz innego klastra)
   HPC_CLUSTER_NAME: 'ICM UW Topola'
   HPC_PARTITION: 'topola'
   HPC_ACCOUNT: '<TWOJ_NUMER_GRANTU>'
   HPC_NODES_COUNT: 192
   HPC_MAX_CORES_PER_NODE: 28
   HPC_MAX_NODES: 1
   HPC_NODE_MEMORY_GB: 62
   HPC_MEM_PER_CPU_MB: 2000
   HPC_MAX_WALLTIME_HOURS: 168
   HPC_DEFAULT_RUNTIME_MINUTES: 60
   HPC_QE_LOAD_CMD: 'module load apps/quantum-espresso/7.5'
   HPC_MPI_CMD: 'srun'
   HPC_EXTRA_SBATCH: []
   HPC_POLL_INTERVAL_SECONDS: 10
   ```
3. **Przetestuj połączenie z klastra przed wysłaniem zadania:**
   ```bash
   curl -sS https://<TWOJ-ADRES-TUNELU>.trycloudflare.com/v1/models
   ```
   Jeśli w odpowiedzi zobaczysz JSON z nazwą `gpt-oss-20b-16k`, tunel działa poprawnie.

> **Alternatywa bez tunelu (serwer GPU / Groq / OpenAI):** skopiuj `config/default.yaml` do `config/local.yaml`, ustaw `LLM_PROVIDER` (`'groq'`, `'vllm'`, `'openai_compatible'` lub `'openai'`), wpisz `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` oraz `HPC_ACCOUNT`, a w uruchomieniu użyj `--config local.yaml`.

---

## 6. Flagi uruchomieniowe i opcje konfiguracji

Główny skrypt `invoke.py` obsługuje następujące flagi z linii poleceń:

| Flaga / argument | Opis | Przykład |
|---|---|---|
| `prompt` *(argument pozycyjny)* | Polecenie naukowe w cudzysłowie przekazywane bezpośrednio z linii poleceń (wymagane, jeśli nie podano `-p` ani `--prompt-file`). | `python invoke.py "Calculate the lattice constant for BCC Li..."` |
| `-p`, `--prompt "<tekst>"` | Polecenie naukowe (równoważne argumentowi pozycyjnemu, czytelniejsze w skryptach SLURM). | `--prompt "Generate a QE input script..."` |
| `--prompt-file <ścieżka>` | Wczytanie treści polecenia naukowego z pliku tekstowego (wygodne dla długich promptów wielokryształowych). | `--prompt-file my_prompt.txt` |
| `--working-dir <ścieżka>` | Wznowienie istniejącego katalogu uruchomienia (automatycznie wczytuje `lattice_constant.json` oraz zbieżne zadania `*.pwi.pwo` do `CANVAS['finished_job_list']`). | `--working-dir runs/2026-12-30_...` |
| `-c`, `--config <plik>` | Nazwa pliku `.yaml` w `./config/` lub pełna ścieżka do konfiguracji (alternatywnie zmienna środowiskowa `DREAMS_CONFIG`). | `--config rysy.local.yaml` |
| `-h`, `--help` | Wyświetla pomoc i listę dostępnych opcji. | `python invoke.py --help` |

**Wymaganie promptu:** `invoke.py` uruchamia eksperymenty wyłącznie na podstawie promptu przekazanego z linii poleceń (`prompt`, `-p`/`--prompt` lub `--prompt-file`). Brak promptu kończy się czytelnym komunikatem błędu CLI.

**Najważniejsze opcje w pliku `.yaml`:**
* `LLM_MODEL` (oraz opcjonalnie `SUPERVISOR_MODEL` / `WORKER_MODEL`, jeśli chcesz rozdzielić modele między kierownika i pracowników),
* `LLM_TEMPERATURE: 0.0` (zalecane dla powtarzalności wyników naukowych),
* `LLM_REASONING_EFFORT` (`'low'` dla `gpt-oss:20b`, `'none'` dla `qwen3:14b`, puste `''` dla modeli natywnie *non-thinking*),
* `LLM_MAX_TOKENS: 2048` (chroni przed zapętleniem pojedynczej odpowiedzi),
* `RUNS_DIR` i opcjonalny `RUN_NAME` (własna etykieta dopisywana do nazwy folderu eksperymentu),
* `HPC_*` (wszystkie parametry docelowego klastra SLURM — bez konieczności edycji kodu Pythona).

---

## 7. Uruchamianie zadania na klastrze przez skrypt SLURM

Na klastrze Topola nie uruchamiamy programu bezpośrednio na węźle logowania — zlecamy go w trybie wsadowym przez `sbatch`. Sam główny proces DREAMS jest bardzo lekki (wystarczy **1 rdzeń CPU** i ok. **4 GB RAM**); właściwe wielordzeniowe zadania Quantum ESPRESSO są zlecane automatycznie przez `HPC_Agent` jako osobne, zagnieżdżone zadania SLURM.

### 7.1. Schemat uniwersalnego skryptu `slurm.sl`

Utwórz lokalnie w głównym folderze projektu plik `slurm.sl` *(nie wrzucaj go do Gita, ponieważ zawiera Twój numer grantu `--account`)* i dostosuj `--account` oraz `--time` do złożoności zadania:

```bash
#!/bin/bash -l
#SBATCH --job-name="dreams_run"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=04:00:00
#SBATCH --account=<TWOJ_NUMER_GRANTU>
#SBATCH --partition=topola
#SBATCH --output="slurm_logs/slurm-%j.out"

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

echo "=== SLURM job started ==="
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node:   $(hostname)"
echo "Date:   $(date)"
echo "CWD:    $(pwd)"

module load apps/anaconda/2024-10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dreams

echo "Python: $(which python) ($(python --version))"
echo "========================="

python -u invoke.py "$@"

echo "=== SLURM job finished at $(date) ==="
```

> **Dlaczego `--ntasks=1` zamiast `--ntasks-per-node=1`?** Zmienna środowiskowa z `--ntasks-per-node=1` potrafi dziedziczyć się do zagnieżdżonych pod-zadań Quantum ESPRESSO uruchamianych przez `HPC_Agent`, generując ostrzeżenia SLURM. Użycie `--ntasks=1` całkowicie eliminuje ten problem.

### 7.2. Uruchamianie z własnym promptem (dwa najwygodniejsze sposoby)

#### Sposób A — Podanie własnego promptu bezpośrednio przy `sbatch` *(zalecany przy krótkich poleceniach)*

Dzięki linii `python -u invoke.py "$@"` w `slurm.sl` możesz przekazać konfigurację i własny prompt bezpośrednio w poleceniu `sbatch`, a flagi SLURM (np. `--job-name`, `--time`) nadpisywać w locie:

```bash
sbatch --job-name=dreams_li_lc --time=01:00:00 slurm.sl \
  --config ollama.local.yaml \
  --prompt "Calculate the equilibrium lattice constant for BCC Li through DFT. The experimental value is 3.451 A; use this to create the initial structure."
```

Szybki test rozruchowy „na sucho” (bez uruchamiania Quantum ESPRESSO, ok. 1 min):
```bash
sbatch --job-name=dreams_dry --time=00:15:00 slurm.sl \
  --config ollama.local.yaml \
  --prompt "Please generate a single SCF input script for Li BCC structure with kspacing 0.1 and ecutwfc 40."
```

#### Sposób B — Wpisanie dłuższego, wielolinijkowego promptu bezpośrednio w skrypcie SLURM

Jeśli Twoje polecenie naukowe ma kilka zdań lub wypunktowane wymagania, najwygodniej skopiować `slurm.sl` (np. do `run_moje_zadanie.sl`) i zdefiniować treść zadania w bloku `PROMPT` przed wywołaniem `invoke.py`:

```bash
#!/bin/bash -l
#SBATCH --job-name="dreams_co_pt"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=08:00:00
#SBATCH --account=<TWOJ_NUMER_GRANTU>
#SBATCH --partition=topola
#SBATCH --output="slurm_logs/slurm-%j.out"

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load apps/anaconda/2024-10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dreams

read -r -d '' MY_PROMPT << 'EOF' || true
Please generate initial structures required to calculate CO adsorption
on Pt(111) surface with 1/4 coverage (2x2x4 supercell), run a convergence
test, relax all required structures, and calculate the adsorption energy.
EOF

python -u invoke.py --config ollama.local.yaml --prompt "$MY_PROMPT"
```

Następnie wyślij skrypt do kolejki:
```bash
sbatch run_moje_zadanie.sl
```

*(Dłuższe prompty można też zapisać w pliku tekstowym i przekazać przez `--prompt-file`, np.: `sbatch slurm_rysy.sl --prompt-file my_prompt.txt`.)*

### 7.3. Monitorowanie, pauzowanie i zatrzymywanie zadań

* **Podgląd aktywnych zadań** (zarówno głównego procesu DREAMS, jak i pod-zadań Quantum ESPRESSO):
  ```bash
  squeue -u $USER
  ```
* **Podgląd logu na żywo:**
  ```bash
  tail -f slurm_logs/slurm-<JOB_ID>.out
  ```
* **Bezpieczne wstrzymanie i wznowienie pętli agentów** (bez przerywania bieżących obliczeń QE):
  ```bash
  echo -n "stop" > runs/<folder_uruchomienia>/status.txt   # pauza
  echo -n "run"  > runs/<folder_uruchomienia>/status.txt   # wznowienie
  ```
* **Przerwanie zadania:** `scancel <JOB_ID>` *(jeśli w tle działają już zagnieżdżone pod-zadania Quantum ESPRESSO, sprawdź `squeue -u $USER` i anuluj również ich ID)*.

---

## 8. Czego oczekiwać na wyjściu (`Expected Output`)

Każde uruchomienie programu tworzy **nowy, niezależny folder** w `./runs/` (poprzednie eksperymenty nigdy nie są usuwane). Dla własnego promptu nazwa ma postać:
```text
runs/YYYY-MM-DD_HH-MM-SS_custom_prompt_<nazwa_modelu>/
```
*(Jeśli w konfiguracji `.yaml` ustawiono pole `RUN_NAME`, zastępuje ono domyślną etykietę `custom_prompt_<model>`.)*

### Zawartość katalogu uruchomienia po pełnym zadaniu

```text
runs/2026-12-14_20-30-00_custom_prompt_gpt-oss-20b-16k/
├── run_metadata.json            # metryczka: data, wersja Git, model, konfiguracja, pełny prompt
├── agent_stream.log             # pełny strumień decyzji grafu LangGraph
├── his.txt                      # czytelny zapis całej rozmowy agentów i wywołań narzędzi
├── token_usage.json             # dokładne zużycie tokenów (łącznie i per agent) + czas trwania
├── canvas.pickle                # stan współdzielonej tablicy CANVAS (binarnie)
├── canvas.pickle.txt            # stan tablicy CANVAS (czytelny dla człowieka)
├── status.txt                   # plik pauzy/wznowienia ('run' / 'stop')
├── resource_suggestions.db      # baza SQLite z dobranymi zasobami SLURM
├── queue.yaml / slurm.sh        # wygenerowane szablony komunikacji z kolejką SLURM
├── slurm_<nazwa>.pwi.sh         # konkretne skrypty wsadowe dla każdego pod-zadania QE
├── *.xyz / adsorbates/*.traj / <Pierwiastek>/<ścianka>/substrate/*.traj
│                                # wygenerowane struktury atomowe (bulk / adsorbat / powierzchnia)
├── *.pwi                        # pliki wejściowe Quantum ESPRESSO (szablon, zbieżność, EOS/relaksacje)
├── *.pwi.pwo                    # surowe wyniki obliczeń Quantum ESPRESSO (energie, BFGS, 'JOB DONE.')
├── *.pwi.out / *.pwi.err        # logi wyjścia i błędów kolejki SLURM dla pod-zadań
├── out/<nazwa_zadania>/         # izolowane pliki tymczasowe Quantum ESPRESSO
└── pliki wynikowe analizy (zależnie od zadania):
    ├── convergence_test.csv / df_k.csv / df_e.csv / convergence_summary.json
    ├── lattice_constant.json / volume_vs_energy.png
    ├── adsorption_energy.json
    └── energies.csv / energy_distribution.png   (dla zadań z BEEF-vdW)
```

### Jak szybko sprawdzić, czy eksperyment zakończył się pełnym sukcesem?

1. **Status kolejki SLURM:** sprawdź `sacct -j <JOB_ID> --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS` — zadanie nadrzędne i wszystkie pod-zadania QE powinny mieć `COMPLETED` oraz `ExitCode 0:0`.
2. **Końcowa odpowiedź agenta:** na dole pliku `slurm_logs/slurm-<JOB_ID>.out` (oraz `agent_stream.log`) znajdziesz zweryfikowaną odpowiedź końcową `Supervisor` wraz z podsumowaniem zużycia tokenów (`=== Token Usage Summary ===`).
3. **Weryfikacja artefaktów na dysku:** w folderze `runs/.../` obecne są docelowe pliki JSON/CSV/PNG (np. `lattice_constant.json` lub `adsorption_energy.json`), a wszystkie użyte pliki `.pwi.pwo` kończą się linią `JOB DONE.` (oraz `bfgs converged` w przypadku relaksacji geometrii).
