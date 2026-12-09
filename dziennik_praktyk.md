# Dziennik praktyk w ICM UW — projekt DREAMS (`material_agent`)

* **Miejsce:** ICM UW | **Opiekun:** dr Hermanowicz
* **Repozytorium:** `zuziabednarska/material_agent` (`main` = czysty oryginał, `dev` = branch roboczy)

---

## 1. O projekcie i celu obecnego etapu

**DREAMS (`material_agent`)** to autonomiczny system wieloagentowy (Python, LangGraph, ASE), który wykorzystuje modele językowe LLM do automatyzacji obliczeń kwantowych (DFT) w programie **Quantum ESPRESSO** — od przygotowania struktur atomowych i plików wejściowych, przez zlecenie obliczeń w kolejce SLURM, po analizę wyników.

**Plan na początek:**  
Na tym etapie robię krótkie rozeznanie i sprawdzam, czy projekt w ogóle działa oraz jak da się go uruchomić. Zaczynam od przygotowania środowiska pracy i zidentyfikowania błędów w repozytorium, które blokują pierwsze uruchomienie.

---

## 2. Przebieg prac (co robię i dlaczego)

### Krok 1 — Przygotowanie izolowanego środowiska Conda i poprawki w `environment.yml`
* **Dlaczego zaczynam od tego kroku?**  
  Bazowa Miniconda na MacBooku korzysta z Pythona `3.14.7`, który jest zbyt nowy dla starszych, przypiętych wersji bibliotek projektu (`langchain==0.3.27`, `langgraph==0.2.53`, `autocat`). Zanim uruchomię lub zmodyfikuję jakikolwiek kod projektu, muszę postawić odizolowane środowisko na bazie pliku `environment.yml` z repozytorium — tak, aby nie zaśmiecać środowiska `base` i mieć powtarzalną konfigurację (którą później łatwo odtworzę na maszynie wirtualnej lub klastrze ICM).
* **Problemy znalezione w oryginalnym `environment.yml` i wprowadzone poprawki:**
  1. **Zaszyta ścieżka z klastra Uniwersytetu Michigan:** oryginalny plik zawierał linię `prefix: /nfs/turbo/coe-venkvis/ziqiw-turbo/conda`, która nie istnieje poza uczelnią autorów i blokuje przenośność pliku → **usunęłam linię `prefix`**.
  2. **Nazwa środowiska i priorytet kanałów:** zmieniłam roboczą nazwę `agent3` na bardziej czytelną `dreams` oraz ustawiłam `conda-forge` przed `defaults` (lepsza dostępność paczek naukowych pod Apple Silicon `osx-arm64`).
  3. **Brakujące jawne zależności:** analiza importów we wszystkich aktywnych plikach (`invoke.py`, `src/planNexe2.py`, `src/tools.py`, `src/utils.py`, `src/myCANVAS.py`) pokazała, że kod bezpośrednio importuje biblioteki niewypisane w `environment.yml`: `ase`, `numpy`, `pandas`, `matplotlib`, `pyyaml` oraz `networkx` (importowany w `src/tools.py`, linia 6) → **dopisałam je jawnie do `environment.yml`**, zamiast liczyć na to, że dociągną się przypadkiem jako zależności podrzędne.
* **Utworzenie środowiska i wykryty błąd zależności przy weryfikacji:**
  * Utworzyłam środowisko Conda `dreams` (`Python 3.11.9`, `/opt/miniconda3/envs/dreams`) na podstawie poprawionego `environment.yml` i podpięłam je jako interpreter projektu w PyCharmie.
  * Przeprowadziłam test importów wszystkich zewnętrznych bibliotek używanych przez DREAMS. Test ujawnił realny problem kompatybilności: biblioteka **`autocat`** (`autocat/data/lattice_parameters/__init__.py`) nadal wykonuje przestarzały `import pkg_resources`, podczas gdy domyślnie zainstalowane **`setuptools 84.2.1`** całkowicie usunęło moduł `pkg_resources` → rzuciło `ModuleNotFoundError: No module named 'pkg_resources'`.
  * **Poprawka:** obniżyłam `setuptools` do wersji `80.10.2` oraz przypięłam `setuptools<81` bezpośrednio w `environment.yml`, aby błąd nie wracał przy odtwarzaniu środowiska na innej maszynie.
* **Wynik weryfikacji:**
  * Ponowny test importów przeszedł w 100% poprawnie (`Python 3.11.9`, `langchain 0.3.27`, `langchain_core 0.3.86`, `langgraph 0.2.53`, `langchain_anthropic 0.3.0`, `ase 3.30.0`, `numpy 2.4.6`, `pandas 2.3.3`, `matplotlib 3.11.2`, `networkx 3.6.1`, `pysqa 1.2.0`, `autocat`, `executorlib`, `h5py`).
  * Komenda `pip check` potwierdziła spójność paczek (`No broken requirements found.`).
  * *Uwaga na przyszłość:* `langgraph` i `autocat` wyświetlają jeszcze niegroźne ostrzeżenia typu *deprecation warning* (`allowed_objects`, `pkg_resources`) — nie blokują działania, ale pokazują, że zależności projektu są już lekko przestarzałe i wymagają przypinania wersji.

---

### Krok 2 — Naprawa uszkodzonego pliku `.gitignore`
* **Dlaczego robię to właśnie teraz?**  
  Przed zapisaniem pierwszych zmian na branchu `dev` i przed odtworzeniem brakującego pliku `src/var.py` muszę naprawić `.gitignore`. W oryginalnym repozytorium plik `.gitignore` zawierał wyłącznie pojedynczy znak `*`, co sprawiało, że Git ignorował **wszystkie** nowe pliki w folderze projektu (prawdopodobnie dlatego sami autorzy nie dodali do repozytorium pliku `src/var.py`). Dodatkowo właściwy `.gitignore` od początku chroni repozytorium przed przypadkowym wysłaniem kluczy API, logów uruchomieniowych oraz plików IDE.
* **Co zmieniłam w `.gitignore`:**
  * Usunęłam błędną regułę `*`.
  * Dodałam standardowe wykluczenia dla:
    * plików pomocniczych Pythona (`__pycache__/`, `*.py[cod]`, `.venv/`),
    * metadanych systemu i środowiska IDE (`.DS_Store`, `.idea/`, `.vscode/`, `skills/`),
    * sekretów i lokalnej konfiguracji (`.env`, `.env.*`, `config/local.yaml`),
    * katalogów i plików generowanych w trakcie uruchamiania DREAMS (`log/`, `runs/`, `pseudos_dummy/`, `*.db`, `*.pickle`, `*.pickle.txt`),
    * prywatnych notatek pomocniczych niezwiązanych z kodem (`github_konfiguracja.txt`, `kontekst_projektu_i_praktyk_dreams_icm.md`, `objasnienie_projektu.md`).
* **Wynik:** `git status` ponownie poprawnie wykrywa nowe i zmodyfikowane pliki projektu (`environment.yml`, `.gitignore`, `dziennik_praktyk.md`), jednocześnie ukrywając pliki IDE i lokalne notatki.

---

### Krok 3 — Czyszczenie repozytorium z nieużywanych plików (martwego kodu)
* **Dlaczego robię porządek przed dalszą edycją kodu?**  
  W oryginalnym repozytorium autorzy zostawili starsze wersje architektury agentów oraz przypadkowe pliki testowe. Usunięcie nieużywanych plików na branchu `dev` (przy zachowaniu pełnego oryginału na nietkniętym branchu `main`) upraszcza strukturę projektu, eliminuje ryzyko edytowania martwego kodu i ułatwia późniejsze utrzymanie oraz analizę zależności.
* **Jak zweryfikowałam, co można bezpiecznie usunąć?**  
  Przejrzałam listę wszystkich plików śledzonych przez Gita (`git ls-files`), przeszukałam cały kod pod kątem importów i odwołań (`grep`) oraz sprawdziłam zawartość każdego kandydata do usunięcia.
* **Usunięte pliki (`git rm`) i uzasadnienie:**
  1. `src/agent.py` — stara funkcja `create_agent`, używana wyłącznie przez przestarzałe `src/graph.py` i `src/planNexeHighPlan.py`; nigdzie nieimportowana przez aktywny pipeline (`invoke.py` → `src/planNexe2.py`).
  2. `src/graph.py` — pierwsza, nieaktywna wersja grafu agentów (w `invoke.py` linia 13 zakomentowana; zawierała odwołania do już nieistniejących nazw funkcji narzędziowych).
  3. `src/planNexeHighPlan.py` — starszy wariant planisty (w `invoke.py` linia 15 zakomentowana; importował nieobecne w `environment.yml` pakiety `langchain_openai` i `langchain_deepseek` oraz stare `src.agent` i `src.graph`).
  4. `src/rag.py` — 35-linijkowy przykład skopiowany z tutoriala LangChaina (indeksowanie bloga Lilian Weng przez `Chroma`/`OpenAIEmbeddings`); nigdzie nieimportowany w projekcie.
  5. `bin/run_md.sh` — jednolinijkowa pozostałość po niedokończonym pomyśle symulacji dynamiki molekularnej LAMMPS (`lmp_mpi`); nieużywana.
  6. `relax.traj` — przypadkowo dodany binarny plik wynikowy trajektorii ASE (jedyne odwołanie w `src/tools.py`, linia 887, było zakomentowane).
* **Pliki celowo pozostawione:**
  * Aktywny kod i konfiguracja: `invoke.py`, `config/default.yaml`, `environment.yml`, `.gitignore`, `src/planNexe2.py`, `src/tools.py`, `src/prompt.py`, `src/myCANVAS.py`, `src/utils.py`.
  * `bin/invoke.sh` — zachowałam jako punkt odniesienia pod klaster HPC (pokazuje zasoby rezerwowane w SLURM dla procesu agenta).
  * `README.md` oraz `figures/` — oryginalna dokumentacja i ilustracje projektu.
* **Wynik:** w katalogu `src/` zostały wyłącznie aktywne moduły faktycznie wykorzystywane przez `invoke.py`.

---

### Krok 4 — Naprawa krytycznych blokerów uruchomieniowych (branch `fix/runtime-blockers`)
* **Metodologia / uwaga o narzędziach:** Wstępną analizę kodu, identyfikację poniższych błędów oraz ich poprawę przeprowadziłam przy pomocy agenta AI (zgodnie z ustaleniami z opiekunem praktyk).
* **Dlaczego wydzieliłam osobny branch `fix/runtime-blockers` od `dev`?**  
  Na `dev` zostawiłam czystą bazę z poprawnym środowiskiem i posprzątanym repozytorium, bez zmian w samej logice programu. Modyfikacje aktywnego kodu prowadzę na dedykowanym branchu zadaniowym `fix/runtime-blockers`, żeby móc je osobno przetestować przed scaleniem do `dev`.
* **Zidentyfikowane błędy blokujące uruchomienie i wprowadzone poprawki:**
  1. **Brakujący moduł `src/var.py`:** cztery aktywne pliki (`invoke.py`, `src/planNexe2.py`, `src/tools.py`, `src/utils.py`) wykonują `from src import var`, ale plik nie istniał w repozytorium (natychmiastowy `ImportError`). Na podstawie wszystkich odwołań `var.*` w kodzie odtworzyłam `src/var.py` z 4 wymaganymi zmiennymi globalnymi: `my_WORKING_DIRECTORY = None`, `OTHER_GLOBAL_VARIABLES = {}`, `my_SAVE_DIALOGUE = True` (ponieważ `src/planNexe2.py` przestawia ją tylko na `False`, gdy opcja jest wyłączona) oraz `TOKEN_USAGE = []`.
  2. **Zaszyte ścieżki klastra autorów i pozostawiony klucz API w `config/default.yaml`:** zastąpiłam nieistniejące ścieżki `/nfs/turbo/coe-venkvis/...` bezpiecznymi lokalnymi domyślnymi katalogami (`PSEUDO_DIR: './pseudos_dummy'`, `WORKING_DIR: './runs/test_dry_run'`) oraz usunęłam pozostawiony przez autorów klucz `ANTHROPIC_API_KEY`.
  3. **Zabezpieczenie `invoke.py`:**
     * Dodałam preferencyjne wczytywanie `config/local.yaml` (ignorowanego przez `.gitignore`), jeśli istnieje — żeby klucze API i lokalne ustawienia nigdy nie trafiały do `config/default.yaml` w Gicie.
     * Zastąpiłam niebezpieczne `os.system(f"rm -rf {WORKING_DIRECTORY}")` bezpiecznym `shutil.rmtree(WORKING_DIRECTORY)` poprzedzonym blokadą uniemożliwiającą skasowanie katalogu głównego (`/`), domowego (`~`) ani bieżącego (`.`).
     * Dodałam `os.makedirs("./log", exist_ok=True)` przed otwarciem pliku logu (wcześniej brak katalogu `./log` powodował `FileNotFoundError`).
  4. **Usunięcie zaszytych na sztywno ścieżek `/nfs/turbo/...` i nieskończonej pętli w `src/tools.py`:**
     * W `write_QE_script_w_ASE` (linie 370 i 416) podmieniłam zaszytą ścieżkę `/nfs/turbo/coe-venkvis/...` na `var.OTHER_GLOBAL_VARIABLES["PSEUDO_DIR"]`, a sprawdzanie ścieżki wejściowej (`inputAtomsDir`) uogólniłam za pomocą `os.path.isabs(...)` zamiast sprawdzania prefiksu `'/nfs'`.
     * W `find_pseudopotential` zastąpiłam nieskończoną pętlę `while(1): time.sleep(60)` przy pustym `PSEUDO_DIR` czytelnym wyjątkiem `ValueError`.
* **Wynik weryfikacji:**
  * Wszystkie aktywne pliki projektu (`invoke.py`, `src/var.py`, `src/utils.py`, `src/myCANVAS.py`, `src/prompt.py`, `src/tools.py`, `src/planNexe2.py`) kompilują się (`py_compile`) i importują w środowisku `dreams` bez żadnych błędów.
  * `load_config('./config/default.yaml')` poprawnie ładuje bezpieczne ścieżki lokalne do modułu `src.var`.

---

### Krok 5 — Dodanie dokumentacji (docstringów) w aktywnym kodzie
* **Dlaczego robię to przed kolejnymi modyfikacjami kodu?**  
  Oryginalne repozytorium prawie nie posiadało docstringów (a pojedyncze istniejące opisy, np. w `select_k_ecut` i `read_BEEF_output` w `src/utils.py`, nie zgadzały się z rzeczywistym kodem i zwracanymi typami). Uporządkowanie dokumentacji teraz — po przeanalizowaniu każdego aktywnego pliku — ułatwia dalszy rozwój i gwarantuje, że przy każdej kolejnej zmianie będę aktualizować spójny opis architektury. (Dokumentację również opracowałam po pełnym przeglądzie kodu przy wsparciu agenta AI).
* **Kluczowa decyzja inżynieryjna (LangChain / LLM safety):**  
  W LangChain docstringi funkcji z dekoratorem `@tool` (w `src/tools.py`) oraz docstringi i opisy `Field(...)` w klasach Pydantic używanych w `with_structured_output(Act)` (`myStep`, `Plan`, `Response`, `Act` w `src/planNexe2.py`) są **wysyłane bezpośrednio w prompcie do modelu LLM**. Aby nie zmienić zachowania agentów ani nie zwiększać zużycia tokenów, **celowo pozostawiłam wszystkie docstringi `@tool`, schematy Pydantic oraz treść promptów w `src/prompt.py` bez zmian**, a dokumentację techniczną umieściłam w docstringach modułów, klas pomocniczych i zwykłych funkcji.
* **Co zostało udokumentowane (w spójnym stylu Google-style docstrings):**
  * `invoke.py` — docstring modułu opisujący pełny przepływ uruchomieniowy programu.
  * `src/var.py` — opisy wszystkich 4 współdzielonych zmiennych globalnych.
  * `src/myCANVAS.py` — docstring modułu oraz pełne opisy `myDictPP`, `_myDictPP`, klasy `myCANVAS` i wszystkich jej metod (`set_working_directory`, `inspect`, `read`, `write`).
  * `src/utils.py` — docstring modułu oraz opisy wszystkich funkcji i klasy `AtomsDict`, w tym poprawienie błędnych oryginalnych docstringów w `select_k_ecut` (rzeczywiste kolumny `kspacing`/`ecutwfc`/`energy`, próg w `meV/atom`, krotka 6-elementowa) oraz `read_BEEF_output` (zwraca `numpy.ndarray | str`, nie `dict`).
  * `src/planNexe2.py` — docstring modułu z topologią grafu LangGraph oraz opisy `PlanExecute`, `print_stream`, `supervisor_chain_node`, `worker_agent_node`, `recusive_agent_node` (zaznaczony jako nieużywany stub), `whos_next` i `create_planning_graph`.
  * `src/prompt.py` — docstring modułu rozróżniający prompty aktywne od nieużywanych pozostałości oraz wskazujący miejsca specyficzne dla klastra Artemis (do adaptacji pod ICM).
  * `src/tools.py` — rozbudowany docstring modułu grupujący narzędzia na aktywne (przypięte do `Supervisor` / `DFT_Agent` / `HPC_Agent`) i niepodpięte/legacy wraz z listą znanych ograniczeń z audytu, oraz docstring funkcji pomocniczej `get_kpoints` (bez dekoratora `@tool`).
* **Wynik weryfikacji:** wszystkie 7 aktywnych plików Pythona kompiluje się (`py_compile`), importuje bez błędów i ma zweryfikowane docstringi modułowe.

---

### Krok 6 — Uniwersalne podpięcie modeli LLM (Groq) i pierwszy test „na sucho” (branch `feat/llm-provider-dry-run`)
* **Dlaczego w tej kolejności i na osobnym branchu?**  
  Po zweryfikowaniu poprawek z `fix/runtime-blockers` scaliłam je do `dev`, a następnie odbiłam od `dev` nowy branch `feat/llm-provider-dry-run`. Zanim podłączę Quantum ESPRESSO lub klaster HPC, chciałam odblokować obsługę otwartych modeli LLM (API kompatybilne z OpenAI: Groq, Ollama, vLLM) i uruchomić pierwszy test „na sucho” samej warstwy agentowej.
* **Zaimplementowane zmiany w kodzie (wraz z dokumentacją, przy wsparciu agenta AI):**
  1. **Nowy moduł `src/llm.py` (`get_llm(config, role)`):** uniwersalna fabryka modeli obsługująca `groq`, `ollama`, `vllm`, `openai_compatible`, `openai` oraz legacy `anthropic`, z możliwością ustawienia osobnych modeli dla `SUPERVISOR_MODEL` i `WORKER_MODEL`.
  2. **Zależność `langchain-openai`:** zainstalowałam `langchain-openai==0.3.35` w środowisku `dreams`, dopisałam `langchain-openai>=0.3.0,<0.4.0` do `environment.yml` i potwierdziłam spójność przez `pip check`.
  3. **Podmiana zaszytego `ChatAnthropic`:** w `src/planNexe2.py` (`create_planning_graph`) oraz w `src/tools.py` (`get_convergence_suggestions`) zastąpiłam bezpośrednie wywołania `ChatAnthropic` funkcją `get_llm(config, role=...)` i zaktualizowałam docstringi modułów.
  4. **Bezpieczna konfiguracja klucza API:** klucz API Groq zapisałam wyłącznie w lokalnym pliku `config/local.yaml` (zweryfikowanym przez `git check-ignore` jako wykluczony w `.gitignore`), natomiast `config/default.yaml` zawiera wyłącznie pusty szablon konfiguracji bez sekretów.
  5. **Wybór zadania przez konfigurację (`TASK_NAME`) w `invoke.py`:** dodałam mapowanie `TASKS` umożliwiające wybór promptu przez `config/local.yaml` lub `config/default.yaml` (domyślnie `testMessage`, które generuje pojedynczy plik `.pwi` bez wywoływania HPC/SLURM ani Quantum ESPRESSO).
  6. **Poprawki kompatybilności z OpenAI-compatible API wykryte podczas testowania:**
     * W `src/planNexe2.py` (`print_stream`) zabezpieczyłam odczyt `message.usage_metadata` przed wartością `None` (`getattr(message, 'usage_metadata', None)`).
     * W `src/tools.py` zmieniłam `inspect_my_canvas()` z `return CANVAS.inspect()` na `return str(CANVAS.inspect())`, ponieważ pusta lista `[]` była odrzucana błędem `400 BadRequestError` przez ścisłe API OpenAI-compatible (Groq).
* **Przeprowadzony test (podsumowanie):**
  * Uruchomiłam pierwszy pełny test programu „na sucho” (`python invoke.py`, zadanie `testMessage`) na API **Groq** z otwartym modelem **`openai/gpt-oss-120b`**, bez użycia klastra HPC ani Quantum ESPRESSO (z lokalną atrapą `./pseudos_dummy/Li_pbe.UPF`).
  * Test zakończył się **sukcesem (`exit code 0`)** — pętla `Supervisor ↔ DFT_Agent` poprawnie wygenerowała pliki `Li-bcc.xyz` i `Li_bcc_scfs.pwi` oraz zaktualizowała `CANVAS`, ujawniając przy okazji bardzo ciekawe obserwacje badawcze (m.in. halucynację w końcowej odpowiedzi tekstowej `Supervisor` mimo poprawnego pliku ASE na dysku oraz wysoki narzut tokenów wejściowych `DFT_Agent`).
  * **Szczegółowy opis eksperymentu (po angielsku), komunikacja między agentami, logi, wyniki i wnioski znajdują się w osobnym raporcie:**  
    → [Experiment 01 — First DREAMS Dry Run (Groq, `openai/gpt-oss-120b`)](experiments/01_dry_run_groq.md)

---

### Krok 7 — Czyszczenie martwego kodu i ujednolicenie standardu LLM do OpenAI-compatible (branch `cleanup-and-logic-fixes`)
* **Dlaczego zaczynam od porządków przed poprawkami logiki?**  
  Po scaleniu `feat/llm-provider-dry-run` do `dev` odbiłam nowy branch `cleanup-and-logic-fixes`. Zanim zacznę naprawiać błędy logiki (telemetria tokenów, halucynacje `Supervisor`, wyszukiwanie pseudopotencjałów, walidatory), chciałam usunąć cały martwy kod, nieużywane funkcje/prompty oraz pozostałości po trybie `legacy` (Anthropic, LAMMPS/MD). Dzięki temu kod jest ponad 1100 linii krótszy i łatwiejszy w utrzymaniu, a pełny oryginał pozostaje nienaruszony na branchu `main`. *(Przegląd odwołań i czyszczenie przeprowadziłam przy wsparciu agenta AI).*
* **Co zostało usunięte i dlaczego (plik po pliku):**
  1. **Ujednolicenie LLM do standardu OpenAI-compatible (`src/llm.py`, `config/default.yaml`, `environment.yml`):**
     * Z `src/llm.py` usunęłam legacy gałąź `anthropic` (`ChatAnthropic`, fallback `ANTHROPIC_MODEL`, klucz `ANTHROPIC_API_KEY`) — fabryka `get_llm` korzysta teraz wyłącznie z `ChatOpenAI` dla wszystkich dostawców (`groq`, `ollama`, `vllm`, `openai_compatible`, `openai`).
     * Z `config/default.yaml` usunęłam przestarzałe pola `ANTHROPIC_API_KEY` i `ANTHROPIC_MODEL` oraz zmieniłam `SAVE_DIALOGUE` na natywny bool (`true`).
     * Z `environment.yml` usunęłam zbędne zależności `langchain-anthropic==0.3.0` (legacy Anthropic) oraz `networkx` (była importowana wyłącznie przez nieużywane `from networkx import predecessor` w `src/tools.py`).
  2. **`src/tools.py` (usunięto 12 nieużywanych funkcji/narzędzi i setki linii zakomentowanego kodu):**
     * Usunęłam 11 niepodpiętych narzędzi legacy (`get_files_in_dir`, `dummy_structure`, `write_script`, `write_LAMMPS_script`, `find_classical_potential`, `get_bulk_modulus`, `get_lattice_constant`, `find_job_list`, `read_file`, `submit_single_job`, `read_single_output`) oraz nieużywaną funkcję pomocniczą `get_kpoints` (nigdzie niewywoływaną).
     * Usunęłam zakomentowane pozostałości (`# time.sleep(60)`, stare konstruktory `ChatAnthropic`/`AzureChatOpenAI`/`ChatDeepSeek`, ~100-linijkowy zakomentowany blok w `submit_and_monitor_job`, duplikat `add_myAdsorbate`).
     * Usunęłam nieużywane i zduplikowane importy (`ChatAnthropic`, `networkx.predecessor`, `math.e`, `ast`, `re`, `subprocess`, `filecmp.cmp`, `Espresso`, `BFGS`, `FIRE`, `write_lammps_data` itp.) i zastąpiłam `from src.utils import *` jawnymi importami. Docstringi wszystkich 19 aktywnych `@tool` pozostawiłam bez zmian.
  3. **`src/prompt.py` (usunięto ~200 linii nieużywanych promptów):**
     * Usunęłam 7 nieużywanych stałych legacy: `supervisor_prompt` (zasłaniany przez inline prompt w `planNexe2.py`), `dftwriter_prompt`, `dft_reader_agent_prompt`, `calculater_prompt`, `HPC_prompt`, `md_agent_prompt` oraz ~110-linijkową dokumentację LAMMPS `meam_doc`.
     * Usunęłam urwany, niekompletny punkt `17. when generating BEEF input files,` z końca `dft_agent_prompt`.
  4. **`src/planNexe2.py`:**
     * Usunęłam nieużywaną funkcję `recusive_agent_node`, nieużywane zmienne (`instructions`, `memory = MemorySaver()`, `myCANVAS = {}`, redundantne `var.my_WORKING_DIRECTORY = var.my_WORKING_DIRECTORY`), zakomentowany kod (`AgentState`, `agent_node`, `MD_Agent`, stare konstruktory LLM) oraz nieużywane importy (`ChatAnthropic`, `operator`, `MemorySaver`, `ToolNode`, `BaseMessage`/`HumanMessage`/`ToolMessage`/`AIMessage`, zasłonięty `supervisor_prompt`).
     * Zastąpiłam `from src.tools import *` jawnym importem 19 aktywnych narzędzi i dodałam jawny `import time` (wcześniej `time` wpadało przypadkiem przez `import *`).
     * Zastąpiłam niebezpieczne `eval(config["SAVE_DIALOGUE"])` bezpiecznym `parse_bool(...)`.
  5. **`src/utils.py`:**
     * Usunęłam funkcje używane wyłącznie przez usunięte narzędzia legacy: `AtomsDict`, `save_graph_to_file`, `parse_qe_input_string`, `element_list`, `filter_potential`, zakomentowane `check_config`/`_set_if_undefined` oraz zbędne importy (`xml.dom.minidom`, `getpass`, `pydantic`, `langchain_core.runnables.graph`, duplikat `pandas`).
     * Dodałam bezpieczną funkcję pomocniczą `parse_bool(value, default=False)` (obsługującą zarówno bool YAML, jak i napisy `'True'`/`'False'` z istniejących plików `local.yaml`) i zamieniłam `yaml.load(..., FullLoader)` na `yaml.safe_load`.
  6. **`invoke.py` i `src/myCANVAS.py`:**
     * Z `invoke.py` usunęłam nieużywane zmienne (`namelist`, `filelist`), zbędne importy (`yaml`, `getpass`, `create_react_agent`, `langchain_core.messages`), zakomentowane bloki `graph.stream` i odwołania do `ANTHROPIC_MODEL`; zastąpiłam `eval(config["SAVE_DIALOGUE"])` funkcją `parse_bool`.
     * Z `src/myCANVAS.py` usunęłam nieużywany blok testowy `if __name__ == "__main__":` zawierający zaszytą ścieżkę `/nfs/turbo/...` oraz zbędny import `ase.io.read`.
* **Wynik weryfikacji:**
  * Łącznie usunięto netto **1 133 linie** martwego kodu i zależności (`579 insertions(+), 1712 deletions(-)` w 9 plikach).
  * Wszystkie 8 aktywnych plików Pythona kompiluje się (`py_compile`) i importuje bez błędów w środowisku `dreams` (`Python 3.11.9`).
  * Testy dymne potwierdziły: poprawne wczytywanie `config/default.yaml`, działanie `parse_bool`, odrzucanie legacy providera `anthropic` przez `get_llm`, poprawną inicjalizację OpenAI-compatible (`ollama`) oraz bezbłędną kompilację grafu `create_planning_graph` (bez wywołań sieciowych).

---

### Krok 8 — Naprawa podwójnego logowania tokenów i pełne zliczanie zużycia LLM (branch `cleanup-and-logic-fixes`)
* **Dlaczego?**  
  W pierwszym teście „na sucho” (`Experiment 01`) oraz podczas audytu kodu wyszły trzy poważne błędy w telemetrii tokenów:
  1. **Podwójne logowanie ostatniego wywołania agenta roboczego:** w `worker_agent_node` (`src/planNexe2.py`) funkcja `print_stream` była wywoływana zarówno dla każdego kroku w pętli `for agent_response in agent.stream(...)`, jak i **ponownie po pętli** dla ostatniego `agent_response` — przez co ostatnia wiadomość `DFT_Agent` / `HPC_Agent` trafiała dwa razy do `his.txt` i podwajała licznik w `var.TOKEN_USAGE`.
  2. **Niewidoczne zużycie `Supervisor`:** łańcuch `supervisor_chain` używał `.with_structured_output(Act)` bez `include_raw=True`, zwracając wyłącznie obiekt Pydantic `Act` i tracąc surową odpowiedź `AIMessage` z metadanymi tokenów.
  3. **Niewidoczne zużycie pomocnika zbieżności (`get_convergence_suggestions`):** ukryte wywołanie LLM wewnątrz narzędzia w `src/tools.py` w ogóle nie rejestrowało swoich tokenów, a `invoke.py` wypisywał podsumowanie `var.TOKEN_USAGE` dopiero na końcu (bez rozbicia na agentów i bez zapisu przy błędzie w trakcie sesji).  
  Dokładne zliczanie wszystkich tokenów jest kluczowe przed dalszą optymalizacją pod małe lokalne modele (Ollama/vLLM) na klastrze HPC.
* **Zaimplementowane zmiany w kodzie (przy wsparciu agenta AI):**
  1. **`src/var.py`:** dodałam globalny zbiór `SEEN_USAGE_MESSAGE_IDS = set()` obok `TOKEN_USAGE = []` do bezpiecznej deduplikacji wiadomości LLM po `message.id`.
  2. **`src/utils.py` (scentralizowana telemetria tokenów):**
     * `reset_token_usage()` — zeruje `var.TOKEN_USAGE` i `var.SEEN_USAGE_MESSAGE_IDS` na starcie sesji.
     * `extract_token_usage(message)` — odczytuje `input_tokens`, `output_tokens`, `total_tokens` ze standardowego `message.usage_metadata` (LangChain 0.3) z automatycznym fallbackiem na `message.response_metadata["token_usage"]` / `["usage"]` (spotykane w części serwerów OpenAI-compatible).
     * `record_token_usage(message, agent_name, log_to_history=True)` — deduplikuje po `message.id`, dopisuje ustrukturyzowany wpis (`agent`, `input_tokens`, `output_tokens`, `total_tokens`, `message_id`) do `var.TOKEN_USAGE` oraz loguje do stdout i `his.txt` w czytelnym formacie `[<agent_name>] input_tokens: ..., output_tokens: ..., total_tokens: ...`.
     * `summarize_token_usage()` oraz `format_token_usage_summary(summary, duration_seconds)` — agregują zużycie całkowite oraz w rozbiciu per agent (`calls`, `input_tokens`, `output_tokens`, `total_tokens`).
  3. **`src/planNexe2.py`:**
     * W `create_planning_graph` przełączyłam `supervisor_chain` na `.with_structured_output(Act, include_raw=True)`.
     * W `supervisor_chain_node` obsługuję słownik `{"raw", "parsed", "parsing_error"}`, rejestruję tokeny z `raw` przez `record_token_usage(raw_msg, agent_name=name, log_to_history=True)` i rzucam czytelny `ValueError` w razie błędu parsowania `Act`.
     * W `print_stream(s, agent_name="Worker")` zastąpiłam ręczne dopisywanie do `var.TOKEN_USAGE` wywołaniem `record_token_usage(...)`.
     * W `worker_agent_node` usunęłam zduplikowane wywołanie `print_stream(agent_response)` po pętli `agent.stream(...)` (oraz powtórzony log `"Agent {name} is processing!!!!!"`) i przekazałam `agent_name=name` do `print_stream`.
  4. **`src/tools.py`:** w `get_convergence_suggestions` dodałam rejestrację tokenów przez `record_token_usage(agent_response, agent_name="Convergence_Helper", log_to_history=True)` natychmiast po `workerllm.invoke(invokingMsg)`.
  5. **`invoke.py`:** na starcie sesji wywołuję `reset_token_usage()` i mierzę `session_start = time.time()`, a główną pętlę `graph.stream(...)` owinęłam blokiem `try ... finally`, dzięki czemu podsumowanie (całkowite i per agent) zawsze trafia na stdout, do `log/<timestamp>_*.log`, do `his.txt` oraz jako plik JSON `<WORKING_DIRECTORY>/token_usage.json` — nawet gdy uruchomienie przerwie się w połowie.
* **Wynik weryfikacji:**
  * Kompilacja `py_compile` przeszła bez błędów na wszystkich 8 plikach Pythona w środowisku `dreams`.
  * Offline'owy test jednostkowo-integracyjny na mockach (`Supervisor` z `include_raw=True`, `DFT_Agent` w `worker_agent_node`, ponowne podanie tego samego `message.id` oraz `Convergence_Helper` korzystający z fallbacku `response_metadata["token_usage"]`) potwierdził:
    * `Supervisor`: 1 wywołanie (500 in / 80 out / 580 total),
    * `DFT_Agent`: 2 wywołania (7100 in / 70 out / 7170 total) — ostatnia wiadomość (`Intermediate Answer: Done.`) i jej wpis tokenów pojawiły się w `his.txt` **dokładnie 1 raz**,
    * duplikat `message.id` został poprawnie zignorowany (brak podwójnego zliczania),
    * `Convergence_Helper`: 1 wywołanie (400 in / 30 out / 430 total),
    * łączna suma z `summarize_token_usage()`: 4 wywołania, 8000 in / 180 out / 8180 total.

---

### Krok 9 — Naprawa halucynacji `Supervisor`: wgląd w `CANVAS`, dostęp do plików i pętla inspekcji `ReadFiles` (branch `cleanup-and-logic-fixes`)
* **Dlaczego?**  
  W `Experiment 01` mimo poprawnie wygenerowanego przez ASE pliku `Li_bcc_scfs.pwi` (`ibrav = 0`, `nat = 2`, `3.49 Å`, `K_POINTS 19 19 19`), `Supervisor` w końcowej odpowiedzi (`Response`) **zhalucynował z pamięci błędny skrypt QE** (`ibrav = 1`, `celldm(1) = 3.51` myląc Bohry z angstremami, `K_POINTS 8 8 8`). Przyczyną były trzy wady architektury:
  1. W `src/planNexe2.py` łańcuch `llm.bind_tools(supervisor_tools).with_structured_output(Act)` był niespójny — `with_structured_output(Act)` nadpisywał podpięte narzędzia (generując ostrzeżenie `PydanticSerializationUnexpectedValue`), a `supervisor_chain_node` wykonywał wyłącznie pojedyncze `chain.invoke(state)` bez żadnej pętli narzędziowej.
  2. `Supervisor` był całkowicie ślepy na rzeczywisty stan `CANVAS` oraz na pliki obecne w `WORKING_DIRECTORY` — dostawał jedynie jednozdaniowe streszczenia od agentów roboczych (`past_steps`).
  3. Prompt systemowy `Supervisor` zawierał sprzeczne instrukcje dotyczące `CANVAS` i nie zabraniał wymyślania zawartości plików z pamięci.
* **Zaimplementowane zmiany w kodzie (przy wsparciu agenta AI):**
  1. **`src/myCANVAS.py`:**
     * Naprawiłam ukryty błąd `KeyError` w `myCANVAS.read("finished_job_list")` przy braku tego klucza na `CANVAS`.
     * Dodałam metodę `myCANVAS.snapshot(max_chars=4000, max_value_chars=800)` generującą zwięzły, bezpiecznie przycinany zrzut całej tablicy `CANVAS` (z zachowaniem indeksowania `finished_job_list`).
  2. **`src/utils.py` (bezpieczny, tylko-do-odczytu dostęp do plików roboczych):**
     * Dodałam `list_working_dir_files(working_dir, max_files=80)` — wypisuje rzeczywiste pliki artefaktów (`.pwi`, `.pwo`, `.xyz`, `.csv` itd.) wraz z rozmiarami, odfiltrowując pliki techniczne (`his.txt`, `status.txt`, `canvas.pickle*`, `token_usage.json`, `resource_suggestions.db`) oraz binarny katalog roboczy QE `out/`.
     * Dodałam `read_working_file(filename, working_dir, max_chars=6000)` — **ścisły sandbox** pilnujący przez `os.path.realpath` i `os.path.commonpath`, aby `Supervisor` mógł czytać wyłącznie pliki z wnętrza `WORKING_DIRECTORY` (blokuje path traversal typu `../../etc/passwd` czy odczyt `config/local.yaml` z kluczami API), obsługuje zarówno ścieżki względne, jak i zapisane w `CANVAS`, odrzuca pliki binarne oraz przycina bardzo długie pliki metodą **head+tail (60% / 40%)**, aby w długich logach `.pwo` zachować zarówno nagłówek, jak i końcową energię / `JOB DONE`.
  3. **`src/planNexe2.py`:**
     * Usunęłam zepsute `.bind_tools(supervisor_tools)` (eliminując ostrzeżenie Pydantic i konflikt z `with_structured_output`).
     * Rozszerzyłam schemat `Act` o nową akcję **`ReadFiles(filenames, canvas_keys, reason)`** obok `Plan` i `Response` oraz dodałam schemat bezpieczeństwa **`FinalAct(Plan | Response)`**. Dzięki temu w zwykłych turach planowania `Supervisor` nie marnuje dodatkowych wywołań LLM (ma już na żywo wstrzyknięty `<CANVAS State>` i `<Working Directory Files>`), a gdy chce zweryfikować lub zacytować prawdziwy plik (np. `.pwi` / `.pwo`) przed odpowiedzią końcową lub w trakcie refleksji, wybiera `ReadFiles`.
     * W `supervisor_chain_node` zaimplementowałam ograniczoną pętlę inspekcji (`MAX_SUPERVISOR_INSPECT_ROUNDS = 3`): wykonuje żądania `ReadFiles` lokalnie w Pythonie (z deduplikacją już przeczytanych plików i logowaniem do `his.txt`), dopisuje prawdziwą zawartość plików do sekcji `<Inspected Files>`, zlicza tokeny każdego wywołania LLM pod nazwą `Supervisor`, a po osiągnięciu limitu rund przełącza na `final_chain` (`FinalAct`), uniemożliwiając zapętlenie się nawet małym lokalnym modelom.
     * Zaktualizowałam prompt systemowy `Supervisor`: przeniosłam sekcje dynamiczne (`<Current State>`, `<CANVAS State>`, `<Working Directory Files>`, `<Inspected Files>`) na koniec promptu (przyjazne dla *prefix caching*), usunęłam sprzeczne reguły o `CANVAS` oraz dodałam twardą regułę **anty-halucynacyjną** (zakaz wymyślania zawartości plików i parametrów z pamięci + obowiązek użycia `ReadFiles` przed zacytowaniem lub podsumowaniem zawartości wygenerowanego pliku w `Response`).
  4. **`src/tools.py`:** zaktualizowałam docstring modułu, aby odzwierciedlał nowy sposób dostępu `Supervisor` do `CANVAS` i plików roboczych.
* **Wynik weryfikacji:**
  * Kompilacja `py_compile` przeszła bez błędów na wszystkich 8 plikach Pythona; `create_planning_graph` kompiluje się czysto bez ostrzeżeń `PydanticSerializationUnexpectedValue`.
  * Testy jednostkowo-integracyjne (offline, w środowisku `dreams`) potwierdziły:
    * brak `KeyError` w `CANVAS.read("finished_job_list")` oraz poprawne działanie `CANVAS.snapshot()`,
    * poprawne filtrowanie `list_working_dir_files()` (pomija pliki wewnętrzne i `out/*.wfc`),
    * skuteczność sandboxa `read_working_file()` (blokuje `../../etc/passwd` oraz pliki spoza `WORKING_DIRECTORY`, wykrywa pliki binarne, poprawnie stosuje przycinanie head+tail na dużym `.pwo`),
    * pełny przepływ `ReadFiles` → wczytanie realnego `Li_bcc_scfs.pwi` i wpisu `CANVAS` → ugruntowane `Response` z dokładnym zliczeniem tokenów obu wywołań `Supervisor` (2 wywołania, 0 duplikatów) i zapisem do `his.txt`,
    * poprawne wymuszenie zakończenia przez `final_chain` (`FinalAct`) po osiągnięciu `MAX_SUPERVISOR_INSPECT_ROUNDS = 3`.

---

### Krok 10 — Osobne, nieusuwane foldery dla każdego eksperymentu i samowystarczalne logi (branch `cleanup-and-logic-fixes`)
* **Dlaczego?**  
  Dotychczas `invoke.py` przy każdym uruchomieniu kasował poprzedni katalog roboczy (`shutil.rmtree(WORKING_DIRECTORY)`) i rozrzucał logi strumienia w osobnym folderze `./log/`. Aby zachować pełną historię i artefakty każdego uruchomienia (do załączenia w dokumentacji praktyk i porównywania modeli), zmieniłam strukturę zapisu wyników na w pełni nieinwazyjną i samowystarczalną.
* **Zaimplementowane zmiany (przy wsparciu agenta AI):**
  1. **`config/default.yaml`:** zastąpiłam stały `WORKING_DIR: './runs/test_dry_run'` katalogiem bazowym `RUNS_DIR: './runs'` oraz opcjonalnym polem `RUN_NAME: ''` (z zachowaniem wstecznej kompatybilności dla starszych plików `local.yaml` z kluczem `WORKING_DIR`).
  2. **`src/utils.py`:** dodałam `create_run_directory(base_dir, task_name, model_name, run_name)` tworzącą unikalny podfolder `YYYY-MM-DD_HH-MM-SS_<task>_<model>` (z automatycznym sufiksem `_01`, `_02` przy kolizji — nigdy nie usuwa wcześniejszych wyników), `get_git_metadata()` (zapisuje branch i skrócony hash commita) oraz dopisałam `agent_stream.log` i `run_metadata.json` do listy plików wewnętrznych ukrywanych przed `Supervisor`.
  3. **`invoke.py`:** usunęłam `shutil.rmtree(WORKING_DIRECTORY)` i przeniosłam wszystkie pliki danego uruchomienia do jego własnego folderu (`agent_stream.log`, `his.txt`, `token_usage.json`, `run_metadata.json` bez sekretów/kluczy API, `canvas.pickle*`, `resource_suggestions.db`, `status.txt` oraz wszystkie wygenerowane pliki DFT).
* **Wynik weryfikacji:** `py_compile` OK na wszystkich plikach; testy offline potwierdziły, że kolejne uruchomienia tworzą osobne foldery z unikalnymi nazwami i nigdy nie naruszają poprzednich wyników.

---

### Krok 11 — Eksperyment 02: weryfikacja na żywo po poprawkach (`Supervisor`, tokeny, osobne foldery) na branchu `test-changes`
* **Cel:** Powtórzenie bazowego testu `testMessage` (Groq, `openai/gpt-oss-120b`, `temperature=0.0`, `./pseudos_dummy/Li_pbe.UPF`) w celu weryfikacji zmian z Kroków 7–10 na branchu `test-changes` (`72b6f36`).
* **Najważniejsze obserwacje (wynik: częściowy sukces / błąd schematu na ostatnim kroku, `exit code 1`):**
  * **Osobny folder i kompletne logi:** uruchomienie automatycznie utworzyło `runs/2026-12-06_20-42-58_testMessage_gpt-oss-120b/` (bez usuwania Eksperymentu 01) i zapisało tam `run_metadata.json`, `agent_stream.log`, `his.txt`, `token_usage.json`, `Li-bcc.xyz` oraz `Li_bcc_scfs.pwi` — nawet mimo błędu na samym końcu (zadziałał blok `try ... finally`).
  * **Pełna telemetria bez duplikatów:** zliczono łącznie **8 wywołań LLM** (`Supervisor`: 2 wywołania = `3 744` in / `814` out; `DFT_Agent`: 6 wywołań = `22 328` in / `1 094` out; razem `26 072` in / `1 908` out / `27 980` total, czas `174.53 s`), **zero podwójnych wpisów** w `his.txt`.
  * **Halucynacje `Supervisor` wyeliminowane:** `Supervisor` sam wywołał `ReadFiles(filenames=['Li_bcc_scfs.pwi'])`, wczytał prawdziwy plik z dysku i przygotował **w 100% wierną odpowiedź końcową** (`ibrav = 0`, `nat = 2`, `3.49 Å`, `K_POINTS 19 19 19`, `Li_pbe.UPF`).
  * **Nowo wykryty błąd do poprawy:** ostatnie wywołanie `Supervisor` zostało odrzucone przez walidator JSON Schema po stronie Groq (`400 BadRequestError: json_validate_failed`), ponieważ niejednoznaczna unia `Union[Plan, Response, ReadFiles]` (`anyOf`) + zbieżność nazw `Response.response` skłoniła model do podwójnego zagnieżdżenia `{"action": {"response": {"response": "..."}}}`. Rozwiązaniem będzie spłaszczenie schematu `Act` do płaskiego obiektu z jawnym polem `action_type: Literal["plan", "read_files", "response"]` i nazwą `response_text`.
* **Szczegółowy raport (po angielsku):** → [Experiment 02 — Post-Refactor Verification (Groq, `openai/gpt-oss-120b`)](experiments/02_grounded_supervisor_groq.md)

---

### Krok 12 — Poprawki wszystkich błędów wykrytych w Eksperymencie 02 (`Act` bez `anyOf`, retry schematu, ścisły zakres kroków `DFT_Agent`, `disk_io`) (branch `test-changes`)
* **Dlaczego?**  
  Eksperyment 02 potwierdził eliminację halucynacji `Supervisor` oraz poprawne zliczanie tokenów i izolację folderów, ale ujawnił 4 konkretne problemy:
  1. **Błąd blokujący `400 json_validate_failed`:** zagnieżdżona unia `Union[Plan, Response, ReadFiles]` (`anyOf`) oraz kolizja nazwy klasy `Response` z polem `response` doprowadziły do podwójnego zagnieżdżenia JSON `{"action": {"response": {"response": "..."}}}` odrzuconego przez Groq.
  2. **Ostrzeżenie `PydanticSerializationUnexpectedValue`:** pochodziło z domyślnego `method="json_schema"` w `langchain-openai` (`completions.parse()` i `ParsedChatCompletion`).
  3. **Wykonywanie wielu kroków naraz przez `DFT_Agent` (*scope creep*):** w jednej turze zamiast samego kroku 1 (`Create Li BCC structure`) wykonał od razu kroki 1–3, bo prompt systemowy w `<Objective>` sugerował generowanie skryptu QE na każdej turze, a `worker_agent_node` pokazywał pełny cel bez jawnego wskazania kroków odłożonych na kolejne tury.
  4. **Ciche nadpisywanie `disk_io` w `write_QE_script_w_ASE`:** `DFT_Agent` podawał `disk_io='low'`, ale narzędzie bezwarunkowo podmieniało wartość na `'none'`.
* **Zaimplementowane zmiany w kodzie (przy wsparciu agenta AI):**
  1. **`src/planNexe2.py`:**
     * Zastąpiłam zagnieżdżone `Union[Plan, Response, ReadFiles]` (`anyOf`) płaskim schematem **`Act`** (i terminalnym **`FinalAct`**) z jawnym dyskryminatorem `action_type: Literal["plan", "read_files", "response"]` oraz płaskimi polami bez `Optional`/`null` (`steps`, `filenames`, `canvas_keys`, `reason`, `response_text`). Cały JSON Schema zawiera teraz **0 wystąpień `anyOf`**, a pole `response_text` eliminuje kolizję nazw. W `myStep` zawęziłam `agent` do `Literal["DFT_Agent", "HPC_Agent"]`.
     * Przełączyłam `with_structured_output(..., method="function_calling", include_raw=True)` — jest wspierane szerzej na serwerach OpenAI-compatible (Groq/Ollama/vLLM), zachowuje `usage_metadata` i eliminuje `completions.parse()` (a tym samym ostrzeżenie `PydanticSerializationUnexpectedValue`).
     * Dodałam `_validate_supervisor_action` oraz `_invoke_supervisor_with_retry` (`MAX_SUPERVISOR_SCHEMA_RETRIES = 2`), dzięki czemu przejściowy błąd `BadRequestError` lub puste pole wymagane (np. puste `steps` / `response_text`) skutkuje kontrolowaną powtórką z komunikatem korygującym i zapisem tokenów zamiast przerwania całej sesji.
     * Przebudowałam prompt w `worker_agent_node`: agent dostaje wyraźnie wyodrębniony **jeden krok (`YOUR SINGLE ASSIGNED STEP FOR THIS TURN`)**, jawną listę kroków przyszłych (`Deferred future steps reserved for LATER turns (DO NOT perform any of these now)`), twardą regułę `STRICT SCOPE RULE`, a pełne zapytanie użytkownika jest oznaczone wyłącznie jako referencja parametrów.
     * Zaktualizowałam `supervisor_prompt`, aby odwoływał się bezpośrednio do płaskich pól `action_type` (`"read_files"`, `"plan"`, `"response"`) i `response_text`.
  2. **`src/prompt.py`:** poprawiłam `<Objective>`, `<Role>` oraz punkty 4, 7 i 8 w `dft_agent_prompt`, usuwając sprzeczność sugerującą generowanie skryptu QE w każdej turze (agent ma kończyć i zwracać `Intermediate Answer` od razu po wykonaniu pojedynczego przydzielonego kroku) oraz poprawiłam drobne literówki.
  3. **`src/tools.py`:** w `write_QE_script_w_ASE` zamieniłam bezwarunkowe `disk_io = 'none'` na `disk_io = disk_io or 'none'`, dzięki czemu narzędzie respektuje wartość `disk_io` przekazaną przez agenta.
* **Wynik weryfikacji:**
  * `py_compile` przeszedł bez błędów na wszystkich 8 plikach; `Act` i `FinalAct` mają **0 `anyOf`** w JSON Schema; `create_planning_graph` kompiluje się czysto.
  * Testy offline potwierdziły: respektowanie `disk_io='low'` w `Li_bcc_scfs.pwi`, pełne odzyskiwanie po błędach (`BadRequestError` + pusty `response_text`) w `_invoke_supervisor_with_retry` z poprawnym zliczaniem tokenów oraz poprawne formatowanie jednostopniowego promptu w `worker_agent_node`.

---

### Krok 13 — Eksperyment 03: weryfikacja płaskiego schematu `Act`, retry i jednostopniowego `DFT_Agent` (branch `test-changes`)
* **Cel:** Powtórzenie bazowego testu `testMessage` (Groq, `openai/gpt-oss-120b`, `temperature=0.0`, `./pseudos_dummy/Li_pbe.UPF`) po poprawkach z Kroku 12 (`412b4f6`).
* **Najważniejsze obserwacje (wynik: częściowy sukces / błąd wielkości liter nazwy narzędzia w turze 2, `exit code 1`):**
  * **Ścisłe przestrzeganie 1 kroku przez `DFT_Agent` — potwierdzone w 100%:** w turze 1 agent wykonał wyłącznie Krok 1 (`init_structure_data` → `write_my_canvas` → `Li-bcc.xyz`), natychmiast się zatrzymał i oddał sterowanie `Supervisor` (nie przeskoczył do kroków 2–3).
  * **Zero ostrzeżeń `PydanticSerializationUnexpectedValue`:** przełączenie na `method="function_calling"` całkowicie wyeliminowało ostrzeżenia z `completions.parse()`.
  * **Płaski schemat `Act` zadziałał poprawnie:** w obu turach argumenty JSON (`action_type="plan"`, `steps=[...]`) były w 100% poprawne i zawierały już prawdziwą nazwę `Li-bcc.xyz` z `CANVAS`/dysku.
  * **Nowo wykryty błąd do poprawy:** w turze 2 pod `method="function_calling"` model wygenerował nazwę funkcji małymi literami **`"act"`** zamiast z dużej litery **`"Act"`** (jak nazwa klasy Pydantic). Groq waliduje nazwy narzędzi z rozróżnianiem wielkości liter i odrzucił wszystkie 3 próby (1 bazowa + 2 retry, deterministycznie przy `temperature=0.0`) błędem `400 BadRequestError: tool_use_failed`. W kolejnym kroku wystarczy wrócić do `method="json_schema"` z naszym nowym, płaskim schematem bez `anyOf` (gdzie nazwa narzędzia w ogóle nie istnieje) oraz poprawić kosmetyczny licznik prób w logu retry (`3/2`).
  * **Pełne logi zachowane w osobnym folderze:** `runs/2026-12-06_21-03-15_testMessage_gpt-oss-120b/` (`4` udane wywołania LLM, `13 302` in / `630` out / `13 932` total, czas `98.75 s`).
* **Szczegółowy raport (po angielsku):** → [Experiment 03 — Verification of Flat `Act` Schema, Retry Guard & Single-Step `DFT_Agent` Scoping (Groq, `openai/gpt-oss-120b`)](experiments/03_flat_schema_single_step_groq.md)

---

### Krok 14 — Powrót do `method="json_schema"` dla płaskiego `Act` oraz Eksperyment 04 (branch `test-changes`)
* **Dlaczego?**  
  W Eksperymencie 03 model pod `method="function_calling"` generował poprawne argumenty, ale wołał narzędzie małymi literami (`"act"` zamiast `"Act"`), co Groq odrzucał błędem `400 tool_use_failed`. Przełączenie na `method="json_schema"` przy zachowaniu naszego nowego, płaskiego schematu `Act` / `FinalAct` (**0 `anyOf`**) całkowicie usuwa z żądania nazwę narzędzia i eliminuje zarówno problem z Eksperymentu 02, jak i z Eksperymentu 03.
* **Zaimplementowane zmiany w `src/planNexe2.py` (przy wsparciu agenta AI):**
  * Przełączyłam `supervisor_chain` i `supervisor_final_chain` na `.with_structured_output(..., method="json_schema", include_raw=True)` i zweryfikowałam przez `to_strict_json_schema(...)`, że oba schematy mają **0 `anyOf`**.
  * Doprecyzowałam opisy pól i prompt `Supervisor` pod ścisły JSON Schema (wszystkie pola w `required` — dla nieużywanych model przekazuje `[]` lub `""`).
  * Poprawiłam kosmetyczny licznik prób w `_invoke_supervisor_with_retry` (`attempt {attempt + 1}/{max_attempts}` zamiast `3/2`).
* **Wynik Eksperymentu 04 (`runs/2026-12-06_21-12-47_testMessage_gpt-oss-120b/`, Groq `openai/gpt-oss-120b`, `testMessage`):**
  * **`Supervisor` zadziałał w 100% bezbłędnie w obu turach:** 0 błędów schematu, 0 powtórek (`Supervisor`: 2 wywołania = `3 723` in / `949` out).
  * **`DFT_Agent` ponownie ściśle wykonał tylko 1 krok w turze 1** (`find_pseudopotential` → `write_my_canvas` → `Intermediate Answer`).
  * **Nowo ujawnione wady narzędzia `write_QE_script_w_ASE` i brak retry w `worker_agent_node` (`exit code 1` w turze 2 `DFT_Agent`):**
    1. `Supervisor` ułożył plan 2-krokowy bez osobnego kroku tworzenia struktury `Li-bcc.xyz`. Gdy `DFT_Agent` wywołał `write_QE_script_w_ASE(inputAtomsDir="")`, błąd `os.path.exists(WORKING_DIRECTORY)` (bo katalog istnieje!) rzucił mylący komunikat `Job  failed or did not converge`.
    2. Mimo że `DFT_Agent` sam naprawił błąd i stworzył `Li-bcc.xyz`, narzędzie `write_QE_script_w_ASE` wymaga od LLM aż **22 argumentów**, w tym 3 nadmiarowych/pułapkowych: `ibrav` (agent podał `ibrav=3`, co ASE odrzuciło błędem `ASE does not support ibrav != 0`), `nat` i `ntyp` (których LLM nie powinien musieć liczyć, bo ASE zna je z obiektu `atoms`). Przy 4. próbie poprawy `ibrav` na `0` model pominął `nat` i `ntyp`, co wywołało nieobsłużony `400 BadRequestError: tool_use_failed` w `worker_agent_node`.
    3. Logi i statystyki zapisały się w całości w osobnym folderze (`13` wywołań, `48 847` in / `4 172` out / `53 019` total, `239.69 s`).
* **Szczegółowy raport (po angielsku):** → [Experiment 04 — Flat `Act` with `json_schema`: `Supervisor` Verified, Exposing `write_QE_script_w_ASE` 22-Parameter Bottleneck](experiments/04_json_schema_flat_act_groq.md)

### Krok 15 — Audyt względem oryginalnego `main`, naprawa `write_QE_script_w_ASE`, retry workerów/API i Eksperyment 05 (`exit code 0`)
* **Co zrobiłam:**
  Najpierw porównałam nasze pliki (`src/tools.py`, `src/prompt.py`, `src/planNexe2.py`) z oryginalną gałęzią `main` (`git show main:...`), aby upewnić się, czy w poprzednich krokach nie usunęłam działającej logiki. Następnie naprawiłam wszystkie błędy ujawnione w Eksperymencie 04 (w narzędziu `write_QE_script_w_ASE`, węźle `worker_agent_node`, prompcie `Supervisor` oraz obsłudze retry w `src/llm.py`), zweryfikowałam zmiany lokalnymi testami jednostkowymi i uruchomiłam **Eksperyment 05** na Groq (`openai/gpt-oss-120b`, `testMessage`), uzyskując pierwszy w pełni czysty przebieg `exit code 0`.
* **Wyniki porównania z oryginalnym `main`:**
  * **Nie wprowadziłam żadnej regresji względem `main`** — wszystkie 3 błędy z Eksperymentu 04 (`write_QE_script_w_ASE` wymagające 21 parametrów bez wartości domyślnych w tym `ibrav`/`nat`/`ntyp`, mylący błąd `os.path.exists(WORKING_DIRECTORY)` → `Job failed or did not converge` dla pustego `inputAtomsDir=""` oraz brak mechanizmu retry dla błędów walidacji narzędzi w `worker_agent_node`) istniały w niezmienionej postaci już w oryginalnym kodzie z `main`.
  * Prompt `dft_agent_prompt` zachował wszystkie reguły z `main` (w tym `ibrav=0` i `conv_thr=1e-6`), a doprecyzowanie 1 kroku z Kroku 12 działa bezbłędnie, więc nie wymagał dalszych zmian.
* **Zaimplementowane poprawki (przy wsparciu agenta AI):**
  * `src/tools.py` (`write_QE_script_w_ASE`): ograniczyłam liczbę wymaganych w JSON Schema parametrów z **21 do 4** (`listofElements`, `ppfiles`, `filename`, `inputAtomsDir`) przy zachowaniu pełnej kompatybilności wstecznej i **0 `anyOf`** (konkretne wartości domyślne: `ibrav=0`, `nat=0`, `ntyp=0`, `ecutrho=0.0`, `disk_io='low'`, `conv_thr=1e-6` itd.); `nat` i `ntyp` są teraz wyliczane deterministycznie z wczytanego obiektu ASE `atoms` (`len(atoms)` i liczba unikalnych pierwiastków), a `ecutrho` domyślnie wynosi `4 * ecutwfc`. Dodałam czytelną walidację `ibrav != 0`, pustego `inputAtomsDir`, katalogu zamiast pliku oraz brakującego pliku (zwracając jasne komunikaty dla agenta zamiast mylącego `ValueError`).
  * `src/planNexe2.py`: dodałam ograniczoną pętlę retry dla `openai.BadRequestError` w `worker_agent_node` (`MAX_WORKER_TOOL_RETRIES = 2`, unikalne `thread_id`, podpowiedź `[Tool-Call Format Correction]` i zabezpieczenie przed `agent_response is None`) oraz dopisałam w `supervisor_prompt` ogólną regułę planowania, aby przed pisaniem skryptu QE zawsze uwzględniać krok utworzenia/wskazania pliku struktury (`.xyz`/`.traj`), jeśli jeszcze nie istnieje w katalogu roboczym ani w `CANVAS`.
  * `src/llm.py`: po pierwszej próbie uruchomienia (`runs/2026-12-06_21-25-01_testMessage_gpt-oss-120b/`), która bezbłędnie przeszła wszystkie 3 kroki i wygenerowała `Li_bcc.scf.pwi`, ale przerwała się tuż przed końcem przez `429 RateLimitError` na Groq Free Tier (limit 8000 TPM przy domyślnym `max_retries=2`), dodałam konfigurowalny parametr `LLM_MAX_RETRIES` (domyślnie `8`).
* **Wynik Eksperymentu 05 (`runs/2026-12-06_21-28-29_testMessage_gpt-oss-120b/`, Groq `openai/gpt-oss-120b`, `testMessage`):**
  * **Pełny sukces `exit code 0` — 0 błędów schematu, 0 błędów narzędzi, 0 powtórek, 0 halucynacji!**
  * `Supervisor` ułożył kompletny 3-krokowy plan (1. struktura BCC Li → 2. pseudopotencjał → 3. skrypt QE), a `DFT_Agent` ściśle przestrzegał zasady 1 kroku we wszystkich 3 turach.
  * Wywołanie `write_QE_script_w_ASE` powiodło się **za 1. razem** z 10 czystymi argumentami (pomijając `nat`, `ntyp`, `ecutrho`, `disk_io` itd.), tworząc poprawny fizycznie plik `Li_bcc.pwi` (`ibrav=0`, `nat=2`, `ntyp=1`, `ecutwfc=40.0`, `ecutrho=160.0`, `disk_io='low'`, `K_POINTS 19 19 19`).
  * Przed końcową odpowiedzią `Supervisor` wykonał `ReadFiles(['Li_bcc.pwi'])`, zweryfikował rzeczywisty plik z dysku i zwrócił w pełni ugruntowaną odpowiedź końcową (`FINISH`).
  * Pełne statystyki: **`15` wywołań LLM** (`5 Supervisor` + `10 DFT_Agent`), **`50 854` input / `3 314` output / `54 168` total tokens**, czas **`145.71 s`**.
* **Szczegółowy raport (po angielsku):** → [Experiment 05 — End-to-End Clean Run: Hardened `write_QE_script_w_ASE`, Worker Retry Guard & Rate-Limit Resilience](experiments/05_end_to_end_clean_run_groq.md)

### Krok 16 — Konfiguracja lokalnej Ollamy (`gpt-oss:20b` / `16k`) i pierwszy pełny eksperyment offline (Eksperyment 06, `exit code 0`)
* **Instrukcja pobrania i uruchomienia modelu w Ollamie (krok po kroku):**
  1. **Instalacja i uruchomienie Ollamy:** po zainstalowaniu i otwarciu aplikacji Ollama na macOS (`v0.40.21`) lokalny serwer uruchamia się automatycznie pod adresem `http://localhost:11434` (CLI dostępne jako `/usr/local/bin/ollama`).
  2. **Pobranie modelu bazowego:** w terminalu wywołałam `ollama pull gpt-oss:20b` (~13 GB). **Model zapisuje się na stałe lokalnie na dysku w globalnym katalogu `~/.ollama/models`**, a **nie** w folderze projektu (dzięki temu nie zaśmieca repozytorium Git i zostaje na komputerze dopóki nie zostanie ręcznie usunięty poleceniem `ollama rm gpt-oss:20b`).
  3. **Zwiększenie okna kontekstu do 16 384 tokenów (0 dodatkowego miejsca na dysku):** w pierwszym przebiegu próbnym (`runs/2026-12-06_21-57-08_testMessage_gpt-oss_20b/`) wykryłam ważną cechę techniczną Ollamy — endpoint kompatybilny z OpenAI (`/v1/chat/completions`) ignoruje parametr `options.num_ctx` przesyłany w zapytaniu i ładuje model z domyślnym `CONTEXT = 4096` (zweryfikowane przez `ollama ps`), co spowodowało `LengthFinishReasonError` w 2. turze `Supervisor`. Rozwiązałam to czysto tworząc w repozytorium lekki plik `config/Modelfile.gpt-oss-20b-16k` (`FROM gpt-oss:20b` + `PARAMETER num_ctx 16384`) i rejestrując alias poleceniem:
     `ollama create gpt-oss-20b-16k -f config/Modelfile.gpt-oss-20b-16k`
     (Ollama współdzieli warstwy wag po SHA-256, więc alias nie zajmuje dodatkowego miejsca na dysku).
  4. **Uruchomienie DREAMS lokalnie:** `python invoke.py --config ollama.yaml` (lub `DREAMS_CONFIG=ollama.yaml python invoke.py`).
* **Wybór modelu i jego charakterystyka (`gpt-oss:20b`):**
  * Na start testów lokalnych na komputerze **Apple M5 Pro (24 GB zunifikowanej pamięci RAM)** wybrałam **`gpt-oss:20b`** — otwarty model OpenAI na licencji Apache 2.0 o architekturze **MoE (20.9B parametrów łącznie, ok. 3.6B aktywnych na token)** w natywnej kwantyzacji **MXFP4**, wspierający natywnie `tools`, `thinking` oraz `json_schema`.
  * **Dlaczego właśnie ten model na początek?** Zajmuje jedynie **12 GB pamięci GPU** (100% na GPU Metal, nawet przy kontekście `16 384`), dzięki czemu pozostawia ~12 GB wolnego RAM-u i w ogóle nie przeciąża komputera, działa szybko dzięki MoE, a dodatkowo jest mniejszym odpowiednikiem `openai/gpt-oss-120b` z Groq — co daje bezpośrednie porównanie **120B (chmura) vs 20B (lokalnie)** na tym samym zadaniu.
* **Zmiany w kodzie i konfiguracji (branch `test-local-models`, przy wsparciu agenta AI):**
  * Dodałam dedykowany plik konfiguracyjny `config/ollama.yaml` (`LLM_PROVIDER: 'ollama'`, `LLM_MODEL: 'gpt-oss-20b-16k'`, `LLM_BASE_URL: 'http://localhost:11434/v1'`, `LLM_TEMPERATURE: 0.0`) — nie ustawia on oddzielnych `SUPERVISOR_MODEL` ani `WORKER_MODEL`, więc **wszyscy agenci (`Supervisor`, `DFT_Agent`, `HPC_Agent`, `Convergence_Helper`) korzystają z tego samego lokalnego modelu**.
  * Dodałam `config/Modelfile.gpt-oss-20b-16k` do łatwego odtworzenia konfiguracji kontekstu `16k` w Ollamie.
  * Rozszerzyłam `invoke.py` o wybór konfiguracji przez flagę `--config` lub zmienną środowiskową `DREAMS_CONFIG`, dzięki czemu można wygodnie przełączać się między lokalną Ollamą a Groq bez nadpisywania prywatnego `config/local.yaml`.
* **Wynik Eksperymentu 06 (`runs/2026-12-06_22-00-16_testMessage_gpt-oss-20b-16k/`, Ollama `gpt-oss-20b-16k`, `testMessage`):**
  * **Pełny sukces `exit code 0` — w 100% lokalnie, offline, przy 0 zł kosztu API i bez limitów TPM!**
  * `Supervisor` ułożył kompletny 3-krokowy plan, a `DFT_Agent` wykonał ściśle 1 krok w każdej z 3 tur (łącznie tylko **9 wywołań**, w tym `write_QE_script_w_ASE` udane **za 1. razem**).
  * Wygenerowany plik `Li-bcc.pwi` jest w pełni poprawny fizycznie (`ibrav=0`, `nat=2`, `ntyp=1`, `a=3.51 Å`, `ecutwfc=40.0`, `ecutrho=160.0`, `disk_io='low'`, `prefix='Li-bcc'`, `K_POINTS 19 19 19`, `conv_thr=1e-06`, `PBE`).
  * W 4. turze mechanizm `_invoke_supervisor_with_retry` (z Kroku 12) **w praktyce uratował przebieg dwukrotnie**, automatycznie korygując chwilowe potknięcia schematu JSON mniejszego modelu lokalnego (puste parsowanie w Rundzie 1 i brak pola `action_type` w Rundzie 2), dzięki czemu `Supervisor` wykonał `ReadFiles(['Li-bcc.pwi'])` i zwrócił w pełni ugruntowaną odpowiedź końcową (`FINISH`).
  * Statystyki: **`15` zalogowanych wywołań LLM** (`6 Supervisor` + `9 DFT_Agent`), **`44 382` input / `5 408` output / `49 790` total tokens**, czas **`183.37 s`** (tylko ~38 s wolniej niż 120B w chmurze Groq!), zużycie pamięci GPU: **12 GB (100% GPU)**.
* **Szczegółowy raport (po angielsku):** → [Experiment 06 — First Local Open-Weight Run on Ollama (`gpt-oss:20b`, 16k Context, Apple M5 Pro 24 GB)](experiments/06_local_ollama_gpt_oss_20b.md)

### Krok 17 — Zejście na model 14B (`qwen3:14b`) i badanie trybu `thinking` vs `reasoning_effort='none'` (Eksperyment 07)
* **Konfiguracja programu pod kolejne modele lokalne (bez mnożenia plików):**
  * Zamiast tworzyć osobne pliki konfiguracyjne i Modelfile dla każdego testowanego modelu, zostawiłam **jeden wspólny plik `config/ollama.yaml`** (podmieniam w nim tylko `LLM_MODEL`), zachowując prywatny `config/local.yaml` nietknięty pod Groq.
  * Model **`qwen3:14b`** (14.8B dense, `Q4_K_M`, 9.3 GB na dysku, Apache 2.0, natywne `tools` + `thinking`) wybrałam, ponieważ rodzina `gpt-oss` nie posiada wariantu 10–14B, a rodzina Qwen3 pozwoli teraz płynnie schodzić w dół w obrębie jednej serii (`14B` → `8B` → `4B`).
  * Instalacja i konfiguracja: `ollama pull qwen3:14b`, jednorazowy alias 16k z pliku tymczasowego `/tmp/Modelfile.dreams` (`ollama create qwen3-14b-16k -f /tmp/Modelfile.dreams`, 0 dodatkowego miejsca na dysku, zużycie GPU: **11 GB / 100% GPU**) oraz podmiana `LLM_MODEL: 'qwen3-14b-16k'` w `config/ollama.yaml`.
* **Rozszerzenia w kodzie (przy wsparciu agenta AI):**
  * W `src/llm.py` dodałam opcjonalne parametry `LLM_REASONING_EFFORT` (przekazywany przez `extra_body={"reasoning_effort": ...}` — zweryfikowany bezpośrednio na Ollamie `v0.40.21` jako działający sposób wyłączania łańcucha `<think>` w Qwen3 przez `/v1/chat/completions`, w przeciwieństwie do `think: false`) oraz `LLM_TIMEOUT` (180 s), a w `invoke.py` dodałam logowanie `reasoning_effort` w `run_metadata.json`.
* **Wyniki Eksperymentu 07 — dwa reżimy pracy `qwen3-14b-16k` (ujawnienie typowych awarii mniejszych modeli!):**
  * **Próba 7a (`thinking=true`, `temperature=0.0`, `runs/2026-12-06_22-18-58_testMessage_qwen3-14b-16k/`):** `Supervisor` poprawnie ułożył plan i usunął wykonany Krok 1 przechodząc do Kroku 2 (utworzono `Li-bcc.xyz` i znaleziono `Li_pbe.UPF`), ale: (1) `DFT_Agent` w Turze 1 skłamał, że zapisał strukturę na `CANVAS`, mimo że nie wywołał `write_my_canvas`, oraz (2) w Turze 3 `Supervisor` przy `temperature=0.0` i `thinking=true` wpadł w >5-minutową pętlę generowania `<think>` i przekroczył **timeout 600 s**.
  * **Próba 7b (`reasoning_effort='none'`, `temperature=0.0`, `runs/2026-12-06_22-29-51_testMessage_qwen3-14b-16k/`):** przebieg zakończył się bardzo szybko (**82.58 s**, `exit code 0`, `13` wywołań, `35 957` tokenów, 0 błędów schematu/narzędzi), **ale był fałszywym sukcesem (False Positive!)**: bez tokenów rozumowania `Supervisor` nie potrafił usunąć ukończonego Kroku 1 z `Current Plan` (powtórzył Krok 1 cztery razy z rzędu), po czym w 5. turze **zhalucynował**, że wygenerował plik `Li-bcc.pwi`, choć `find_pseudopotential` i `write_QE_script_w_ASE` nigdy nie zostały wywołane, a na dysku istnieje tylko `Li-bcc.xyz`!
* **Wnioski badawcze:**
  * Przy `14B` wyłączenie łańcucha rozumowania niszczy wieloturowe zarządzanie planem `Supervisor`, natomiast `thinking=true` przy zachłannym `temperature=0.0` powoduje pętle `<think>` w Qwen3.
  * Sam kod wyjścia `exit code 0` nie wystarcza przy benchmarkowaniu małych LLM-ów — konieczna jest weryfikacja wygenerowanych artefaktów na dysku (czy plik `.pwi` fizycznie istnieje i parsuje się w ASE).
* **Szczegółowy raport (po angielsku):** → [Experiment 07 — Stepping Down to 14B Dense Local Model (`qwen3:14b`, 16k Context, Thinking vs Non-Thinking Regimes)](experiments/07_local_ollama_qwen3_14b.md)

### Krok 18 — Programistyczne zdejmowanie kroków planu, walidator ugruntowania i pełny sukces 14B przy `temperature=0.0` (Eksperyment 08, `exit code 0`)
* **Co zrobiłam i dlaczego (branch `tests-14B-models`):**
  Aby utrzymać ścisłą deterministyczność eksperymentów naukowych (**`temperature = 0.0`** — bez podnoszenia temperatury), zamiast obchodzić problemy modelu 14B parametrami losowania, usunęłam w kodzie trzy źródła błędów ujawnione w Eksperymencie 07.
* **Zaimplementowane poprawki (przy wsparciu agenta AI):**
  * `src/planNexe2.py` (`worker_agent_node` + `supervisor_chain_node` + `supervisor_prompt`): `worker_agent_node` zdejmuje teraz automatycznie wykonany krok z planu (`"plan": plan[1:]`), a `Supervisor` otrzymuje czysto sformatowaną listę `Remaining Unexecuted Plan` oddzielnie od `Past Steps` — dzięki temu mniejsze modele bez łańcucha `<think>` nie zapętlają się już na kopiowaniu Kroku 1.
  * `src/planNexe2.py` (`_validate_supervisor_action`): dodałam programistyczny walidator ugruntowania odpowiedzi końcowej (`action_type="response"`), który sprawdza wymienione nazwy plików (`.pwi`, `.pwo`, `.xyz`, `.traj`) względem katalogu roboczego: blokuje halucynację nieistniejącego pliku oraz wymusza uprzednie wywołanie `action_type="read_files"` dla plików `.pwi`/`.pwo`, jeśli nie zostały jeszcze odczytane z dysku.
  * `src/tools.py` (`init_structure_data`): dodałam automatyczny zapis nazwy wygenerowanego pliku struktury na `CANVAS` (`CANVAS.write(f"{element}_{lattice}_structure", filename, overwrite=True)`), analogicznie do `write_QE_script_w_ASE`.
* **Wynik Eksperymentu 08 (`runs/2026-12-06_22-41-34_testMessage_qwen3-14b-16k/`, Ollama `qwen3-14b-16k`, `temperature=0.0`, `reasoning_effort='none'`):**
  * **Pełny sukces `exit code 0` — najszybszy i najoszczędniejszy poprawny przebieg w całym projekcie!**
  * Czas wykonania: **`91.82 s`** (szybciej niż chmurowy `gpt-oss-120b` — `145.71 s` i lokalny `gpt-oss-20b-16k` — `183.37 s`!), zużycie pamięci GPU: **11 GB (100% GPU)**.
  * Statystyki: **`12` wywołań LLM** (`6 Supervisor` + `6 DFT_Agent`), **`37 438` input / `950` output / `38 388` total tokens** — `DFT_Agent` wykonał wszystkie 3 kroki w 2 wywołaniach na turę, a `write_QE_script_w_ASE` udało się **za 1. razem z zaledwie 6 argumentami**.
  * W 4. turze nasz nowy walidator ugruntowania zadziałał w praktyce: zablokował próbę bezpośredniej odpowiedzi przed odczytem `Li-bcc.pwi`, zmusił `Supervisor` do `ReadFiles(['Li-bcc.pwi'])`, po czym `Supervisor` zwrócił w pełni zweryfikowaną odpowiedź (`a = 3.5 Å`, `19x19x19`, `PBE`, `Li_pbe.UPF`).
  * Niezależna weryfikacja `ase.io.read(..., format="espresso-in")` potwierdziła pełną poprawność fizyczną i składniową wygenerowanych plików `Li-bcc.xyz` oraz `Li-bcc.pwi`.
* **Szczegółowy raport (po angielsku):** → [Experiment 08 — Unlocking Deterministic 14B Local Execution (`qwen3:14b`, `temperature=0.0`, `reasoning_effort='none'`) via Plan-Popping & Grounding Guard](experiments/08_local_ollama_qwen3_14b_fixed.md)

### Krok 19 — Ponowny test modelu 20B po poprawkach w kodzie i analiza porównawcza: 20B przed vs 20B po vs 14B (Eksperyment 09, `exit code 0`)
* **Cel i konfiguracja (branch `tests-14B-models`, `temperature = 0.0`):**
  Przełączyłam wspólny plik `config/ollama.yaml` z powrotem na lokalny model **`gpt-oss-20b-16k`** (20.9B MoE / 3.6B aktywnych, MXFP4, 12 GB GPU), aby zmierzyć wpływ zmian z Kroku 18 (`plan[1:]`, `_validate_supervisor_action`, auto-`CANVAS` w `init_structure_data`) na model 20B i porównać go bezpośrednio z lokalnym 14B (`qwen3-14b-16k`).
* **Wyniki dwóch wariantów `gpt-oss-20b-16k` po poprawkach (przy wsparciu agenta AI):**
  * **Wariant 09a (`reasoning_effort=''` / domyślne `'medium'`, `runs/2026-12-06_22-48-16_testMessage_gpt-oss-20b-16k/`):** Tury 1–3 przebiegły znacznie sprawniej niż w Eksperymencie 06 — tokeny wyjściowe `Supervisor` spadły o **63.4%** (`3 220` → `1 180`), `init_structure_data` zaoszczędziło jedno wywołanie `write_my_canvas`, a poprawny i zweryfikowany w ASE plik `Li_BCC.pwi` powstał w **~115 s**. Jednak w 4. turze przy pustym planie i zachłannym `temperature=0.0` model wpadł w deterministyczną pętlę rozumowania (>5 150 tokenów / timeout `180 s`) — identyczne zjawisko jak w `qwen3:14b` przy `thinking=true` (Eksperyment 07a).
  * **Wariant 09b (`reasoning_effort='low'`, `runs/2026-12-06_22-56-20_testMessage_gpt-oss-20b-16k/`):** **PEŁNY SUKCES (`exit code 0`, ASE-zweryfikowany `Li_bcc.scf.pwi`) — NOWY REKORD CAŁEGO PROJEKTU!**
    * Czas wykonania: **`63.68 s`** (**-65.3%** względem 20B przed poprawkami `183.37 s`, **-30.6%** względem 14B `91.82 s` i **2.3× szybciej** niż chmurowy 120B `145.71 s`!).
    * Wywołania i tokeny: **`11` wywołań** (`4 Supervisor` + `7 DFT_Agent`), **`33 686` in / `1 779` out / `35 465` total tokens** (**-28.8%** tokenów vs 20B przed zmianami i **-7.6%** vs 14B!), **0 powtórek schematu/ugruntowania** (wobec 2 w Exp 06 i 1 w Exp 08).
    * `Supervisor` ułożył zwarty 2-krokowy plan i **samodzielnie** zweryfikował oba pliki (`ReadFiles(['Li-bcc.xyz', 'Li_bcc.scf.pwi'])`). Co ważne, `DFT_Agent` przekazał błędne `nat=8` oraz klucz `CANVAS` zamiast nazwy pliku — oba błędy zostały bezbłędnie przechwycone i poprawione przez nasze zabezpieczenia w `write_QE_script_w_ASE` z Kroku 15 (`nat` przeliczone automatycznie na `2`).
* **Kluczowe wnioski porównawcze (20B vs 14B):**
  * **Dlaczego 20B (`63.68 s`) jest szybsze od 14B (`91.82 s`)?** Architektura **MoE (`3.6B` aktywnych parametrów / MXFP4)** wymaga ~4× mniejszego transferu pamięci niż gęsty model **14.8B (`Q4_K_M`)** na zunifikowanym RAM-ie Apple Silicon; ponadto tokenizer Harmony zużywa o ~868 tokenów wejściowych mniej na każde wywołanie `DFT_Agent`.
  * **Asymetria ról:** `gpt-oss-20b-16k` (`low`) jest wyraźnie silniejszy jako **`Supervisor`** (samodzielne `ReadFiles` obu plików, 0 retry, `a = 3.51 Å`, opisowy `prefix='Li_bcc'`), podczas gdy `qwen3-14b-16k` (`none`) wykazał wzorową dyscyplinę jako **`DFT_Agent`** (0 błędów narzędzi, 6 minimalnych argumentów za 1. razem, o 1 GB mniejszy VRAM).
  * **Reguła naukowa dla `temperature = 0.0`:** przy ścisłej deterministyczności należy ograniczać budżet rozumowania modeli myślących (`reasoning_effort='low'` dla `gpt-oss:20b`, `'none'` dla `qwen3:14b`), co eliminuje pętle bez podnoszenia temperatury.
* **Szczegółowy raport porównawczy (po angielsku):** → [Experiment 09 — Comparative Benchmark: Local 20B Before vs After Code Fixes vs Local 14B (`temperature = 0.0`)](experiments/09_comparison_20b_before_after_vs_14b.md)

### Krok 20 — Podawanie własnego promptu (zadania) z linii poleceń w `invoke.py`
* **Dlaczego?**  
  Dotychczas wybór zadania wymagał edycji `TASK_NAME` w pliku YAML lub dopisywania nowych promptów bezpośrednio w `invoke.py`. Aby móc szybko testować własne zadania (oraz docelowo przekazywać prompty ze skryptów testowych lub na klastrze HPC) bez modyfikowania kodu ani konfiguracji, dodałam obsługę argumentów wiersza poleceń opartą o `argparse`.
* **Zaimplementowane zmiany w `invoke.py` (przy wsparciu agenta AI):**
  * Zastąpiłam ręczne parsowanie `sys.argv` funkcjami `parse_args()` i `resolve_task()`, udostępniając:
    * opcjonalny argument pozycyjny `prompt` (np. `python invoke.py "please generate a single input script for Li BCC structure"`),
    * opcjonalną flagę `-p` / `--prompt` (równoważną argumentowi pozycyjnemu),
    * opcjonalną flagę `-t` / `--task` do wyboru gotowego zadania ze słownika `TASKS` (np. `userMessage_6`),
    * dotychczasową flagę `-c` / `--config` do wyboru pliku YAML.
  * **Priorytet wyboru zadania:** własny prompt z CLI (`task_name="custom_prompt"`, `prompt_source="cli_prompt"`) → `--task` z CLI (`prompt_source="cli_task"`) → domyślnie `TASK_NAME` z konfiguracji, z fallbackiem na `testMessage` (`prompt_source="config"`).
  * Dodałam walidację konfliktujących flag oraz pustych promptów i zapisałam pole `prompt_source` w `run_metadata.json` oraz `token_usage.json`.
  * Zaktualizowałam docstring modułu oraz pomoc `python invoke.py --help` o przykłady użycia.
* **Przykłady uruchomienia z linii poleceń:**
  ```bash
  # 1. Domyślne zadanie z configu (TASK_NAME, domyślnie testMessage):
  python invoke.py --config ollama.yaml

  # 2. Własny prompt jako argument pozycyjny w cudzysłowie:
  python invoke.py --config ollama.yaml "please generate a single input script for Li BCC structure with kspacing 0.1 and ecutwfc 40"

  # 3. Alternatywnie z flagą -p / --prompt:
  python invoke.py --config ollama.yaml -p "generate a QE script for Li BCC"

  # 4. Wybór gotowego zadania z TASKS bez edycji YAML:
  python invoke.py --config ollama.yaml --task userMessage_6

  # 5. Pomoc:
  python invoke.py --help
  ```
* **Wynik weryfikacji:**
  * `py_compile` przeszedł bez błędów na `invoke.py` w środowisku `dreams`.
  * Testy jednostkowe (offline) potwierdziły poprawne działanie wszystkich wariantów (brak argumentów → domyślny `testMessage` / `TASK_NAME`, prompt pozycyjny przed i po `--config`, `-p`/`--prompt`, `-t`/`--task`) oraz odrzucanie pustych lub sprzecznych argumentów (`ValueError`).

### Krok 21 — Automatyczne pobieranie prawdziwych pseudopotencjałów SSSP PBE Efficiency i usunięcie `pseudos_dummy`
* **Dlaczego?**  
  Dotychczas projekt korzystał z pustego, 0-bajtowego pliku-atrapy `pseudos_dummy/Li_pbe.UPF`, który wystarczał wyłącznie do „suchych testów” generowania skryptów `.pwi` (bez uruchamiania Quantum ESPRESSO `pw.x`). Do prawdziwych obliczeń DFT potrzebne są realne pliki `.UPF`, a jednocześnie rozwiązanie powinno działać przenośnie na każdym komputerze (macOS / Linux / Windows / HPC) po zwykłym `git clone`, bez wrzucania ~57 MiB danych binarnych do repozytorium Git.
* **Zaimplementowane zmiany (przy wsparciu agenta AI):**
  * Utworzyłam katalog `pseudos/` z opisem w `pseudos/README.md` i usunęłam zbędny katalog-atrapę `pseudos_dummy/`.
  * Zaktualizowałam `.gitignore` (`pseudos/*`, `!pseudos/README.md`, `*.UPF`, `*.upf`), aby sam katalog był widoczny w repozytorium, ale pobrane pliki `.UPF` pozostawały poza Gitem.
  * W `src/utils.py` dodałam przenośne (oparte wyłącznie o bibliotekę standardową Pythona) funkcje `list_upf_files()` oraz `ensure_pseudopotentials()`:
    * rozwiązuje `PSEUDO_DIR` do ścieżki absolutnej niezależnej od systemu operacyjnego (`os.path.abspath(os.path.expanduser(...))`),
    * sprawdza, czy w folderze istnieją już niepuste pliki `.UPF`/`.upf` — jeśli tak, natychmiast kończy bez ruchu sieciowego,
    * jeśli folder jest pusty i `AUTO_DOWNLOAD_PSEUDOS: true`, automatycznie pobiera oficjalne archiwum **SSSP PBE Efficiency v1.3.0** z Materials Cloud Archive (`DOI: 10.24435/materialscloud:f3-ym`, ~56.8 MiB), weryfikuje sumę kontrolną **MD5** (`a58f1b3373f330179fd0832c48bb9a52`), bezpiecznie rozpakowuje wszystkie pliki `.UPF` płasko do `PSEUDO_DIR` i usuwa tymczasowe archiwum,
    * w trybie offline / na klastrze HPC z gotową biblioteką można wskazać ścieżkę w `PSEUDO_DIR` oraz ustawić `AUTO_DOWNLOAD_PSEUDOS: false`.
  * W `invoke.py` podpięłam `ensure_pseudopotentials()` na starcie programu i zapisuję rozwiązaną ścieżkę absolutną do `config["PSEUDO_DIR"]` oraz `var.OTHER_GLOBAL_VARIABLES["PSEUDO_DIR"]`.
  * W `config/default.yaml`, `config/ollama.yaml` (oraz lokalnym `config/local.yaml`) przełączyłam `PSEUDO_DIR: './pseudos'` i dodałam flagę `AUTO_DOWNLOAD_PSEUDOS: true`.
* **Wynik weryfikacji:**
  * Pierwsze wywołanie `ensure_pseudopotentials('./pseudos')` pobrało paczkę z Materials Cloud, przeszło weryfikację MD5 i wypakowało **103 prawdziwe pliki `.UPF`** dla pierwiastków całego układu okresowego w ~6 s.
  * Drugie wywołanie wykryło istniejące 103 pliki natychmiast (bez ponownego pobierania).
  * Test dla pustego folderu z `auto_download=False` poprawnie zgłosił czytelny błąd `FileNotFoundError`.
  * `git status -u pseudos/` potwierdził, że żaden ze 103 pobranych plików `.UPF` nie trafia do Gita.

### Krok 22 — Naprawa wyszukiwania pseudopotencjałów (`find_pseudopotential`) i zapisu `pseudo_dir` pod paczkę SSSP
* **Dlaczego?**  
  Dotychczasowa funkcja `find_pseudopotential` w `src/tools.py` rozpoznawała symbol pierwiastka wyłącznie przez `file.split('_')[0].capitalize()` i nie sprawdzała rozszerzenia pliku. W prawdziwej paczce **SSSP PBE Efficiency v1.3.0** występują cztery konwencje nazewnictwa (z kropką, np. `Al.pbe-n-kjpaw_psl.1.0.0.UPF`, `C.pbe-...`, `O.pbe-...`; z podkreślnikiem, np. `Ca_pbe_v1.uspp.F.UPF`; z myślnikiem, np. `Hf-sp.oncvpsp.upf`; oraz małymi literami, np. `li_pbe_v1.4.uspp.F.UPF`, `pt_pbe_v1.4.uspp.F.UPF`), przez co większość pierwiastków nie była znajdowana. Dodatkowo `write_QE_script_w_ASE` wpisywało do pliku `.pwi` względną ścieżkę `pseudo_dir = './pseudos'`, co psułoby uruchamianie `pw.x` z wnętrza folderu uruchomienia `runs/<folder_runa>/`.
* **Zaimplementowane zmiany w `src/tools.py` (przy wsparciu agenta AI):**
  * Dodałam funkcję pomocniczą `_extract_element_from_upf()`, która akceptuje wyłącznie pliki z rozszerzeniem `.UPF`/`.upf` (ignorując m.in. `README.md`, `.json`, `.DS_Store`), ucina rozszerzenie, dzieli nazwę po pierwszym separatorze `.`, `_` lub `-` (`re.split(r"[._-]", stem, maxsplit=1)[0]`) i normalizuje symbol pierwiastka (`.capitalize()`).
  * W `find_pseudopotential()` (bez zmiany docstringa `@tool`):
    * normalizuję przekazany symbol pierwiastka (`.strip().capitalize()`), dzięki czemu działają warianty typu `"li"`, `"LI"`, `" Li "`,
    * rozwiązuję `PSEUDO_DIR` przez `os.path.abspath(os.path.expanduser(...))`, sprawdzam istnienie katalogu i pomijam puste (0-bajtowe) pliki,
    * zwracam deterministycznie posortowane ścieżki względne względem `PSEUDO_DIR` (spójnie z walidacją w `write_QE_script_w_ASE`, także przy ewentualnych podfolderach).
  * W `write_QE_script_w_ASE()`:
    * zapisuję w `.pwi` ścieżkę absolutną `pseudo_dir` (`os.path.abspath(os.path.expanduser(...))`), dzięki czemu Quantum ESPRESSO (`pw.x`) odnajdzie pseudopotencjały niezależnie od katalogu roboczego,
    * odrzucam puste (0-bajtowe) pliki `.UPF` oraz automatycznie normalizuję sytuację, gdy model LLM przekaże pełną ścieżkę pliku z `PSEUDO_DIR` zamiast samej nazwy pliku.
* **Wynik weryfikacji:**
  * `py_compile` przeszedł bez błędów na `src/tools.py`.
  * Test automatyczny potwierdził **100% skuteczności (103 / 103 plików `.UPF` z SSSP PBE Efficiency v1.3.0)** — w tym wszystkie warianty separatorów (`.`, `_`, `-`), wielkości liter (`li`, `LI`, `Hf`, `Al`, `C`, `O`, `Si`, `Ca`, `Pt`) oraz ignorowanie `README.md` i pustych plików 0-bajtowych.
  * Test end-to-end `write_QE_script_w_ASE` potwierdził zapis pełnej ścieżki `pseudo_dir` w `.pwi`, normalizację pełnej ścieżki pliku do samej nazwy w `ATOMIC_SPECIES` oraz poprawne parsowanie wygenerowanego pliku przez `ase.io.read(..., format='espresso-in')`.

---

## 3. Załączniki — raporty z eksperymentów

1. [Experiment 01 — First DREAMS Dry Run (Groq, `openai/gpt-oss-120b`)](experiments/01_dry_run_groq.md) — weryfikacja pętli Plan-and-Execute (`testMessage`) bez HPC i Quantum ESPRESSO.
2. [Experiment 02 — Post-Refactor Verification: Grounded `Supervisor`, Full Token Telemetry & Isolated Run Folders (Groq, `openai/gpt-oss-120b`)](experiments/02_grounded_supervisor_groq.md) — powtórzenie `testMessage` po Krokach 7–10; potwierdzenie braku halucynacji (`ReadFiles`), pełnego zliczania tokenów i izolowanych folderów oraz diagnoza błędu schematu `anyOf` (`400 json_validate_failed`).
3. [Experiment 03 — Verification of Flat `Act` Schema, Retry Guard & Single-Step `DFT_Agent` Scoping (Groq, `openai/gpt-oss-120b`)](experiments/03_flat_schema_single_step_groq.md) — powtórzenie `testMessage` po Kroku 12; potwierdzenie ścisłego 1 kroku `DFT_Agent`, braku ostrzeżeń Pydantic i poprawnego płaskiego JSON `Act` oraz diagnoza kolizji wielkości liter narzędzia `'act'` vs `'Act'` pod `method="function_calling"`.
4. [Experiment 04 — Flat `Act` with `json_schema`: `Supervisor` Verified, Exposing `write_QE_script_w_ASE` 22-Parameter Bottleneck (Groq, `openai/gpt-oss-120b`)](experiments/04_json_schema_flat_act_groq.md) — potwierdzenie bezbłędnego działania `Supervisor` pod płaskim `json_schema` (0 błędów/retry) i identyfikacja wad 22-parametrowego narzędzia `write_QE_script_w_ASE` (`ibrav`, `nat`, `ntyp`, pusty `inputAtomsDir`).
5. [Experiment 05 — End-to-End Clean Run: Hardened `write_QE_script_w_ASE`, Worker Retry Guard & Rate-Limit Resilience (Groq, `openai/gpt-oss-120b`)](experiments/05_end_to_end_clean_run_groq.md) — audyt względem `main`, naprawa `write_QE_script_w_ASE` (21 → 4 wymagane parametry, auto-wyliczanie `nat`/`ntyp`/`ecutrho`, `ibrav=0`), retry w `worker_agent_node` i `src/llm.py` (`LLM_MAX_RETRIES=8`) oraz pierwszy w pełni bezbłędny przebieg końcowy (`exit code 0`, 0 błędów/retry/halucynacji).
6. [Experiment 06 — First Local Open-Weight Run on Ollama (`gpt-oss:20b`, 16k Context, Apple M5 Pro 24 GB)](experiments/06_local_ollama_gpt_oss_20b.md) — pierwszy w pełni lokalny przebieg `exit code 0` na Ollamie (`gpt-oss-20b-16k`, 12 GB GPU, 183.37 s), diagnoza limitu `CONTEXT=4096`, porównanie 120B (chmura) vs 20B (lokalnie) i potwierdzenie skuteczności `_invoke_supervisor_with_retry`.
7. [Experiment 07 — Stepping Down to 14B Dense Local Model (`qwen3:14b`, 16k Context, Thinking vs Non-Thinking Regimes)](experiments/07_local_ollama_qwen3_14b.md) — test lokalnego modelu 14.8B `qwen3-14b-16k` w dwóch trybach: `thinking=true` (timeout 600 s przez pętlę `<think>` przy `temp=0.0`) oraz `reasoning_effort='none'` (82.58 s, fałszywy sukces `exit code 0` bez pliku `.pwi` przez brak usuwania wykonanego Kroku 1 z planu).
8. [Experiment 08 — Unlocking Deterministic 14B Local Execution (`qwen3:14b`, `temperature=0.0`, `reasoning_effort='none'`) via Plan-Popping & Grounding Guard](experiments/08_local_ollama_qwen3_14b_fixed.md) — automatyczne zdejmowanie `plan[0]`, programistyczny walidator ugruntowania plików i auto-zapis struktury na `CANVAS`; pełny, zweryfikowany w ASE sukces lokalnego modelu 14B przy `temperature=0.0` w `91.82 s` (`12` wywołań, `38 388` tokenów).
9. [Experiment 09 — Comparative Benchmark: Local 20B Before vs After Code Fixes vs Local 14B (`temperature = 0.0`)](experiments/09_comparison_20b_before_after_vs_14b.md) — ponowny test `gpt-oss-20b-16k` po poprawkach z Kroku 18 (`medium` → pętla w Turze 4 przy `temp=0.0`; `low` → rekordowe `63.68 s`, `11` wywołań, `35 465` tokenów, 0 retry, ASE-zweryfikowany `Li_bcc.scf.pwi`) oraz szczegółowa analiza porównawcza 20B przed/po vs 14B (architektura MoE vs dense, wady, zalety i asymetria ról agentów).
