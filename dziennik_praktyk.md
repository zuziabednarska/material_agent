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
