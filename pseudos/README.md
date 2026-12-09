# Pseudopotentials Directory (`./pseudos`)

This directory stores real Quantum ESPRESSO pseudopotential files (`.UPF`) used by DREAMS (`material_agent`).

- **Default library:** [SSSP PBE Efficiency v1.3.0](https://archive.materialscloud.org/records/rcyfm-68h65) (Materials Cloud Archive, DOI: `10.24435/materialscloud:f3-ym`, ~85 elements, ~57 MiB).
- **Automatic setup:** On startup, `invoke.py` checks `PSEUDO_DIR`. If no `.UPF` files are found and `AUTO_DOWNLOAD_PSEUDOS: true` (the default), the SSSP PBE Efficiency archive is automatically downloaded, verified via MD5, and extracted here.
- **Offline / HPC usage:** To use a pre-installed cluster library, set `PSEUDO_DIR` to the cluster path (and optionally `AUTO_DOWNLOAD_PSEUDOS: false`) in `config/local.yaml` or your custom YAML config.
- **Git hygiene:** Downloaded `.UPF` files are ignored by `.gitignore` and should not be committed to the repository.
