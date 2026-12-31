"""SSSP pseudopotential provisioning and DFT/BEEF numerical analysis helpers."""

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from typing import List, Optional

import numpy as np
import pandas as pd
from ase.io import read
from ase.units import Ry

SSSP_PBE_EFFICIENCY_VERSION = "1.3.0"
SSSP_PBE_EFFICIENCY_URL = (
    "https://archive.materialscloud.org/api/records/rcyfm-68h65/"
    "files/SSSP_1.3.0_PBE_efficiency.tar.gz/content"
)
SSSP_PBE_EFFICIENCY_MD5 = "a58f1b3373f330179fd0832c48bb9a52"


def list_upf_files(pseudo_dir: str) -> List[str]:
    """Return sorted paths (relative to ``pseudo_dir``) of non-empty ``.UPF`` files."""
    if not pseudo_dir or not os.path.isdir(pseudo_dir):
        return []
    found: List[str] = []
    for root, _, files in os.walk(pseudo_dir):
        for fname in files:
            if not fname.lower().endswith(".upf"):
                continue
            full_path = os.path.join(root, fname)
            try:
                if os.path.isfile(full_path) and os.path.getsize(full_path) > 0:
                    found.append(os.path.relpath(full_path, pseudo_dir))
            except OSError:
                continue
    return sorted(found)


def ensure_pseudopotentials(
    pseudo_dir: str,
    auto_download: bool = True,
    url: str = SSSP_PBE_EFFICIENCY_URL,
    expected_md5: Optional[str] = SSSP_PBE_EFFICIENCY_MD5,
    timeout: int = 120,
) -> str:
    """Ensure ``pseudo_dir`` contains real ``.UPF`` pseudopotential files.

    Resolves ``pseudo_dir`` to a cross-platform absolute path. If the directory
    already contains at least one non-empty ``.UPF``/``.upf`` file, returns it
    immediately without network access. Otherwise, when ``auto_download=True``,
    downloads the official SSSP PBE Efficiency archive from Materials Cloud
    Archive, verifies its MD5 checksum, and extracts all ``.UPF`` files flat
    into ``pseudo_dir``.

    Args:
        pseudo_dir (str): Target pseudopotential directory (relative or absolute).
        auto_download (bool): Whether to automatically download SSSP when no
            ``.UPF`` files are present. Set to ``False`` on offline HPC nodes.
        url (str): Direct download URL for the ``.tar.gz`` pseudopotential archive.
        expected_md5 (str | None): Optional MD5 hex digest to verify integrity.
        timeout (int): Network socket timeout in seconds.

    Returns:
        str: Resolved absolute path to ``pseudo_dir``.

    Raises:
        ValueError: If ``pseudo_dir`` is empty.
        FileNotFoundError: If no ``.UPF`` files exist and ``auto_download`` is ``False``.
        RuntimeError: If downloading, checksum verification, or extraction fails.
    """
    if not pseudo_dir or not str(pseudo_dir).strip():
        raise ValueError("PSEUDO_DIR must be a non-empty path.")

    resolved_dir = os.path.abspath(os.path.expanduser(str(pseudo_dir).strip()))
    existing = list_upf_files(resolved_dir)
    if existing:
        print(f"Pseudopotentials ready: {len(existing)} UPF files in {resolved_dir}")
        return resolved_dir

    if not auto_download:
        raise FileNotFoundError(
            f"No non-empty .UPF pseudopotential files found in '{resolved_dir}' "
            "and AUTO_DOWNLOAD_PSEUDOS is disabled. Either enable AUTO_DOWNLOAD_PSEUDOS "
            "or set PSEUDO_DIR to an existing SSSP/UPF library directory."
        )

    os.makedirs(resolved_dir, exist_ok=True)
    print(
        f"No .UPF pseudopotentials found in {resolved_dir}.\n"
        f"Downloading SSSP PBE Efficiency v{SSSP_PBE_EFFICIENCY_VERSION} from Materials Cloud Archive..."
    )

    try:
        with tempfile.TemporaryDirectory(prefix=".sssp_download_", dir=resolved_dir) as tmp_dir:
            archive_path = os.path.join(tmp_dir, f"SSSP_{SSSP_PBE_EFFICIENCY_VERSION}_PBE_efficiency.tar.gz")
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "DREAMS-material-agent/1.0"},
            )
            md5 = hashlib.md5()
            downloaded_bytes = 0
            next_report_mb = 10
            chunk_size = 1024 * 1024  # 1 MiB

            with urllib.request.urlopen(request, timeout=timeout) as response, open(archive_path, "wb") as out_f:
                total_header = response.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else None
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    md5.update(chunk)
                    downloaded_bytes += len(chunk)
                    downloaded_mb = downloaded_bytes / (1024 * 1024)
                    if downloaded_mb >= next_report_mb:
                        if total_bytes:
                            total_mb = total_bytes / (1024 * 1024)
                            print(f"  ... {downloaded_mb:.1f} / {total_mb:.1f} MiB", flush=True)
                        else:
                            print(f"  ... {downloaded_mb:.1f} MiB", flush=True)
                        next_report_mb += 10

            digest = md5.hexdigest()
            if expected_md5 and digest.lower() != expected_md5.lower():
                raise RuntimeError(
                    f"Checksum mismatch for downloaded SSSP archive: expected {expected_md5}, got {digest}."
                )

            extracted_count = 0
            with tarfile.open(archive_path, mode="r:gz") as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    base_name = os.path.basename(member.name)
                    if not base_name or not base_name.lower().endswith(".upf"):
                        continue
                    src_obj = tar.extractfile(member)
                    if src_obj is None:
                        continue
                    dest_path = os.path.join(resolved_dir, base_name)
                    with src_obj, open(dest_path, "wb") as dst_f:
                        shutil.copyfileobj(src_obj, dst_f)
                    extracted_count += 1

            if extracted_count == 0:
                raise RuntimeError(
                    f"Downloaded archive from {url} did not contain any .UPF files."
                )
    except (urllib.error.URLError, OSError, tarfile.TarError) as exc:
        raise RuntimeError(
            f"Failed to download or extract SSSP pseudopotentials into '{resolved_dir}': {exc}. "
            "If you are on an offline machine/HPC node, place .UPF files manually in PSEUDO_DIR "
            "or point PSEUDO_DIR to a pre-installed cluster library."
        ) from exc

    print(
        f"Downloaded and extracted {extracted_count} SSSP PBE Efficiency "
        f"v{SSSP_PBE_EFFICIENCY_VERSION} UPF files into {resolved_dir}"
    )
    return resolved_dir


def select_k_ecut(convergence_data: pd.DataFrame, error_threshold: float, natom: int):
    """Select optimal ``kspacing`` and ``ecutwfc`` values from DFT convergence test results.

    Evaluates energy error relative to the finest grid (minimum ``kspacing`` and
    maximum ``ecutwfc``) in meV/atom, choosing the cheapest parameters below
    ``error_threshold``.

    Args:
        convergence_data (pd.DataFrame): DataFrame containing columns
            ``kspacing`` (float), ``ecutwfc`` (int/float), and ``energy`` (float, in eV).
        error_threshold (float): Acceptable energy error threshold in meV/atom.
        natom (int): Number of atoms in the simulation cell.

    Returns:
        tuple: ``(k_chosen, ecutwfc_chosen, finnerEcut, df_kspacing, df_ecutwfc, finnerKspacing)``,
        where ``finnerEcut`` and ``finnerKspacing`` flag whether the chosen parameter
        hit the boundary of the tested range (indicating finer grids may be needed).
    """
    finnerEcut = False
    finnerKspacing = False

    if convergence_data is None or convergence_data.empty:
        raise ValueError("convergence_data is empty; no converged calculations available.")
    if not natom or natom <= 0:
        raise ValueError(f"Invalid natom={natom}: must be a positive integer.")

    convergence_data = convergence_data.drop_duplicates(subset=['kspacing', 'ecutwfc'], keep='last').copy()
    min_kspacing = convergence_data['kspacing'].min()
    max_ecutwfc = convergence_data['ecutwfc'].max()
    df_kspacing = (
        convergence_data.loc[convergence_data['kspacing'] == min_kspacing]
        .sort_values(by='ecutwfc', ascending=True)
        .copy()
    )
    if df_kspacing.empty:
        raise ValueError(f"No converged calculations found at finest kspacing={min_kspacing}.")
    # convert the energy to meV/atom and require tail-monotonic convergence
    # (chosen value AND all finer tested values must remain below error_threshold)
    df_kspacing['error'] = (df_kspacing['energy'] - df_kspacing.iloc[-1]['energy']).abs() / natom * 1000
    raw_ok_e = df_kspacing['error'] < error_threshold
    tail_ok_e = raw_ok_e.iloc[::-1].cummin().iloc[::-1]
    df_kspacing['Acceptable'] = tail_ok_e
    acc_ecut = df_kspacing[df_kspacing['Acceptable'] == True]
    if acc_ecut.empty:
        raise ValueError(f"No ecutwfc satisfied threshold={error_threshold} meV/atom.")
    ecutwfc_chosen = acc_ecut.iloc[0]['ecutwfc']
    print(df_kspacing)
    print(f'Chosen ecutwfc: {ecutwfc_chosen}')
    if ecutwfc_chosen == max_ecutwfc:
        finnerEcut = True

    df_ecutwfc = (
        convergence_data.loc[convergence_data['ecutwfc'] == max_ecutwfc]
        .sort_values(by='kspacing', ascending=False)
        .copy()
    )
    if df_ecutwfc.empty:
        raise ValueError(f"No converged calculations found at highest ecutwfc={max_ecutwfc}.")
    # convert the energy to meV/atom and require tail-monotonic convergence
    df_ecutwfc['error'] = (df_ecutwfc['energy'] - df_ecutwfc.iloc[-1]['energy']).abs() / natom * 1000
    raw_ok_k = df_ecutwfc['error'] < error_threshold
    tail_ok_k = raw_ok_k.iloc[::-1].cummin().iloc[::-1]
    df_ecutwfc['Acceptable'] = tail_ok_k
    acc_k = df_ecutwfc[df_ecutwfc['Acceptable'] == True]
    if acc_k.empty:
        raise ValueError(f"No kspacing satisfied threshold={error_threshold} meV/atom.")
    k_chosen = acc_k.iloc[0]['kspacing']

    if k_chosen == min_kspacing:
        finnerKspacing = True

    print(df_ecutwfc)
    print(f'Chosen kspacing: {k_chosen}')

    return k_chosen, ecutwfc_chosen, finnerEcut, df_kspacing, df_ecutwfc, finnerKspacing


def read_BEEF_output(file_path: str):
    """Parse a Quantum ESPRESSO BEEF-vdW output file and extract ensemble energies.

    Reads the reference total energy (in eV) via ASE and adds each of the 2000
    ensemble energy perturbations printed under ``BEEFens 2000 ensemble energies``
    after converting Quantum ESPRESSO's Rydberg perturbations to eV via
    ``ase.units.Ry``.

    Args:
        file_path (str): Path to the Quantum ESPRESSO ``.pwo`` output file.

    Returns:
        numpy.ndarray | str: Array of absolute ensemble energies (in eV), or the
        string ``"WrongCalc"`` if the BEEF ensemble block is missing.
    """
    with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    atoms = read(file_path)
    reference = float(atoms.get_potential_energy())
    start_index = None
    end_index = None
    for i, line in enumerate(lines):
        if 'BEEFens 2000 ensemble energies' in line:
            start_index = i + 1
        elif start_index is not None and 'BEEF-vdW xc energy contributions' in line:
            end_index = i
            break

    if start_index is None or end_index is None or end_index <= start_index:
        return "WrongCalc"

    energies = []
    for i in range(start_index, end_index):
        parts = lines[i].split()
        if not parts:
            continue
        try:
            # Quantum ESPRESSO prints BEEFens 2000 perturbations in Rydbergs (Ry),
            # whereas ASE's atoms.get_potential_energy() returns `reference` in eV.
            energies.append(float(parts[0]) * float(Ry) + reference)
        except ValueError:
            continue

    if not energies:
        return "WrongCalc"

    return np.array(energies, dtype=float)
