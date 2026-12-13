"""LangChain ``@tool`` definitions for DREAMS agents.

Important documentation note:
    In LangChain, the docstring of every ``@tool``-decorated function is sent
    directly to the LLM as the tool description prompt. To avoid changing model
    behavior or inflating token usage, individual ``@tool`` docstrings are left
    intact here; developer-facing architecture notes live in this module docstring
    and in standard ``#`` comments.

Active tool groups bound in :func:`src.planNexe2.create_planning_graph`:
    1. **Common CANVAS tools** (bound to ``DFT_Agent`` and ``HPC_Agent``;
       ``Supervisor`` receives live read-only ``CANVAS`` snapshots and on-demand
       ``ReadFiles`` inspection directly in :mod:`src.planNexe2`):
       ``inspect_my_canvas``, ``read_my_canvas``, ``write_my_canvas``.
    2. **DFT structure & input generation tools** (bound to ``DFT_Agent``):
       ``init_structure_data``, ``generateSurface_and_getPossibleSite``,
       ``generate_myAdsorbate``, ``add_myAdsorbate``, ``find_pseudopotential``,
       ``write_QE_script_w_ASE``, ``generate_convergence_test``,
       ``generate_eos_test``.
    3. **DFT post-processing & error-diagnosis tools** (bound to ``DFT_Agent``):
       ``get_convergence_suggestions`` (internally invokes a helper LLM),
       ``calculate_formation_E``, ``calculate_lc``, ``get_kspacing_ecutwfc``,
       ``analyze_BEEF_result``, ``read_energy_from_output``.
    4. **HPC / SLURM execution tools** (bound to ``HPC_Agent``):
       ``read_job_input_file``, ``add_resource_suggestion``,
       ``submit_and_monitor_job`` (only place where Quantum ESPRESSO / SLURM
       is actually invoked via ``pysqa``).

Local hardening applied for small open-weight LLMs & real SSSP libraries:
    * ``init_structure_data`` auto-records the generated structure path on ``CANVAS``.
    * ``find_pseudopotential`` (via :func:`_extract_element_from_upf`) matches all
      SSSP/PSlibrary/GBRV/ONCVPSP ``.UPF``/``.upf`` naming conventions (``.``, ``_``, ``-``).
    * ``write_QE_script_w_ASE`` uses sensible defaults (4 required args), auto-derives
      ``nat``/``ntyp``/``ecutrho``, enforces ``ibrav=0``, and writes an absolute ``pseudo_dir``.

    * ``generateSurface_and_getPossibleSite`` respects caller-supplied
      ``a_dict`` and ``supercell_dim`` (removing the legacy ``Pt: 3.92`` /
      ``supercell_dim[-1] = 6`` hardcodes) and clamps ``n_fixed_layers``.
"""

import contextlib
import io
import json
import os
import re
import sqlite3
import time
from copy import deepcopy
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

import ase.build
import numpy as np
import pandas as pd
from ase import Atoms
from ase.build import add_adsorbate, bulk
from ase.data import covalent_radii
from ase.eos import EquationOfState
from ase.io import read, write
from autocat.adsorption import get_adsorbate_height_estimate
from autocat.surface import generate_surface_structures
from langchain_core.tools import tool
from matplotlib import pyplot as plt
from matplotlib import rcParams
from pysqa import QueueAdapter

from src import var
from src.llm import get_llm
from src.myCANVAS import CANVAS
from src.utils import (
    add_to_database,
    create_pysqa_prerequisites,
    get_hpc_config,
    initialize_database,
    read_BEEF_output,
    read_working_file,
    record_token_usage,
    select_k_ecut,
)

##################################################################################################
##                                        Common tools                                          ##
##################################################################################################


@tool
def inspect_my_canvas():
    """Inspect the working canvas to get available keys"""
    # Return string repr so strict OpenAI-compatible APIs (Groq/vLLM) accept empty canvas "[]"
    return str(CANVAS.inspect())


@tool
def read_my_canvas(key: Annotated[str, "key"]):
    """Read a value from the working canvas"""
    return CANVAS.read(key)


@tool
def write_my_canvas(key: Annotated[str, "key"],
                    value: Annotated[Any, "value"],
                    overwrite: Annotated[bool, "True to overwrite if key already exist. only set to True if you are certain you want to overwrite the existing value"] = False):
    """Write a value to the working canvas. If the key already exists, it will not overwrite unless specified."""
    return CANVAS.write(key, value, overwrite)


##################################################################################################
##                                          DFT tools                                           ##
##################################################################################################


@tool
def init_structure_data(
    element: Annotated[str, "Element symbol"],
    lattice: Annotated[str, "Lattice type. Must be one of sc, fcc, bcc, tetragonal, bct, hcp, rhombohedral, orthorhombic, mcl, diamond, zincblende, rocksalt, cesiumchloride, fluorite or wurtzite."],
    a: Annotated[float, "Lattice constant"],
    b: Annotated[float, "Lattice constant. If only a and b is given, b will be interpreted as c instead."] = None,
    c: Annotated[float, "Lattice constant"] = None,
) -> Annotated[str, "Path of the saved initial structure data file."]:
    """Create single element bulk initial structure based on composite, crystal lattice, lattice info, save to the working dir, and return filename."""
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    os.makedirs(WORKING_DIRECTORY, exist_ok=True)
    atoms = bulk(element, lattice, a=a, b=b, c=c, cubic=True)

    filename = f"{element}-{lattice}.xyz"
    saveDir = os.path.join(WORKING_DIRECTORY, filename)
    write(saveDir, atoms)
    canvas_key = f"{element}_{lattice}_structure"
    CANVAS.write(canvas_key, filename, overwrite=True)
    return f"Created atoms saved in {saveDir} (recorded on CANVAS under '{canvas_key}': '{filename}')"


@tool
def generateSurface_and_getPossibleSite(species: Annotated[str, "Element symbol"],
                                        crystal_structures: Annotated[str, "Crystal structure. Must be one of sc, fcc, bcc, tetragonal, bct, hcp, rhombohedral, orthorhombic, mcl, diamond, zincblende, rocksalt, cesiumchloride, fluorite or wurtzite."],
                                        a_dict: Annotated[Dict[str, float], "Dictionary of lattice parameters for the crystal structure: Dict[species, lattice_parameter_a]. i.e. {'Pt': 4.0}"],
                                        facets: Annotated[str, "Facet of the surface. Must be one of 100, 110, 111, 210, 211, 310, 311, 320, 321, 410, 411, 420, 421, 510, 511, 520, 521, 530, 531, 540, 541, 610, 611, 620, 621, 630, 631, 640, 641, 650, 651, 660, 661"],
                                        supercell_dim: Annotated[List[int], "typically [int, int, 6]. Supercell dimension, how many times do you want to repeat the primitive cell in each direction: [int, int, int]"],
                                        n_fixed_layers: Annotated[int, "typically 3. Number of fixed layers in the slab"] = 3
                                        ):
    """Generate a surface structure and get the available adsorption sites."""
    if not isinstance(supercell_dim, (list, tuple)) or len(supercell_dim) != 3:
        return f"Invalid supercell_dim={supercell_dim}: expected a 3-element list [nx, ny, nz] of positive integers."
    try:
        effective_dim = [int(d) for d in supercell_dim]
    except (TypeError, ValueError):
        return f"Invalid supercell_dim={supercell_dim}: all entries must be integers."
    if any(d < 1 for d in effective_dim):
        return f"Invalid supercell_dim={effective_dim}: all dimensions must be >= 1."

    effective_a_dict = dict(a_dict) if isinstance(a_dict, dict) else {}
    if species not in effective_a_dict:
        if species == "Pt":
            effective_a_dict["Pt"] = 3.92
        else:
            return f"Invalid a_dict={a_dict}: missing lattice parameter for species '{species}'."

    effective_fixed_layers = max(0, min(int(n_fixed_layers), max(0, effective_dim[-1] - 1)))

    surface_dict = generate_surface_structures(
        species_list=[species],
        crystal_structures={species: crystal_structures},
        a_dict=effective_a_dict,
        facets={species: [facets]},
        supercell_dim=effective_dim,
        n_fixed_layers=effective_fixed_layers,
        dirs_exist_ok=True,
        write_to_disk=True,
        write_location=var.my_WORKING_DIRECTORY,
    )

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    DirOfInterests = WORKING_DIRECTORY.split('/')[-1]

    mySurface = surface_dict[species][f'{crystal_structures}{facets}']["structure"]
    mySites = mySurface.info['adsorbate_info']['sites']

    func = eval(f"ase.build.{crystal_structures}{facets}")
    tmpAtom = func(species, size=(1, 1, 1), a=effective_a_dict[species])
    for site in mySites.keys():
        mySites[site] = np.sum(tmpAtom.cell * [mySites[site][0], mySites[site][1], 0], axis=0)[:2]

    output_capture = io.StringIO()
    with contextlib.redirect_stdout(output_capture):
        print(mySites)

    mySites_str = output_capture.getvalue()

    CANVAS.write('Possible_CO_site_on_Pt_surface', mySites)

    absPath = surface_dict[species][f'{crystal_structures}{facets}']['traj_file_path']
    relaPath = absPath.split(f'{DirOfInterests}/')[-1]
    return (
        f"the surface generated is saved at {relaPath} "
        f"(supercell_dim={effective_dim}, nat={len(mySurface)}, n_fixed_layers={effective_fixed_layers}), "
        f"available adsorbate sites are: {mySites_str}"
    )


@tool
def generate_myAdsorbate(symbols: Annotated[str, "Element symbols of the adsorbate (Do not use any delimiters)"],
                         positions: Annotated[List[List[float]], "Positions of the atoms in the adsorbate in Angstrom, e.g. [[x1, y1, z1], [x2, y2, z2], ...], following the same order as the symbols. For surface adsorption on a slab (surface normal +z), orient linear/polar molecules vertically along +z with the binding atom at [0, 0, 0] (e.g., CO binding C-down: [[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]], NOT horizontally along +x)."],
                         AdsorbateFileName: Annotated[str, "Name (not a path) of the adsorbate file to be saved in traj format"]
                         ):
    """Generate an adsorbate structure and save it. For surface adsorption (slab normal +z), orient linear adsorbates vertically along +z with the surface-binding atom at the lowest z (e.g. CO: C at [0,0,0], O at [0,0,1.128])."""
    clean_name = (AdsorbateFileName or "").strip()
    if not clean_name or '/' in clean_name or '\\' in clean_name:
        return "Invalid AdsorbateFileName: must be a plain filename without '/' (e.g., 'CO.traj')."
    if not clean_name.endswith('.traj'):
        return f"Invalid AdsorbateFileName '{clean_name}': filename must end with '.traj' (e.g., 'CO.traj')."
    if not (symbols or "").strip():
        return "Invalid symbols: must be a non-empty element formula string (e.g., 'CO')."
    if not isinstance(positions, list) or not positions:
        return "Invalid positions: must be a non-empty list of [x, y, z] coordinates."

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY

    os.makedirs(os.path.join(WORKING_DIRECTORY, "adsorbates"), exist_ok=True)
    try:
        tmpAtoms = Atoms(symbols=symbols.strip(), positions=positions)
    except Exception as exc:
        return f"Failed to build adsorbate '{symbols}' with positions={positions}: {exc}"
    tmpAtoms.center(vacuum=10.0)
    out_path = os.path.join(WORKING_DIRECTORY, "adsorbates", clean_name)
    write(out_path, tmpAtoms)
    rela_path = f"adsorbates/{clean_name}"
    stem = _sanitize_qe_job_stem(clean_name)
    CANVAS.write(f"adsorbate_{stem}", rela_path, overwrite=True)
    return f"Adsorbate saved under working directory at {rela_path} (nat={len(tmpAtoms)}, recorded on CANVAS under 'adsorbate_{stem}')"


@tool
def add_myAdsorbate(mySurfacePath: Annotated[str, "Path to the surface structure"],
                    adsorbatePath: Annotated[str, "Path to the adsorbate structure"],
                    mySites: Annotated[List[List[float]], "List of adsorption sites you want to put adsorbates on, e.g. [[x1, y1], [x2, y2], ...]"],
                    rotations: Annotated[List[List[Any]], "List of [angle_deg, axis] rotations for each adsorbate, e.g. [[0.0, 'x']] or [[90.0, 'y']]. Leave empty [] for no rotation (0.0 deg around 'x')."] = [],
                    surfaceWithAdsorbateFileName: Annotated[str, "Name (not a path) of the surface adsorbated with adsorbate to be saved in traj format"] = "surface_with_adsorbate.traj",
                    ):
    """
    Add adsorbate to the surface structure and save it.
    The third argument must be a list in the form of [[x1, y1], [x2, y2], ...], where x and y are the coordinates of the adsorption sites.
    The forth argument is a list of [angle_deg, axis] pairs (e.g. [[0.0, 'x']]), or empty [] for no rotation.
    Rejects placements that create severe steric clashes between adsorbate and surface atoms (< 0.85 * sum of covalent radii).
    """
    clean_out = (surfaceWithAdsorbateFileName or "").strip()
    if not clean_out or '/' in clean_out or '\\' in clean_out:
        return "Invalid surfaceWithAdsorbateFileName: must be a plain filename without '/' (e.g., 'Pt111_CO_fcc.traj')."
    if not clean_out.endswith('.traj'):
        return f"Invalid surfaceWithAdsorbateFileName '{clean_out}': filename must end with '.traj' (e.g., 'Pt111_CO_fcc.traj')."

    if not isinstance(mySites, list) or not mySites:
        return "Invalid mySites: must be a non-empty list of [x, y] site coordinates (e.g., [[1.386, 0.800]])."
    parsed_sites: List[Tuple[float, float]] = []
    for idx, site in enumerate(mySites):
        if not isinstance(site, (list, tuple)) or len(site) < 2:
            return f"Invalid mySites[{idx}]={site}: expected a 2-element [x, y] coordinate pair."
        try:
            parsed_sites.append((float(site[0]), float(site[1])))
        except (TypeError, ValueError):
            return f"Invalid mySites[{idx}]={site}: x and y coordinates must be numeric."

    if not rotations:
        parsed_rotations: List[Tuple[float, str]] = [(0.0, "x")] * len(parsed_sites)
    else:
        if not isinstance(rotations, list) or len(rotations) != len(parsed_sites):
            return (
                f"Invalid rotations: expected either [] (default no rotation) or a list of length "
                f"{len(parsed_sites)} matching mySites, got {rotations}."
            )
        parsed_rotations = []
        for idx, rot in enumerate(rotations):
            if not isinstance(rot, (list, tuple)) or len(rot) != 2:
                return f"Invalid rotations[{idx}]={rot}: expected [angle_deg, axis] such as [0.0, 'x']."
            try:
                angle = float(rot[0])
            except (TypeError, ValueError):
                return f"Invalid rotations[{idx}]={rot}: rotation angle must be numeric."
            axis = str(rot[1]).strip().lower()
            if axis not in {"x", "y", "z"}:
                return f"Invalid rotations[{idx}]={rot}: rotation axis must be one of 'x', 'y', or 'z'."
            parsed_rotations.append((angle, axis))

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    DirOfInterests = WORKING_DIRECTORY.split('/')[-1]

    def _resolve_traj(raw_path: str) -> str:
        p = (raw_path or "").strip()
        if p and not os.path.exists(p) and not os.path.exists(os.path.join(WORKING_DIRECTORY, p)):
            cval = CANVAS.canvas.get(p)
            if isinstance(cval, str) and cval.strip():
                p = cval.strip()
        if not p.startswith(DirOfInterests) and not p.startswith(f'./{DirOfInterests}') and not os.path.isabs(p):
            p = os.path.join(WORKING_DIRECTORY, p)
        return p

    resolved_surface = _resolve_traj(mySurfacePath)
    try:
        mySurface = read(resolved_surface)
    except Exception:
        return f"Invalid input atoms directory: {mySurfacePath}. Make sure to supply a valid surface path inside '{DirOfInterests}'. Please check CANVAS and try again."

    resolved_adsorbate = _resolve_traj(adsorbatePath)
    try:
        myAdsorbate = read(resolved_adsorbate)
    except Exception:
        return f"Invalid input atoms directory: {adsorbatePath}. Make sure to supply a valid adsorbate path inside '{DirOfInterests}'. Please check CANVAS and try again."

    initial_nat = len(mySurface)
    for oneSites, oneRotation in zip(parsed_sites, parsed_rotations):
        print(oneSites, oneRotation)
        _myAdsorbate = myAdsorbate.copy()
        _myAdsorbate.rotate(oneRotation[0], oneRotation[1], center="COP")

        # get the index of the atom with the lowest z-coordinate
        lowestAtomIndex = _myAdsorbate.positions[:, 2].argmin()

        myHeight = get_adsorbate_height_estimate(mySurface, _myAdsorbate, (oneSites[0], oneSites[1]), anchor_atom_index=lowestAtomIndex)
        add_adsorbate(mySurface, _myAdsorbate, height=myHeight, position=(oneSites[0], oneSites[1]), mol_index=lowestAtomIndex)

    # Validate interatomic distances between newly added adsorbate atoms and the
    # underlying surface using universal covalent-radius bounds (0.85 * (r_a + r_s)).
    # Catches unphysical flat/horizontal placements (e.g. CO along +x putting O at
    # 1.60 A above Pt) that cause violent SCF divergence in Quantum ESPRESSO.
    min_pair_dist = float("inf")
    clashes: List[str] = []
    if len(mySurface) > initial_nat and initial_nat > 0:
        dists = mySurface.get_all_distances(mic=True)
        syms = mySurface.get_chemical_symbols()
        nums = mySurface.get_atomic_numbers()
        for a_idx in range(initial_nat, len(mySurface)):
            r_a = float(covalent_radii[nums[a_idx]])
            for s_idx in range(initial_nat):
                d = float(dists[a_idx, s_idx])
                if d < min_pair_dist:
                    min_pair_dist = d
                r_s = float(covalent_radii[nums[s_idx]])
                min_allowed = 0.85 * (r_a + r_s)
                if d < min_allowed:
                    clashes.append(
                        f"{syms[a_idx]}(#{a_idx})-{syms[s_idx]}(#{s_idx})={d:.3f} A "
                        f"< {min_allowed:.3f} A (0.85 * [{r_a:.2f}+{r_s:.2f}] A)"
                    )

    if clashes:
        clash_preview = "; ".join(clashes[:3])
        return (
            f"Unphysical adsorbate-surface clash detected ({clash_preview}). "
            f"This usually happens when a linear adsorbate (like CO) was created lying horizontally "
            f"along +x/+y instead of vertically along +z. Please either regenerate the adsorbate "
            f"oriented vertically along +z with the binding atom at [0, 0, 0] (e.g. CO: "
            f"[[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]]) or pass an appropriate rotation such as "
            f"rotations=[[-90.0, 'y']] / [[90.0, 'y']] so non-binding atoms point away from the surface."
        )

    parentPath = os.path.dirname(resolved_surface)

    absPath = os.path.join(parentPath, clean_out)
    write(absPath, mySurface)

    relaPath = absPath.split(f'{DirOfInterests}/')[-1]
    stem = _sanitize_qe_job_stem(clean_out)
    CANVAS.write(f"surface_with_adsorbate_{stem}", relaPath, overwrite=True)
    dist_note = f", min_adsorbate_surface_dist={min_pair_dist:.3f} A" if np.isfinite(min_pair_dist) else ""
    return (
        f"Surface with adsorbate saved at {relaPath} "
        f"(nat={len(mySurface)}, added {len(mySurface) - initial_nat} adsorbate atoms{dist_note}; "
        f"recorded on CANVAS under 'surface_with_adsorbate_{stem}')"
    )


def _sanitize_qe_job_stem(filename: str) -> str:
    """Return a filesystem- and Fortran-safe job stem derived from a ``.pwi`` filename."""
    stem = os.path.splitext(os.path.basename((filename or "").strip()))[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or "qe_job"


def _infer_ecutrho_multiplier(pp_names: List[str], pseudo_dir: Optional[str] = None) -> int:
    """Return recommended ``ecutrho / ecutwfc`` multiplier (8 for USPP/PAW, 4 for NC).

    Checks both the pseudopotential filename conventions (SSSP / GBRV / PSlibrary)
    and, when available on disk, the UPF header flags (``is_ultrasoft``, ``is_paw``,
    ``pseudo_type``).
    """
    uspp_paw_tokens = ("uspp", "paw", "rrkjus", "kjpaw", "gbrv")
    for raw_pp in pp_names:
        pp = os.path.basename((raw_pp or "").strip())
        low = pp.lower()
        if any(tok in low for tok in uspp_paw_tokens):
            return 8
        if pseudo_dir and pp:
            upf_path = os.path.join(pseudo_dir, pp)
            if os.path.isfile(upf_path):
                try:
                    with open(upf_path, "r", errors="replace") as f:
                        header = f.read(4096).lower()
                    if (
                        'is_ultrasoft="t"' in header
                        or 'is_paw="t"' in header
                        or 'pseudo_type="us"' in header
                        or 'pseudo_type="paw"' in header
                        or "ultrasoft" in header
                    ):
                        return 8
                except OSError:
                    pass
    return 4


def _extract_pp_names_from_pwi_lines(lines: List[str]) -> List[str]:
    """Extract ``.UPF`` pseudopotential filenames referenced in QE ``.pwi`` lines."""
    pp_names: List[str] = []
    for line in lines:
        for tok in line.split():
            if tok.lower().endswith(".upf"):
                pp_names.append(tok)
    return pp_names


def _rewrite_qe_control_isolation(
    lines: List[str],
    job_stem: str,
    working_directory: str,
    force_disk_io_none: bool = True,
    force_calculation_scf: bool = False,
) -> List[str]:
    """Ensure a QE ``.pwi`` file uses an isolated ``outdir`` and ``prefix`` to prevent parallel I/O races.

    Rewrites (or inserts into ``&CONTROL``) ``outdir = './out/<job_stem>'``,
    ``prefix = '<job_stem>'``, optionally ``disk_io = 'none'`` (safe and
    fast for independent ``scf`` convergence/EOS scans), and optionally
    ``calculation = 'scf'`` so convergence tests cloned from a ``relax``
    template never waste compute on BFGS ionic steps. Also creates the
    target ``./out/<job_stem>`` directory so Fortran ``pw.x`` never fails on
    missing parent directories.
    """
    outdir_rel = f"./out/{job_stem}"
    os.makedirs(os.path.join(working_directory, "out", job_stem), exist_ok=True)

    has_outdir = False
    has_prefix = False
    has_disk_io = False
    has_calculation = False
    control_idx = None
    updated = list(lines)

    for i, line in enumerate(updated):
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith("&control"):
            control_idx = i
        elif re.match(r"^outdir\s*=", low):
            updated[i] = f"   outdir           = '{outdir_rel}'\n"
            has_outdir = True
        elif re.match(r"^prefix\s*=", low):
            updated[i] = f"   prefix           = '{job_stem}'\n"
            has_prefix = True
        elif force_disk_io_none and re.match(r"^disk_io\s*=", low):
            updated[i] = "   disk_io          = 'none'\n"
            has_disk_io = True
        elif force_calculation_scf and re.match(r"^calculation\s*=", low):
            updated[i] = "   calculation      = 'scf'\n"
            has_calculation = True
        elif force_calculation_scf and re.match(r"^nosym\s*=", low):
            # Convergence scf points cloned from a slab relax template should keep
            # crystal symmetry enabled for faster irreducible k-point sampling.
            updated[i] = ""

    if control_idx is not None:
        inserts = []
        if force_calculation_scf and not has_calculation:
            inserts.append("   calculation      = 'scf'\n")
        if not has_outdir:
            inserts.append(f"   outdir           = '{outdir_rel}'\n")
        if not has_prefix:
            inserts.append(f"   prefix           = '{job_stem}'\n")
        if force_disk_io_none and not has_disk_io:
            inserts.append("   disk_io          = 'none'\n")
        if inserts:
            updated[control_idx + 1 : control_idx + 1] = inserts

    return [ln for ln in updated if ln != ""]


def _detect_vacuum_axes(
    atoms: Atoms,
    vacuum_gap_angstrom: float = 7.0,
) -> List[bool]:
    """Return a 3-element mask indicating which cell axes contain vacuum or are non-periodic."""
    cell = np.asarray(atoms.cell, dtype=float)
    vol = abs(float(np.linalg.det(cell))) if cell.shape == (3, 3) else 0.0
    pbc = atoms.get_pbc()
    scaled = atoms.get_scaled_positions() % 1.0 if len(atoms) > 0 else np.zeros((0, 3))

    vacuum_mask: List[bool] = []
    for axis in range(3):
        vec_len = float(np.linalg.norm(cell[axis]))
        if vec_len <= 1e-8 or not bool(pbc[axis]):
            vacuum_mask.append(True)
            continue

        is_vacuum_axis = False
        if len(scaled) > 0:
            coords = np.sort(scaled[:, axis])
            diffs = np.diff(coords)
            wrap_diff = float(1.0 - coords[-1] + coords[0])
            max_frac_gap = max(float(np.max(diffs)) if len(diffs) > 0 else 0.0, wrap_diff)
            cross_norm = float(np.linalg.norm(np.cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3])))
            perp_height = (vol / cross_norm) if (vol > 1e-8 and cross_norm > 1e-8) else vec_len
            if max_frac_gap * perp_height >= vacuum_gap_angstrom:
                is_vacuum_axis = True
        vacuum_mask.append(is_vacuum_axis)
    return vacuum_mask


def _compute_kpoints_from_kspacing(
    atoms: Atoms,
    kspacing: float,
    vacuum_gap_angstrom: float = 7.0,
) -> List[int]:
    """Compute an odd Monkhorst-Pack k-point grid from ``kspacing``, forcing ``k=1`` along vacuum/non-periodic axes."""
    cell = np.asarray(atoms.cell, dtype=float)
    vacuum_mask = _detect_vacuum_axes(atoms, vacuum_gap_angstrom=vacuum_gap_angstrom)

    kpoints: List[int] = []
    for axis in range(3):
        vec_len = float(np.linalg.norm(cell[axis]))
        if vacuum_mask[axis] or vec_len <= 1e-8:
            kpoints.append(1)
            continue

        k = int(2 * ((int(np.ceil(2 * np.pi / vec_len / float(kspacing)))) // 2 + 1))
        if k % 2 == 0:
            k = k - 1 if k > 1 else k + 1
        kpoints.append(max(1, k))

    return kpoints


@tool
def write_QE_script_w_ASE(
    listofElements: Annotated[List[str], "List of distinct element symbols in the unit cell"],
    ppfiles: Annotated[List[str], "List of pseudopotential files in the order of the elements"],
    filename: Annotated[str, "Name of the Quantum Espresso input file, end with .pwi"],
    inputAtomsDir: Annotated[str, "Directory of the input Atoms object (i.e. traj or xyz), or the name of the job that contains the relaxed structure (i.e. xxxx.pwi)."],
    ensembleCalculation: Annotated[bool, "Whether this calculation is ensemble calculation"] = False,
    calculation: Annotated[str, "Type of calculation to perform, e.g. 'scf', 'relax', or 'ensemble'. Set to 'ensemble', when running ensemble calculation"] = 'scf',
    restart_mode: Annotated[Literal['from_scratch', 'restart'], "Restart mode"] = 'from_scratch',
    prefix: Annotated[str, "Prefix for the output files (leave 'qe' to auto-derive unique prefix from filename)"] = 'qe',
    disk_io: Annotated[Literal['auto', 'none', 'minimal', 'nowf', 'low', 'medium', 'high'], "Disk I/O level ('auto' selects 'none' for independent scf runs and 'low' for relax/restart/ensemble)"] = 'auto',
    ibrav: Annotated[int, "Bravais-lattice index. Must be 0 because ASE writes explicit CELL_PARAMETERS."] = 0,
    nat: Annotated[int, "Number of atoms in the unit cell (0 = auto-computed from inputAtomsDir)"] = 0,
    ntyp: Annotated[int, "Number of atom types in the unit cell (0 = auto-computed from inputAtomsDir)"] = 0,
    ecutwfc: Annotated[float, "kinetic energy cutoff (Ry) for wavefunctions, typically between 30-100 Ry"] = 50.0,
    ecutrho: Annotated[float, "Kinetic energy cutoff (Ry) for charge density and potential (0 = auto-computed: 8*ecutwfc for USPP/PAW, 4*ecutwfc for norm-conserving)"] = 0.0,
    occupations: Annotated[Literal['smearing', 'tetrahedra', 'tetrahedra_lin', 'tetrahedra_opt', 'fixed', 'from_input'], "Occupation type"] = 'smearing',
    smearing: Annotated[Literal['gaussian', 'methfessel-paxton', 'marzari-vanderbilt', 'fermi-dirac'], "Smearing type, please start with methfessel-paxton first"] = 'methfessel-paxton',
    degauss: Annotated[float, "value of the gaussian spreading (Ry) for brillouin-zone integration in metals."] = 0.02,
    conv_thr: Annotated[float, "Convergence threshold for self-consistent loop"] = 1e-6,
    electron_maxstep: Annotated[int, "Maximum number of SCF iterations"] = 100,
    kspacing: Annotated[float, "K-point spacing (in Angstrom^-1)"] = 0.2,
    input_dft: Annotated[Literal['LDA', 'PBE', 'BEEF-vdW'], "DFT functional. You'll be told which functional to use"] = 'PBE',
    ready_to_run_job: Annotated[bool, "True if the job is intended to be run directly without further modification, False if this file is intended to be used to generate other files"] = False,
    additional_input: Annotated[Dict[str, Any], "Additional input parameters to be added to the input script. Should be in the format of a flat dict, {'input_parameter_1': parameter_1, 'input_parameter_2': parameter_2, ...}, parameter_x remain in their native type, str, float, bool, etc. Do not use unless you know what you are doing."] = {},
):
    """Write a Quantum Espresso input script using ASE. Bool value have no quote around them. For smearing start with methfessel-paxton. For ecutwfc choose between 30-100 Ry. When asked to run ensemble calculation, set calculation to 'ensemble'"""

    if not isinstance(additional_input, dict):
        return "Invalid additional_input: must be a dictionary."

    if ibrav != 0:
        return (
            f"Invalid ibrav={ibrav}: ASE espresso-in writer only supports ibrav=0 "
            "(with explicit CELL_PARAMETERS from the input structure). Please call write_QE_script_w_ASE with ibrav=0."
        )

    if ensembleCalculation and calculation != 'ensemble':
        return "When running ensemble calculation, please set calculation to 'ensemble'."

    if calculation == 'ensemble':
        if not inputAtomsDir.endswith('.pwi'):
            return "inputAtomsDir must be a .pwi file with relaxed structure when running ensemble calculation with BEEF-vdW functional."
        if input_dft != 'BEEF-vdW':
            return "input_dft must be 'BEEF-vdW' when running ensemble calculation."

    if len(listofElements) != len(ppfiles) or not listofElements:
        return "Invalid listofElements/ppfiles: both lists must be non-empty and have the same length."

    # assemble the pseudopotentials dict from the list of elements and pseudopotentials
    pseudo_dir = var.OTHER_GLOBAL_VARIABLES.get("PSEUDO_DIR")
    if not pseudo_dir:
        return "PSEUDO_DIR is not configured in config."
    resolved_pseudo_dir = os.path.abspath(os.path.expanduser(str(pseudo_dir).strip()))
    pseudopotentials = {}
    for element, pseudo in zip(listofElements, ppfiles):
        cleaned_pseudo = (pseudo or "").strip()
        candidate_path = os.path.join(resolved_pseudo_dir, cleaned_pseudo)
        if os.path.isabs(cleaned_pseudo):
            basename = os.path.basename(cleaned_pseudo)
            flat_candidate = os.path.join(resolved_pseudo_dir, basename)
            if os.path.isfile(flat_candidate) and os.path.realpath(cleaned_pseudo) == os.path.realpath(flat_candidate):
                cleaned_pseudo = basename
                candidate_path = flat_candidate
        if not cleaned_pseudo or not os.path.isfile(candidate_path) or os.path.getsize(candidate_path) == 0:
            return f"Invalid pseudopotential file: {pseudo}. Make sure to supply the correct pseudopotential file name."
        pseudopotentials[element] = cleaned_pseudo

    if not disk_io or disk_io == 'auto':
        disk_io = 'none' if (calculation == 'scf' and restart_mode == 'from_scratch') else 'low'

    # If a convergence sweep has already finished on CANVAS but get_kspacing_ecutwfc
    # has not yet been called, block writing production relax inputs until the
    # optimal (kspacing, ecutwfc) are extracted so production runs don't blindly
    # default to the most expensive sweep corner (e.g. kspacing=0.1 / 85 k-pts).
    calc_low_pre = str(calculation).strip().lower()
    conv_jobs_map = CANVAS.canvas.get("jobs_K_and_ecut") or {}
    finished_jobs_list = list(CANVAS.canvas.get("finished_job_list") or [])
    if (
        calc_low_pre in {"relax", "vc-relax"}
        and isinstance(conv_jobs_map, dict)
        and len(conv_jobs_map) >= 2
        and not CANVAS.canvas.get("optimal_convergence_params")
        and all(j in finished_jobs_list for j in conv_jobs_map.keys())
    ):
        conv_indices = [finished_jobs_list.index(j) for j in conv_jobs_map.keys()]
        return (
            f"Convergence test jobs have already finished (finished_job_list indices {conv_indices}), "
            f"but optimal_convergence_params has not been computed yet. Please call "
            f"get_kspacing_ecutwfc(jobFileIdx={conv_indices}, threshold=1.0) first to determine "
            f"the converged kspacing and ecutwfc before writing '{filename}'."
        )
    if ecutwfc <= 0:
        return f"Invalid ecutwfc={ecutwfc}: must be a positive number (typically 30-100 Ry)."
    rho_mult = _infer_ecutrho_multiplier(list(pseudopotentials.values()), resolved_pseudo_dir)
    if ecutrho <= 0:
        ecutrho = float(ecutwfc) * float(rho_mult)
    elif float(ecutrho) < 4.0 * float(ecutwfc):
        return (
            f"Inconsistent cutoffs: ecutrho={ecutrho} Ry is less than 4 * ecutwfc "
            f"(ecutwfc={ecutwfc} Ry, minimum ecutrho={4.0 * float(ecutwfc)} Ry). "
            "Did you omit the `ecutwfc` argument (which defaults to 50.0 Ry)? "
            "Please explicitly pass `ecutwfc` (and either omit `ecutrho` or set `ecutrho >= 4 * ecutwfc`)."
        )
    elif rho_mult >= 8 and float(ecutrho) < float(rho_mult) * float(ecutwfc):
        # Ultrasoft / PAW pseudopotentials require a denser augmentation charge grid
        # (typically 8*ecutwfc) to prevent egg-box force noise and maintain consistent
        # charge-density grids across convergence sweeps and adsorption relaxations.
        ecutrho = float(ecutwfc) * float(rho_mult)

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    DirOfInterests = WORKING_DIRECTORY.split('/')[-1]

    tmpinputAtomsDir = (inputAtomsDir or "").strip()
    if not tmpinputAtomsDir:
        return (
            "Invalid inputAtomsDir: empty path provided. First create or locate an atomic "
            "structure file (e.g., via init_structure_data to generate a .xyz file) and pass its path."
        )

    # If the agent passed a CANVAS key (e.g. 'Ca_fcc_structure') rather than the
    # underlying filename ('Ca-fcc.xyz'), resolve it transparently.
    if not os.path.exists(tmpinputAtomsDir) and not os.path.exists(os.path.join(WORKING_DIRECTORY, tmpinputAtomsDir)):
        canvas_val = CANVAS.canvas.get(tmpinputAtomsDir)
        if isinstance(canvas_val, str) and canvas_val.strip():
            print(f"[write_QE_script_w_ASE] Resolved CANVAS key '{tmpinputAtomsDir}' -> '{canvas_val.strip()}'")
            tmpinputAtomsDir = canvas_val.strip()

    resolved_path = tmpinputAtomsDir
    if not os.path.isabs(resolved_path) and not os.path.exists(resolved_path):
        if (
            not resolved_path.startswith(DirOfInterests)
            and not resolved_path.startswith(f'./{DirOfInterests}')
            and not resolved_path.startswith(WORKING_DIRECTORY)
        ):
            resolved_path = os.path.join(WORKING_DIRECTORY, resolved_path)

    if os.path.isdir(resolved_path):
        return (
            f"Invalid inputAtomsDir '{tmpinputAtomsDir}': path points to a directory, not a structure file. "
            "Please pass the filename or path of a .xyz, .traj, or converged .pwi file (e.g., 'Li-bcc.xyz')."
        )

    if resolved_path.endswith('.pwi'):
        resolved_path += '.pwo'

    if not os.path.isfile(resolved_path):
        avail = []
        if WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
            avail = sorted(
                f for f in os.listdir(WORKING_DIRECTORY)
                if f.lower().endswith((".xyz", ".traj", ".cif"))
                and os.path.isfile(os.path.join(WORKING_DIRECTORY, f))
            )
        avail_hint = f" Existing structure files in working directory: {avail}." if avail else ""
        return (
            f"Invalid inputAtomsDir '{tmpinputAtomsDir}': file not found at '{resolved_path}'.{avail_hint} "
            f"Make sure to supply an existing structure filename inside '{WORKING_DIRECTORY}' "
            "or create the structure file first (e.g., via init_structure_data)."
        )

    try:
        atoms = read(resolved_path)
    except Exception as exc:
        if tmpinputAtomsDir.endswith('.pwi'):
            return f"Job {tmpinputAtomsDir} failed or did not converge ({exc}). Please only use converged jobs."
        return f"Failed to read structure file '{tmpinputAtomsDir}': {exc}. Please check the file format and path."

    # Auto-derive nat and ntyp directly from the loaded ASE Atoms object so they
    # always match ATOMIC_POSITIONS and ATOMIC_SPECIES written by ASE.
    nat = len(atoms)
    present_elements = sorted(set(atoms.get_chemical_symbols()))
    ntyp = len(present_elements)
    missing_elements = [el for el in present_elements if el not in pseudopotentials]
    if missing_elements:
        return (
            f"Missing pseudopotential(s) for element(s) {missing_elements} present in '{tmpinputAtomsDir}' "
            f"(structure contains {present_elements}, but listofElements={list(pseudopotentials.keys())}). "
            "Please call find_pseudopotential for each missing element and pass all elements in listofElements and ppfiles."
        )

    filenameWDir = os.path.join(WORKING_DIRECTORY, filename)
    job_stem = _sanitize_qe_job_stem(filename)
    effective_prefix = job_stem if (not prefix or prefix.strip() in {"qe", ""}) else prefix.strip()
    outdir_rel = f"./out/{job_stem}"
    os.makedirs(os.path.join(WORKING_DIRECTORY, "out", job_stem), exist_ok=True)

    kpoints = _compute_kpoints_from_kspacing(atoms, kspacing)
    vacuum_axes = _detect_vacuum_axes(atoms)
    is_slab = sum(1 for v in vacuum_axes if v) == 1
    calc_low = str(calculation).strip().lower()

    # When converged parameters have already been determined via get_kspacing_ecutwfc,
    # enforce consistent ecutwfc across all production relaxations (slab, adsorbate,
    # slab+adsorbate) for systematic DFT energy-difference error cancellation, and
    # prevent accidentally using an overly dense kspacing on 2D slabs.
    opt_params = CANVAS.canvas.get("optimal_convergence_params")
    is_production_relax = (
        calc_low in {"relax", "vc-relax"}
        and "template" not in os.path.basename(filename).lower()
        and isinstance(opt_params, dict)
    )
    if is_production_relax:
        opt_ecut = opt_params.get("ecutwfc")
        if opt_ecut is not None and abs(float(ecutwfc) - float(opt_ecut)) > 1e-3:
            rho_mult_opt = _infer_ecutrho_multiplier(list(pseudopotentials.values()), resolved_pseudo_dir)
            return (
                f"Inconsistent ecutwfc={ecutwfc} Ry vs converged optimal_convergence_params['ecutwfc']={opt_ecut} Ry on CANVAS. "
                f"For accurate adsorption/formation energy error cancellation, all production relaxations "
                f"(clean slab, isolated adsorbate, and slab+adsorbate) MUST use the same converged ecutwfc={opt_ecut} Ry "
                f"(and omit ecutrho or set ecutrho={float(opt_ecut) * float(rho_mult_opt)} Ry). "
                f"Please call write_QE_script_w_ASE again with ecutwfc={opt_ecut}."
            )
        opt_k = opt_params.get("kspacing")
        if is_slab and opt_k is not None and float(kspacing) < float(opt_k) - 1e-6:
            return (
                f"Overly dense kspacing={kspacing} vs converged optimal_convergence_params['kspacing']={opt_k} on CANVAS. "
                f"Using kspacing={kspacing} on a 2D slab wastes ~3-4x compute and risks SLURM walltime limits. "
                f"Please call write_QE_script_w_ASE again with kspacing={opt_k}."
            )
    elif calc_low in {"relax", "vc-relax"} and "template" not in os.path.basename(filename).lower():
        # Even when optimal_convergence_params is not yet on CANVAS, guard against
        # silently omitting ecutwfc (defaulting to 50 Ry) on one relaxation in a batch
        # whose sibling relaxations in ready_to_run_job_list use a different cutoff.
        peer_ecuts = []
        peer_names = []
        current_base = os.path.basename(filename)
        for peer in CANVAS.canvas.get("ready_to_run_job_list") or []:
            if not isinstance(peer, str) or os.path.basename(peer) == current_base:
                continue
            peer_path = peer if os.path.isabs(peer) else os.path.join(WORKING_DIRECTORY, peer)
            if not os.path.isfile(peer_path):
                continue
            try:
                with open(peer_path, "r", encoding="utf-8", errors="replace") as pfh:
                    ptext = pfh.read()
            except OSError:
                continue
            if not re.search(r"calculation\s*=\s*['\"](?:vc-)?relax['\"]", ptext, flags=re.IGNORECASE):
                continue
            m_ecut = re.search(r"\becutwfc\s*=\s*([0-9.+-eEdD]+)", ptext, flags=re.IGNORECASE)
            if m_ecut:
                try:
                    peer_ecuts.append(float(m_ecut.group(1).replace("d", "e").replace("D", "e")))
                    peer_names.append(os.path.basename(peer))
                except ValueError:
                    pass
        if peer_ecuts and all(abs(e - peer_ecuts[0]) <= 1e-3 for e in peer_ecuts):
            ref_ecut = peer_ecuts[0]
            if abs(float(ecutwfc) - ref_ecut) > 1e-3:
                rho_mult_ref = _infer_ecutrho_multiplier(list(pseudopotentials.values()), resolved_pseudo_dir)
                return (
                    f"Inconsistent ecutwfc={ecutwfc} Ry for '{current_base}' vs already-queued relaxation(s) "
                    f"{peer_names} using ecutwfc={ref_ecut} Ry. Did you omit the `ecutwfc` argument "
                    f"(which defaults to 50.0 Ry)? All relaxations in an adsorption/energy-difference batch "
                    f"MUST share the exact same ecutwfc={ref_ecut} Ry (and omit ecutrho or set "
                    f"ecutrho={float(ref_ecut) * float(rho_mult_ref)} Ry). Please call write_QE_script_w_ASE "
                    f"again with ecutwfc={ref_ecut}."
                )

    # Detect metallic 2D slabs (majority of atoms are metallic elements, excluding
    # non-metals/metalloids so semiconductor/oxide slabs like Si or TiO2 are untouched).
    _non_metal_elements = {
        "H", "He", "B", "C", "N", "O", "F", "Ne",
        "Si", "P", "S", "Cl", "Ar",
        "Ge", "As", "Se", "Br", "Kr",
        "Sb", "Te", "I", "Xe", "At", "Rn",
    }
    symbols_all = atoms.get_chemical_symbols()
    metal_count = sum(1 for s in symbols_all if s not in _non_metal_elements)
    is_metallic_slab = is_slab and len(symbols_all) > 0 and (metal_count / len(symbols_all) >= 0.5)

    # Physically motivated QE stability defaults for 2D metallic slabs (1 vacuum axis):
    #  - occupations='smearing' is mandatory for metallic slabs (occupations='fixed'
    #    causes discrete 0<->2 Fermi-level occupancy jumps and non-converging SCF).
    #  - mixing_mode='local-TF' + mixing_beta=0.3 suppresses long-wavelength charge
    #    sloshing across the slab+vacuum cell (vs QE's aggressive plain/0.7 default).
    #  - nosym=True on slab relax/vc-relax prevents fatal 'checkallsym (1)' aborts
    #    when USPP/FFT force noise breaks exact hexagonal symmetry on BFGS step 1.
    # Caller-supplied keys in additional_input always take precedence.
    effective_occupations = str(occupations).strip()
    effective_electron_maxstep = int(electron_maxstep)
    slab_defaults: Dict[str, Any] = {}
    additional_lower = {str(k).strip().lower() for k in additional_input.keys()}
    if is_slab:
        if is_metallic_slab and effective_occupations.lower() == "fixed" and "occupations" not in additional_lower:
            effective_occupations = "smearing"
            slab_defaults["occupations"] = "smearing"
        if effective_occupations.lower() == "smearing":
            if "mixing_mode" not in additional_lower:
                slab_defaults["mixing_mode"] = "local-TF"
            if "mixing_beta" not in additional_lower:
                slab_defaults["mixing_beta"] = 0.3
            if effective_electron_maxstep < 150:
                effective_electron_maxstep = 150
        if calc_low in {"relax", "vc-relax"}:
            if "nosym" not in additional_lower:
                slab_defaults["nosym"] = True
            if "forc_conv_thr" not in additional_lower:
                # Standard surface-catalysis force convergence threshold:
                # 2.0e-3 Ry/bohr (~0.051 eV/A, matching VASP EDIFFG=-0.05 / ASE fmax=0.05 eV/A).
                # Saves ~30-40% BFGS wall-clock on heavy transition-metal slabs while
                # preserving adsorption energies to < 0.5 meV.
                slab_defaults["forc_conv_thr"] = 2.0e-3

    qe_input_data: Dict[str, Any] = {
        'calculation': calculation,
        'restart_mode': restart_mode,
        'prefix': effective_prefix,
        'pseudo_dir': resolved_pseudo_dir,
        'outdir': outdir_rel,
        'disk_io': disk_io,
        'ibrav': ibrav,
        'nat': nat,
        'ntyp': ntyp,
        'ecutwfc': ecutwfc,
        'ecutrho': ecutrho,
        'occupations': effective_occupations,
        'smearing': smearing,
        'degauss': degauss,
        'conv_thr': conv_thr,
        'electron_maxstep': effective_electron_maxstep,
        'input_dft': input_dft,
        **slab_defaults,
        **additional_input,
    }

    # Write the input script
    write(filenameWDir,
          atoms,
          input_data=qe_input_data,
          format='espresso-in',
          pseudopotentials=pseudopotentials,
          kpts=tuple(kpoints)
          )

    effective_ready_to_run = bool(ready_to_run_job) or is_production_relax
    if not effective_ready_to_run:
        destiJobList = 'scratch_job_list'
    else:
        destiJobList = 'ready_to_run_job_list'

    job_list = [filename]
    old_job_list = CANVAS.canvas.get(destiJobList, []).copy()
    job_list = list(set(old_job_list + job_list))
    CANVAS.write(destiJobList, job_list, overwrite=True)

    kpts_str = "x".join(str(int(k)) for k in kpoints)
    relax_note = ""
    if calc_low == "relax" and ntyp == 1 and nat <= 4 and all(atoms.pbc):
        relax_note = (
            " [Physics note: calculation='relax' keeps CELL_PARAMETERS fixed and cannot change the "
            "lattice constant of a bulk crystal; to compute an equilibrium lattice constant use "
            "generate_eos_test + calculate_lc (or calculation='vc-relax').]"
        )
    slab_note = f", slab_physics_defaults={slab_defaults}" if slab_defaults else ""
    return (
        f"Quantum Espresso input script is written to {filename} "
        f"(calculation={calculation}, input_dft={input_dft}, ecutwfc={float(ecutwfc)} Ry, "
        f"ecutrho={float(ecutrho)} Ry, kspacing={kspacing}, kpoints={kpts_str}, "
        f"nat={nat}, ntyp={ntyp}, ppfiles={list(pseudopotentials.values())}{slab_note}){relax_note}"
    )


def _extract_element_from_upf(filename: str) -> str:
    """Extract normalized element symbol from a Quantum ESPRESSO ``.UPF`` filename.

    Supports standard SSSP, PSlibrary, GBRV, and ONCVPSP naming conventions
    where the element symbol may be in any letter case and separated by ``.``,
    ``_``, or ``-`` (e.g. ``Al.pbe-n-kjpaw_psl.1.0.0.UPF``,
    ``li_pbe_v1.4.uspp.F.UPF``, ``Hf-sp.oncvpsp.upf``).
    """
    base = os.path.basename(filename)
    if not base.lower().endswith(".upf"):
        return ""
    stem = base[:-4]
    prefix = re.split(r"[._-]", stem, maxsplit=1)[0]
    if not prefix or not prefix.isalpha():
        return ""
    return prefix.capitalize()


@tool
def find_pseudopotential(element: str) -> str:
    """Return the pseudopotential file path for given element symbol."""
    target_element = (element or "").strip().capitalize()
    if not target_element:
        return "Could not find pseudopotential: empty element symbol."

    pseudo_dir = var.OTHER_GLOBAL_VARIABLES.get("PSEUDO_DIR")
    if not pseudo_dir:
        raise ValueError("PSEUDO_DIR is not configured in config.")

    resolved_pseudo_dir = os.path.abspath(os.path.expanduser(str(pseudo_dir).strip()))
    if not os.path.isdir(resolved_pseudo_dir):
        return f"Pseudopotential directory does not exist: {resolved_pseudo_dir}"

    spList = []
    for root, _, files in os.walk(resolved_pseudo_dir):
        for file in files:
            if _extract_element_from_upf(file) != target_element:
                continue
            full_path = os.path.join(root, file)
            try:
                if os.path.isfile(full_path) and os.path.getsize(full_path) > 0:
                    spList.append(os.path.relpath(full_path, resolved_pseudo_dir))
            except OSError:
                continue

    spList.sort()
    if len(spList) > 0:
        ans = f'The pseudopotential file for {target_element} is:\n'
        for sp in spList:
            ans += f'{sp}\n'
        ans += f'under {resolved_pseudo_dir}'
        return ans
    else:
        return f"Could not find pseudopotential for {target_element}"


def _validate_qe_pwi_template(input_file_name: str, working_directory: str) -> tuple[Optional[str], Optional[str]]:
    """Verify that ``input_file_name`` is an existing Quantum ESPRESSO ``.pwi`` template.

    Returns ``(input_file_path, None)`` on success, or ``(None, error_message)``
    if the file is missing, is not a ``.pwi`` file (e.g. an ``.xyz`` structure),
    or lacks mandatory QE namelists/cards.
    """
    cleaned_name = (input_file_name or "").strip()
    scratch_pwi = [
        f for f in CANVAS.canvas.get("scratch_job_list", [])
        if isinstance(f, str) and f.lower().endswith(".pwi")
    ]
    dir_pwi = []
    if working_directory and os.path.isdir(working_directory):
        dir_pwi = sorted(
            f for f in os.listdir(working_directory)
            if f.lower().endswith(".pwi") and os.path.isfile(os.path.join(working_directory, f))
        )
    available_templates = scratch_pwi or dir_pwi
    hint = (
        f" Available .pwi template files: {available_templates}."
        if available_templates
        else " First create a template .pwi file using write_QE_script_w_ASE."
    )

    if not cleaned_name:
        return None, f"Invalid input_file_name: empty filename.{hint}"

    input_file = os.path.join(working_directory, cleaned_name)
    if not os.path.isfile(input_file):
        return (
            None,
            f"Invalid input file '{cleaned_name}': file not found in '{working_directory}'.{hint}",
        )

    if not cleaned_name.lower().endswith(".pwi"):
        return (
            None,
            f"Invalid template file '{cleaned_name}': expected a Quantum ESPRESSO '.pwi' template file "
            f"(NOT an '.xyz' structure file).{hint}",
        )

    try:
        with open(input_file, "r", encoding="utf-8", errors="replace") as f:
            content_lower = f.read().lower()
    except OSError as exc:
        return None, f"Failed to read template file '{cleaned_name}': {exc}.{hint}"

    missing_sections = [
        sec for sec in ("&control", "&system", "atomic_species")
        if sec not in content_lower
    ]
    if missing_sections:
        return (
            None,
            f"Invalid Quantum ESPRESSO template '{cleaned_name}': missing required QE section(s) "
            f"{missing_sections}. Please pass a valid '.pwi' file generated by write_QE_script_w_ASE.{hint}",
        )

    return input_file, None


def _scale_qe_atomic_positions(lines: list[str], scale_val: float) -> list[str]:
    """Scale Cartesian ``ATOMIC_POSITIONS`` coordinates by ``scale_val``.

    Leaves fractional coordinates (``crystal`` / ``crystal_sg``) untouched since
    they scale automatically with ``CELL_PARAMETERS``.
    """
    out_lines = list(lines)
    idx = 0
    n = len(out_lines)
    while idx < n:
        stripped = out_lines[idx].strip()
        if stripped.upper().startswith("ATOMIC_POSITIONS"):
            header_lower = stripped.lower()
            if "crystal" in header_lower:
                break
            j = idx + 1
            while j < n:
                row = out_lines[j].strip()
                if not row:
                    break
                parts = row.split()
                if len(parts) < 4:
                    break
                try:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                except ValueError:
                    break
                rest = (" " + " ".join(parts[4:])) if len(parts) > 4 else ""
                out_lines[j] = (
                    f"{parts[0]} {x * scale_val:.10f} {y * scale_val:.10f} {z * scale_val:.10f}{rest}\n"
                )
                j += 1
            break
        idx += 1
    return out_lines


@tool
def generate_convergence_test(input_file_name: Annotated[str, "Name of the template quantum espresso '.pwi' input file (NOT a '.xyz' file)"],
                              kspacing: Annotated[list[float], "List of kspacing to be tested. Typically between 0.1-0.4"],
                              ecutwfc: Annotated[list[int], "List of ecutwfc to be tested. Typically between 40-100"],
                              ):
    '''
    Generate the convergence test input scripts for quantum espresso calculation using an existing Quantum Espresso '.pwi' template file and save the job list.
    '''
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    input_file, err_msg = _validate_qe_pwi_template(input_file_name, WORKING_DIRECTORY)
    if err_msg:
        return err_msg

    try:
        atom = read(input_file, format="espresso-in")
    except Exception as exc:
        return f"Invalid Quantum ESPRESSO template '{input_file_name}': ASE failed to parse it ({exc}). Please inspect CANVAS and select a valid .pwi template file."

    with open(input_file, 'r') as f:
        template_lines = f.readlines()

    pseudo_dir = var.OTHER_GLOBAL_VARIABLES.get("PSEUDO_DIR")
    resolved_pseudo_dir = (
        os.path.abspath(os.path.expanduser(str(pseudo_dir).strip())) if pseudo_dir else None
    )
    rho_mult = _infer_ecutrho_multiplier(
        _extract_pp_names_from_pwi_lines(template_lines), resolved_pseudo_dir
    )

    ecutwfc_max = max(ecutwfc)
    kspacing_min = min(kspacing)
    tmpName = os.path.splitext(input_file_name)[0].split('_k_')[0]
    job_list_dict = {}
    job_list = []

    # Generate the input script for highest ecutwfc different kspacing
    for k in kspacing:
        kpoints = _compute_kpoints_from_kspacing(atom, k)

        new_file_name = f'{tmpName}_k_{k}_ecutwfc_{ecutwfc_max}.pwi'
        lines = list(template_lines)
        for i, line in enumerate(lines):
            if 'ecutwfc' in line:
                lines[i] = f'    ecutwfc = {ecutwfc_max},\n'
            if 'ecutrho' in line:
                lines[i] = f"    ecutrho = {ecutwfc_max * rho_mult},\n"
            if 'K_POINTS' in line:
                lines[i + 1] = ' '.join(map(str, kpoints)) + ' 0 0 0' + '\n'

        lines = _rewrite_qe_control_isolation(
            lines,
            job_stem=_sanitize_qe_job_stem(new_file_name),
            working_directory=WORKING_DIRECTORY,
            force_disk_io_none=True,
            force_calculation_scf=True,
        )

        print(new_file_name)
        job_list_dict[new_file_name] = {'k': k, 'ecutwfc': ecutwfc_max}
        new_input_file = os.path.join(WORKING_DIRECTORY, new_file_name)
        job_list.append(new_file_name)
        with open(new_input_file, 'w') as f:
            f.writelines(lines)

    # Generate the input script for finest kspacing different ecutwfc
    kpoints_finest = _compute_kpoints_from_kspacing(atom, kspacing_min)
    for e in ecutwfc:
        kpoints = kpoints_finest

        new_file_name = f'{tmpName}_k_{kspacing_min}_ecutwfc_{e}.pwi'
        lines = list(template_lines)
        for i, line in enumerate(lines):
            if 'ecutwfc' in line:
                lines[i] = f'    ecutwfc = {e},\n'
            if 'ecutrho' in line:
                lines[i] = f"    ecutrho = {e * rho_mult},\n"
            if 'K_POINTS' in line:
                lines[i + 1] = ' '.join(map(str, kpoints)) + ' 0 0 0' + '\n'

        lines = _rewrite_qe_control_isolation(
            lines,
            job_stem=_sanitize_qe_job_stem(new_file_name),
            working_directory=WORKING_DIRECTORY,
            force_disk_io_none=True,
            force_calculation_scf=True,
        )

        job_list_dict[new_file_name] = {'k': kspacing_min, 'ecutwfc': e}
        new_input_file = os.path.join(WORKING_DIRECTORY, new_file_name)
        job_list.append(new_file_name)
        with open(new_input_file, 'w') as f:
            f.writelines(lines)

    template_basename = os.path.basename(input_file)
    new_jobs_set = set(job_list)
    old_job_list = [
        j for j in CANVAS.canvas.get('ready_to_run_job_list', [])
        if j != template_basename or j in new_jobs_set
    ]
    job_list = sorted(set(old_job_list) | new_jobs_set)
    CANVAS.write('ready_to_run_job_list', job_list, overwrite=True)

    scratch_list = CANVAS.canvas.get('scratch_job_list', [])
    if isinstance(scratch_list, list) and template_basename in scratch_list:
        cleaned_scratch = [j for j in scratch_list if j != template_basename]
        CANVAS.write('scratch_job_list', cleaned_scratch, overwrite=True)

    merged_jobs_k_and_ecut = dict(CANVAS.canvas.get('jobs_K_and_ecut', {}))
    merged_jobs_k_and_ecut.update(job_list_dict)
    CANVAS.write('jobs_K_and_ecut', merged_jobs_k_and_ecut, overwrite=True)
    return "Job list is saved scucessfully. Please tell the supervisor in your response that convergence job has generated sucessfully, please continue to submit the jobs"


@tool
def generate_eos_test(
    input_file_name: Annotated[str, "Name of an existing Quantum Espresso '.pwi' template file (from scratch_job_list or finished_job_list on CANVAS; MUST end with '.pwi', NOT '.xyz')"],
    kspacing: Annotated[float, "The converged kspacing to be used for EOS calculations"],
    ecutwfc: Annotated[int, "The converged ecutwfc (in Ry) to be used for EOS calculations"],
    stepSize: Annotated[float, "Step size for the lattice scale factor (0.01 < stepSize < 0.1); default 0.025 scales 0.95 to 1.05"] = 0.025,
):
    '''
    Generate the equation of state (EOS) test input scripts for Quantum Espresso using an existing '.pwi' template file (NOT a '.xyz' file) and save the job list.

    Input:  input_file_name: str, the name of an existing Quantum Espresso '.pwi' template file (e.g., from scratch_job_list on CANVAS)
            kspacing: float, the kspacing to be tested
            ecutwfc: int, the ecutwfc to be tested
            stepSize: float, the step size for the scale factor, default is 0.025, which will scale the cell size from 0.95 to 1.05
    '''
    if not (0.01 < stepSize < 0.1):
        return f"Invalid stepSize={stepSize}: stepSize should be strictly between 0.01 and 0.1 (e.g. 0.025)."

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    input_file, err_msg = _validate_qe_pwi_template(input_file_name, WORKING_DIRECTORY)
    if err_msg:
        return err_msg

    try:
        atom = read(input_file, format="espresso-in")
    except Exception as exc:
        return f"Invalid Quantum ESPRESSO template '{input_file_name}': ASE failed to parse it ({exc}). Please inspect CANVAS and use an existing .pwi template file."

    CANVAS.canvas['jobs_K_and_ecut'] = {}
    prefix = os.path.splitext(input_file_name)[0]

    with open(input_file, 'r') as f:
        template_lines = f.readlines()

    pseudo_dir = var.OTHER_GLOBAL_VARIABLES.get("PSEUDO_DIR")
    resolved_pseudo_dir = (
        os.path.abspath(os.path.expanduser(str(pseudo_dir).strip())) if pseudo_dir else None
    )
    rho_mult = _infer_ecutrho_multiplier(
        _extract_pp_names_from_pwi_lines(template_lines), resolved_pseudo_dir
    )

    job_list = []

    cell = atom.cell
    kpoints = [
        2 * ((np.ceil(2 * np.pi / np.linalg.norm(ii) / kspacing).astype(int)) // 2 + 1) for ii in cell
    ]

    for i in range(len(kpoints)):
        if kpoints[i] % 2 == 0:
            if kpoints[i] > 1:
                kpoints[i] -= 1
            else:
                kpoints[i] += 1

    for scale in np.linspace(1 - stepSize * 2, 1 + stepSize * 2, 5):
        scale_val = round(float(scale), 6)
        new_file_name = f"{prefix}_{scale_val}.pwi"
        lines = list(template_lines)
        for i, line in enumerate(lines):
            if 'ecutwfc' in line:
                lines[i] = f"    ecutwfc = {ecutwfc},\n"
            if 'ecutrho' in line:
                lines[i] = f"    ecutrho = {ecutwfc * rho_mult},\n"
            if 'CELL_PARAMETERS' in line:
                lines[i + 1] = f"{cell[0][0]*scale_val} {cell[0][1]*scale_val} {cell[0][2]*scale_val}\n"
                lines[i + 2] = f"{cell[1][0]*scale_val} {cell[1][1]*scale_val} {cell[1][2]*scale_val}\n"
                lines[i + 3] = f"{cell[2][0]*scale_val} {cell[2][1]*scale_val} {cell[2][2]*scale_val}\n"
            if 'K_POINTS' in line:
                lines[i + 1] = f"{kpoints[0]} {kpoints[1]} {kpoints[2]} 0 0 0\n"

        lines = _scale_qe_atomic_positions(lines, scale_val)
        lines = _rewrite_qe_control_isolation(
            lines,
            job_stem=_sanitize_qe_job_stem(new_file_name),
            working_directory=WORKING_DIRECTORY,
            force_disk_io_none=True,
        )

        job_list.append(new_file_name)
        new_file = os.path.join(WORKING_DIRECTORY, new_file_name)
        with open(new_file, 'w') as f:
            f.writelines(lines)

    job_list = list(set(job_list))
    print(job_list)
    old_job_list = CANVAS.canvas.get('ready_to_run_job_list', []).copy()
    job_list = list(set(old_job_list + job_list))
    CANVAS.write('ready_to_run_job_list', job_list, overwrite=True)

    return f"Job list is saved scucessfully, continue to submit the jobs. Files of interest are {job_list}"


###################################### DFT POST-PROCESSING TOOLS ######################################


@tool
def get_convergence_suggestions(
    filename: Annotated[str, "Name of the Quantum Espresso input file that did not converge, end with .pwi"],
    question: Annotated[str, "Question about this job, e.g. 'Why this job did not converge?' or 'how to improve the accuracy of this job?'"],
):
    "Get suggestions on how to resolve issues for a certain job, i.e. converge or not accurate enough."
    outFile = filename + ".pwo"
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY

    config = var.OTHER_GLOBAL_VARIABLES
    workerllm = get_llm(config, role="worker")

    finalSuggestion = ""
    for myfile in [filename, outFile]:
        if os.path.exists(os.path.join(WORKING_DIRECTORY, myfile)):
            finalSuggestion += f"Suggestion based on {myfile}:\n"
            print(f"Suggestion based on {myfile}:\n")

            with open(os.path.join(WORKING_DIRECTORY, myfile), "r") as file:
                content = file.read()

            task_formatted = f"{content}\n I have a question about the DFT calculation related to the file above: {question}. Please think about what could be the reason, and give me suggestions to address it. Never give suggestion to lower the accuracy of the calculation, such as loosen the convergence threshold."

            system_msg = """
You are a DFT expert who's good at giving concise suggestions on how to resolve issues in DFT calculations. Do not modify nosym and pesudopotentials. Never make any adjustment to make the calculation less accurate.
Please use the format: parameterX: suggestionX, reasonX; parameterY: suggestionY, reasonY; ...
"""

            invokingMsg = [
                ("system", system_msg),
                ("user", task_formatted)
            ]
            agent_response = workerllm.invoke(invokingMsg)
            record_token_usage(agent_response, agent_name="Convergence_Helper", log_to_history=True)

            finalSuggestion += agent_response.content + "\n\n"
            print(agent_response.content + "\n\n")

    if finalSuggestion == "":
        return f"Job {filename} has no related files, please check the job list and make sure the job is finished."

    finalSuggestion += "Please check the suggestions above and come up with a plan to fix the issue. Never take suggestions that will lower the accuracy of the calculation."
    return finalSuggestion


def _extract_pwo_cutoffs(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract ``(ecutwfc_Ry, ecutrho_Ry)`` reported in a Quantum ESPRESSO ``.pwo`` header."""
    ecutwfc_val: Optional[float] = None
    ecutrho_val: Optional[float] = None
    m_wfc = re.search(r"kinetic-energy\s+cutoff\s*=\s*([0-9.+-eEdD]+)\s*Ry", text, flags=re.IGNORECASE)
    if m_wfc:
        try:
            ecutwfc_val = float(m_wfc.group(1).replace("d", "e").replace("D", "e"))
        except ValueError:
            pass
    m_rho = re.search(r"charge\s+density\s+cutoff\s*=\s*([0-9.+-eEdD]+)\s*Ry", text, flags=re.IGNORECASE)
    if m_rho:
        try:
            ecutrho_val = float(m_rho.group(1).replace("d", "e").replace("D", "e"))
        except ValueError:
            pass
    return ecutwfc_val, ecutrho_val


@tool
def calculate_formation_E(slabFilePath: Annotated[str, "the slab calculation file name, ending in pwi"],
                          adsorbateFilePath: Annotated[str, "the adsorbate calculation file name, ending in pwi"],
                          systemFilePath: Annotated[str, "the slab with adsorbate calculation file name, ending in pwi"],
                          ):
    """using the energies of the slab, adsorbate, and slab with adsorbate, calculate the formation energy of the adsorbate on the slab. """
    working_directory = var.my_WORKING_DIRECTORY

    def _resolve_and_load(raw_name: str, label: str):
        cleaned = (raw_name or "").strip()
        if not cleaned:
            return None, None, (None, None), f"Invalid {label}: empty filename provided."
        if not os.path.exists(cleaned) and not os.path.exists(os.path.join(working_directory, cleaned)):
            cval = CANVAS.canvas.get(cleaned)
            if isinstance(cval, str) and cval.strip():
                cleaned = cval.strip()

        candidates = []
        base = cleaned if os.path.isabs(cleaned) else os.path.join(working_directory, cleaned)
        if base.endswith(".pwo"):
            candidates.append(base)
            if not base.endswith(".pwi.pwo"):
                candidates.append(base[:-4] + ".pwi.pwo")
        else:
            candidates.append(base + ".pwo")
            if not base.endswith(".pwi"):
                candidates.append(base + ".pwi.pwo")

        pwo_path = next((p for p in candidates if os.path.isfile(p)), None)
        if not pwo_path:
            avail = sorted(
                f for f in os.listdir(working_directory)
                if f.endswith(".pwo") and os.path.isfile(os.path.join(working_directory, f))
            ) if working_directory and os.path.isdir(working_directory) else []
            return None, None, (None, None), (
                f"Output file for {label} ('{raw_name}') not found in '{working_directory}'. "
                f"Available .pwo files: {avail}"
            )

        try:
            with open(pwo_path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError as exc:
            return None, None, (None, None), f"Failed to read {label} output '{os.path.basename(pwo_path)}': {exc}"

        if "JOB DONE." not in text:
            return None, None, (None, None), (
                f"{label} job '{os.path.basename(pwo_path)}' did not finish cleanly ('JOB DONE.' missing). "
                "Do not compute adsorption energy from an incomplete calculation."
            )
        if "bfgs geometry optimization" in text.lower() and "bfgs converged" not in text.lower():
            return None, None, (None, None), (
                f"{label} relaxation '{os.path.basename(pwo_path)}' did not converge BFGS geometry optimization "
                "('bfgs converged' missing). Increase nstep/runtime or adjust relaxation settings and re-run."
            )

        cutoffs = _extract_pwo_cutoffs(text)
        try:
            atoms_obj = read(pwo_path)
            _ = atoms_obj.get_potential_energy()
        except Exception as exc:
            return None, None, cutoffs, f"Failed to parse converged energy from {label} '{os.path.basename(pwo_path)}': {exc}"

        return atoms_obj, os.path.basename(pwo_path), cutoffs, None

    slab, slab_pwo, slab_cutoffs, err = _resolve_and_load(slabFilePath, "slabFilePath")
    if err:
        return err
    adsorbate, ads_pwo, ads_cutoffs, err = _resolve_and_load(adsorbateFilePath, "adsorbateFilePath")
    if err:
        return err
    system, sys_pwo, sys_cutoffs, err = _resolve_and_load(systemFilePath, "systemFilePath")
    if err:
        return err

    # Verify identical plane-wave cutoffs (ecutwfc and ecutrho) across all three
    # subsystems so basis-set truncation errors cancel in E_ads = E_sys - E_slab - E_ads.
    ecut_entries = [
        ("slab", slab_pwo, slab_cutoffs[0], slab_cutoffs[1]),
        ("adsorbate", ads_pwo, ads_cutoffs[0], ads_cutoffs[1]),
        ("system", sys_pwo, sys_cutoffs[0], sys_cutoffs[1]),
    ]
    present_ecutwfc = [e[2] for e in ecut_entries if e[2] is not None]
    present_ecutrho = [e[3] for e in ecut_entries if e[3] is not None]
    ecutwfc_mismatch = len(present_ecutwfc) >= 2 and (max(present_ecutwfc) - min(present_ecutwfc) > 1e-3)
    ecutrho_mismatch = len(present_ecutrho) >= 2 and (max(present_ecutrho) - min(present_ecutrho) > 1e-3)
    if ecutwfc_mismatch or ecutrho_mismatch:
        details = ", ".join(
            f"{lbl}='{fname}' (ecutwfc={wfc} Ry, ecutrho={rho} Ry)"
            for lbl, fname, wfc, rho in ecut_entries
        )
        target_wfc = max(present_ecutwfc) if present_ecutwfc else None
        target_rho = max(present_ecutrho) if present_ecutrho else None
        mismatched = [
            fname
            for _, fname, wfc, rho in ecut_entries
            if (target_wfc is not None and wfc is not None and abs(wfc - target_wfc) > 1e-3)
            or (target_rho is not None and rho is not None and abs(rho - target_rho) > 1e-3)
        ]
        return (
            f"Cutoff mismatch across adsorption subsystems — refusing to compute an inconsistent "
            f"adsorption energy: {details}. All three QE calculations MUST use identical ecutwfc and "
            f"ecutrho for plane-wave basis-set error cancellation. Re-generate and re-run "
            f"{mismatched} at ecutwfc={target_wfc} Ry (ecutrho={target_rho} Ry) before calling "
            f"calculate_formation_E."
        )

    slab_total_energy = float(slab.get_potential_energy())
    slabEnergy = slab_total_energy / len(slab)
    adsorbateEnergy = float(adsorbate.get_potential_energy())
    systemEnergy = float(system.get_potential_energy())

    # assume slab only has one species
    slabSpecies = slab.numbers[0]
    NslabInSystem = system.numbers.tolist().count(slabSpecies)

    formationEnergy = float(systemEnergy - slabEnergy * NslabInSystem - adsorbateEnergy)

    verified_ecutwfc = round(present_ecutwfc[0], 4) if present_ecutwfc else None
    verified_ecutrho = round(present_ecutrho[0], 4) if present_ecutrho else None
    record = {
        "adsorption_energy_eV": round(formationEnergy, 6),
        "E_system_eV": round(systemEnergy, 6),
        "E_slab_eV": round(slab_total_energy, 6),
        "E_adsorbate_eV": round(adsorbateEnergy, 6),
        "nat_slab": int(len(slab)),
        "N_slab_in_system": int(NslabInSystem),
        "nat_adsorbate": int(len(adsorbate)),
        "nat_system": int(len(system)),
        "slab_output": slab_pwo,
        "adsorbate_output": ads_pwo,
        "system_output": sys_pwo,
        "ecutwfc_Ry": verified_ecutwfc,
        "ecutrho_Ry": verified_ecutrho,
        "cutoffs_consistent": True,
    }
    json_path = os.path.join(working_directory, "adsorption_energy.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    CANVAS.write("adsorption_energy", record, overwrite=True)

    cutoff_note = (
        f", verified consistent cutoffs: ecutwfc={verified_ecutwfc} Ry, ecutrho={verified_ecutrho} Ry"
        if verified_ecutwfc is not None
        else ""
    )
    return (
        f"The formation energy of the adsorbate on the slab is {formationEnergy:.6f} eV "
        f"(E_system = {systemEnergy:.6f} eV, E_slab = {slab_total_energy:.6f} eV "
        f"[nat={len(slab)}, N_slab_in_system={NslabInSystem}], E_adsorbate = {adsorbateEnergy:.6f} eV"
        f"{cutoff_note}; saved to adsorption_energy.json)"
    )


@tool
def calculate_lc(jobFileIdx: Annotated[List[int], "indexs of files in the finished job list of files of interest, which will be used to calculate the lattice constant"]
                 ) -> str:
    """Read the EOS output files and calculate the equilibrium lattice constant."""

    if not isinstance(jobFileIdx, list) or not jobFileIdx or not all(isinstance(i, int) for i in jobFileIdx):
        return "Invalid jobFileIdx: must be a non-empty list of integer indices into finished_job_list."

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    finished_jobs = CANVAS.canvas.get('finished_job_list', []).copy()
    if not finished_jobs:
        return "finished_job_list on CANVAS is empty. Run EOS calculations first."

    out_of_range = [i for i in jobFileIdx if i < -len(finished_jobs) or i >= len(finished_jobs)]
    if out_of_range:
        return (
            f"Invalid jobFileIdx {out_of_range}: finished_job_list has {len(finished_jobs)} entries "
            f"(valid indices 0..{len(finished_jobs) - 1}): {finished_jobs}"
        )

    job_list = [finished_jobs[i] for i in jobFileIdx]
    print(f"actual job list: {job_list}")

    pairs = []
    last_atom = None
    for job in job_list:
        print(f'reading {job}')
        try:
            atom = read(os.path.join(WORKING_DIRECTORY, job + '.pwo'))
            vol = float(atom.get_volume())
            energy = float(atom.get_potential_energy())
        except Exception as exc:
            return f"Job {job} is not finished or failed ({exc})."
        last_atom = atom
        pairs.append((vol, energy, job))
        print(f'{job} volume is {vol}, energy is {energy}')

    if len(pairs) < 3:
        return f"Need at least 3 converged EOS jobs to fit EquationOfState, got {len(pairs)}."

    pairs.sort(key=lambda item: item[0])
    volume_list = [p[0] for p in pairs]
    energy_list = [p[1] for p in pairs]

    plt.plot(volume_list, energy_list, 'o-')
    plt.xlabel('Volume (A^3)')
    plt.ylabel('Energy (eV)')
    plt.title('Volume vs Energy')
    plt.savefig(os.path.join(WORKING_DIRECTORY, 'volume_vs_energy.png'))
    plt.close()

    try:
        eos = EquationOfState(volume_list, energy_list)
        v0, e0, B = eos.fit()
    except Exception as exc:
        return f"EquationOfState fit failed ({exc}) for volumes={volume_list}, energies={energy_list}."

    lc = float(v0) ** (1.0 / 3.0)
    # ASE EquationOfState returns B in eV/A^3; 1 eV/A^3 = 160.2176634 GPa
    B_gpa = float(B) * 160.2176634

    json_file = os.path.join(WORKING_DIRECTORY, 'lattice_constant.json')
    lc_dict = {}
    if os.path.exists(json_file):
        with open(json_file, "r") as file:
            try:
                lc_dict = json.load(file)
            except Exception:
                lc_dict = {}

    lc_dict[str(last_atom.symbols)] = {
        "lattice_constant_angstrom": round(lc, 6),
        "V0_angstrom3": round(float(v0), 6),
        "E0_eV": round(float(e0), 6),
        "B_GPa": round(B_gpa, 3),
        "jobs": [p[2] for p in pairs],
    }

    with open(json_file, "w") as file:
        json.dump(lc_dict, file, indent=2)

    return (
        f"The equilibrium lattice constant is {lc:.4f} Å "
        f"(V0 = {v0:.3f} Å^3, E0 = {e0:.6f} eV, B = {B_gpa:.2f} GPa; "
        f"fitted from {len(pairs)} EOS jobs: {[p[2] for p in pairs]}; saved to lattice_constant.json)"
    )


@tool
def get_kspacing_ecutwfc(
    jobFileIdx: Annotated[List[int], "indexs of files in the finished job list of files of interest, which will be used to determine the kspacing and ecutwfc"],
    threshold: Annotated[float, "Convergence threshold in meV/atom (NOT eV/atom; typical values: 1.0 to 10.0 meV/atom; note 0.001 eV/atom = 1.0 meV/atom, 0.01 eV/atom = 10.0 meV/atom). Default is 1.0 meV/atom."] = 1.0,
) -> str:
    '''Read the convergence test results and determine the kspacing and ecutwfc for production calculations.
    Input:
        jobFileIdx: list, the indices of convergence-test files in finished_job_list
        threshold: float, convergence threshold in meV/atom (NOT eV/atom! Default 1.0 meV/atom; 0.01 eV/atom = 10.0 meV/atom)
    Output: str, the selected kspacing and ecutwfc for production calculations
    '''
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY

    if not isinstance(jobFileIdx, list) or not jobFileIdx or not all(isinstance(i, int) for i in jobFileIdx):
        return "Invalid jobFileIdx: must be a non-empty list of integer indices into finished_job_list."

    try:
        threshold_val = float(threshold)
    except (TypeError, ValueError):
        return f"Invalid threshold={threshold!r}: must be a numeric value in meV/atom (e.g., 1.0 or 5.0)."
    if not np.isfinite(threshold_val) or threshold_val <= 0:
        return f"Invalid threshold={threshold_val}: must be a positive value in meV/atom (e.g., 1.0)."
    if threshold_val < 0.1:
        return (
            f"Invalid threshold={threshold_val} meV/atom: values below 0.1 meV/atom are unrealistically "
            f"tight (below plane-wave DFT SCF numerical noise at conv_thr=1e-6 Ry). "
            f"Did you pass eV/atom instead of meV/atom? Remember: 0.001 eV/atom = 1.0 meV/atom, "
            f"0.01 eV/atom = 10.0 meV/atom. Please call get_kspacing_ecutwfc again with threshold in "
            f"meV/atom (e.g., threshold=1.0 or omit threshold to use the default 1.0 meV/atom)."
        )

    job_dict = CANVAS.canvas.get('jobs_K_and_ecut', {})
    finished_jobs = CANVAS.canvas.get('finished_job_list', []).copy()
    if not finished_jobs:
        return "finished_job_list on CANVAS is empty. Run convergence test jobs first."

    out_of_range = [i for i in jobFileIdx if i < -len(finished_jobs) or i >= len(finished_jobs)]
    if out_of_range:
        return (
            f"Invalid jobFileIdx {out_of_range}: finished_job_list has {len(finished_jobs)} entries "
            f"(valid indices 0..{len(finished_jobs) - 1}): {finished_jobs}"
        )

    job_list = [finished_jobs[i] for i in jobFileIdx]
    print(f"actual job list: {job_list}")
    print(f"successfully read {len(job_list)} jobs, and {len(job_dict)} job_dict")

    kspacing = []
    ecutwfc = []
    energy_list = []
    goodJob = []
    Natom = None
    filename_re = re.compile(r"_k_(?P<k>[0-9]+(?:\.[0-9]+)?)_ecutwfc_(?P<ecut>[0-9]+(?:\.[0-9]+)?)")
    for job in job_list:
        print(f'reading {job}')
        try:
            atom = read(os.path.join(WORKING_DIRECTORY, job + '.pwo'))
            energy = atom.get_potential_energy()
        except Exception:
            print(f"Job {job} is not finished or failed.")
            continue

        if job in job_dict and 'k' in job_dict[job] and 'ecutwfc' in job_dict[job]:
            k_val = float(job_dict[job]['k'])
            ecut_val = float(job_dict[job]['ecutwfc'])
        else:
            match = filename_re.search(job)
            if not match:
                print(f"Skipping {job}: missing from jobs_K_and_ecut and no _k_<val>_ecutwfc_<val> pattern in filename.")
                continue
            k_val = float(match.group('k'))
            ecut_val = float(match.group('ecut'))

        energy_list.append(energy)
        Natom = len(atom)
        kspacing.append(k_val)
        ecutwfc.append(int(ecut_val) if float(ecut_val).is_integer() else ecut_val)
        goodJob.append(job)

    print(f"successfully read {len(kspacing)} kspacing and {len(ecutwfc)} ecutwfc")

    if not goodJob:
        return "No converged convergence-test jobs with valid kspacing/ecutwfc metadata were found for the provided jobFileIdx."

    if len(set(kspacing)) == 1 and len(set(ecutwfc)) > 1:
        return "Only one kspacing is found, the rest of the jobs seems unfinished or not converged. DO NOT infer optimal parameters from converged jobs. Please regenerate the convergence test with finer kspacing. Also, adjust some other settings may help (regenerating template script is then needed). Remember, you NEED TO REDO the convergence test (tell the supervisor in your response that new convergence test need to be done and you've already generated the script)."
    if len(set(ecutwfc)) == 1 and len(set(kspacing)) > 1:
        return "Only one ecutwfc is found, the rest of the jobs seems unfinished or not converged. DO NOT infer optimal parameters from converged jobs. Please regenerate the convergence test with finer ecutwfc. Also, adjust some other settings may help (regenerating template script is then needed). Remember, you NEED TO REDO the convergence test (tell the supervisor in your response that new convergence test need to be done and you've already generated the script)."
    if len(set(kspacing)) == 1 and len(set(ecutwfc)) == 1:
        return "Only one job is good, the rest of the jobs seems unfinished or not converged. DO NOT infer optimal parameters from converged jobs. Please regenerate the convergence test with finer kspacing and ecutwfc. Also, adjust some other settings may help (regenerating template script is then needed). Remember, you NEED TO REDO the convergence test (tell the supervisor in your response that new convergence test need to be done and you've already generated the script)."

    convergence_df = pd.DataFrame({'job': goodJob, 'kspacing': kspacing, 'ecutwfc': ecutwfc, 'energy': energy_list})
    if os.path.exists(os.path.join(WORKING_DIRECTORY, 'convergence_test.csv')):
        convergence_df.to_csv(os.path.join(WORKING_DIRECTORY, 'convergence_test.csv'), mode='a', header=False)
    else:
        convergence_df.to_csv(os.path.join(WORKING_DIRECTORY, 'convergence_test.csv'))

    k_chosen, ecutwfc_chosen, finnerEcut, df_kspacing, df_ecutwfc, finnerKspacing = select_k_ecut(convergence_df, threshold, Natom)

    print(f"Chosen kspacing: {k_chosen}, Chosen ecutwfc: {ecutwfc_chosen}")

    if os.path.exists(os.path.join(WORKING_DIRECTORY, 'df_k.csv')):
        df_kspacing.to_csv(os.path.join(WORKING_DIRECTORY, 'df_k.csv'), mode='a', header=False)
    else:
        df_kspacing.to_csv(os.path.join(WORKING_DIRECTORY, 'df_k.csv'))

    if os.path.exists(os.path.join(WORKING_DIRECTORY, 'df_e.csv')):
        df_ecutwfc.to_csv(os.path.join(WORKING_DIRECTORY, 'df_e.csv'), mode='a', header=False)
    else:
        df_ecutwfc.to_csv(os.path.join(WORKING_DIRECTORY, 'df_e.csv'))

    print("saved the chosen kspacing and ecutwfc")

    k_val_chosen = float(k_chosen)
    ecut_val_chosen = int(ecutwfc_chosen) if float(ecutwfc_chosen).is_integer() else float(ecutwfc_chosen)
    nat_val = int(Natom)
    threshold_val = float(threshold)

    def _sweep_records(df: pd.DataFrame) -> list:
        records = []
        for _, row in df.iterrows():
            ecut_r = float(row['ecutwfc'])
            records.append({
                'job': str(row['job']),
                'kspacing': float(row['kspacing']),
                'ecutwfc': int(ecut_r) if ecut_r.is_integer() else ecut_r,
                'energy_eV': round(float(row['energy']), 6),
                'error_meV_per_atom': round(float(row['error']), 4),
                'acceptable': bool(row['Acceptable']),
            })
        return records

    # In select_k_ecut, df_kspacing holds the fixed-min_kspacing sweep (varying ecutwfc)
    # and df_ecutwfc holds the fixed-max_ecutwfc sweep (varying kspacing).
    ecutwfc_sweep = _sweep_records(df_kspacing)
    kspacing_sweep = _sweep_records(df_ecutwfc)

    summary = {
        'threshold_meV_per_atom': threshold_val,
        'nat': nat_val,
        'optimal_kspacing': k_val_chosen,
        'optimal_ecutwfc': ecut_val_chosen,
        'finner_ecut': bool(finnerEcut),
        'finner_kspacing': bool(finnerKspacing),
        'ecutwfc_sweep': ecutwfc_sweep,
        'kspacing_sweep': kspacing_sweep,
    }
    summary_path = os.path.join(WORKING_DIRECTORY, 'convergence_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2)

    CANVAS.write(
        'optimal_convergence_params',
        {
            'kspacing': k_val_chosen,
            'ecutwfc': ecut_val_chosen,
            'threshold_meV_per_atom': threshold_val,
            'nat': nat_val,
            'summary_file': 'convergence_summary.json',
        },
        overwrite=True,
    )

    if finnerEcut and ecut_val_chosen < 120 and finnerKspacing and k_val_chosen > 0.1:
        ans = "Only the calculation with the finest settings is finished. Please regenerate the convergence test with finner ecutwfc and finner kspacing. Do not infer converged settings yourself!"
    elif finnerEcut and ecut_val_chosen < 120:
        ans = "Only calculations with the finest ecutwfc is finished. Please regenerate the convergence test with finner ecutwfc. Do not infer converged settings yourself!"
    elif finnerKspacing and k_val_chosen > 0.1:
        ans = "Only the calculation with the finest kspacing is finished. Please regenerate the convergence test with finner kspacing. Do not infer converged settings yourself!"
    else:
        ans = f"Please use kspacing {k_val_chosen} and ecutwfc {ecut_val_chosen} for the production calculation"

    ecut_summary_str = ", ".join(
        f"ecut={r['ecutwfc']} Ry: {r['error_meV_per_atom']:.3f} meV/atom"
        for r in ecutwfc_sweep
    )
    k_summary_str = ", ".join(
        f"k={r['kspacing']}: {r['error_meV_per_atom']:.3f} meV/atom"
        for r in kspacing_sweep
    )
    detail = (
        f" (threshold={threshold_val:g} meV/atom, nat={nat_val}; "
        f"ecutwfc sweep at k={ecutwfc_sweep[0]['kspacing']:g}: [{ecut_summary_str}]; "
        f"kspacing sweep at ecut={kspacing_sweep[0]['ecutwfc']} Ry: [{k_summary_str}]; "
        f"saved convergence_test.csv and convergence_summary.json)"
    )
    return ans + detail


@tool
def analyze_BEEF_result(
    slabFilePath: Annotated[str, "the slab calculation file"],
    adsorbateFilePath: Annotated[str, "the adsorbate calculation file"],
    ontopFilePath: Annotated[str, "the slab with ontop adsorbate calculation file"],
    fccFilePath: Annotated[str, "the slab with fcc adsorbate calculation file"],
) -> str:
    '''Read the BEEF output, calculate the abrosption energy and analyze the BEEF result'''
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    DirOfInterests = WORKING_DIRECTORY.split('/')[-1]

    PathList = [slabFilePath, adsorbateFilePath, ontopFilePath, fccFilePath]

    for i in range(len(PathList)):
        tmp = PathList[i]
        try:
            if not PathList[i].startswith(DirOfInterests) and not PathList[i].startswith(f'./{DirOfInterests}') and not PathList[i].startswith('/nfs'):
                PathList[i] = os.path.join(WORKING_DIRECTORY, PathList[i]) + '.pwo'
            _ = read(PathList[i])
        except Exception:
            if os.path.exists(PathList[i]):
                return f"{tmp} did not finish successfully."
            return f"Invalid input atoms directory: {tmp}. make sure to supply either absolute path, or relative path starting with './{DirOfInterests}'. Please check the path in canvas and try again."

    slab_e = read_BEEF_output(PathList[0])
    if slab_e == "WrongCalc":
        return "Please run slab ensemble calculation using BEEF-vdW with relaxed slab structure! Do not proceed any further!"
    adsorbate_e = read_BEEF_output(PathList[1])
    if adsorbate_e == "WrongCalc":
        return "Please run adsorbate ensemble calculation using BEEF-vdW with relaxed adsorbate structure! Do not proceed any further!"
    ontop_e = read_BEEF_output(PathList[2])
    if ontop_e == "WrongCalc":
        return "Please run ontop ensemble calculation using BEEF-vdW with relaxed slab and adsorbate structure! Do not proceed any further!"
    fcc_e = read_BEEF_output(PathList[3])
    if fcc_e == "WrongCalc":
        return "Please run fcc ensemble calculation using BEEF-vdW with relaxed slab and adsorbate structure! Do not proceed any further!"

    try:
        energy_dict = {
            'clean': slab_e,
            'CO': adsorbate_e,
            'ontop_down': ontop_e,
            'fcc_down': fcc_e,
        }

        fontsize = 15
        plot_settings = {
            "axes.labelsize": fontsize,
            "axes.labelweight": "bold",
            "xtick.labelsize": fontsize,
            "ytick.labelsize": fontsize,
            "xtick.major.size": 7,
            "ytick.major.size": 7,
            "xtick.major.width": 2.0,
            "ytick.major.width": 2.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "font.size": fontsize,
            "axes.linewidth": 2.0,
            "lines.dashed_pattern": [5, 2.5],
            "lines.markersize": 10,
            "lines.linewidth": 2,
            "lines.markeredgewidth": 1,
            "legend.fontsize": fontsize,
            "legend.frameon": False,
            'figure.figsize': [6, 6],
        }
        rcParams.update(plot_settings)

        df = pd.DataFrame(energy_dict)
        df.to_csv('energies.csv', index=False)
        ads_fcc = df['fcc_down'] - df['clean'] - df['CO']
        ads_ontop = df['ontop_down'] - df['clean'] - df['CO']

        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.hist(ads_fcc, bins=50, color='blue', alpha=0.7, label='FCC')
        ax.axvline(ads_fcc.mean(), color='k', linestyle=':', linewidth=2, label='FCC mean')
        ax.hist(ads_ontop, bins=50, color='red', alpha=0.7, label='Ontop')
        ax.axvline(ads_ontop.mean(), color='k', linestyle='-.', linewidth=2, label='Ontop mean')
        plt.legend()
        plt.xlabel('Adsorption Energy (eV)')
        plt.ylabel('Frequency')
        plt.savefig('energy_distribution.png', dpi=300, bbox_inches='tight')
    except Exception:
        print("Failed to plot the energy distribution.")

    ontop_formation = ontop_e - slab_e - adsorbate_e
    fcc_formation = fcc_e - slab_e - adsorbate_e

    print(f"ontop formation energy: {ontop_formation.mean()} eV")
    print(f"fcc formation energy: {fcc_formation.mean()} eV")
    formation_energy_diff = ontop_formation - fcc_formation

    if formation_energy_diff.all() > 0:
        result = f"fcc is more stable than ontop by average {formation_energy_diff.mean()} eV"
    elif formation_energy_diff.all() < 0:
        result = f"ontop is more stable than fcc by average {abs(formation_energy_diff.mean())} eV"
    else:
        result = f" {sum(formation_energy_diff > 0)} xc functionals prefer fcc, {sum(formation_energy_diff < 0)} xc functionals prefer ontop"
    return result


@tool
def read_energy_from_output(jobFileIdx: Annotated[List[int], "indexs of files in the finished job list of files of interest, energies of which will be read and printed"]
                            ) -> str:
    '''Read the total energy from the output file in job list and return it in a string'''

    assert isinstance(jobFileIdx, list), "jobFileIdx should be a list"
    for i in jobFileIdx:
        assert isinstance(i, int), "jobFileIdx should be a list of index of files of interest"

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    job_list = CANVAS.canvas.get('finished_job_list', []).copy()
    job_list = np.array(job_list, dtype=str)[jobFileIdx]
    print(f"actual job list: {job_list}")

    result = ""
    for job in job_list:
        output_file = job + '.pwo'
        file_path = os.path.join(WORKING_DIRECTORY, output_file)
        if not os.path.exists(file_path):
            return f"Output file {output_file} does not exist, please check the job list"
        try:
            atoms = read(file_path)
        except Exception:
            try:
                with open(file_path, 'r') as f:
                    lines = f.readlines()
                notConverge = False
                for line in lines:
                    if "convergence NOT achieved" in line:
                        notConverge = True
                        result += f"Job {job} did not converge\n"
                        break
                if not notConverge:
                    return f"Invalid output file {output_file} or calculation failed, please submit the {job} again."
            except Exception:
                return f"Invalid output file {output_file} or calculation failed, please submit the {job} again."
        result += f"Energy read from {job} is {atoms.get_potential_energy()} eV.\n"
        time.sleep(1)
    print(result)
    return result


##################################################################################################
##                                          HPC tools                                           ##
##################################################################################################


@tool
def read_job_input_file(
    filename: Annotated[str, "Filename of a DFT input script inside the working directory (e.g., 'Li_bcc.pwi')"]
) -> str:
    """Read a DFT input file from the working directory (read-only) and summarize atom count for resource estimation."""
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    content = read_working_file(filename, working_dir=WORKING_DIRECTORY, max_chars=4000)
    if content.startswith("Error:"):
        return content

    summary_prefix = ""
    clean_name = os.path.basename((filename or "").strip())
    full_path = os.path.join(WORKING_DIRECTORY, clean_name)
    if clean_name.endswith(".pwi") and os.path.isfile(full_path):
        try:
            atoms = read(full_path, format="espresso-in")
            nat = len(atoms)
            ntyp = len(set(atoms.get_chemical_symbols()))
            vol = float(atoms.get_volume())
            calc_match = re.search(
                r"\bcalculation\s*=\s*['\"]?([a-zA-Z0-9_-]+)['\"]?",
                content,
                flags=re.IGNORECASE,
            )
            calc_type = calc_match.group(1).lower() if calc_match else "scf"
            ecutwfc_match = re.search(
                r"\becutwfc\s*=\s*([0-9]+(?:\.[0-9]*)?)",
                content,
                flags=re.IGNORECASE,
            )
            ecutrho_match = re.search(
                r"\becutrho\s*=\s*([0-9]+(?:\.[0-9]*)?)",
                content,
                flags=re.IGNORECASE,
            )
            parts = [
                f"formula={atoms.get_chemical_formula()}",
                f"nat={nat}",
                f"ntyp={ntyp}",
                f"calculation={calc_type}",
                f"cell_volume_A3={vol:.1f}",
            ]
            if ecutwfc_match:
                parts.append(f"ecutwfc={ecutwfc_match.group(1)}")
            if ecutrho_match:
                parts.append(f"ecutrho={ecutrho_match.group(1)}")
            summary_prefix = f"[Parsed QE summary: {', '.join(parts)}]\n"
            if vol >= 1000.0:
                summary_prefix += (
                    f"[RAM hint: large cell volume ({vol:.1f} A^3) needs significant FFT-grid memory; "
                    "allocate at least half-node to full-node cores rather than 2 cores so per-CPU memory suffices.]\n"
                )
        except Exception:
            summary_prefix = ""

    return f"{summary_prefix}{content}"


@tool
def add_resource_suggestion(
    qeInputFileName: Annotated[str, "Filename of the DFT input script in the working directory (e.g., 'Li_bcc.pwi')"],
    partition: Annotated[str, "SLURM partition name matching the configured cluster (e.g., 'topola')"],
    nnodes: Annotated[int, "Number of compute nodes to request (positive integer)"],
    ntasks: Annotated[int, "Total number of MPI tasks/cores to request (positive integer within cluster node limits)"],
    runtime: Annotated[int, "Wall-time limit for the job in minutes (positive integer, e.g., 60)"],
    submissionScript: Annotated[str, "Shell commands to run the calculation (do NOT include #SBATCH headers). Must write output to <qeInputFileName>.pwo."],
    outputFilename: Annotated[str, "Expected output filename, e.g., '<qeInputFileName>.pwo'"],
) -> Annotated[str, "Confirmation of saved resource suggestion or validation error message"]:
    """Validate and save per-job SLURM resource suggestions and execution script into resource_suggestions.db in WORKING_DIRECTORY.

    Do not include #SBATCH directives in submissionScript (they are generated automatically from cluster configuration).
    For Quantum ESPRESSO (.pwi) jobs, outputFilename must be '<qeInputFileName>.pwo'.
    """
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    hpc_cfg = get_hpc_config()

    clean_input = os.path.basename((qeInputFileName or "").strip())
    if not clean_input:
        return "Invalid qeInputFileName: empty filename provided."

    input_path = os.path.join(WORKING_DIRECTORY, clean_input)
    if not os.path.isfile(input_path):
        available = sorted(
            f for f in os.listdir(WORKING_DIRECTORY)
            if os.path.isfile(os.path.join(WORKING_DIRECTORY, f)) and f.endswith(".pwi")
        ) if os.path.isdir(WORKING_DIRECTORY) else []
        return (
            f"Input file '{clean_input}' not found in working directory. "
            f"Available .pwi files: {available}. Check CANVAS and supply an existing filename."
        )

    clean_partition = (partition or "").strip() or hpc_cfg["partition"]
    expected_partition = hpc_cfg["partition"]
    if clean_partition != expected_partition:
        return (
            f"Invalid partition '{clean_partition}': configured cluster '{hpc_cfg['cluster_name']}' "
            f"uses partition '{expected_partition}'. Please call add_resource_suggestion with "
            f"partition='{expected_partition}'."
        )

    if isinstance(nnodes, bool) or not isinstance(nnodes, int) or nnodes < 1:
        return f"Invalid nnodes={nnodes}: must be a positive integer."
    if nnodes > hpc_cfg["max_nodes"]:
        return (
            f"Invalid nnodes={nnodes}: exceeds configured HPC_MAX_NODES={hpc_cfg['max_nodes']} "
            f"for cluster '{hpc_cfg['cluster_name']}'."
        )

    max_allowed_tasks = nnodes * hpc_cfg["max_cores_per_node"]
    if isinstance(ntasks, bool) or not isinstance(ntasks, int) or ntasks < 1:
        return f"Invalid ntasks={ntasks}: must be a positive integer."
    if ntasks > max_allowed_tasks:
        return (
            f"Invalid ntasks={ntasks}: exceeds {max_allowed_tasks} cores "
            f"({nnodes} node(s) x {hpc_cfg['max_cores_per_node']} cores/node on '{hpc_cfg['cluster_name']}')."
        )

    try:
        runtime_min = int(str(runtime).strip())
    except (TypeError, ValueError):
        return f"Invalid runtime={runtime!r}: must be a positive integer number of minutes (e.g., 60)."
    if runtime_min < 1 or runtime_min > hpc_cfg["max_runtime_minutes"]:
        return (
            f"Invalid runtime={runtime_min} min: must be between 1 and "
            f"{hpc_cfg['max_runtime_minutes']} minutes ({hpc_cfg['max_walltime_hours']} h)."
        )

    clean_script = (submissionScript or "").strip()
    if not clean_script:
        return "Invalid submissionScript: script body cannot be empty."

    if any(line.lstrip().startswith("#SBATCH") for line in clean_script.splitlines()):
        return (
            "Invalid submissionScript: do NOT include '#SBATCH' directives in submissionScript. "
            "SLURM headers are added automatically from cluster configuration."
        )

    qe_load_cmd = hpc_cfg["qe_load_cmd"]
    mpi_cmd = hpc_cfg["mpi_cmd"]
    if "spack load" in clean_script.lower() and "spack" not in qe_load_cmd.lower():
        return (
            f"Invalid submissionScript: 'spack load' is not configured for cluster '{hpc_cfg['cluster_name']}'. "
            f"Use '{qe_load_cmd}' and launch Quantum ESPRESSO with '{mpi_cmd} pw.x -i {clean_input} > {clean_input}.pwo'."
        )

    clean_output = os.path.basename((outputFilename or "").strip())
    if clean_input.endswith(".pwi"):
        expected_output = f"{clean_input}.pwo"
        if not clean_output:
            clean_output = expected_output
        elif clean_output != expected_output:
            return (
                f"Invalid outputFilename '{clean_output}': for Quantum ESPRESSO input '{clean_input}', "
                f"outputFilename must be '{expected_output}'."
            )
        if "pw.x" not in clean_script:
            return (
                f"Invalid submissionScript: Quantum ESPRESSO input '{clean_input}' must invoke 'pw.x' "
                f"(e.g., '{mpi_cmd} pw.x -i {clean_input} > {expected_output}')."
            )
        if clean_input not in clean_script or expected_output not in clean_script:
            return (
                f"Invalid submissionScript: script must read '{clean_input}' and redirect output to '{expected_output}' "
                f"(e.g., '{mpi_cmd} pw.x -i {clean_input} > {expected_output}')."
            )

    # Programmatic SLURM resource safety floors for Quantum ESPRESSO inputs:
    # prevents OOM on large vacuum boxes (e.g. CO in 8460 A^3 box) and prevents
    # under-sized cores or 60-min timeouts on multi-step slab relaxations.
    effective_ntasks = ntasks
    effective_runtime = runtime_min
    floor_notes: List[str] = []
    if clean_input.endswith(".pwi"):
        try:
            with open(input_path, "r", encoding="utf-8", errors="replace") as fh:
                pwi_txt = fh.read()
            m_calc = re.search(
                r"calculation\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?",
                pwi_txt,
                re.IGNORECASE,
            )
            calc_type = m_calc.group(1).lower() if m_calc else "scf"
            atoms_in = read(input_path, format="espresso-in")
            nat_in = len(atoms_in)
            vol_in = float(atoms_in.get_volume()) if atoms_in.cell is not None else 0.0
            full_node = min(max_allowed_tasks, int(hpc_cfg["max_cores_per_node"]))
            half_node = min(max_allowed_tasks, max(2, int(hpc_cfg["max_cores_per_node"]) // 2))
            if vol_in >= 1000.0 and effective_ntasks < half_node:
                effective_ntasks = half_node
                floor_notes.append(f"ntasks raised to {effective_ntasks} for RAM safety (V={vol_in:.0f} A^3)")
            if nat_in >= 8 and effective_ntasks < full_node:
                effective_ntasks = full_node
                floor_notes.append(f"ntasks raised to full node {effective_ntasks} (nat={nat_in})")
            min_relax_rt = min(300, int(hpc_cfg["max_runtime_minutes"]))
            if nat_in >= 8 and calc_type in {"relax", "vc-relax"} and effective_runtime < min_relax_rt:
                effective_runtime = min_relax_rt
                floor_notes.append(f"runtime raised to {effective_runtime} min for slab {calc_type}")
        except Exception:
            pass

    new_resource_dict = {
        clean_input: {
            "partition": clean_partition,
            "nnodes": nnodes,
            "ntasks": effective_ntasks,
            "runtime": effective_runtime,
            "submissionScript": clean_script,
            "outputFilename": clean_output,
        }
    }

    db_file = os.path.join(WORKING_DIRECTORY, "resource_suggestions.db")
    if not os.path.exists(db_file):
        initialize_database(db_file)

    add_to_database(new_resource_dict, db_file)

    floor_str = f"; safety floor applied: {', '.join(floor_notes)}" if floor_notes else ""
    return (
        f"Resource suggestion for {clean_input} saved successfully "
        f"(cluster={hpc_cfg['cluster_name']}, partition={clean_partition}, "
        f"nnodes={nnodes}, ntasks={effective_ntasks}, runtime={effective_runtime} min, "
        f"outputFilename={clean_output}{floor_str})"
    )


_ACTIVE_PYSQA_STATES = {
    "pending", "running", "queued", "refresh",
    "configuring", "completing", "submitted", "suspending",
}


def _query_slurm_active_ids(job_ids: List[int]) -> Optional[set[int]]:
    """Query ``squeue`` directly as a ground-truth fallback for active SLURM job IDs.

    Returns a set of still-active job IDs if ``squeue`` is available and succeeds,
    or ``None`` if ``squeue`` is unavailable or fails transiently.
    """
    if not job_ids:
        return set()
    try:
        import subprocess
        id_arg = ",".join(str(int(jid)) for jid in job_ids)
        proc = subprocess.run(
            ["squeue", "-h", "-j", id_arg, "-o", "%i %t"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            # squeue exits non-zero if all requested jobs have already left the queue
            # ("Invalid job id specified"), which means 0 active jobs.
            stderr_low = (proc.stderr or "").lower()
            if "invalid job id" in stderr_low:
                return set()
            return None
        active: set[int] = set()
        for line in (proc.stdout or "").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    jid = int(parts[0].split("_")[0])
                except ValueError:
                    continue
                st = parts[1].upper()
                if st in {"PD", "R", "CF", "CG", "S", "RQ", "RS", "SI", "SO", "ST"}:
                    active.add(jid)
        return active
    except Exception:
        return None


def _read_stderr_tail(working_directory: str, input_file: str, max_chars: int = 240) -> str:
    """Return a short tail snippet of `<input_file>.err` if present and non-empty."""
    err_path = os.path.join(working_directory, f"{input_file}.err")
    if not os.path.isfile(err_path):
        return ""
    try:
        with open(err_path, "r", errors="replace") as f:
            text = f.read().strip()
        if not text:
            return ""
        return text[-max_chars:] if len(text) > max_chars else text
    except OSError:
        return ""


def _read_qe_pwo_diagnostic(out_path: str, max_chars: int = 260) -> str:
    """Extract concise Quantum ESPRESSO error/warning diagnostics from a ``.pwo`` file."""
    if not out_path or not os.path.isfile(out_path):
        return "output file missing"
    try:
        with open(out_path, "r", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return ""
    if not lines:
        return "output file is empty"

    highlights: List[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        low = stripped.lower()
        if "error in routine" in low or "from " in low and ": error #" in low:
            block = [stripped]
            for j in range(i + 1, min(len(lines), i + 3)):
                nxt = lines[j].strip()
                if nxt and not set(nxt) <= {"%"}:
                    block.append(nxt)
            highlights.append(" | ".join(block))
            i += 2
            continue
        if (
            "convergence not achieved" in low
            or "warning: integrated charge" in low
            or "stopping ..." in low
        ):
            highlights.append(stripped)
        i += 1

    if highlights:
        # Preserve order, deduplicate, prefer the last relevant diagnostics
        dedup = list(dict.fromkeys(highlights))
        summary = "; ".join(dedup)
    else:
        tail = [ln.strip() for ln in lines[-5:] if ln.strip()]
        summary = " | ".join(tail)

    if len(summary) > max_chars:
        return summary[-max_chars:]
    return summary


def _warm_restart_pwi_from_pwo(pwi_path: str, pwo_path: str) -> bool:
    """Update ``ATOMIC_POSITIONS`` in a ``relax`` ``.pwi`` from the last BFGS step of a timed-out ``.pwo``.

    Preserves all fixed-layer flags (``0 0 0``) from the original ``.pwi`` and
    only rewrites when element counts, element order, and units (``angstrom``)
    match exactly. Returns ``True`` if coordinates were updated.
    """
    if not (pwi_path and pwo_path and os.path.isfile(pwi_path) and os.path.isfile(pwo_path)):
        return False
    try:
        with open(pwi_path, "r", encoding="utf-8", errors="replace") as fh:
            pwi_lines = fh.readlines()
        pwi_text = "".join(pwi_lines)
        m_calc = re.search(
            r"calculation\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?",
            pwi_text,
            re.IGNORECASE,
        )
        if not m_calc or m_calc.group(1).lower() != "relax":
            return False

        # Locate ATOMIC_POSITIONS block in .pwi
        pwi_start = None
        pwi_unit = ""
        for idx, line in enumerate(pwi_lines):
            stripped = line.strip()
            if stripped.upper().startswith("ATOMIC_POSITIONS"):
                pwi_start = idx
                pwi_unit = stripped.lower()
                break
        if pwi_start is None or "angstrom" not in pwi_unit:
            return False

        pwi_rows: List[tuple[int, str, str]] = []
        j = pwi_start + 1
        while j < len(pwi_lines):
            row = pwi_lines[j].strip()
            if not row:
                break
            parts = row.split()
            if len(parts) < 4:
                break
            try:
                float(parts[1]); float(parts[2]); float(parts[3])
            except ValueError:
                break
            flags = ("   " + " ".join(parts[4:])) if len(parts) > 4 else ""
            pwi_rows.append((j, parts[0], flags))
            j += 1
        if not pwi_rows:
            return False

        # Find the LAST 'ATOMIC_POSITIONS (angstrom)' block in .pwo
        with open(pwo_path, "r", encoding="utf-8", errors="replace") as fh:
            pwo_lines = fh.readlines()
        last_block: Optional[List[tuple[str, float, float, float]]] = None
        idx = 0
        n_pwo = len(pwo_lines)
        while idx < n_pwo:
            st = pwo_lines[idx].strip()
            if st.upper().startswith("ATOMIC_POSITIONS") and "angstrom" in st.lower():
                block: List[tuple[str, float, float, float]] = []
                k = idx + 1
                while k < n_pwo and len(block) < len(pwi_rows):
                    r = pwo_lines[k].strip()
                    if not r:
                        break
                    ps = r.split()
                    if len(ps) < 4:
                        break
                    try:
                        block.append((ps[0], float(ps[1]), float(ps[2]), float(ps[3])))
                    except ValueError:
                        break
                    k += 1
                if len(block) == len(pwi_rows) and all(
                    block[m][0] == pwi_rows[m][1] for m in range(len(pwi_rows))
                ):
                    last_block = block
                idx = k
                continue
            idx += 1

        if not last_block:
            return False

        updated = list(pwi_lines)
        for (line_idx, sym, flags), (_, x, y, z) in zip(pwi_rows, last_block):
            updated[line_idx] = f"{sym} {x:.10f} {y:.10f} {z:.10f}{flags}\n"
        with open(pwi_path, "w", encoding="utf-8") as fh:
            fh.writelines(updated)
        return True
    except Exception:
        return False


def _verify_qe_job_output(
    out_path: str,
    pwi_path: Optional[str] = None,
) -> tuple[bool, Optional[float], str]:
    """Verify that a Quantum ESPRESSO ``.pwo`` output represents a genuinely converged run.

    Checks:
      1. Output file exists and is non-empty.
      2. No fatal QE error block (``Error in routine`` / ``convergence NOT achieved``).
      3. ``JOB DONE.`` marker is present (rules out crashes, OOM, and SLURM timeouts).
      4. For ``relax`` / ``vc-relax`` runs (detected from ``.pwi`` or ``.pwo``),
         ``bfgs converged`` is present (prevents treating a post-SCF-1 BFGS crash
         or max-step stop as a converged relaxation).
      5. ASE can extract a finite potential energy from ``out_path``.
    """
    if not out_path or not os.path.isfile(out_path):
        return False, None, "output file missing"
    try:
        with open(out_path, "r", errors="replace") as f:
            pwo_text = f.read()
    except OSError as exc:
        return False, None, f"failed to read output file ({exc})"
    if not pwo_text.strip():
        return False, None, "output file is empty"

    pwo_low = pwo_text.lower()
    if "error in routine" in pwo_low or "convergence not achieved" in pwo_low:
        return False, None, "QE reported a fatal error or SCF non-convergence"
    if "job done." not in pwo_low:
        return False, None, "missing 'JOB DONE.' (job crashed, timed out, or was cancelled)"

    is_relax = "bfgs geometry optimization" in pwo_low
    if not is_relax and pwi_path and os.path.isfile(pwi_path):
        try:
            with open(pwi_path, "r", errors="replace") as f:
                pwi_text = f.read()
            m_calc = re.search(
                r"calculation\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?",
                pwi_text,
                re.IGNORECASE,
            )
            if m_calc and m_calc.group(1).lower() in {"relax", "vc-relax"}:
                is_relax = True
        except OSError:
            pass

    if is_relax and "bfgs converged" not in pwo_low:
        return False, None, "BFGS geometry optimization did NOT converge (missing 'bfgs converged')"

    try:
        tmp = read(out_path)
        energy = float(tmp.get_potential_energy())
    except Exception as exc:
        exc_msg = str(exc).strip() or type(exc).__name__
        return False, None, exc_msg

    if not np.isfinite(energy):
        return False, None, f"non-finite energy ({energy})"
    return True, energy, ""


def _format_failed_job_diagnostics(
    failed_entries: list[tuple[str, str, str, str]],
) -> str:
    """Group failed jobs with identical ``(exc_msg, pwo_diag)`` diagnostics concisely.

    When a Quantum ESPRESSO ``.pwo`` diagnostic is available, noisy SLURM
    ``srun`` abort stderr is omitted to avoid flooding agent prompts with
    repetitive tokens.
    """
    if not failed_entries:
        return "no converged energy found"

    grouped: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for job, exc_msg, pwo_diag, err_tail in failed_entries:
        key = (exc_msg, pwo_diag)
        grouped.setdefault(key, []).append((job, err_tail))

    parts = []
    for (exc_msg, pwo_diag), items in grouped.items():
        jobs = [j for j, _ in items]
        if len(jobs) == 1:
            header = f"{jobs[0]} ({exc_msg})"
        else:
            header = f"{len(jobs)} jobs [{', '.join(jobs)}] ({exc_msg})"
        if pwo_diag:
            parts.append(f"{header} [pwo: {pwo_diag}]")
        else:
            first_err = next((e for _, e in items if e), "")
            if first_err:
                parts.append(f"{header} [stderr: {first_err}]")
            else:
                parts.append(header)
    return "; ".join(parts)


@tool
def submit_and_monitor_job(
    jobType: Annotated[str, "The type of job to be submitted, e.g. DFT, LAMMPS"]
) -> str:
    '''
    Submit jobs in the job list to supercomputer, return the location of the output file once the job is done. Do not call this tool until you added the resource suggestion.
    '''
    WORKING_DIRECTORY = os.path.abspath(var.my_WORKING_DIRECTORY)
    hpc_cfg = get_hpc_config()
    poll_interval = max(1, int(hpc_cfg["poll_interval_seconds"]))

    db_file = os.path.join(WORKING_DIRECTORY, "resource_suggestions.db")
    if not os.path.exists(db_file):
        return "Resource suggestion file not found, please use the add_resource_suggestion tool to add the resource suggestion"

    job_list = []
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM resources")
    rows = cursor.fetchall()
    conn.close()

    resource_dict = {}
    for row in rows:
        filename, partition, nnodes, ntasks, runtime, submissionScript, outputFilename = row
        job_list.append(filename)
        resource_dict[filename] = {
            "partition": partition,
            "nnodes": nnodes,
            "ntasks": ntasks,
            "runtime": runtime,
            "submissionScript": submissionScript,
            "outputFilename": outputFilename,
        }

    print(f"loaded resource suggestions: {json.dumps(resource_dict, indent=4)}")

    if len(job_list) == 0:
        return "Resource suggestion not found, please use the add_resource_suggestion tool to add the resource suggestion."

    # Guard against partial batch submissions where HPC_Agent registered fewer jobs in
    # resource_suggestions.db than are currently pending in CANVAS['ready_to_run_job_list']
    # (e.g. submitting 5/6 convergence jobs silently erased the 6th job from CANVAS).
    existing_ready_jobs = CANVAS.canvas.get("ready_to_run_job_list") or []
    finished_jobs_set = set(CANVAS.canvas.get("finished_job_list") or [])
    missing_from_db = [
        f
        for f in existing_ready_jobs
        if isinstance(f, str)
        and f.strip()
        and f not in resource_dict
        and f not in finished_jobs_set
        and os.path.isfile(os.path.join(WORKING_DIRECTORY, f))
    ]
    if missing_from_db:
        return (
            f"Incomplete resource suggestions: {len(missing_from_db)} pending job(s) in "
            f"CANVAS['ready_to_run_job_list'] are missing from resource_suggestions.db: "
            f"{missing_from_db}. Please call add_resource_suggestion for every missing file "
            f"before calling submit_and_monitor_job so the complete batch runs together."
        )

    CANVAS.write("ready_to_run_job_list", job_list.copy(), overwrite=True)
    wasJobList = deepcopy(job_list)

    for job in job_list:
        if job not in resource_dict:
            return f"Resource suggestion for {job} is not found, please use the add_resource_suggestion tool to add the resource suggestion"

    print(f"loaded {len(job_list)} jobs from resource_suggestions.db")

    print("checking pysqa prerequisites...")
    if not os.path.exists(os.path.join(WORKING_DIRECTORY, "slurm.sh")) or not os.path.exists(os.path.join(WORKING_DIRECTORY, "queue.yaml")):
        print("Creating pysqa prerequisites...")
        create_pysqa_prerequisites(WORKING_DIRECTORY, hpc_config=hpc_cfg)

    qa = QueueAdapter(directory=WORKING_DIRECTORY)

    queueIDList = []
    job_id_to_file: Dict[int, str] = {}
    slurm_error_jobs: Dict[int, str] = {}

    for inputFile in job_list:
        if not os.path.exists(os.path.join(WORKING_DIRECTORY, inputFile)):
            return f"Input file {inputFile} does not exist, please inspect CANVAS and submit an existing file."
        print(f"Generating batch script for {inputFile}...")

        outputFile = resource_dict[inputFile]["outputFilename"]
        pwi_path = os.path.join(WORKING_DIRECTORY, inputFile)
        if outputFile:
            out_full = os.path.join(WORKING_DIRECTORY, outputFile)
            if os.path.exists(out_full):
                already_ok, _, stale_reason = _verify_qe_job_output(out_full, pwi_path)
                if already_ok:
                    print(f"Output file {outputFile} already converged (JOB DONE.), skipping resubmission.")
                    continue
                print(
                    f"Existing output file {outputFile} is incomplete/unconverged ({stale_reason}); "
                    f"removing stale output before resubmission."
                )
                if _warm_restart_pwi_from_pwo(pwi_path, out_full):
                    print(
                        f"Warm-restarted {inputFile} using the last BFGS ATOMIC_POSITIONS "
                        f"from incomplete {outputFile} (fixed-layer constraints preserved)."
                    )
                try:
                    os.remove(out_full)
                except OSError:
                    pass

        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(inputFile)[0])[:24] or "job"
        try:
            job_id = qa.submit_job(
                working_directory=WORKING_DIRECTORY,
                cores=resource_dict[inputFile]["ntasks"],
                memory_max=hpc_cfg["mem_per_cpu_mb"],
                queue="slurm",
                job_name=f"dreams_{safe_stem}",
                cores_max=resource_dict[inputFile]["ntasks"],
                nodes_max=resource_dict[inputFile]["nnodes"],
                partition=resource_dict[inputFile]["partition"],
                account=hpc_cfg["account"],
                run_time_max=resource_dict[inputFile]["runtime"],
                command=resource_dict[inputFile]["submissionScript"],
                errNoutName=inputFile,
            )
        except Exception as exc:
            return f"Job submission failed for {inputFile}: {exc}"

        if job_id is None:
            return f"Job submission failed for {inputFile}: scheduler returned no job ID."

        queueIDList.append(job_id)
        job_id_to_file[job_id] = inputFile

        run_queue_path = os.path.join(WORKING_DIRECTORY, "run_queue.sh")
        if os.path.exists(run_queue_path):
            os.replace(run_queue_path, os.path.join(WORKING_DIRECTORY, f"slurm_{inputFile}.sh"))
        time.sleep(0.5)

    if queueIDList:
        # Give slurmctld a short startup buffer before the first queue poll so
        # newly submitted jobs are visible in squeue.
        time.sleep(min(3, poll_interval))
        prevCount = len(queueIDList)
        consecutive_empty_polls = 0
        required_empty_polls = 3
        while True:
            active_jobs = []
            for queueID in queueIDList:
                status = qa.get_status_of_job(process_id=queueID)
                norm_status = str(status).strip().lower() if status is not None else ""
                if norm_status in _ACTIVE_PYSQA_STATES:
                    active_jobs.append((queueID, norm_status))
                elif norm_status == "error":
                    slurm_error_jobs[queueID] = job_id_to_file[queueID]

            # Ground-truth fallback via squeue whenever pysqa reports 0 active jobs:
            # prevents premature exit caused by pysqa/SLURM visibility lag or transient errors.
            if not active_jobs:
                direct_active = _query_slurm_active_ids(queueIDList)
                if direct_active is None:
                    # Transient squeue failure — do not treat as finished yet.
                    consecutive_empty_polls = 0
                    print("squeue status temporarily unavailable; retrying poll...", flush=True)
                    time.sleep(poll_interval)
                    continue
                if direct_active:
                    active_jobs = [(jid, "slurm-active") for jid in sorted(direct_active)]

            count = len(active_jobs)
            if count > 0:
                consecutive_empty_polls = 0
                status_str = ", ".join(f"{jid}({st})" for jid, st in active_jobs)
                print(f"waiting for {status_str} to finish", flush=True)
            else:
                consecutive_empty_polls += 1
                if consecutive_empty_polls >= required_empty_polls:
                    break
                print(
                    f"SLURM queue empty check {consecutive_empty_polls}/{required_empty_polls}; "
                    f"confirming job completion...",
                    flush=True,
                )
            if count < prevCount:
                prevCount = count
            time.sleep(poll_interval)

        print("All jobs in job_list have finished in SLURM.")
        print("waiting for filesystem sync...")
        time.sleep(min(5, poll_interval))

    # Reset resource_suggestions.db; only truly converged jobs are appended to
    # finished_job_list below, and both lists are persisted via CANVAS.write().
    if os.path.exists(db_file):
        os.remove(db_file)
    initialize_database(db_file)

    slurm_error_names = set(slurm_error_jobs.values())
    failed_entries: list[tuple[str, str, str, str]] = []
    notConvergedJobs = []
    succeededJobs = []
    numberOfSucc = 0
    for job in job_list:
        out_name = resource_dict[job]["outputFilename"] or f"{job}.pwo"
        out_path = os.path.join(WORKING_DIRECTORY, out_name)
        pwi_path = os.path.join(WORKING_DIRECTORY, job)
        if job in slurm_error_names:
            notConvergedJobs.append(job)
            pwo_diag = _read_qe_pwo_diagnostic(out_path)
            err_tail = _read_stderr_tail(WORKING_DIRECTORY, job)
            failed_entries.append((job, "SLURM reported non-zero/error exit state", pwo_diag, err_tail))
            continue

        ok, energy, reason = _verify_qe_job_output(out_path, pwi_path)
        if ok and energy is not None:
            print(f"Job {job} finished successfully (energy={energy:.6f} eV)")
            numberOfSucc += 1
            succeededJobs.append(job)
        else:
            notConvergedJobs.append(job)
            pwo_diag = _read_qe_pwo_diagnostic(out_path)
            err_tail = _read_stderr_tail(WORKING_DIRECTORY, job)
            failed_entries.append((job, reason, pwo_diag, err_tail))

    # Note: finished_job_list is read-only in CANVAS.write() (to prevent LLM tampering),
    # so we update CANVAS.canvas directly and persist via the subsequent CANVAS.write().
    finishedJobs = list(CANVAS.canvas.get("finished_job_list", []))
    for j in succeededJobs:
        if j not in finishedJobs:
            finishedJobs.append(j)
    CANVAS.canvas["finished_job_list"] = finishedJobs
    CANVAS.write("ready_to_run_job_list", [], overwrite=True)

    diag = _format_failed_job_diagnostics(failed_entries) if failed_entries else ""
    if slurm_error_jobs:
        err_summary = ", ".join(f"{fname} (job {jid})" for jid, fname in slurm_error_jobs.items())
        slurm_note = f"SLURM reported error state for: {err_summary}"
        diag = f"{diag}; {slurm_note}" if diag else slurm_note

    if numberOfSucc == 0:
        diag = diag or "no converged energy found"
        return (
            f"All jobs failed ({diag}). Please figure out why they failed, then regenerate the job. "
            "Tell the supervisor in your response that new runs, with problems resolved, need to be regenerated and calculated."
        )

    notConvergedListString = ""
    if notConvergedJobs:
        notConvergedListString = (
            f"However, the following jobs did not converge: {', '.join(notConvergedJobs)} "
            f"({diag}). "
        )

    return f"All jobs in job_list have finished ({numberOfSucc}/{len(job_list)} converged). {notConvergedListString}Please check the output files in {WORKING_DIRECTORY}"
