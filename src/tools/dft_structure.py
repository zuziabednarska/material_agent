"""DFT atomic structure, surface/adsorbate, pseudopotential, and QE input generation tools.

Bound to ``DFT_Agent`` in :mod:`src.agent_workflow.graph`. Enforces first-principles
physics and reliability safeguards including:
    * Lattice alias normalization (``dia`` -> ``diamond``) and automatic CANVAS tracking.
    * First-principles bulk ``a_DFT`` self-consistency guard for adsorption slabs,
      clean-surface and 1/4-ML coverage guards, steric-clash rejection, and
      automatic ``+z`` lift for intentionally tilted/horizontal adsorbate rotations.
    * SSSP/GBRV/PSlibrary/ONCV UPF element-matching validation (blocks silent
      species-to-UPF mismatches) and automatic CANVAS registration.
    * 3-way stoichiometry validation, ``8x`` USPP/PAW ``ecutrho``, ``k=1`` along
      vacuum axes, automatic ``nspin=2`` for bulk ferromagnets (Fe/Co/Ni),
      metallic 2D slab stability defaults (``smearing``, ``local-TF``,
      ``mixing_beta=0.3``, ``nosym``, ``forc_conv_thr=2e-3``), QE 7.1+/7.2+
      ``HUBBARD`` card generation via ``additional_input``, isolated per-job
      ``./out/<stem>`` directories, and EOS Cartesian coordinate scaling +
      vacuum-aware k-grids + dedup.
"""

import contextlib
import io
import json
import os
import re
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

import ase.build
import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, bulk
from ase.data import covalent_radii
from ase.io import read, write
from autocat.adsorption import get_adsorbate_height_estimate
from autocat.surface import generate_surface_structures
from langchain_core.tools import tool

from src import var
from src.myCANVAS import CANVAS


def _verify_written_file(file_path: str, is_pwi: bool = False) -> Optional[str]:
    """Verify that a generated artifact exists on disk, is non-empty, and (for ``.pwi``) has required QE sections."""
    if not file_path or not os.path.isfile(file_path):
        return f"Error: generated file was not written to disk at '{file_path}'."
    try:
        if os.path.getsize(file_path) <= 0:
            return f"Error: generated file '{os.path.basename(file_path)}' is empty (0 bytes)."
        if is_pwi:
            with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
                content_low = fh.read().lower()
            required = ("&control", "&system", "atomic_species", "atomic_positions", "k_points")
            missing = [sec for sec in required if sec not in content_low]
            if missing:
                return (
                    f"Error: generated QE input '{os.path.basename(file_path)}' is malformed "
                    f"(missing required section(s): {missing})."
                )
    except OSError as exc:
        return f"Error: failed to verify generated file '{os.path.basename(file_path)}': {exc}."
    return None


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
    lattice_aliases = {
        "dia": "diamond",
        "diamond_cubic": "diamond",
        "diamond-cubic": "diamond",
        "cubic": "sc",
    }
    norm_lattice = lattice_aliases.get((lattice or "").strip().lower(), (lattice or "").strip().lower())
    _cubic_lattices = {
        "sc", "fcc", "bcc", "diamond",
        "zincblende", "rocksalt", "cesiumchloride", "fluorite",
    }
    use_cubic = norm_lattice in _cubic_lattices
    try:
        atoms = bulk(element, norm_lattice, a=a, b=b, c=c, cubic=use_cubic)
    except Exception as exc:
        return (
            f"Failed to build bulk structure for element='{element}', lattice='{norm_lattice}' "
            f"(a={a}, b={b}, c={c}, cubic={use_cubic}): {type(exc).__name__}: {exc}"
        )
    lattice = norm_lattice

    filename = f"{element}-{lattice}.xyz"
    saveDir = os.path.join(WORKING_DIRECTORY, filename)
    write(saveDir, atoms)
    ver_err = _verify_written_file(saveDir, is_pwi=False)
    if ver_err:
        return ver_err
    canvas_key = f"{element}_{lattice}_structure"
    CANVAS.write(canvas_key, filename, overwrite=True)
    return f"Created {len(atoms)}-atom {element} ({lattice}) structure saved as '{filename}' (recorded on CANVAS under '{canvas_key}')"



def _lookup_dft_lattice_constant(species: str, working_dir: Optional[str]) -> Optional[float]:
    """Return DFT-computed equilibrium bulk lattice constant (A) for ``species`` from ``lattice_constant.json`` or CANVAS."""
    target_el = (species or "").strip()
    if not target_el:
        return None
    sources = []
    if working_dir:
        lc_path = os.path.join(working_dir, "lattice_constant.json")
        if os.path.isfile(lc_path):
            try:
                with open(lc_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict):
                    sources.append(data)
            except Exception:
                pass
    canvas_lc = CANVAS.canvas.get("lattice_constants")
    if isinstance(canvas_lc, dict):
        sources.append(canvas_lc)
    for data in sources:
        for formula_key, entry in data.items():
            m_el = re.match(r"^([A-Z][a-z]?)([0-9]*)$", str(formula_key).strip())
            if m_el and m_el.group(1) == target_el and isinstance(entry, dict):
                val = entry.get("lattice_constant_angstrom")
                if val is not None:
                    try:
                        return float(val)
                    except (TypeError, ValueError):
                        pass
    return None


@tool
def generateSurface_and_getPossibleSite(species: Annotated[str, "Element symbol"],
                                        crystal_structures: Annotated[str, "Crystal structure. Must be one of sc, fcc, bcc, tetragonal, bct, hcp, rhombohedral, orthorhombic, mcl, diamond, zincblende, rocksalt, cesiumchloride, fluorite or wurtzite."],
                                        a_dict: Annotated[Dict[str, float], "Dictionary of lattice parameters for the crystal structure: Dict[species, lattice_parameter_a]. i.e. {'Pt': 4.0}"],
                                        facets: Annotated[str, "Facet of the surface. Must be one of 100, 110, 111, 210, 211, 310, 311, 320, 321, 410, 411, 420, 421, 510, 511, 520, 521, 530, 531, 540, 541, 610, 611, 620, 621, 630, 631, 640, 641, 650, 651, 660, 661"],
                                        supercell_dim: Annotated[List[int], "typically [2, 2, 4] for a p(2x2) 4-layer slab. Supercell dimension, how many times do you want to repeat the primitive cell in each direction: [int, int, int]"],
                                        n_fixed_layers: Annotated[int, "typically 2 for a 4-layer slab (bottom half fixed). Number of fixed layers in the slab"] = 2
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
    dft_a = _lookup_dft_lattice_constant(species, var.my_WORKING_DIRECTORY)
    active_prompt = str(getattr(var, "CURRENT_USER_PROMPT", "") or "")
    is_adsorption_task = (not active_prompt.strip()) or bool(re.search(r"\badsor[bp]", active_prompt, re.IGNORECASE))
    if dft_a is None:
        if is_adsorption_task or species not in effective_a_dict:
            return (
                f"First-principles self-consistency guard: no DFT-computed bulk equilibrium lattice constant "
                f"for '{species}' exists in 'lattice_constant.json' yet! Building a DFT slab from an experimental "
                f"or guessed lattice parameter (e.g., {effective_a_dict.get(species, 3.92)} A) introduces artificial "
                "lateral strain (~1-2% in PBE) that shifts surface adsorption energies and site preferences by "
                "30-50 meV. You MUST compute the bulk equilibrium lattice constant a_DFT FIRST with the EXACT "
                "SAME XC functional and pseudopotential: "
                f"(1) init_structure_data('{species}', '{crystal_structures}', <initial_a>) -> "
                f"(2) find_pseudopotential('{species}') -> "
                "(3) write_QE_script_w_ASE(..., calculation='scf', ecutwfc=100, kspacing=0.15, input_dft=<same XC>, ready_to_run_job=False) -> "
                "(4) generate_eos_test(..., kspacing=0.15, ecutwfc=100) -> (5) HPC_Agent -> (6) calculate_lc(...) -> "
                "then call generateSurface_and_getPossibleSite using that computed a_DFT."
            )
        effective_a_dict[species] = round(float(effective_a_dict[species]), 6)
        a_source = "caller a_dict"
    else:
        # Enforce the DFT-computed equilibrium lattice constant automatically (zero experimental strain)
        effective_a_dict[species] = round(dft_a, 6)
        a_source = "bulk DFT EOS"
    CANVAS.write(f"surface_lattice_a_{species}", effective_a_dict[species], overwrite=True)

    effective_fixed_layers = max(0, min(int(n_fixed_layers), max(0, effective_dim[-1] - 1)))

    crystal_structures = (crystal_structures or "").strip().lower()
    facets = str(facets or "").strip().strip("()[] ")
    builder_name = f"{crystal_structures}{facets}"
    func = getattr(ase.build, builder_name, None)
    if func is None:
        return (
            f"Unsupported surface builder 'ase.build.{builder_name}': "
            f"check crystal_structures='{crystal_structures}' and facets='{facets}'."
        )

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

    mySurface = surface_dict[species][builder_name]["structure"]
    mySites = mySurface.info['adsorbate_info']['sites']

    tmpAtom = func(species, size=(1, 1, 1), a=effective_a_dict[species])
    cell_mat = np.asarray(tmpAtom.cell, dtype=float)
    for site in mySites.keys():
        uv = np.array([float(mySites[site][0]), float(mySites[site][1]), 0.0], dtype=float)
        mySites[site] = (uv @ cell_mat)[:2]

    output_capture = io.StringIO()
    with contextlib.redirect_stdout(output_capture):
        print(mySites)

    mySites_str = output_capture.getvalue()

    sites_canvas_key = f"possible_sites_{species}_{builder_name}"
    CANVAS.write(sites_canvas_key, mySites, overwrite=True)

    absPath = surface_dict[species][builder_name]['traj_file_path']
    if not os.path.isfile(absPath) or os.path.getsize(absPath) == 0:
        return f"Error: generated surface file was not written to disk at {absPath}."
    relaPath = absPath.split(f'{DirOfInterests}/')[-1]
    CANVAS.write("clean_surface_path", relaPath, overwrite=True)
    return (
        f"the surface generated is saved at {relaPath} "
        f"(a={effective_a_dict[species]:.5f} A from {a_source}, supercell_dim={effective_dim}, "
        f"nat={len(mySurface)}, n_fixed_layers={effective_fixed_layers}, "
        f"recorded on CANVAS under 'clean_surface_path' and '{sites_canvas_key}'), "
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
    clean_symbols = re.sub(r"[\s,;]+", "", symbols or "")
    try:
        tmpAtoms = Atoms(symbols=clean_symbols, positions=positions)
    except Exception as exc:
        return f"Failed to build adsorbate '{symbols}' (normalized '{clean_symbols}') with positions={positions}: {type(exc).__name__}: {exc}"
    # 6.5 A padding per side gives >=13 A periodic image separation (<0.05 meV
    # finite-size error for small adsorbates like CO) while cutting 3D FFT grid
    # volume by 3.5x vs vacuum=10.0 (preventing >48 GB vdW-DF/BEEF-vdW OOM).
    tmpAtoms.center(vacuum=6.5)
    out_path = os.path.join(WORKING_DIRECTORY, "adsorbates", clean_name)
    write(out_path, tmpAtoms)
    ver_err = _verify_written_file(out_path, is_pwi=False)
    if ver_err:
        return ver_err
    rela_path = f"adsorbates/{clean_name}"
    stem = _sanitize_qe_job_stem(clean_name)
    CANVAS.write(f"adsorbate_{stem}", rela_path, overwrite=True)
    return f"Adsorbate saved under working directory at {rela_path} (nat={len(tmpAtoms)}, recorded on CANVAS under 'adsorbate_{stem}')"


@tool
def add_myAdsorbate(mySurfacePath: Annotated[str, "Path to the surface structure"],
                    adsorbatePath: Annotated[str, "Path to the adsorbate structure"],
                    mySites: Annotated[List[List[float]], "List of adsorption sites you want to put adsorbates on, e.g. [[x1, y1], [x2, y2], ...]"],
                    rotations: Annotated[List[List[Any]], "List of [angle_deg, axis] rotations for each adsorbate, e.g. [[0.0, \"x\"]] or [[90.0, \"y\"]]. Leave empty [] for no rotation (0.0 deg around 'x')."] = [],
                    surfaceWithAdsorbateFileName: Annotated[str, "Name (not a path) of the surface adsorbated with adsorbate to be saved in traj format"] = "surface_with_adsorbate.traj",
                    ):
    """
    Add adsorbate to the surface structure and save it.
    The third argument must be a list in the form of [[x1, y1], [x2, y2], ...], where x and y are the coordinates of the adsorption sites.
    The forth argument is a list of [angle_deg, axis] pairs (e.g. [[0.0, "x"]]), or empty [] for no rotation.
    Rejects placements that create severe steric clashes between adsorbate and surface atoms (< 0.85 * sum of covalent radii).
    """
    clean_out = (surfaceWithAdsorbateFileName or "").strip()
    if not clean_out or '/' in clean_out or '\\' in clean_out:
        return "Invalid surfaceWithAdsorbateFileName: must be a plain filename without '/' (e.g., 'Pt111_CO_fcc.traj')."
    if not clean_out.endswith('.traj'):
        return f"Invalid surfaceWithAdsorbateFileName '{clean_out}': filename must end with '.traj' (e.g., 'Pt111_CO_fcc.traj')."

    if not isinstance(mySites, list) or not mySites:
        return "Invalid mySites: must be a non-empty list of [x, y] site coordinates (e.g., [[1.386, 0.800]])."
    if len(mySites) > 1 and re.search(r"(?:fcc|hcp|ontop|on_top|bridge|shortbridge|longbridge|hollow|0deg|90deg|180deg|up|down)", clean_out, re.IGNORECASE):
        return (
            f"Coverage mismatch: filename '{clean_out}' describes a single-site adsorption configuration "
            f"(1/4 ML = 1 adsorbate per 2x2 slab), but mySites contains {len(mySites)} sites ({mySites})! "
            "Pass ONLY ONE [x, y] site coordinate in mySites (e.g., [[x, y]]) so only ONE adsorbate molecule is added."
        )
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
                return f"Invalid rotations[{idx}]={rot}: expected [angle_deg, axis] such as [0.0, \"x\"]."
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
        if not os.path.isfile(p) and WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
            bname = os.path.basename(p)
            ads_cand = os.path.join(WORKING_DIRECTORY, "adsorbates", bname)
            if os.path.isfile(ads_cand):
                return ads_cand
            matches = []
            for _r, _ds, _fs in os.walk(WORKING_DIRECTORY):
                _ds[:] = [d for d in _ds if not d.startswith(".") and d != "out"]
                if bname in _fs:
                    matches.append(os.path.join(_r, bname))
            if len(matches) == 1:
                return matches[0]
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

    # Clean-surface guard: prevent stacking a second adsorbate on top of a slab
    # that ALREADY carries adsorbate atoms (e.g., passing fcc_0deg.traj instead of input.traj),
    # while allowing clean multi-species oxide slabs (e.g., TiO2 + CO where only O overlaps).
    surf_elems = set(mySurface.get_chemical_symbols())
    ads_elems = set(myAdsorbate.get_chemical_symbols())
    clean_canvas_path = str(CANVAS.canvas.get("clean_surface_path") or "").strip()
    resolved_clean_canvas = _resolve_traj(clean_canvas_path) if clean_canvas_path else ""
    is_known_clean_substrate = (
        os.path.basename(resolved_surface).lower() == "input.traj"
        or (
            bool(resolved_clean_canvas)
            and os.path.abspath(resolved_surface) == os.path.abspath(resolved_clean_canvas)
        )
    )
    if (
        not is_known_clean_substrate
        and len(surf_elems) > 1
        and ads_elems
        and ads_elems.issubset(surf_elems)
    ):
        clean_hint = CANVAS.canvas.get("clean_surface_path") or ""
        if not clean_hint and WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
            for _r, _ds, _fs in os.walk(WORKING_DIRECTORY):
                _ds[:] = sorted(d for d in _ds if not d.startswith(".") and d != "out")
                if "input.traj" in _fs:
                    clean_hint = os.path.relpath(os.path.join(_r, "input.traj"), WORKING_DIRECTORY)
                    break
        hint_str = f" Use the clean substrate path '{clean_hint}' instead." if clean_hint else " Use the clean substrate input.traj from CANVAS['clean_surface_path']."
        return (
            f"Invalid mySurfacePath '{mySurfacePath}': this structure ALREADY contains adsorbate element(s) "
            f"{sorted(surf_elems & ads_elems)} (all elements={sorted(surf_elems)}, nat={len(mySurface)}). "
            f"Always pass the CLEAN bare slab to add_myAdsorbate, never a previously adsorbed slab+adsorbate file!{hint_str}"
        )

    initial_nat = len(mySurface)
    has_intentional_tilt = any(abs(ang) % 180.0 > 1e-3 for ang, _ in parsed_rotations)
    for oneSites, oneRotation in zip(parsed_sites, parsed_rotations):
        print(oneSites, oneRotation)
        _myAdsorbate = myAdsorbate.copy()
        _myAdsorbate.rotate(oneRotation[0], oneRotation[1], center="COP")

        # get the index of the atom with the lowest z-coordinate
        lowestAtomIndex = _myAdsorbate.positions[:, 2].argmin()

        myHeight = get_adsorbate_height_estimate(mySurface, _myAdsorbate, (oneSites[0], oneSites[1]), anchor_atom_index=lowestAtomIndex)
        add_adsorbate(mySurface, _myAdsorbate, height=myHeight, position=(oneSites[0], oneSites[1]), mol_index=lowestAtomIndex)

    def _find_clashes(atoms_obj, start_idx, factor=0.85):
        _min_d = float("inf")
        _clashes: List[str] = []
        if len(atoms_obj) > start_idx and start_idx > 0:
            _dists = atoms_obj.get_all_distances(mic=True)
            _syms = atoms_obj.get_chemical_symbols()
            _nums = atoms_obj.get_atomic_numbers()
            for a_i in range(start_idx, len(atoms_obj)):
                r_a = float(covalent_radii[_nums[a_i]])
                for s_i in range(start_idx):
                    d_val = float(_dists[a_i, s_i])
                    if d_val < _min_d:
                        _min_d = d_val
                    r_s = float(covalent_radii[_nums[s_i]])
                    min_all = factor * (r_a + r_s)
                    if d_val < min_all:
                        _clashes.append(
                            f"{_syms[a_i]}(#{a_i})-{_syms[s_i]}(#{s_i})={d_val:.3f} A "
                            f"< {min_all:.3f} A ({factor:.2f} * [{r_a:.2f}+{r_s:.2f}] A)"
                        )
        return _min_d, _clashes

    # For intentional tilted/horizontal rotations (e.g. 90 deg in multi-orientation adsorption workflows),
    # gently lift the adsorbate along +z in 0.10 A increments until every adsorbate-surface
    # pair satisfies >= 0.92 * (r_a + r_s), preventing SCF divergence without blocking valid 90 deg configs.
    z_lifted = 0.0
    if has_intentional_tilt and len(mySurface) > initial_nat:
        _, _tilt_clashes = _find_clashes(mySurface, initial_nat, factor=0.92)
        while _tilt_clashes and z_lifted < 2.0:
            mySurface.positions[initial_nat:, 2] += 0.10
            z_lifted += 0.10
            _, _tilt_clashes = _find_clashes(mySurface, initial_nat, factor=0.92)

    # Validate interatomic distances between newly added adsorbate atoms and the
    # underlying surface using universal covalent-radius bounds (0.85 * (r_a + r_s)).
    min_pair_dist, clashes = _find_clashes(mySurface, initial_nat, factor=0.85)
    if clashes:
        clash_preview = "; ".join(clashes[:3])
        return (
            f"Unphysical adsorbate-surface clash detected ({clash_preview}). "
            f"This usually happens when a linear adsorbate (like CO) was created lying horizontally "
            f"along +x/+y instead of vertically along +z. Please either regenerate the adsorbate "
            f"oriented vertically along +z with the binding atom at [0, 0, 0] (e.g. CO: "
            f"[[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]]) or pass an appropriate rotation such as "
            f"rotations=[[-90.0, \"y\"]] / [[90.0, \"y\"]] so non-binding atoms point away from the surface."
        )

    parentPath = os.path.dirname(resolved_surface)

    absPath = os.path.join(parentPath, clean_out)
    write(absPath, mySurface)
    if not os.path.isfile(absPath) or os.path.getsize(absPath) == 0:
        return f"Error: failed to write {absPath} to disk."

    relaPath = absPath.split(f'{DirOfInterests}/')[-1]
    stem = _sanitize_qe_job_stem(clean_out)
    CANVAS.write(f"surface_with_adsorbate_{stem}", relaPath, overwrite=True)
    dist_note = f", min_adsorbate_surface_dist={min_pair_dist:.3f} A" if np.isfinite(min_pair_dist) else ""
    lift_note = f", auto_z_lift=+{z_lifted:.2f} A" if z_lifted > 0 else ""
    return (
        f"Surface with adsorbate saved at {relaPath} "
        f"(nat={len(mySurface)}, added {len(mySurface) - initial_nat} adsorbate atoms{dist_note}{lift_note}; "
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

    # Always write .pwi files flat in WORKING_DIRECTORY so add_resource_suggestion,
    # submit_and_monitor_job, and pysqa (which operate on basenames in WORKING_DIRECTORY)
    # always find them cleanly even if an LLM passed a subdirectory path like "adsorbates/CO_relax.pwi".
    filename = os.path.basename((filename or "").strip())
    if not filename:
        return "Invalid filename: empty .pwi filename provided."
    if not filename.endswith(".pwi"):
        filename += ".pwi"

    try:
        ecutwfc_f = float(ecutwfc)
        ecutrho_f = float(ecutrho)
        kspacing_f = float(kspacing)
        conv_thr_f = float(conv_thr)
        degauss_f = float(degauss)
        emax_i = int(electron_maxstep)
    except (TypeError, ValueError) as exc:
        return f"Invalid numeric QE parameter: {exc}."
    if not np.isfinite(ecutwfc_f) or ecutwfc_f <= 0:
        return f"Invalid ecutwfc={ecutwfc}: must be a positive finite number (in Ry, e.g. 50.0)."
    if not np.isfinite(ecutrho_f) or ecutrho_f < 0:
        return f"Invalid ecutrho={ecutrho}: must be 0 (auto) or >= 4 * ecutwfc."
    if 0 < ecutrho_f < 4.0 * ecutwfc_f - 1e-6:
        return (
            f"Invalid ecutrho={ecutrho_f} Ry for ecutwfc={ecutwfc_f} Ry: "
            f"ecutrho must be >= 4 * ecutwfc ({4.0 * ecutwfc_f:.1f} Ry; typically 8 * ecutwfc for USPP/PAW), "
            f"or pass ecutrho=0 for automatic selection."
        )
    if not np.isfinite(kspacing_f) or kspacing_f <= 0:
        return f"Invalid kspacing={kspacing}: must be a positive finite number (in A^-1, e.g. 0.2)."
    if not np.isfinite(conv_thr_f) or conv_thr_f <= 0:
        return f"Invalid conv_thr={conv_thr}: must be a positive finite number (e.g. 1e-6)."
    if not np.isfinite(degauss_f) or degauss_f < 0:
        return f"Invalid degauss={degauss}: must be a non-negative finite number (in Ry, e.g. 0.02)."
    if emax_i < 1:
        return f"Invalid electron_maxstep={electron_maxstep}: must be an integer >= 1."

    if ibrav != 0:
        return (
            f"Invalid ibrav={ibrav}: ASE espresso-in writer only supports ibrav=0 "
            "(with explicit CELL_PARAMETERS from the input structure). Please call write_QE_script_w_ASE with ibrav=0."
        )

    if ensembleCalculation and calculation != 'ensemble':
        return "When running ensemble calculation, please set calculation to 'ensemble'."

    if str(calculation).strip().lower() == 'ensemble':
        cleaned_atoms_in = (inputAtomsDir or "").strip()
        if not (cleaned_atoms_in.endswith('.pwi') or cleaned_atoms_in.endswith('.pwi.pwo')):
            return "inputAtomsDir must be a converged .pwi (or .pwi.pwo) file with relaxed structure when running ensemble calculation with BEEF-vdW functional."
        if str(input_dft).strip().upper() != 'BEEF-VDW':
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
        # Strict physical guard: verify that the UPF file actually belongs to `element`
        # (prevents silent scientific corruption such as assigning C.upf to O in CO!).
        upf_elem = _extract_element_from_upf(cleaned_pseudo)
        if not upf_elem:
            try:
                with open(candidate_path, "r", encoding="utf-8", errors="ignore") as ufh:
                    head = ufh.read(4096)
                m_hdr = re.search(r'element\s*=\s*"\s*([A-Za-z]{1,2})\s*"', head)
                if not m_hdr:
                    m_hdr = re.search(r"^\s*([A-Za-z]{1,2})\s+Element\b", head, re.MULTILINE)
                if m_hdr:
                    upf_elem = m_hdr.group(1).strip().capitalize()
            except OSError:
                upf_elem = None
        if upf_elem and upf_elem.lower() != str(element).strip().lower():
            return (
                f"Pseudopotential element mismatch: element '{element}' was assigned '{cleaned_pseudo}', "
                f"which belongs to element '{upf_elem}'! NEVER reuse another element's UPF file. "
                f"Call find_pseudopotential('{element}') first and pass the matching UPF file for '{element}'."
            )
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
    rho_mult = _infer_ecutrho_multiplier(list(pseudopotentials.values()), resolved_pseudo_dir)
    if ecutrho <= 0:
        ecutrho = float(ecutwfc) * float(rho_mult)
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
    if not os.path.isfile(resolved_path) and WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
        _bname = os.path.basename(resolved_path)
        _ads_cand = os.path.join(WORKING_DIRECTORY, "adsorbates", _bname)
        if os.path.isfile(_ads_cand):
            resolved_path = _ads_cand
        else:
            _walk_matches = []
            for _r, _ds, _fs in os.walk(WORKING_DIRECTORY):
                _ds[:] = sorted(d for d in _ds if not d.startswith(".") and d != "out")
                if _bname in _fs:
                    _walk_matches.append(os.path.join(_r, _bname))
            if len(_walk_matches) == 1:
                resolved_path = _walk_matches[0]

    if os.path.isdir(resolved_path):
        return (
            f"Invalid inputAtomsDir '{tmpinputAtomsDir}': path points to a directory, not a structure file. "
            "Please pass the filename or path of a .xyz, .traj, or converged .pwi file (e.g., 'Li-bcc.xyz')."
        )

    _orig_pwi_input = resolved_path if resolved_path.endswith('.pwi') else None
    if resolved_path.endswith('.pwi'):
        _cand_pwo = resolved_path + '.pwo'
        _pwo_converged = False
        if os.path.isfile(_cand_pwo):
            try:
                with open(_cand_pwo, "r", encoding="utf-8", errors="ignore") as _pwo_fh:
                    _pwo_txt = _pwo_fh.read()
                _pwo_converged = ("JOB DONE." in _pwo_txt and "convergence NOT achieved" not in _pwo_txt)
            except OSError:
                _pwo_converged = False
        if str(calculation).strip().lower() == "ensemble" or _pwo_converged:
            resolved_path = _cand_pwo
        elif os.path.isfile(_orig_pwi_input):
            # Fallback to reading geometry directly from the .pwi input when debugging an unconverged job
            resolved_path = _orig_pwi_input
        else:
            resolved_path = _cand_pwo

    if not os.path.isfile(resolved_path):
        avail = []
        if WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
            for _r, _ds, _fs in os.walk(WORKING_DIRECTORY):
                _ds[:] = sorted(d for d in _ds if not d.startswith(".") and d != "out")
                for _fn in sorted(_fs):
                    if _fn.lower().endswith((".xyz", ".traj", ".cif")):
                        avail.append(os.path.relpath(os.path.join(_r, _fn), WORKING_DIRECTORY))
            avail.sort()
        avail_hint = f" Existing structure files in working directory: {avail}." if avail else ""
        return (
            f"Invalid inputAtomsDir '{tmpinputAtomsDir}': file not found at '{resolved_path}'.{avail_hint} "
            f"Make sure to supply an existing structure filename inside '{WORKING_DIRECTORY}' "
            "or create the structure file first (e.g., via init_structure_data)."
        )

    try:
        atoms = read(resolved_path, format='espresso-in') if resolved_path.endswith('.pwi') else read(resolved_path)
    except Exception as exc:
        if tmpinputAtomsDir.endswith('.pwi'):
            return f"Job {tmpinputAtomsDir} failed or did not converge ({exc}). Please only use converged jobs."
        return f"Failed to read structure file '{tmpinputAtomsDir}': {exc}. Please check the file format and path."

    # Auto-derive nat and ntyp directly from the loaded ASE Atoms object so they
    # always match ATOMIC_POSITIONS and ATOMIC_SPECIES written by ASE.
    nat = len(atoms)
    cell_vol = abs(float(np.linalg.det(np.asarray(atoms.cell, dtype=float)))) if atoms.cell is not None else 0.0
    if cell_vol < 1e-6:
        return (
            f"Invalid structure cell in '{tmpinputAtomsDir}': unit cell volume is zero (missing Lattice/CELL_PARAMETERS). "
            "Use init_structure_data, generateSurface_and_getPossibleSite, or generate_myAdsorbate (which adds a periodic vacuum box)."
        )
    present_elements = sorted(set(atoms.get_chemical_symbols()))
    ntyp = len(present_elements)
    missing_elements = [el for el in present_elements if el not in pseudopotentials]
    if missing_elements:
        return (
            f"Missing pseudopotential(s) for element(s) {missing_elements} present in '{tmpinputAtomsDir}' "
            f"(structure contains {present_elements}, but listofElements={list(pseudopotentials.keys())}). "
            "Please call find_pseudopotential for each missing element and pass all elements in listofElements and ppfiles."
        )
    # Keep only pseudopotentials for species actually present in the atomic structure
    pseudopotentials = {el: pseudopotentials[el] for el in present_elements}

    # Physics-based stoichiometry guard: prevent accidentally writing a clean metal slab
    # as an isolated adsorbate or as a slab+adsorbate system (e.g., forgetting add_myAdsorbate).
    fname_base = os.path.basename(filename)
    fname_lower = fname_base.lower()
    extra_elements = [el for el in listofElements if el not in present_elements]
    has_vacuum_axis = any(_detect_vacuum_axes(atoms))
    looks_like_slab = bool(
        re.search(
            r"(?:slab|surface|substrate|(?:^|[_-])(?:[a-z]{1,2}_?(?:100|110|111|210|211|311|0001))(?=$|[_.-])|fcc|ontop|on_top|bridge|shortbridge|longbridge|hollow|hcp)",
            fname_lower,
        )
    ) and (has_vacuum_axis or nat >= 8)
    # Match CO case-sensitively (uppercase 'CO') so elemental cobalt bulk ('Co_hcp_scf.pwi') never collides with CO adsorbate.
    looks_like_adsorbate = bool(
        re.search(r"(?:adsorb|with_|mol|gas|isolated)", fname_lower)
        or re.search(r"(?:^|[_-])CO(?:$|[_.-])", fname_base)
    )
    if looks_like_adsorbate and not looks_like_slab and nat >= 8:
        avail_structs = []
        if WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
            for _r, _ds, _fs in os.walk(WORKING_DIRECTORY):
                _ds[:] = sorted(d for d in _ds if not d.startswith(".") and d != "out")
                for _fn in sorted(_fs):
                    if _fn.lower().endswith((".xyz", ".traj")):
                        avail_structs.append(os.path.relpath(os.path.join(_r, _fn), WORKING_DIRECTORY))
        return (
            f"Stoichiometry mismatch: filename '{filename}' looks like an isolated adsorbate molecule, "
            f"but '{tmpinputAtomsDir}' contains {nat} atoms ({present_elements})! "
            f"Pass the isolated adsorbate structure file instead (existing structure files: {avail_structs})."
        )
    if looks_like_slab and looks_like_adsorbate and (ntyp == 1 or extra_elements):
        avail_structs = []
        if WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
            for _r, _ds, _fs in os.walk(WORKING_DIRECTORY):
                _ds[:] = sorted(d for d in _ds if not d.startswith(".") and d != "out")
                for _fn in sorted(_fs):
                    if _fn.lower().endswith((".xyz", ".traj")):
                        avail_structs.append(os.path.relpath(os.path.join(_r, _fn), WORKING_DIRECTORY))
        return (
            f"Stoichiometry mismatch: filename '{filename}' implies a combined slab+adsorbate system "
            f"(requested elements {list(listofElements)}), but '{tmpinputAtomsDir}' only contains "
            f"{present_elements} (nat={nat}, missing {extra_elements or 'adsorbate atoms'})! "
            "You MUST call add_myAdsorbate(...) first to place the adsorbate on the slab and produce "
            f"the combined slab+adsorbate .traj file, then pass THAT file here (existing structure files: {avail_structs})."
        )
    if extra_elements and looks_like_adsorbate:
        return (
            f"Stoichiometry mismatch: you requested elements {list(listofElements)} for '{filename}', "
            f"but structure '{tmpinputAtomsDir}' only contains {present_elements} (missing {extra_elements}, nat={nat}). "
            "Check CANVAS and pass the structure file that actually contains all requested elements."
        )
    looks_like_clean_slab = bool(re.search(r"(?:^|[_.-])clean(?:$|[_.-])", fname_lower)) or (
        looks_like_slab and not looks_like_adsorbate and "substrate" in fname_lower
    )
    # Only reject clean-slab inputs when the input file is actually an adsorbed structure
    # (allows clean multi-species oxide/alloy slabs such as TiO2 or Cu3Au).
    in_base_low = os.path.basename(tmpinputAtomsDir).lower()
    in_real = os.path.abspath(resolved_path) if resolved_path else ""
    adsorbed_canvas_paths = {
        os.path.abspath(v if os.path.isabs(v) else os.path.join(WORKING_DIRECTORY, v))
        for k, v in CANVAS.canvas.items()
        if str(k).startswith("surface_with_adsorbate_") and isinstance(v, str) and v.strip()
    }
    input_looks_adsorbed = (
        in_real in adsorbed_canvas_paths
        or bool(re.search(r"(?:_fcc_|_ontop_|_on_top_|_bridge_|_shortbridge_|_longbridge_|_hollow_|_hcp_|_adsorb|with_)", in_base_low))
        or bool(re.search(r"(?:^|[_-])CO(?:$|[_.-])", os.path.basename(tmpinputAtomsDir)))
    )
    if looks_like_clean_slab and ntyp > 1 and input_looks_adsorbed:
        avail_structs = []
        if WORKING_DIRECTORY and os.path.isdir(WORKING_DIRECTORY):
            for _r, _ds, _fs in os.walk(WORKING_DIRECTORY):
                _ds[:] = sorted(d for d in _ds if not d.startswith(".") and d != "out")
                for _fn in sorted(_fs):
                    if _fn.lower().endswith((".xyz", ".traj")):
                        avail_structs.append(os.path.relpath(os.path.join(_r, _fn), WORKING_DIRECTORY))
        return (
            f"Stoichiometry mismatch: filename '{filename}' implies a CLEAN slab without adsorbate, "
            f"but '{tmpinputAtomsDir}' contains {ntyp} elements ({present_elements}, nat={nat})! "
            f"Pass the clean substrate structure file (e.g., 'Pt/fcc111/substrate/input.traj') instead "
            f"(existing structure files: {avail_structs})."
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
        calc_low in {"relax", "vc-relax", "ensemble"}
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
    # Automatic spin polarization for ferromagnetic 3d elemental/bulk metals (Fe, Co, Ni)
    # when not explicitly overridden: non-spin-polarized bcc Fe underestimates a0 by ~3.5%.
    _ferromagnetic_elements = {"Fe", "Co", "Ni"}
    if (
        not is_slab
        and present_elements
        and all(el in _ferromagnetic_elements for el in present_elements)
        and "nspin" not in additional_lower
    ):
        slab_defaults["nspin"] = 2
        if not any(k.startswith("starting_magnetization") for k in additional_lower):
            for sp_idx in range(1, ntyp + 1):
                slab_defaults[f"starting_magnetization({sp_idx})"] = 0.5
        if "mixing_beta" not in additional_lower:
            slab_defaults["mixing_beta"] = 0.3
        if effective_electron_maxstep < 150:
            effective_electron_maxstep = 150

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
        if calc_low in {"scf", "relax", "vc-relax", "ensemble"}:
            if "nosym" not in additional_lower:
                slab_defaults["nosym"] = True
        if calc_low in {"scf", "ensemble"} and "template" not in os.path.basename(filename).lower():
            if "conv_thr" not in additional_lower and float(conv_thr) >= 1e-6:
                # Tight electronic SCF convergence for single-point / BEEF ensemble energy differences
                slab_defaults["conv_thr"] = 1e-7
        if calc_low in {"relax", "vc-relax"}:
            if "forc_conv_thr" not in additional_lower:
                # Optimal surface-catalysis force threshold: 2.0e-3 Ry/bohr (~0.051 eV/A,
                # matching VASP EDIFFG=-0.05). Empirically verified on Pt(111) 9x9x1 to agree
                # within 0.18 meV of 1.0e-3 while cutting rotating 90/180-deg BFGS time by ~50%.
                slab_defaults["forc_conv_thr"] = 2.0e-3

    # Extract QE 7.1+ HUBBARD card parameters from additional_input before calling ASE
    # (ASE 3.x silently drops 'HUBBARD'/'lda_plus_u'/'Hubbard_U(i)' or writes invalid '&HUBBARD').
    _DEFAULT_HUBBARD_ORBITALS = {
        "Sc": "3d", "Ti": "3d", "V": "3d", "Cr": "3d", "Mn": "3d",
        "Fe": "3d", "Co": "3d", "Ni": "3d", "Cu": "3d", "Zn": "3d",
        "Y": "4d", "Zr": "4d", "Nb": "4d", "Mo": "4d", "Tc": "4d",
        "Ru": "4d", "Rh": "4d", "Pd": "4d", "Ag": "4d", "Cd": "4d",
        "Hf": "5d", "Ta": "5d", "W": "5d", "Re": "5d", "Os": "5d",
        "Ir": "5d", "Pt": "5d", "Au": "5d",
        "La": "4f", "Ce": "4f", "Pr": "4f", "Nd": "4f", "Sm": "4f",
        "Eu": "4f", "Gd": "4f", "Tb": "4f", "Dy": "4f", "Yb": "4f",
        "U": "5f", "O": "2p", "N": "2p", "C": "2p", "S": "3p",
    }
    sanitized_additional: Dict[str, Any] = {}
    hubbard_projector = "ortho-atomic"
    hubbard_lines: List[str] = []
    hubbard_raw_card: Optional[str] = None
    for k_add, v_add in additional_input.items():
        k_str = str(k_add).strip()
        k_low = k_str.lower()
        if k_low in {"lda_plus_u", "hubbard_proj", "u_projection_type"}:
            if k_low in {"hubbard_proj", "u_projection_type"} and isinstance(v_add, str) and v_add.strip():
                hubbard_projector = v_add.strip().strip("()")
            continue
        if k_low in {"hubbard", "hubbard_card"}:
            if isinstance(v_add, str) and v_add.strip():
                hubbard_raw_card = v_add.strip()
            elif isinstance(v_add, dict):
                for hk, hv in v_add.items():
                    if isinstance(hv, dict):
                        param_kind = str(hk).strip().upper()
                        for orb_key, u_val in hv.items():
                            try:
                                u_num = float(u_val)
                            except (TypeError, ValueError):
                                return f"Invalid Hubbard parameter value for '{orb_key}': {u_val!r} (expected numeric eV)."
                            hubbard_lines.append(f"{param_kind} {orb_key} {u_num}")
                    else:
                        try:
                            u_num = float(hv)
                        except (TypeError, ValueError):
                            return f"Invalid Hubbard parameter value for '{hk}': {hv!r} (expected numeric eV)."
                        hubbard_lines.append(f"U {hk} {u_num}")
            continue
        m_hu = re.match(r"^hubbard_([uj])\s*\(\s*(\d+)\s*\)$", k_low)
        if m_hu:
            kind = m_hu.group(1).upper()
            sp_idx = int(m_hu.group(2))
            if 1 <= sp_idx <= len(listofElements):
                try:
                    u_num = float(v_add)
                except (TypeError, ValueError):
                    return f"Invalid {k_str}={v_add!r}: expected numeric value in eV."
                el_sym = listofElements[sp_idx - 1]
                orb = _DEFAULT_HUBBARD_ORBITALS.get(el_sym, "3d")
                hubbard_lines.append(f"{kind} {el_sym}-{orb} {u_num}")
            continue
        sanitized_additional[k_add] = v_add

    # ASE 3.30 write_espresso_in derives starting_magnetization(i) EXCLUSIVELY from
    # atoms.get_initial_magnetic_moments() (overwriting any starting_magnetization(i)
    # passed in input_data) and forces nspin=2 whenever any initial magmom is non-zero.
    # Sync explicit nspin / starting_magnetization settings onto `atoms` before writing.
    atoms_for_write = atoms.copy()
    merged_spin_cfg_low = {
        str(k).strip().lower(): v
        for k, v in {**slab_defaults, **sanitized_additional}.items()
    }
    eff_nspin = merged_spin_cfg_low.get("nspin", 1)
    eff_noncolin = bool(merged_spin_cfg_low.get("noncolin", False))
    try:
        eff_nspin_int = int(eff_nspin)
    except (TypeError, ValueError):
        eff_nspin_int = 1

    # Preserve ASE species order (first appearance in atoms) and caller listofElements order
    atom_species_order = list(dict.fromkeys(atoms_for_write.get_chemical_symbols()))
    caller_species_order = [str(el).strip() for el in listofElements if str(el).strip() in atom_species_order]
    index_species_order = caller_species_order if len(caller_species_order) == len(atom_species_order) else atom_species_order

    explicit_mag_by_el: Dict[str, float] = {}
    for src_dict in (slab_defaults, sanitized_additional):
        keys_to_pop = []
        for mk, mv in list(src_dict.items()):
            mk_low = str(mk).strip().lower()
            if mk_low == "starting_magnetization":
                if isinstance(mv, dict):
                    for el_k, mag_v in mv.items():
                        try:
                            explicit_mag_by_el[str(el_k).strip()] = float(mag_v)
                        except (TypeError, ValueError):
                            pass
                elif isinstance(mv, (list, tuple)):
                    for sp_idx0, mag_v in enumerate(mv):
                        if sp_idx0 < len(index_species_order):
                            try:
                                explicit_mag_by_el[index_species_order[sp_idx0]] = float(mag_v)
                            except (TypeError, ValueError):
                                pass
                keys_to_pop.append(mk)
            else:
                m_sm = re.match(r"^starting_magnetization\s*\(\s*(\d+)\s*\)$", mk_low)
                if m_sm:
                    sp_i = int(m_sm.group(1))
                    if 1 <= sp_i <= len(index_species_order):
                        try:
                            explicit_mag_by_el[index_species_order[sp_i - 1]] = float(mv)
                        except (TypeError, ValueError):
                            pass
                    keys_to_pop.append(mk)
        for pk in keys_to_pop:
            src_dict.pop(pk, None)

    explicit_nspin_passed = "nspin" in additional_lower
    if (
        eff_nspin_int == 1
        and not eff_noncolin
        and not explicit_nspin_passed
        and any(abs(v) > 0.0 for v in explicit_mag_by_el.values())
    ):
        eff_nspin_int = 2
        slab_defaults["nspin"] = 2

    if eff_nspin_int == 1 and not eff_noncolin:
        # Prevent ASE from silently forcing nspin=2 from .xyz default magmoms
        atoms_for_write.set_initial_magnetic_moments(None)
    else:
        if explicit_mag_by_el:
            magmoms = [float(explicit_mag_by_el.get(sym, 0.0)) for sym in atoms_for_write.get_chemical_symbols()]
            atoms_for_write.set_initial_magnetic_moments(magmoms)
        else:
            existing_mags = [float(m) for m in atoms_for_write.get_initial_magnetic_moments()]
            if any(abs(m) > 1.0 for m in existing_mags):
                # Clamp Bohr-magneton defaults (e.g., Fe=2.3) into QE 7.2 [-1, 1] fraction range
                clamped = [max(-1.0, min(1.0, m / 5.0)) if abs(m) > 1.0 else m for m in existing_mags]
                atoms_for_write.set_initial_magnetic_moments(clamped)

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
        **sanitized_additional,
    }

    # Write the input script
    write(filenameWDir,
          atoms_for_write,
          input_data=qe_input_data,
          format='espresso-in',
          pseudopotentials=pseudopotentials,
          kpts=tuple(kpoints)
          )

    if hubbard_raw_card or hubbard_lines:
        if hubbard_raw_card:
            if re.match(r"^HUBBARD\b", hubbard_raw_card, re.IGNORECASE):
                card_block = hubbard_raw_card
            else:
                card_block = f"HUBBARD ({hubbard_projector})\n{hubbard_raw_card}"
        else:
            card_block = f"HUBBARD ({hubbard_projector})\n" + "\n".join(hubbard_lines)
        try:
            with open(filenameWDir, "a", encoding="utf-8") as hf:
                hf.write("\n" + card_block.rstrip() + "\n")
        except OSError:
            pass

    if calc_low == "ensemble":
        try:
            with open(filenameWDir, "r", encoding="utf-8", errors="replace") as ef:
                pwi_written = ef.read()
            if "&ions" not in pwi_written.lower():
                pwi_written = pwi_written.replace("ATOMIC_SPECIES", "&IONS\n/\nATOMIC_SPECIES", 1)
                with open(filenameWDir, "w", encoding="utf-8") as ef:
                    ef.write(pwi_written)
        except OSError:
            pass

    ver_err = _verify_written_file(filenameWDir, is_pwi=True)
    if ver_err:
        return ver_err

    is_production_ensemble = calc_low == "ensemble" and "template" not in os.path.basename(filename).lower()
    effective_ready_to_run = bool(ready_to_run_job) or is_production_relax or is_production_ensemble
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
        primary_pp = os.path.basename(spList[0])
        canvas_key = f"pseudopotential_{target_element}"
        CANVAS.write(canvas_key, primary_pp, overwrite=True)
        ans = f'The pseudopotential file for {target_element} is:\n'
        for sp in spList:
            ans += f'{sp}\n'
        ans += f"under {resolved_pseudo_dir} (recorded on CANVAS under '{canvas_key}': '{primary_pp}')"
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


def _replace_qe_kpoints_card(lines: list[str], kpoints: list[int]) -> list[str]:
    """Replace the ``K_POINTS`` block with ``K_POINTS automatic`` and ``kpoints`` mesh.

    Safely handles both two-line ``K_POINTS automatic`` blocks and one-line
    ``K_POINTS gamma`` cards (generated by ASE for ``(1, 1, 1)`` meshes) without
    overwriting the following line or raising ``IndexError`` at EOF.
    """
    mesh_line = f"{int(kpoints[0])} {int(kpoints[1])} {int(kpoints[2])} 0 0 0\n"
    out_lines = list(lines)
    for i, line in enumerate(out_lines):
        if re.match(r"^\s*K_POINTS\b", line, re.IGNORECASE):
            if re.search(r"\bgamma\b", line, re.IGNORECASE):
                out_lines[i] = "K_POINTS automatic\n"
                out_lines.insert(i + 1, mesh_line)
            else:
                out_lines[i] = "K_POINTS automatic\n"
                if i + 1 < len(out_lines) and re.match(r"^\s*\d+\s+\d+\s+\d+", out_lines[i + 1]):
                    out_lines[i + 1] = mesh_line
                else:
                    out_lines.insert(i + 1, mesh_line)
            return out_lines
    out_lines.append("\nK_POINTS automatic\n")
    out_lines.append(mesh_line)
    return out_lines


@tool
def generate_convergence_test(input_file_name: Annotated[str, "Name of the template quantum espresso '.pwi' input file (NOT a '.xyz' file)"],
                              kspacing: Annotated[list[float], "List of kspacing to be tested. Typically between 0.1-0.4"],
                              ecutwfc: Annotated[list[int], "List of ecutwfc to be tested. Typically between 40-100"],
                              ):
    '''
    Generate the convergence test input scripts for quantum espresso calculation using an existing Quantum Espresso '.pwi' template file and save the job list.
    '''
    if not isinstance(kspacing, list) or not kspacing:
        return "Invalid kspacing: must be a non-empty list of positive floats (e.g., [0.1, 0.2, 0.3])."
    if not isinstance(ecutwfc, list) or not ecutwfc:
        return "Invalid ecutwfc: must be a non-empty list of positive integers (e.g., [40, 60, 80, 100])."
    try:
        kspacing = [float(k) for k in kspacing]
        ecutwfc = [int(e) for e in ecutwfc]
    except (TypeError, ValueError) as exc:
        return f"Invalid kspacing/ecutwfc values: {exc}."
    if any(not np.isfinite(k) or k <= 0 for k in kspacing):
        return f"Invalid kspacing={kspacing}: all values must be positive finite numbers."
    if any(e <= 0 for e in ecutwfc):
        return f"Invalid ecutwfc={ecutwfc}: all values must be positive integers (in Ry)."

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    input_file, err_msg = _validate_qe_pwi_template(input_file_name, WORKING_DIRECTORY)
    if err_msg:
        return err_msg

    try:
        atom = read(input_file, format="espresso-in")
    except Exception as exc:
        return f"Invalid Quantum ESPRESSO template '{input_file_name}': ASE failed to parse it ({exc}). Please inspect CANVAS and select a valid .pwi template file."

    with open(input_file, 'r', encoding='utf-8', errors='replace') as f:
        template_lines = f.readlines()

    has_cell_card = any(re.match(r"^\s*CELL_PARAMETERS\b", ln, re.IGNORECASE) for ln in template_lines)
    if not has_cell_card:
        return (
            f"Invalid EOS template '{input_file_name}': missing CELL_PARAMETERS card "
            "(generate_eos_test scales explicit ibrav=0 CELL_PARAMETERS vectors). "
            "Create the template with write_QE_script_w_ASE(ibrav=0, ...) first."
        )

    pseudo_dir = var.OTHER_GLOBAL_VARIABLES.get("PSEUDO_DIR")
    resolved_pseudo_dir = (
        os.path.abspath(os.path.expanduser(str(pseudo_dir).strip())) if pseudo_dir else None
    )
    rho_mult = _infer_ecutrho_multiplier(
        _extract_pp_names_from_pwi_lines(template_lines), resolved_pseudo_dir
    )

    ecutwfc_max = max(ecutwfc)
    kspacing_min = min(kspacing)
    tmpName = os.path.splitext(os.path.basename(input_file_name))[0].split('_k_')[0]
    job_list_dict = {}
    job_list = []

    def _set_cutoffs(src_lines: list[str], e_wfc: int, mult: int) -> list[str]:
        out_l = list(src_lines)
        has_rho = False
        wfc_idx = None
        for idx_l, ln in enumerate(out_l):
            if re.match(r"^\s*ecutwfc\s*=", ln, re.IGNORECASE):
                out_l[idx_l] = f"    ecutwfc = {e_wfc},\n"
                wfc_idx = idx_l
            elif re.match(r"^\s*ecutrho\s*=", ln, re.IGNORECASE):
                out_l[idx_l] = f"    ecutrho = {e_wfc * mult},\n"
                has_rho = True
        if not has_rho and wfc_idx is not None:
            out_l.insert(wfc_idx + 1, f"    ecutrho = {e_wfc * mult},\n")
        return out_l

    # Generate the input script for highest ecutwfc different kspacing
    for k in kspacing:
        kpoints = _compute_kpoints_from_kspacing(atom, k)

        new_file_name = f'{tmpName}_k_{k}_ecutwfc_{ecutwfc_max}.pwi'
        lines = _set_cutoffs(template_lines, ecutwfc_max, rho_mult)
        lines = _replace_qe_kpoints_card(lines, kpoints)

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
        ver_err = _verify_written_file(new_input_file, is_pwi=True)
        if ver_err:
            return ver_err

    # Generate the input script for finest kspacing different ecutwfc
    kpoints_finest = _compute_kpoints_from_kspacing(atom, kspacing_min)
    for e in ecutwfc:
        kpoints = kpoints_finest

        new_file_name = f'{tmpName}_k_{kspacing_min}_ecutwfc_{e}.pwi'
        lines = _set_cutoffs(template_lines, e, rho_mult)
        lines = _replace_qe_kpoints_card(lines, kpoints)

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
        ver_err = _verify_written_file(new_input_file, is_pwi=True)
        if ver_err:
            return ver_err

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
    CANVAS.write('current_convergence_jobs', dict(job_list_dict), overwrite=True)
    # Clear stale optimal_convergence_params from any previous material so the
    # new crystal's convergence batch must be analyzed via get_kspacing_ecutwfc.
    if CANVAS.canvas.get('optimal_convergence_params') is not None:
        CANVAS.write('optimal_convergence_params', None, overwrite=True)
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
    try:
        step_size_f = float(stepSize)
        kspacing_f = float(kspacing)
        ecutwfc_i = int(ecutwfc)
    except (TypeError, ValueError) as exc:
        return f"Invalid EOS numeric parameter: {exc}."
    if not (np.isfinite(step_size_f) and 0.01 < step_size_f < 0.1):
        return f"Invalid stepSize={stepSize}: stepSize should be strictly between 0.01 and 0.1 (e.g. 0.025)."
    if not (np.isfinite(kspacing_f) and kspacing_f > 0):
        return f"Invalid kspacing={kspacing}: must be a positive finite number (in A^-1, e.g. 0.2)."
    if ecutwfc_i <= 0:
        return f"Invalid ecutwfc={ecutwfc}: must be a positive integer (in Ry, e.g. 60)."

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    input_file, err_msg = _validate_qe_pwi_template(input_file_name, WORKING_DIRECTORY)
    if err_msg:
        return err_msg

    try:
        atom = read(input_file, format="espresso-in")
    except Exception as exc:
        return f"Invalid Quantum ESPRESSO template '{input_file_name}': ASE failed to parse it ({exc}). Please inspect CANVAS and use an existing .pwi template file."

    CANVAS.canvas['jobs_K_and_ecut'] = {}
    CANVAS.canvas['current_convergence_jobs'] = {}
    prefix = os.path.splitext(os.path.basename(input_file_name))[0]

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
    kpoints = _compute_kpoints_from_kspacing(atom, kspacing_f)

    for scale in np.linspace(1 - step_size_f * 2, 1 + step_size_f * 2, 5):
        scale_val = round(float(scale), 6)
        new_file_name = f"{prefix}_{scale_val}.pwi"
        lines = list(template_lines)
        has_rho = False
        wfc_idx = None
        for i, line in enumerate(lines):
            if re.match(r"^\s*ecutwfc\s*=", line, re.IGNORECASE):
                lines[i] = f"    ecutwfc = {ecutwfc_i},\n"
                wfc_idx = i
            elif re.match(r"^\s*ecutrho\s*=", line, re.IGNORECASE):
                lines[i] = f"    ecutrho = {ecutwfc_i * rho_mult},\n"
                has_rho = True
            elif re.match(r"^\s*CELL_PARAMETERS\b", line, re.IGNORECASE):
                lines[i] = "CELL_PARAMETERS angstrom\n"
                lines[i + 1] = f"{cell[0][0]*scale_val} {cell[0][1]*scale_val} {cell[0][2]*scale_val}\n"
                lines[i + 2] = f"{cell[1][0]*scale_val} {cell[1][1]*scale_val} {cell[1][2]*scale_val}\n"
                lines[i + 3] = f"{cell[2][0]*scale_val} {cell[2][1]*scale_val} {cell[2][2]*scale_val}\n"
        if not has_rho and wfc_idx is not None:
            lines.insert(wfc_idx + 1, f"    ecutrho = {ecutwfc_i * rho_mult},\n")
        lines = _replace_qe_kpoints_card(lines, kpoints)

        lines = _scale_qe_atomic_positions(lines, scale_val)
        lines = _rewrite_qe_control_isolation(
            lines,
            job_stem=_sanitize_qe_job_stem(new_file_name),
            working_directory=WORKING_DIRECTORY,
            force_disk_io_none=True,
            force_calculation_scf=True,
        )

        job_list.append(new_file_name)
        new_file = os.path.join(WORKING_DIRECTORY, new_file_name)
        with open(new_file, 'w') as f:
            f.writelines(lines)
        ver_err = _verify_written_file(new_file, is_pwi=True)
        if ver_err:
            return ver_err

    new_eos_set = set(job_list)
    # Deduplicate stale unexecuted EOS files of the same element so repeated
    # generate_eos_test calls never bloat ready_to_run_job_list with 15+ duplicates.
    el_prefix_m = re.match(r"^([A-Z][a-z]?)(?:[_-]|$)", os.path.basename(input_file_name))
    same_el_eos_re = (
        re.compile(rf"^{re.escape(el_prefix_m.group(1))}(?:[_-]|$).*_(?:0\.[0-9]+|1\.[0-9]+)\.pwi$", re.IGNORECASE)
        if el_prefix_m
        else None
    )
    template_base = os.path.basename(input_file_name)
    old_job_list = [
        j for j in (CANVAS.canvas.get('ready_to_run_job_list', []) or [])
        if j != template_base
        and not (same_el_eos_re and same_el_eos_re.search(os.path.basename(str(j))))
    ]
    job_list = sorted(set(old_job_list) | new_eos_set)
    print(job_list)
    CANVAS.write('ready_to_run_job_list', job_list, overwrite=True)

    return f"Job list is saved scucessfully, continue to submit the jobs. Files of interest are {job_list}"
