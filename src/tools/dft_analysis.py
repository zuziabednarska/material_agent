"""DFT post-processing, convergence selection, EOS, adsorption energy, and BEEF-vdW analysis tools.

Bound to ``DFT_Agent`` in :mod:`src.agent_workflow.graph`. Provides:
    * :func:`get_convergence_suggestions` — bounded (12k-char) LLM convergence diagnostics.
    * :func:`get_kspacing_ecutwfc` — deterministic ``meV/atom`` convergence selection
      with unit-confusion guard and ``convergence_summary.json`` / ``.csv`` output.
    * :func:`calculate_lc` — ASE ``EquationOfState`` fitting for cubic and non-cubic
      cells (volume deduplication, physicality checks, ``lattice_constant.json``,
      and per-crystal ``volume_vs_energy_<formula>.png`` plots).
    * :func:`calculate_formation_E` — cutoff-consistency verification, elemental and
      multi-species slab support, and cumulative ``adsorption_energies.json`` ledger.
    * :func:`analyze_BEEF_result` — 2000-member BEEF-vdW ensemble uncertainty
      quantification with cutoff-consistency and integer supercell/stoichiometry
      guards (``beef_analysis.json``, ``energies.csv``, headless Agg plot).
    * :func:`read_energy_from_output` — bounds-checked converged energy reader.
"""

import json
import os
import re
import time
from typing import Annotated, List, Optional, Tuple

import numpy as np
import pandas as pd
from ase.eos import EquationOfState
from ase.io import read
from langchain_core.tools import tool
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import rcParams

from src import var
from src.llm import get_llm
from src.myCANVAS import CANVAS
from src.utils.physics import read_BEEF_output, select_k_ecut
from src.utils.tokens import record_token_usage


@tool
def get_convergence_suggestions(
    filename: Annotated[str, "Name of the Quantum Espresso input file that did not converge, end with .pwi"],
    question: Annotated[str, "Question about this job, e.g. 'Why this job did not converge?' or 'how to improve the accuracy of this job?'"],
):
    "Get suggestions on how to resolve issues for a certain job, i.e. converge or not accurate enough."
    clean_name = os.path.basename((filename or "").strip())
    if clean_name.endswith(".pwi.pwo"):
        clean_name = clean_name[:-4]
    filename = clean_name
    outFile = filename + ".pwo"
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY

    config = var.OTHER_GLOBAL_VARIABLES
    workerllm = get_llm(config, role="worker")

    finalSuggestion = ""
    for myfile in [filename, outFile]:
        if os.path.exists(os.path.join(WORKING_DIRECTORY, myfile)):
            finalSuggestion += f"Suggestion based on {myfile}:\n"
            print(f"Suggestion based on {myfile}:\n")

            with open(os.path.join(WORKING_DIRECTORY, myfile), "r", encoding="utf-8", errors="replace") as file:
                content = file.read()
            if len(content) > 12000:
                content = (
                    content[:4000]
                    + f"\n... [middle truncated ({len(content) - 12000} chars omitted)] ...\n"
                    + content[-8000:]
                )

            task_formatted = f"{content}\n I have a question about the DFT calculation related to the file above: {question}. Please think about what could be the reason, and give me suggestions to address it. Never give suggestion to lower the accuracy of the calculation, such as loosen the convergence threshold."

            system_msg = """
You are a DFT expert who's good at giving concise suggestions on how to resolve issues in DFT calculations. Do not modify nosym and pseudopotentials. Never make any adjustment to make the calculation less accurate.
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


def _extract_pwo_xc(text: str) -> Optional[str]:
    """Extract normalized exchange-correlation functional name from a QE ``.pwo`` header."""
    m_xc = re.search(r"Exchange-correlation\s*=\s*([^\n(]+)", text, flags=re.IGNORECASE)
    if not m_xc:
        return None
    norm = " ".join(m_xc.group(1).strip().upper().split())
    return norm or None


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

        cutoffs = (*_extract_pwo_cutoffs(text), _extract_pwo_xc(text))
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

    # Verify identical XC functional and plane-wave cutoffs across all three subsystems
    xc_entries = [
        ("slab", slab_pwo, slab_cutoffs[2] if len(slab_cutoffs) > 2 else None),
        ("adsorbate", ads_pwo, ads_cutoffs[2] if len(ads_cutoffs) > 2 else None),
        ("system", sys_pwo, sys_cutoffs[2] if len(sys_cutoffs) > 2 else None),
    ]
    present_xcs = {x[2] for x in xc_entries if x[2]}
    if len(present_xcs) > 1:
        xc_details = ", ".join(f"{lbl}='{fn}' (XC={xc})" for lbl, fn, xc in xc_entries)
        return (
            f"Exchange-correlation functional mismatch across adsorption subsystems — refusing to "
            f"compute an invalid adsorption energy: {xc_details}. All three QE calculations MUST "
            f"use the exact same XC functional (input_dft)."
        )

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

    from collections import Counter

    slab_total_energy = float(slab.get_potential_energy())
    adsorbateEnergy = float(adsorbate.get_potential_energy())
    systemEnergy = float(system.get_potential_energy())

    slab_counts = Counter(slab.get_chemical_symbols())
    ads_counts = Counter(adsorbate.get_chemical_symbols())
    sys_counts = Counter(system.get_chemical_symbols())

    if sys_counts == (slab_counts + ads_counts):
        slab_scale = 1.0
        NslabInSystem = int(len(slab))
    else:
        # Unified stoichiometry validation for both single-element and multi-species slabs
        # (ensures all adsorbate atoms are actually present and remaining atoms form a valid multiple of slab).
        if not all(sys_counts[el] >= cnt for el, cnt in ads_counts.items()):
            return (
                f"Stoichiometry mismatch in calculate_formation_E: system ({dict(sys_counts)}) "
                f"does not contain the adsorbate atoms ({dict(ads_counts)}). "
                "Verify that systemFilePath points to the relaxed slab+adsorbate calculation."
            )
        remaining = sys_counts - ads_counts
        ratios = [remaining[el] / cnt for el, cnt in slab_counts.items() if cnt > 0]
        if (
            set(remaining.keys()) != set(slab_counts.keys())
            or not ratios
            or any(r <= 0 for r in ratios)
            or (max(ratios) - min(ratios) > 1e-6)
        ):
            return (
                f"Stoichiometry mismatch in calculate_formation_E: system ({dict(sys_counts)}) "
                f"is not a consistent multiple of slab ({dict(slab_counts)}) + adsorbate ({dict(ads_counts)})."
            )
        slab_scale = float(ratios[0])
        NslabInSystem = int(round(slab_scale * len(slab)))

    formationEnergy = float(systemEnergy - slab_total_energy * slab_scale - adsorbateEnergy)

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

    # Also maintain a cumulative multi-configuration ledger (adsorption_energies.json)
    # sorted from most stable (most negative E_ads) to least stable so multi-site /
    # multi-site and multi-orientation adsorption workflows never overwrite prior results.
    ledger_path = os.path.join(working_directory, "adsorption_energies.json")
    existing_entries = {}
    if os.path.isfile(ledger_path):
        try:
            with open(ledger_path, "r", encoding="utf-8") as lfh:
                prev_data = json.load(lfh)
            for item in prev_data.get("configurations", []):
                key = item.get("system_output")
                if key:
                    existing_entries[key] = item
        except Exception:
            existing_entries = {}
    existing_entries[sys_pwo] = dict(record)
    sorted_configs = sorted(existing_entries.values(), key=lambda r: float(r["adsorption_energy_eV"]))
    best_e = float(sorted_configs[0]["adsorption_energy_eV"])
    for item in sorted_configs:
        item["delta_from_best_eV"] = round(float(item["adsorption_energy_eV"]) - best_e, 6)
    ledger = {
        "count": len(sorted_configs),
        "most_favorable": sorted_configs[0],
        "configurations": sorted_configs,
    }
    with open(ledger_path, "w", encoding="utf-8") as lfh:
        json.dump(ledger, lfh, indent=2)
    CANVAS.write("adsorption_energies", ledger, overwrite=True)

    cutoff_note = (
        f", verified consistent cutoffs: ecutwfc={verified_ecutwfc} Ry, ecutrho={verified_ecutrho} Ry"
        if verified_ecutwfc is not None
        else ""
    )
    return (
        f"The formation energy of the adsorbate on the slab is {formationEnergy:.6f} eV "
        f"(E_system = {systemEnergy:.6f} eV, E_slab = {slab_total_energy:.6f} eV "
        f"[nat={len(slab)}, N_slab_in_system={NslabInSystem}], E_adsorbate = {adsorbateEnergy:.6f} eV"
        f"{cutoff_note}; saved to adsorption_energy.json and adsorption_energies.json [{len(sorted_configs)} config(s) recorded])"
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

    dedup_idx = list(dict.fromkeys(jobFileIdx))
    job_list = [finished_jobs[i] for i in dedup_idx]
    print(f"actual job list: {job_list}")

    pairs = []
    formulas_seen = set()
    eos_cutoffs = []
    last_atom = None
    for job in job_list:
        print(f'reading {job}')
        out_file = job if str(job).endswith('.pwo') else f'{job}.pwo'
        out_path = os.path.join(WORKING_DIRECTORY, out_file)
        try:
            with open(out_path, "r", encoding="utf-8", errors="replace") as _fh:
                _pwo_txt = _fh.read()
        except OSError as exc:
            return f"Job {job} output '{out_file}' could not be read ({exc})."
        if "JOB DONE." not in _pwo_txt or "convergence not achieved" in _pwo_txt.lower():
            return (
                f"Job {job} ('{out_file}') did not finish cleanly "
                "(missing 'JOB DONE.' or SCF convergence NOT achieved). "
                "Do not fit EquationOfState using incomplete/unconverged runs."
            )
        eos_cutoffs.append((job, *_extract_pwo_cutoffs(_pwo_txt), _extract_pwo_xc(_pwo_txt)))
        try:
            atom = read(out_path)
            vol = float(atom.get_volume())
            energy = float(atom.get_potential_energy())
        except Exception as exc:
            return f"Job {job} is not finished or failed ({exc})."
        formulas_seen.add(str(atom.symbols))
        last_atom = atom
        pairs.append((vol, energy, job))
        print(f'{job} volume is {vol}, energy is {energy}')

    if len(formulas_seen) > 1:
        return (
            f"Mixed-material EOS error: jobFileIdx={jobFileIdx} mixes different crystal species "
            f"{sorted(formulas_seen)} (jobs={job_list}). Pass ONLY the EOS job indices belonging to ONE crystal."
        )

    xc_set = {c[3] for c in eos_cutoffs if c[3]}
    if len(xc_set) > 1:
        xc_details = ", ".join(f"{j}: XC={xc}" for j, _, _, xc in eos_cutoffs)
        return (
            f"Exchange-correlation functional mismatch across EOS jobs — refusing to fit an inconsistent "
            f"EquationOfState ({xc_details}). All EOS points MUST use the exact same XC functional."
        )
    wfc_list = [c[1] for c in eos_cutoffs if c[1] is not None]
    rho_list = [c[2] for c in eos_cutoffs if c[2] is not None]
    if (len(wfc_list) >= 2 and max(wfc_list) - min(wfc_list) > 1e-3) or (
        len(rho_list) >= 2 and max(rho_list) - min(rho_list) > 1e-3
    ):
        details = ", ".join(f"{j}: ecutwfc={w} Ry, ecutrho={r} Ry" for j, w, r, _ in eos_cutoffs)
        return (
            f"Cutoff mismatch across EOS jobs — refusing to fit an inconsistent EquationOfState "
            f"({details}). All EOS points MUST use identical ecutwfc and ecutrho."
        )

    if len(pairs) < 3:
        return f"Need at least 3 converged EOS jobs to fit EquationOfState, got {len(pairs)}."

    # Deduplicate near-identical volumes (e.g. if scale=1.0 appeared twice) so EOS fit never hits a singular matrix
    dedup_by_vol = {}
    for vol, energy, job in pairs:
        vkey = round(vol, 4)
        if vkey not in dedup_by_vol or energy < dedup_by_vol[vkey][1]:
            dedup_by_vol[vkey] = (vol, energy, job)
    pairs = sorted(dedup_by_vol.values(), key=lambda item: item[0])
    if len(pairs) < 3:
        return f"Need at least 3 distinct-volume converged EOS jobs to fit EquationOfState, got {len(pairs)}."
    volume_list = [p[0] for p in pairs]
    energy_list = [p[1] for p in pairs]

    formula_tag = str(last_atom.symbols)
    plt.plot(volume_list, energy_list, 'o-')
    plt.xlabel('Volume (A^3)')
    plt.ylabel('Energy (eV)')
    plt.title(f'Volume vs Energy ({formula_tag})')
    plt.savefig(os.path.join(WORKING_DIRECTORY, 'volume_vs_energy.png'))
    plt.savefig(os.path.join(WORKING_DIRECTORY, f'volume_vs_energy_{formula_tag}.png'))
    plt.close()

    try:
        eos = EquationOfState(volume_list, energy_list)
        v0, e0, B = eos.fit()
    except Exception as exc:
        return f"EquationOfState fit failed ({exc}) for volumes={volume_list}, energies={energy_list}."

    if not (np.isfinite(v0) and np.isfinite(e0) and np.isfinite(B) and float(v0) > 0 and float(B) > 0):
        return (
            f"Unphysical EquationOfState fit (v0={v0}, B={B}): check that EOS energies form a convex parabola "
            f"around the equilibrium volume (volumes={volume_list}, energies={energy_list})."
        )
    cell_lengths = last_atom.cell.lengths()
    cell_angles = last_atom.cell.angles()
    is_cubic = (
        len(cell_lengths) == 3
        and (max(cell_lengths) - min(cell_lengths) < 1e-3)
        and all(abs(ang - 90.0) < 0.1 for ang in cell_angles)
    )
    if is_cubic:
        lc = float(v0) ** (1.0 / 3.0)
        extra_cell_fields = {}
        noncubic_note = ""
    else:
        # Isotropic EOS scaling (V / V_last = s^3) recovers equilibrium a, b, c for non-cubic cells (e.g., HCP)
        scale_opt = (float(v0) / float(last_atom.get_volume())) ** (1.0 / 3.0)
        a_eq = float(cell_lengths[0]) * scale_opt
        b_eq = float(cell_lengths[1]) * scale_opt
        c_eq = float(cell_lengths[2]) * scale_opt
        lc = a_eq
        extra_cell_fields = {
            "b_angstrom": round(b_eq, 6),
            "c_angstrom": round(c_eq, 6),
            "c_over_a": round(c_eq / a_eq, 6) if a_eq > 0 else None,
        }
        noncubic_note = f", b = {b_eq:.4f} Å, c = {c_eq:.4f} Å"

    # ASE EquationOfState returns B in eV/A^3; 1 eV/A^3 = 160.2176634 GPa
    B_gpa = float(B) * 160.2176634

    json_file = os.path.join(WORKING_DIRECTORY, 'lattice_constant.json')
    lc_dict = {}
    if os.path.exists(json_file):
        with open(json_file, "r", encoding="utf-8") as file:
            try:
                lc_dict = json.load(file)
            except Exception:
                lc_dict = {}

    lc_dict[str(last_atom.symbols)] = {
        "lattice_constant_angstrom": round(lc, 6),
        **extra_cell_fields,
        "V0_angstrom3": round(float(v0), 6),
        "E0_eV": round(float(e0), 6),
        "B_GPa": round(B_gpa, 3),
        "jobs": [p[2] for p in pairs],
    }

    with open(json_file, "w", encoding="utf-8") as file:
        json.dump(lc_dict, file, indent=2)
    CANVAS.write("lattice_constants", lc_dict, overwrite=True)

    return (
        f"The equilibrium lattice constant is {lc:.4f} Å{noncubic_note} "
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

    dedup_idx = list(dict.fromkeys(jobFileIdx))
    job_list = [finished_jobs[i] for i in dedup_idx]
    print(f"actual job list: {job_list}")
    print(f"successfully read {len(job_list)} jobs, and {len(job_dict)} job_dict")

    kspacing = []
    ecutwfc = []
    energy_list = []
    goodJob = []
    conv_formulas = set()
    conv_xcs = set()
    Natom = None
    filename_re = re.compile(r"_k_(?P<k>[0-9]+(?:\.[0-9]+)?)_ecutwfc_(?P<ecut>[0-9]+(?:\.[0-9]+)?)")
    for job in job_list:
        print(f'reading {job}')
        out_file = job if str(job).endswith('.pwo') else f'{job}.pwo'
        out_path = os.path.join(WORKING_DIRECTORY, out_file)
        try:
            with open(out_path, "r", encoding="utf-8", errors="replace") as _fh:
                _pwo_txt = _fh.read()
        except OSError:
            print(f"Job {job} output file missing or unreadable.")
            continue
        if "JOB DONE." not in _pwo_txt or "convergence not achieved" in _pwo_txt.lower():
            print(f"Job {job} did not finish cleanly (missing JOB DONE. or SCF not converged); skipping.")
            continue
        _xc = _extract_pwo_xc(_pwo_txt)
        if _xc:
            conv_xcs.add(_xc)
        try:
            atom = read(out_path)
            energy = atom.get_potential_energy()
        except Exception:
            print(f"Job {job} is not finished or failed.")
            continue
        conv_formulas.add(str(atom.symbols))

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

    if len(conv_formulas) > 1:
        return (
            f"Mixed-material convergence error: jobFileIdx={jobFileIdx} mixes different crystal species "
            f"{sorted(conv_formulas)} (jobs={job_list}). Pass ONLY the convergence job indices for ONE crystal."
        )
    if len(conv_xcs) > 1:
        return (
            f"Exchange-correlation functional mismatch in convergence test: jobFileIdx={jobFileIdx} "
            f"mixes different XC functionals {sorted(conv_xcs)} (jobs={job_list}). "
            "Pass ONLY convergence jobs run with the same input_dft."
        )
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

    try:
        k_chosen, ecutwfc_chosen, finnerEcut, df_kspacing, df_ecutwfc, finnerKspacing = select_k_ecut(convergence_df, threshold_val, Natom)
    except ValueError as exc:
        return f"Convergence selection failed: {exc}"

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

    needs_finer_ecut = bool(finnerEcut and ecut_val_chosen < 120)
    needs_finer_k = bool(finnerKspacing and k_val_chosen > 0.1)

    if needs_finer_ecut and needs_finer_k:
        CANVAS.write('optimal_convergence_params', None, overwrite=True)
        ans = "Only the calculation with the finest settings is finished. Please regenerate the convergence test with finner ecutwfc and finner kspacing. Do not infer converged settings yourself!"
    elif needs_finer_ecut:
        CANVAS.write('optimal_convergence_params', None, overwrite=True)
        ans = "Only calculations with the finest ecutwfc is finished. Please regenerate the convergence test with finner ecutwfc. Do not infer converged settings yourself!"
    elif needs_finer_k:
        CANVAS.write('optimal_convergence_params', None, overwrite=True)
        ans = "Only the calculation with the finest kspacing is finished. Please regenerate the convergence test with finner kspacing. Do not infer converged settings yourself!"
    else:
        CANVAS.write(
            'optimal_convergence_params',
            {
                'kspacing': k_val_chosen,
                'ecutwfc': ecut_val_chosen,
                'threshold_meV_per_atom': threshold_val,
                'nat': nat_val,
                'formula': next(iter(conv_formulas), ""),
                'summary_file': 'convergence_summary.json',
            },
            overwrite=True,
        )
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


def _resolve_beef_pwo_path(raw_path: str, working_dir: str) -> str:
    """Resolve a BEEF-vdW ensemble `.pwi` or `.pwo` path safely inside `working_dir`."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return cleaned
    candidates = []
    if os.path.isabs(cleaned):
        if cleaned.endswith(".pwi"):
            candidates.append(cleaned + ".pwo")
            candidates.append(cleaned)
        else:
            candidates.append(cleaned)
            if not cleaned.endswith(".pwo"):
                candidates.append(cleaned + ".pwo")
    else:
        norm = cleaned.lstrip("./")
        base = os.path.basename(norm)
        for cand in (
            os.path.join(working_dir, norm),
            os.path.join(working_dir, base),
            cleaned,
        ):
            if cand.endswith(".pwi"):
                candidates.append(cand + ".pwo")
                candidates.append(cand)
            else:
                candidates.append(cand)
                if not cand.endswith(".pwo"):
                    candidates.append(cand + ".pwo")
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    fallback = os.path.join(working_dir, os.path.basename(cleaned))
    if not fallback.endswith(".pwo"):
        fallback += ".pwo"
    return fallback


@tool
def analyze_BEEF_result(
    slabFilePath: Annotated[str, "the slab BEEF ensemble calculation file (.pwi or .pwi.pwo)"],
    adsorbateFilePath: Annotated[str, "the adsorbate BEEF ensemble calculation file (.pwi or .pwi.pwo)"],
    ontopFilePath: Annotated[str, "the slab with ontop adsorbate BEEF ensemble calculation file (.pwi or .pwi.pwo)"],
    fccFilePath: Annotated[str, "the slab with fcc adsorbate BEEF ensemble calculation file (.pwi or .pwi.pwo)"],
) -> str:
    '''Read the BEEF-vdW ensemble outputs, compute adsorption energy distributions and uncertainty, and save artifacts to WORKING_DIRECTORY.'''
    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY or os.getcwd()
    raw_paths = [slabFilePath, adsorbateFilePath, ontopFilePath, fccFilePath]
    labels = ["slab", "adsorbate", "ontop", "fcc"]
    from collections import Counter

    resolved_paths = []
    ref_energies = []
    ref_atoms = []
    cutoffs_by_label = {}

    for label, raw in zip(labels, raw_paths):
        resolved = _resolve_beef_pwo_path(raw, WORKING_DIRECTORY)
        if not os.path.isfile(resolved):
            return (
                f"Invalid {label} BEEF output path '{raw}' (resolved to '{resolved}'): file not found. "
                f"Please pass the exact ensemble .pwi or .pwi.pwo filename from CANVAS['finished_job_list']."
            )
        try:
            with open(resolved, "r", encoding="utf-8", errors="replace") as _pwo_f:
                _pwo_txt = _pwo_f.read()
        except OSError as exc:
            return f"Failed to read {label} BEEF output '{resolved}': {exc}."
        if "JOB DONE." not in _pwo_txt or "convergence not achieved" in _pwo_txt.lower():
            return (
                f"{label} BEEF output '{os.path.basename(resolved)}' did not finish cleanly "
                "(missing 'JOB DONE.' or SCF convergence NOT achieved). Re-run before analyzing BEEF ensembles."
            )
        cutoffs_by_label[label] = (*_extract_pwo_cutoffs(_pwo_txt), _extract_pwo_xc(_pwo_txt))
        try:
            atoms_ref = read(resolved)
            ref_energies.append(float(atoms_ref.get_potential_energy()))
            ref_atoms.append(atoms_ref)
        except Exception as exc:
            return f"{raw} ({resolved}) did not finish successfully ({exc})."
        resolved_paths.append(resolved)

    # Verify identical XC functional across all 4 BEEF ensemble outputs
    beef_xcs = {v[2] for v in cutoffs_by_label.values() if len(v) > 2 and v[2]}
    if len(beef_xcs) > 1:
        xc_det = ", ".join(f"{lbl}: XC={cutoffs_by_label[lbl][2]}" for lbl in labels)
        return (
            f"Exchange-correlation functional mismatch detected in analyze_BEEF_result ({xc_det}). "
            "All four BEEF-vdW ensemble calculations MUST use identical input_dft='BEEF-vdW'."
        )

    # Verify identical kinetic-energy and charge-density cutoffs across all 4 BEEF ensemble outputs
    wfc_vals = [v[0] for v in cutoffs_by_label.values() if v[0] is not None]
    rho_vals = [v[1] for v in cutoffs_by_label.values() if v[1] is not None]
    if (wfc_vals and (max(wfc_vals) - min(wfc_vals) > 0.5)) or (
        rho_vals and (max(rho_vals) - min(rho_vals) > 1.0)
    ):
        details = ", ".join(
            f"{lbl}: ecutwfc={cutoffs_by_label[lbl][0]} Ry, ecutrho={cutoffs_by_label[lbl][1]} Ry"
            for lbl in labels
        )
        return (
            f"Cutoff mismatch detected in analyze_BEEF_result ({details}). "
            "All four BEEF-vdW ensemble calculations (slab, adsorbate, ontop, fcc) MUST use identical "
            "ecutwfc and ecutrho for valid energy cancellation."
        )

    # Verify stoichiometry / supercell slab scaling for both ontop and fcc systems
    slab_counts = Counter(ref_atoms[0].get_chemical_symbols())
    ads_counts = Counter(ref_atoms[1].get_chemical_symbols())
    slab_scales = {}
    for idx_sys, lbl_sys in ((2, "ontop"), (3, "fcc")):
        sys_counts = Counter(ref_atoms[idx_sys].get_chemical_symbols())
        if sys_counts == (slab_counts + ads_counts):
            slab_scales[lbl_sys] = 1.0
        else:
            rem = sys_counts - ads_counts
            ratios = [rem[el] / cnt for el, cnt in slab_counts.items() if cnt > 0]
            if (
                set(rem.keys()) != set(slab_counts.keys())
                or not ratios
                or any(r <= 0 for r in ratios)
                or (max(ratios) - min(ratios) > 1e-6)
                or abs(ratios[0] - round(ratios[0])) > 1e-6
            ):
                return (
                    f"Stoichiometry mismatch in analyze_BEEF_result for '{lbl_sys}': "
                    f"system ({dict(sys_counts)}) is not a consistent multiple of "
                    f"slab ({dict(slab_counts)}) + adsorbate ({dict(ads_counts)})."
                )
            slab_scales[lbl_sys] = float(ratios[0])

    slab_e = read_BEEF_output(resolved_paths[0])
    if isinstance(slab_e, str):
        return "Please run slab ensemble calculation using BEEF-vdW with relaxed slab structure! Do not proceed any further!"
    adsorbate_e = read_BEEF_output(resolved_paths[1])
    if isinstance(adsorbate_e, str):
        return "Please run adsorbate ensemble calculation using BEEF-vdW with relaxed adsorbate structure! Do not proceed any further!"
    ontop_e = read_BEEF_output(resolved_paths[2])
    if isinstance(ontop_e, str):
        return "Please run ontop ensemble calculation using BEEF-vdW with relaxed slab and adsorbate structure! Do not proceed any further!"
    fcc_e = read_BEEF_output(resolved_paths[3])
    if isinstance(fcc_e, str):
        return "Please run fcc ensemble calculation using BEEF-vdW with relaxed slab and adsorbate structure! Do not proceed any further!"

    n_ens = min(len(slab_e), len(adsorbate_e), len(ontop_e), len(fcc_e))
    slab_e = np.asarray(slab_e[:n_ens], dtype=float)
    adsorbate_e = np.asarray(adsorbate_e[:n_ens], dtype=float)
    ontop_e = np.asarray(ontop_e[:n_ens], dtype=float)
    fcc_e = np.asarray(fcc_e[:n_ens], dtype=float)

    ontop_formation = ontop_e - slab_e * slab_scales["ontop"] - adsorbate_e
    fcc_formation = fcc_e - slab_e * slab_scales["fcc"] - adsorbate_e
    formation_energy_diff = ontop_formation - fcc_formation  # >0 => fcc more stable than ontop

    ref_ontop_ads = ref_energies[2] - ref_energies[0] * slab_scales["ontop"] - ref_energies[1]
    ref_fcc_ads = ref_energies[3] - ref_energies[0] * slab_scales["fcc"] - ref_energies[1]
    ref_diff = ref_ontop_ads - ref_fcc_ads

    csv_path = os.path.join(WORKING_DIRECTORY, "energies.csv")
    png_path = os.path.join(WORKING_DIRECTORY, "energy_distribution.png")
    json_path = os.path.join(WORKING_DIRECTORY, "beef_analysis.json")

    ads_col_name = ref_atoms[1].get_chemical_formula() if ref_atoms and len(ref_atoms) > 1 else "adsorbate"
    energy_dict = {
        "clean": slab_e,
        ads_col_name: adsorbate_e,
        "ontop": ontop_e,
        "fcc": fcc_e,
        "E_ads_ontop_eV": ontop_formation,
        "E_ads_fcc_eV": fcc_formation,
        "delta_ontop_minus_fcc_eV": formation_energy_diff,
    }
    df = pd.DataFrame(energy_dict)
    df.to_csv(csv_path, index=False)

    plot_saved = False
    try:
        fontsize = 14
        rcParams.update({
            "axes.labelsize": fontsize,
            "axes.labelweight": "bold",
            "xtick.labelsize": fontsize,
            "ytick.labelsize": fontsize,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "font.size": fontsize,
            "axes.linewidth": 1.8,
            "legend.fontsize": 12,
            "legend.frameon": False,
        })
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(fcc_formation, bins=50, color="blue", alpha=0.65, label=f"FCC (mean={fcc_formation.mean():.3f}+/-{fcc_formation.std():.3f} eV)")
        ax.axvline(fcc_formation.mean(), color="navy", linestyle=":", linewidth=2)
        ax.hist(ontop_formation, bins=50, color="red", alpha=0.65, label=f"Ontop (mean={ontop_formation.mean():.3f}+/-{ontop_formation.std():.3f} eV)")
        ax.axvline(ontop_formation.mean(), color="darkred", linestyle="-.", linewidth=2)
        ax.legend()
        ax.set_xlabel("Adsorption Energy (eV)")
        ax.set_ylabel("Frequency")
        ax.set_title("BEEF-vdW Ensemble Adsorption Energy Distribution")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        plot_saved = True
    except Exception as exc:
        print(f"Failed to plot the energy distribution: {exc}")

    n_prefer_fcc = int(np.sum(formation_energy_diff > 0.0))
    n_prefer_ontop = int(np.sum(formation_energy_diff < 0.0))
    pct_fcc = 100.0 * n_prefer_fcc / max(1, n_ens)
    pct_ontop = 100.0 * n_prefer_ontop / max(1, n_ens)

    if bool((formation_energy_diff > 0.0).all()):
        preference_summary = (
            f"All {n_ens}/{n_ens} (100.0%) BEEF-vdW ensemble functionals prefer fcc over ontop "
            f"by {formation_energy_diff.mean():.4f} +/- {formation_energy_diff.std():.4f} eV."
        )
    elif bool((formation_energy_diff < 0.0).all()):
        preference_summary = (
            f"All {n_ens}/{n_ens} (100.0%) BEEF-vdW ensemble functionals prefer ontop over fcc "
            f"by {abs(formation_energy_diff.mean()):.4f} +/- {formation_energy_diff.std():.4f} eV."
        )
    else:
        preference_summary = (
            f"{n_prefer_fcc}/{n_ens} ({pct_fcc:.1f}%) BEEF-vdW ensemble functionals prefer fcc, "
            f"and {n_prefer_ontop}/{n_ens} ({pct_ontop:.1f}%) prefer ontop "
            f"(Delta E = E_ads(ontop) - E_ads(fcc) = {formation_energy_diff.mean():+.4f} +/- {formation_energy_diff.std():.4f} eV)."
        )

    summary_payload = {
        "n_ensemble": int(n_ens),
        "reference_E_ads_fcc_eV": round(float(ref_fcc_ads), 6),
        "reference_E_ads_ontop_eV": round(float(ref_ontop_ads), 6),
        "reference_delta_ontop_minus_fcc_eV": round(float(ref_diff), 6),
        "ensemble_E_ads_fcc_mean_eV": round(float(fcc_formation.mean()), 6),
        "ensemble_E_ads_fcc_std_eV": round(float(fcc_formation.std()), 6),
        "ensemble_E_ads_ontop_mean_eV": round(float(ontop_formation.mean()), 6),
        "ensemble_E_ads_ontop_std_eV": round(float(ontop_formation.std()), 6),
        "delta_ontop_minus_fcc_mean_eV": round(float(formation_energy_diff.mean()), 6),
        "delta_ontop_minus_fcc_std_eV": round(float(formation_energy_diff.std()), 6),
        "n_prefer_fcc": n_prefer_fcc,
        "n_prefer_ontop": n_prefer_ontop,
        "pct_prefer_fcc": round(pct_fcc, 2),
        "pct_prefer_ontop": round(pct_ontop, 2),
        "preference_summary": preference_summary,
        "input_files": {
            "slab": os.path.basename(resolved_paths[0]),
            "adsorbate": os.path.basename(resolved_paths[1]),
            "ontop": os.path.basename(resolved_paths[2]),
            "fcc": os.path.basename(resolved_paths[3]),
        },
        "artifacts": {
            "json": "beef_analysis.json",
            "csv": "energies.csv",
            "plot": "energy_distribution.png" if plot_saved else None,
        },
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary_payload, jf, indent=2)
    CANVAS.write("beef_analysis", summary_payload, overwrite=True)

    print(f"ontop formation energy: {ontop_formation.mean():.4f} +/- {ontop_formation.std():.4f} eV")
    print(f"fcc formation energy: {fcc_formation.mean():.4f} +/- {fcc_formation.std():.4f} eV")
    print(f"delta (ontop - fcc): {formation_energy_diff.mean():+.4f} +/- {formation_energy_diff.std():.4f} eV")

    return (
        f"BEEF-vdW ensemble analysis complete (N={n_ens}). "
        f"Reference BEEF-vdW: E_ads(fcc) = {ref_fcc_ads:.4f} eV, E_ads(ontop) = {ref_ontop_ads:.4f} eV, "
        f"Delta E (ontop - fcc) = {ref_diff:+.4f} eV. "
        f"Ensemble statistics: E_ads(fcc) = {fcc_formation.mean():.4f} +/- {fcc_formation.std():.4f} eV, "
        f"E_ads(ontop) = {ontop_formation.mean():.4f} +/- {ontop_formation.std():.4f} eV, "
        f"Delta E (ontop - fcc) = {formation_energy_diff.mean():+.4f} +/- {formation_energy_diff.std():.4f} eV. "
        f"{preference_summary} "
        f"Saved beef_analysis.json, energies.csv"
        + (", energy_distribution.png" if plot_saved else "")
        + " in working directory."
    )


@tool
def read_energy_from_output(jobFileIdx: Annotated[List[int], "indexs of files in the finished job list of files of interest, energies of which will be read and printed"]
                            ) -> str:
    '''Read the total energy from the output file in job list and return it in a string'''

    if not isinstance(jobFileIdx, list) or not jobFileIdx or not all(isinstance(i, int) for i in jobFileIdx):
        return "Invalid jobFileIdx: must be a non-empty list of integer indices into finished_job_list."

    WORKING_DIRECTORY = var.my_WORKING_DIRECTORY
    full_job_list = CANVAS.canvas.get('finished_job_list', []).copy()
    if not full_job_list:
        return "CANVAS['finished_job_list'] is empty — no completed jobs to read."
    invalid_idx = [i for i in jobFileIdx if i < 0 or i >= len(full_job_list)]
    if invalid_idx:
        return f"Invalid jobFileIdx {invalid_idx}: finished_job_list has length {len(full_job_list)} (valid indices 0..{len(full_job_list)-1})."
    dedup_idx = list(dict.fromkeys(jobFileIdx))
    job_list = np.array(full_job_list, dtype=str)[dedup_idx]
    print(f"actual job list: {job_list}")

    result = ""
    for job in job_list:
        output_file = job if str(job).endswith('.pwo') else f"{job}.pwo"
        file_path = os.path.join(WORKING_DIRECTORY, output_file)
        if not os.path.exists(file_path):
            return f"Output file {output_file} does not exist, please check the job list"
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as _rf:
                _pwo_text = _rf.read()
        except OSError:
            return f"Invalid output file {output_file} or calculation failed, please submit the {job} again."
        _pwo_low = _pwo_text.lower()
        if "convergence not achieved" in _pwo_low:
            result += f"Job {job} did not converge\n"
            continue
        if "job done." not in _pwo_low:
            return f"Output file {output_file} is incomplete (missing 'JOB DONE.'), please check or resubmit {job}."
        if "bfgs geometry optimization" in _pwo_low and "bfgs converged" not in _pwo_low:
            return f"Relaxation job {job} ('{output_file}') did not converge BFGS geometry optimization."
        try:
            atoms = read(file_path)
            energy_ev = atoms.get_potential_energy()
        except Exception:
            return f"Invalid output file {output_file} or calculation failed, please submit the {job} again."
        result += f"Energy read from {job} is {energy_ev} eV.\n"
        time.sleep(0.1)
    print(result)
    return result
