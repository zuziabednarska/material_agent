"""DFT post-processing, convergence selection, EOS, adsorption energy, and BEEF-vdW analysis tools.

Bound to ``DFT_Agent`` in :mod:`src.agent_workflow.graph`.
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

    # Also maintain a cumulative multi-configuration ledger (adsorption_energies.json)
    # sorted from most stable (most negative E_ads) to least stable so multi-site /
    # multi-orientation workflows (userMessage_9, userMessage_10) never overwrite prior results.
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
    full_job_list = CANVAS.canvas.get('finished_job_list', []).copy()
    if not full_job_list:
        return "CANVAS['finished_job_list'] is empty — no completed jobs to read."
    invalid_idx = [i for i in jobFileIdx if i < 0 or i >= len(full_job_list)]
    if invalid_idx:
        return f"Invalid jobFileIdx {invalid_idx}: finished_job_list has length {len(full_job_list)} (valid indices 0..{len(full_job_list)-1})."
    job_list = np.array(full_job_list, dtype=str)[jobFileIdx]
    print(f"actual job list: {job_list}")

    result = ""
    for job in job_list:
        output_file = job if str(job).endswith('.pwo') else f"{job}.pwo"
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
                continue
            except Exception:
                return f"Invalid output file {output_file} or calculation failed, please submit the {job} again."
        result += f"Energy read from {job} is {atoms.get_potential_energy()} eV.\n"
        time.sleep(0.1)
    print(result)
    return result
