#!/usr/bin/env python3
"""Standalone pure-Python helper to warm-restart a QE ``relax`` input from a
partially completed ``.pwo`` output (preserving fixed-atom ``0 0 0`` flags).

Used inside GPU SLURM batch scripts to transparently recover from the known
Quantum ESPRESSO 7.2 / NVHPC 23.7 GPU VRAM leak that triggers ``SIGSEGV (11)``
after ~11-13 BFGS steps on large metallic slabs at 120 Ry: restarting a fresh
``pw.x`` process resets GPU VRAM to 0 while continuing from the exact last
BFGS ``ATOMIC_POSITIONS`` block.

CLI usage::

    python3 /path/to/src/utils/qe_resume.py <input.pwi> <output.pwo> <archive.pwo>

Exit codes:
    0 — successfully extracted the last BFGS ``ATOMIC_POSITIONS`` block,
        updated ``<input.pwi>`` in place (with ``restart_mode = 'from_scratch'``
        and preserved ``0 0 0`` constraints), and archived ``<output.pwo>``.
    1 — no usable ``ATOMIC_POSITIONS`` progress found in ``<output.pwo>``
        (do not retry).
"""

import os
import re
import shutil
import sys


_POS_BLOCK_RE = re.compile(
    r"ATOMIC_POSITIONS\s*(?:\(([^)]+)\)|([A-Za-z_]+))[^\n]*\n((?:\s*[A-Za-z]{1,2}\s+[-0-9.eEdD+]+\s+[-0-9.eEdD+]+\s+[-0-9.eEdD+]+[^\n]*\n)+)"
)
_CELL_BLOCK_RE = re.compile(
    r"CELL_PARAMETERS\s*(?:\(([^)]+)\)|([A-Za-z_=\s0-9.]+))?\s*\n((?:\s*[-0-9.eEdD+]+\s+[-0-9.eEdD+]+\s+[-0-9.eEdD+]+[^\n]*\n){3})"
)


def _extract_pwi_flags(pwi_text: str):
    """Extract per-atom trailing constraint tokens (e.g., ``0 0 0``) from ``.pwi``."""
    m = _POS_BLOCK_RE.search(pwi_text)
    if not m:
        return None, None, []
    flags = []
    for line in m.group(3).strip().splitlines():
        parts = line.split()
        if len(parts) >= 7:
            flags.append(" ".join(parts[4:7]))
        else:
            flags.append("")
    return m.start(), m.end(), flags


def warm_restart_pwi_from_pwo(pwi_path: str, pwo_path: str, archive_path: str = "") -> bool:
    """Update ``pwi_path`` with the final BFGS ``ATOMIC_POSITIONS`` from ``pwo_path``."""
    if not (os.path.isfile(pwi_path) and os.path.isfile(pwo_path)):
        return False
    try:
        pwi_text = open(pwi_path, "r", encoding="utf-8", errors="replace").read()
        pwo_text = open(pwo_path, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        return False

    pwo_blocks = list(_POS_BLOCK_RE.finditer(pwo_text))
    if not pwo_blocks:
        return False
    last_block = pwo_blocks[-1]
    unit = (last_block.group(1) or last_block.group(2) or "angstrom").strip()
    pwo_lines = [ln.strip() for ln in last_block.group(3).strip().splitlines() if ln.strip()]

    pwi_start, pwi_end, orig_flags = _extract_pwi_flags(pwi_text)
    if pwi_start is None or len(pwo_lines) != len(orig_flags):
        return False

    rebuilt_lines = []
    for raw_ln, flg in zip(pwo_lines, orig_flags):
        parts = raw_ln.split()
        if len(parts) < 4:
            return False
        sym, x, y, z = parts[0], parts[1], parts[2], parts[3]
        # Prefer explicit flags from pwo if present, otherwise preserve original pwi flags
        eff_flag = " ".join(parts[4:7]) if len(parts) >= 7 else flg
        if eff_flag:
            rebuilt_lines.append(f"{sym:<4s} {x:>18s} {y:>18s} {z:>18s}  {eff_flag}")
        else:
            rebuilt_lines.append(f"{sym:<4s} {x:>18s} {y:>18s} {z:>18s}")

    new_block = f"ATOMIC_POSITIONS ({unit})\n" + "\n".join(rebuilt_lines) + "\n"
    updated_pwi = pwi_text[:pwi_start] + new_block + pwi_text[pwi_end:]

    # For vc-relax warm restarts, also update CELL_PARAMETERS with the latest cell from .pwo
    # so atomic positions and lattice vectors remain physically consistent.
    pwo_cell_blocks = list(_CELL_BLOCK_RE.finditer(pwo_text))
    pwi_cell_match = _CELL_BLOCK_RE.search(updated_pwi)
    if pwo_cell_blocks and pwi_cell_match:
        last_cell = pwo_cell_blocks[-1]
        cell_unit = (last_cell.group(1) or last_cell.group(2) or "angstrom").strip()
        cell_body = last_cell.group(3)
        new_cell_block = f"CELL_PARAMETERS ({cell_unit})\n{cell_body}"
        updated_pwi = (
            updated_pwi[: pwi_cell_match.start()]
            + new_cell_block
            + updated_pwi[pwi_cell_match.end() :]
        )
    updated_pwi = re.sub(
        r"(restart_mode\s*=\s*)['\"][^'\"]*['\"]",
        r"\1'from_scratch'",
        updated_pwi,
        flags=re.IGNORECASE,
    )

    if archive_path:
        try:
            shutil.copy2(pwo_path, archive_path)
        except OSError:
            pass

    with open(pwi_path, "w", encoding="utf-8") as fh:
        fh.write(updated_pwi)
    return True


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: qe_resume.py <input.pwi> <output.pwo> [archive.pwo]", file=sys.stderr)
        return 1
    pwi_path = sys.argv[1]
    pwo_path = sys.argv[2]
    archive_path = sys.argv[3] if len(sys.argv) >= 4 else ""
    ok = warm_restart_pwi_from_pwo(pwi_path, pwo_path, archive_path)
    if ok:
        print(f"[qe_resume] Warm-restarted {pwi_path} from last BFGS ATOMIC_POSITIONS in {pwo_path}")
        return 0
    print(f"[qe_resume] No usable BFGS ATOMIC_POSITIONS progress found in {pwo_path}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
