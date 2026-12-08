#!/usr/bin/env python3
"""PBC-aware, named ligand dihedrals with timestamped debug/progress output.

Edit the USER SETTINGS section at the top and run:
  python -u compute_dihedrals.py

Input:  <input-root>/lig_<ligand>/eq/<phase>/<repeat>/eqout.gro,traj_comp.xtc
Output: <working-directory>/dihedral_analysis/<ligand>/<phase>/dihedrals_all_repeats.csv
Angles: degrees in [-180, 180). No alignment required.
"""
from pathlib import Path
from datetime import datetime
import time
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_dihedrals

# ================================================================
# USER SETTINGS — EDIT HERE, THEN RUN: python -u compute_dihedrals_v5.py
# ================================================================
LIGAND = "p38a_2u"           # input folder: lig_p38a_2n
PHASE = "protein"              # "water" or "protein"
RESNAME = "MOL"              # ligand residue name in GRO

# Name each dihedral and list its four bonded atom names, in order.
# Replace examples with VERIFIED atom names before running.
DIHEDRALS = {
        'Exocyclic Amino' : 'C9 N3 C1 N2',
        'Aryl Ether' : 'C3 C6 O2 C15',
        'Lactam N-Piperidyl': 'C N1 C20 C21',
        'Sulfonamide N-S': 'C22 N4 S C23'

}

INPUT_ROOT = Path("UPDATE_AS_NEEDED")
OUTPUT_ROOT = Path.cwd() / "dihedral_analysis"   # anchored to working directory
GRO_NAME = "eqout.gro"
XTC_NAME = "traj_comp.xtc"

USE_PBC = True              # minimum-image correction on each dihedral
DEBUG = True                # detailed atom matching + first-frame angles
PROGRESS_EVERY = 1000       # print progress every N frames

#Can use all repeats or split them
REPEAT_START = 13
REPEAT_END = 24

RUN_TAG = f"rep{REPEAT_START:02d}_{REPEAT_END:02d}"

# ================================================================


def log(message, level="INFO"):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] [{level}] {message}", flush=True)


def get_indices(u, resname, definitions, debug=False):
    ligand = u.select_atoms(f"resname {resname}")
    log(f"Ligand selection 'resname {resname}': {len(ligand)} atoms")
    if not len(ligand):
        raise ValueError(f"Residue {resname!r} not found; check RESNAME in the user settings")

    result = []
    for label, atom_string in definitions.items():
        names = atom_string.split()
        if len(names) != 4:
            raise ValueError(f"{label}: require exactly four atom names, got {names}")
        indices = []
        for name in names:
            matches = ligand.select_atoms(f"name {name}")
            if len(matches) != 1:
                raise ValueError(f"{label}: atom {name!r} matched {len(matches)} atoms; expected exactly 1")
            indices.append(int(matches.indices[0]))
        if len(set(indices)) != 4:
            raise ValueError(f"{label}: repeated atom in {names}")
        result.append(indices)
        log(f"Torsion '{label}': {'-'.join(names)} -> 0-based topology indices {indices}", "DEBUG" if debug else "INFO")
    return np.asarray(result, dtype=int)


def calculate_one_replica(gro, xtc, definitions, resname, use_pbc, progress_every, debug=False):
    log(f"Opening topology: {gro}")
    log(f"Opening trajectory: {xtc}")
    u = mda.Universe(str(gro), str(xtc))
    n_frames = len(u.trajectory)
    log(f"Loaded universe: {len(u.atoms)} atoms, {n_frames} trajectory frames")
    indices = get_indices(u, resname, definitions, debug)
    log(f"Starting calculations: {len(definitions)} torsions/frame, PBC={'ON' if use_pbc else 'OFF'}")
    if debug:
        log(f"First-frame dimensions: {u.trajectory.ts.dimensions}", "DEBUG")

    rows, times = [], []
    t0 = time.monotonic()
    for count, ts in enumerate(u.trajectory, 1):
        
        if ts.time <= 2000.0:
            continue

        box = ts.dimensions if use_pbc else None
        if use_pbc and (box is None or not np.all(np.isfinite(box)) or np.any(box[:3] <= 0)):
            raise ValueError(f"Invalid simulation box at frame {ts.frame}: {box}")
        xyz = u.atoms.positions
        radians = calc_dihedrals(
            xyz[indices[:, 0]], xyz[indices[:, 1]],
            xyz[indices[:, 2]], xyz[indices[:, 3]], box=box,
        )
        degrees = (np.rad2deg(radians) + 180.0) % 360.0 - 180.0
        if not np.all(np.isfinite(degrees)):
            raise ValueError(f"Undefined/non-finite dihedral at frame {ts.frame}; check atom geometry")
        rows.append(degrees)
        times.append(ts.time)
        if debug and count == 1:
            log("First-frame torsions (deg): " + ", ".join(
                f"{name}={value:.2f}" for name, value in zip(definitions, degrees)
            ), "DEBUG")
        if count % progress_every == 0 or count == n_frames:
            elapsed = time.monotonic() - t0
            log(f"Frame {count:,}/{n_frames:,} ({100*count/n_frames:.1f}%), "
                f"time={ts.time:.1f} ps, elapsed={elapsed:.1f} s, "
                f"rate={count/max(elapsed, 1e-9):.1f} frames/s", "PROGRESS")

    if not rows:
        raise ValueError(f"No trajectory frames in {xtc}")
    df = pd.DataFrame(np.asarray(rows), columns=list(definitions))
    df.insert(0, "time_ps", times)
    for label in definitions:
        vals = df[label]
        log(f"Summary {label}: min={vals.min():.2f}°, max={vals.max():.2f}°, "
            f"mean={vals.mean():.2f}° (arithmetic; descriptive only)", "DEBUG" if debug else "INFO")
    return df


def main():
    if not LIGAND.strip():
        raise ValueError("Set LIGAND in the USER SETTINGS section")
    if PHASE not in ("water", "protein"):
        raise ValueError("PHASE must be 'water' or 'protein'")
    if PROGRESS_EVERY < 1:
        raise ValueError("PROGRESS_EVERY must be >= 1")
    if not DIHEDRALS:
        raise ValueError("Define at least one real dihedral in DIHEDRALS at the top of this script")

    log("=" * 65)
    log("STARTING P38 DIHEDRAL CALCULATIONS")
    log(f"Ligand={LIGAND}; phase={PHASE}; residue={RESNAME}")
    log(f"Defined torsions ({len(DIHEDRALS)}): {list(DIHEDRALS)}")
    log(f"PBC={'ON' if USE_PBC else 'OFF'}; DEBUG={DEBUG}; progress every {PROGRESS_EVERY} frames")
    source = INPUT_ROOT / f"lig_{LIGAND}" / "eq" / PHASE
    dest = OUTPUT_ROOT / LIGAND / PHASE
    log(f"Input directory: {source.resolve()}")
    log(f"Output directory: {dest.resolve()}")
    if not source.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {source}")

    all_dirs = sorted(d for d in source.iterdir() if d.is_dir())
    replicas = []
    
    for d in all_dirs:

        # Expect directory names such as REP0, REP1, REP2, ...
        name = d.name.lower()

        if not name.startswith("repeat-") or not name[7:].isdigit():
            continue

        rep_number = int(name[7:])

        # Only process repeats in the selected range
        if not (REPEAT_START <= rep_number <= REPEAT_END):
            continue

        missing = [
            fname for fname in (GRO_NAME, XTC_NAME)
            if not (d / fname).is_file()
        ]

        if missing:
            log(f"Skipping {d.name}: missing {', '.join(missing)}", "WARN")
        else:
            replicas.append(d)

    log(
        f"Selected repeats REP{REPEAT_START}–REP{REPEAT_END}: "
        f"{len(replicas)} valid replicas"
        )

    log(f"Discovered {len(all_dirs)} subdirectories; {len(replicas)} valid replica(s)")
    if not replicas:
        raise FileNotFoundError(f"No replica directories with {GRO_NAME} and {XTC_NAME} in {source}")

    total_frames = 0
    start = time.monotonic()
    combined = []
    for rep_no, replica in enumerate(replicas, 1):
        log("-" * 65)
        log(f"Replica {rep_no}/{len(replicas)}: {replica.name}")
        try:
            df = calculate_one_replica(
                replica / GRO_NAME, replica / XTC_NAME, DIHEDRALS,
                RESNAME, USE_PBC, PROGRESS_EVERY, DEBUG,
            )
            # Keep provenance even after concatenation; times restart per replica.
            df.insert(0, "replica", replica.name)
            combined.append(df)
            total_frames += len(df)
            log(f"Queued {replica.name}: {len(df):,} frames × {len(DIHEDRALS)} torsions")
        except Exception as exc:
            log(f"FAILED in replica {replica.name}: {type(exc).__name__}: {exc}", "ERROR")
            raise

    dest.mkdir(parents=True, exist_ok=True)
    output = dest / f"dihedrals_{RUN_TAG}.csv"
    pooled = pd.concat(combined, ignore_index=True)
    log(f"Concatenated {len(replicas)} repeats → {len(pooled):,} rows")
    log(f"Output columns: {list(pooled.columns)}")
    log(f"Writing combined CSV: {output.resolve()}")
    pooled.to_csv(output, index=False)
    log("=" * 65)
    log(f"FINISHED: {len(replicas)} replicas, {total_frames:,} frames, "
        f"{len(DIHEDRALS)} torsions, elapsed {time.monotonic()-start:.1f} s")


if __name__ == "__main__":
    main()

