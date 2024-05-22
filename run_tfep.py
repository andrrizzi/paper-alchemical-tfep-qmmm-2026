#!/usr/bin/env python

# =============================================================================
# MODULE DOCSTRING
# =============================================================================

"""
Run TFEP on the alchemical calculations.

Examples:

    python run_tfep.py train --ligand p38a_2g --phase protein --potential dft

For debugging training

    python run_tfep.py train --ligand p38a_2g --phase protein --potential mock --debug

For computing (after training the free energy correction)

    python run_tfep.py estimate --ligand p38a_2g --phase protein

"""


# =============================================================================
# GLOBAL IMPORTS
# =============================================================================

import collections
from collections.abc import Sequence
import contextlib
import functools
import glob
import json
import os
import shutil
import subprocess

import lightning
import logging
import MDAnalysis
import MDAnalysis.transformations
import numpy as np
import pint
import scipy.stats
import torch

import tfep.app.mixedmaf
import tfep.analysis
import tfep.io
import tfep.loss
from tfep.potentials.base import PotentialBase
from tfep.potentials.openmm import OpenMMPotential
from tfep.potentials.tblite import TBLitePotential
from tfep.utils.cli import SRunLauncher
from tfep.utils.misc import atom_to_flattened_indices
from tfep.utils.parallel import ProcessPoolStrategy, SerialStrategy


# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

# Configure logging.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Various hardcoded paths and directory names.
GMX = 'gmx_mpi_d'

# Path to this script.
SCRIPT_DIR_PATH = os.path.dirname(os.path.realpath(__file__))

# Contain all MD and TFEP output for a ligand.
LIGAND_DIR_PATH = os.path.join(SCRIPT_DIR_PATH, 'p38', 'calculations', 'lig_{ligand}')

# Include gromacs topology files for the ligand.
TOPOLOGY_DIR_PATH = os.path.join(LIGAND_DIR_PATH, 'topology')

# Equilibrium MD data for a given ligand, phase, and repeat.
SIMULATION_REPEATS_DIR_PATH = os.path.join(LIGAND_DIR_PATH, 'eq', '{phase}', 'repeat-{repeat_idx}')

# Holds GROMACS mdp file (which are the same for all systems) used by MiMiC.
MIMIC_MDP_DIR_PATH = os.path.join(SCRIPT_DIR_PATH, 'mimic')

# Holds the CPMD input and index files for a given ligand and phase.
MIMIC_INPUT_DIR_PATH = os.path.join(MIMIC_MDP_DIR_PATH, 'p38', 'lig_{ligand}', '{phase}')

# Root directory where the TFEP output is saved.
ROOT_TFEP_OUTPUT_DIR_PATH = os.path.join(LIGAND_DIR_PATH, '{output_dir_name}', '{phase}')

# Global unit registry.
UNIT = pint.UnitRegistry()

# Thermodynamic variable of the simulation.
TEMPERATURE = 298.0 * UNIT.kelvin
KT = TEMPERATURE * UNIT.molar_gas_constant


# =============================================================================
# PARALLELIZATION UTILS
# =============================================================================

def set_worker_default_dtype(worker):
    """Passed as init function to DataLoader workers."""
    torch.set_default_dtype(torch.double)


def set_global_srun_options(queue):
    """Assign a node index to each parallel process running MiMiC and shared srun options."""
    process_idx = queue.get()
    SRunLauncher.GLOBAL_SRUN_OPTIONS['relative_node_idx'] = process_idx
    SRunLauncher.GLOBAL_SRUN_OPTIONS['cpu_bind'] = 'threads'
    SRunLauncher.GLOBAL_SRUN_OPTIONS['distribution'] = 'block:block:fcyclic'

    # Assign the process to its own CPUs.
    pid = os.getpid()
    n_cpus_per_task = int(os.getenv('SLURM_CPUS_PER_TASK', 1))
    mask = [cpu_idx + n_cpus_per_task*process_idx for cpu_idx in range(n_cpus_per_task)]
    os.sched_setaffinity(pid, mask)


@contextlib.contextmanager
def create_parallelization_strategy(n_nodes, batch_size, serial=False):
    """Used to seamlessly handle Pool and Serial parallelization strategies."""
    if serial:
        yield SerialStrategy()
    else:
        # We use a Queue to associate each Pool process to a node.
        mp_context = torch.multiprocessing.get_context('forkserver')
        process_indices = mp_context.Queue()
        for process_idx in range(n_nodes):
            process_indices.put(process_idx)

        # Create a pool of parallel processes that will launch several instances of MiMiC.
        with mp_context.Pool(batch_size, initializer=set_global_srun_options, initargs=(process_indices,)) as pool:
            yield ProcessPoolStrategy(pool)


# =============================================================================
# I/O UTILS
# =============================================================================

def read_reference_potentials(ligand, phase):
    """Read and return the reference potentials from disk."""
    ref_energy_col_idx = 1  # Column of the XVG corresponding to the potential energy.
    # TODO: DOUBLE CHECK THIS. IT MIGHT BE DIFFERENT FOR PROTEIN AND WATER.
    gmx_energy_potential_idx = 11  # Index selecting "Potential" with gmx energy.

    # Kwargs dictionary to be passed to format() to determine various file/directory paths.
    format_kwargs = dict(ligand=ligand, phase=phase)

    # Find all repeats and order them by repeat index.
    repeat_dir_paths = list(glob.glob(SIMULATION_REPEATS_DIR_PATH.format(repeat_idx='*', **format_kwargs)))
    repeat_dir_paths.sort(key=lambda x: int(x.split('-')[-1]))

    # Read the reference potentials from the GROMACS output files.
    ref_potentials = []
    for repeat_dir_path in repeat_dir_paths:
        ref_potentials_file_path = os.path.join(repeat_dir_path, 'ener.xvg')

        # GROMACS outputs the energies in .edr format. Convert them to xvg if
        # we didn't do it in a previous analysis.
        if not os.path.isfile(ref_potentials_file_path):
            edr_file_path = os.path.join(repeat_dir_path, 'ener.edr')

            # echo 11 | gmx energy -f ener.edr -o ener.xvg
            echo_cmd = ["echo", str(gmx_energy_potential_idx)]
            gmx_energy_cmd = [GMX, 'energy', '-f', edr_file_path, '-o', ref_potentials_file_path]
            with subprocess.Popen(echo_cmd, stdout=subprocess.PIPE) as p1:
                with subprocess.Popen(gmx_energy_cmd, stdin=p1.stdout) as p2:
                    p2.communicate()

        # Read all the reference potentials from the XVG.
        with open(ref_potentials_file_path, 'r') as f:
            repeat_ref_potentials = np.loadtxt(f, usecols=ref_energy_col_idx, comments=['#', '@'])
        ref_potentials.append(torch.from_numpy(repeat_ref_potentials))

    # Transform into a single array.
    ref_potentials = torch.cat(ref_potentials)

    return ref_potentials


# =============================================================================
# PREPROCESSING UTILITIES
# =============================================================================

def find_ligand_neighbors(
        universe,
        n_repeats,
        step,
        stability_threshold,
        mapped_distance_cutoff,  # Angstrom
        conditioning_distance_cutoff,  # Angstrom
        ligand_selection,
        water_selection,
):
    """Find and return the water and protein neighbor atoms.

    The protein atom neighbors are chosen as the atoms found within
    mapped/conditioning_distance_cutoff Angstrom of the ligand for at least
    stability_threshold of the time. Water molecules exchange so we select the
    most commonly observed number of waters within the distance cutoff and a
    reference configuration that will be used to match the water molecules for
    all other frames.

    """
    import statistics

    assert mapped_distance_cutoff < conditioning_distance_cutoff
    cutoffs = [mapped_distance_cutoff, conditioning_distance_cutoff]
    n_cutoffs = len(cutoffs)

    # Initialize water-related lists (one element for each cutoff).
    # Map n_neighbor_waters -> List[frame_index]
    n_waters_frame_indices = [{} for _ in cutoffs]
    # Map n_neighbor_waters -> len(n_waters_frame_indices[n_neighbor_waters])
    waters_counters = [collections.Counter() for _ in cutoffs]
    # We consider only the waters' oxygens to determine the number of water neighbors.
    water_oxy_atom_groups = [universe.select_atoms(
        f'(around {cutoff} ({ligand_selection})) and ({water_selection}) and element O',
        updating=True) for cutoff in cutoffs]

    # Initialize protein-related lists (one element for each cutoff).
    # Map atom_idx -> n_occurrences_within_cutoff_of_ligand
    protein_atom_counters = [collections.Counter() for _ in cutoffs]
    # This selection includes solvent ions, but if they are not stably interacting
    # with the ligand (without exchanging), they will not be selected.
    protein_atom_groups = [universe.select_atoms(
        f'(around {cutoff} ({ligand_selection})) and not ({water_selection})',
        updating=True) for cutoff in cutoffs]

    # We exclude the first frame of each repeat which is identical and might change the counting.
    n_frames_per_repeat = len(universe.trajectory) // n_repeats
    first_repeat_frame_indices = {i*n_frames_per_repeat for i in range(n_repeats)}
    frame_indices = [i for i in range(1, len(universe.trajectory), step) if i not in first_repeat_frame_indices]
    for frame_idx in frame_indices:
        # Update atom groups.
        universe.trajectory[frame_idx]

        for cutoff_idx in range(n_cutoffs):
            # Update water atom counts.
            n_waters = len(water_oxy_atom_groups[cutoff_idx])
            waters_counters[cutoff_idx][n_waters] += 1
            try:
                n_waters_frame_indices[cutoff_idx][n_waters].append(frame_idx)
            except KeyError:
                n_waters_frame_indices[cutoff_idx][n_waters] = [frame_idx]
            # print('\r', waters_counters, end='')

            # Update protein atom counter.
            protein_atom_counters[cutoff_idx].update(protein_atom_groups[cutoff_idx].ix.tolist())
    print()

    # Select neighbor protein atoms.
    protein_atom_indices = []
    for cutoff_idx in range(n_cutoffs):
        # Case with distance threshold == 0.
        if len(protein_atom_counters[cutoff_idx]) == 0:
            protein_atom_indices.append(np.array([], dtype=int))
            continue

        # Select protein atoms close to the ligand for stability_threshold of time.
        atom_indices, atom_counts = zip(*protein_atom_counters[cutoff_idx].most_common())
        atom_counts = np.array(atom_counts) / len(frame_indices)
        last_atom_idx = np.searchsorted(-atom_counts, -stability_threshold)
        protein_atom_indices.append(np.array(atom_indices[:last_atom_idx], dtype=int))

    # Select as reference the first frame that has the most common number of neighbor waters.
    mapped_n_waters_mode = waters_counters[0].most_common()[0][0]
    mapped_ref_frames = set(n_waters_frame_indices[0][mapped_n_waters_mode])
    sorted_conditioning_n_waters = [x[0] for x in waters_counters[1].most_common()]
    for n_waters in sorted_conditioning_n_waters:
        shared_frames = mapped_ref_frames & set(n_waters_frame_indices[1][n_waters])
        if len(shared_frames) > 0:
            break
    else:  # This should not happen
        assert False

    # Pick the first frame (just to make it deterministic).
    water_ref_frame_idx = sorted(shared_frames)[0]

    # Isolate the atom indices.
    universe.trajectory[water_ref_frame_idx]
    ref_water_atom_indices = [universe.select_atoms(
        'same resid as group water_oxy', water_oxy=water_oxy_atom_groups[cutoff_idx]).ix[:]
                              for cutoff_idx in range(n_cutoffs)]

    # Removes the atoms within the smaller cutoff from the set with the larger one.
    protein_atom_indices[1] = np.setdiff1d(
        protein_atom_indices[1], protein_atom_indices[0], assume_unique=True)
    ref_water_atom_indices[1] = np.setdiff1d(
        ref_water_atom_indices[1], ref_water_atom_indices[0], assume_unique=True)

    # Print water statistics.
    logger.info('Number of water histogram:')
    logger.info(str(waters_counters[0]))
    logger.info(str(waters_counters[1]))
    logger.info(f'Mean number of waters: {[statistics.mean(waters_counters[i]) for i in range(n_cutoffs)]}')
    logger.info(f'Median number of waters: {[statistics.median(waters_counters[i]) for i in range(n_cutoffs)]}')
    logger.info(f'Selected number of waters: {[len(ref_water_atom_indices[i]) for i in range(n_cutoffs)]}')
    stdevs = [statistics.stdev(waters_counters[i]) for i in range(n_cutoffs) if len(waters_counters[i]) > 1]
    logger.info(f'Standard deviation: {stdevs}')

    return *protein_atom_indices, *ref_water_atom_indices, water_ref_frame_idx


def match_waters(
        repeat_dir_path,
        ref_universe,
        ref_frame_idx,
        ligand_scaffold_selection,
        water_selection,
        neighbor_distance_cutoff,  # Angstrom
        environment_atom_indices,
):
    """Solve the water atoms assignment problem and compute RMSD distance for a single trajectory.

    The function assigns the water atoms in each frame against the reference
    one after aligning the ligand's scaffold atoms.

    Moreover, it computes the RMS distances between the atoms with index
    environment_atom_indices and the ligand atoms. These are used to select the
    origin and axes atoms of the relative frame of reference.

    Returns
    -------
    ref_water_atom_indices : np.ndarray
        Shape ``(n_water_atoms,)``. The indices of the reference water atoms that
        will be used as input for the flow.
    matched_water_atom_indices : np.ndarray
        Shape ``(n_frames, n_water_atoms)``. ``matched_water_atom_indices[i][j]`` is
        the index of the water's oxygen atom assigned for the ``i``-th frame to
        the ``j``-th reference water's oxygen atom.
    matched_water_atoms_rmsd : np.ndarray
        Shape ``(n_frames,)``. The root mean squared deviations between the water's
        oxygen against the reference frame.
    environment_ligand_distances : np.ndarray
        Shape ``(n_frames, n_environment_atoms, n_ligand_atoms)``. All-to-all distances
        between the environment and the ligand's scaffold atoms.

    """
    import MDAnalysis.analysis.distances
    import scipy.optimize

    def _get_groups(universe, cutoff, ligand_scaffold_selection, water_selection):
        """Return the relevant atom groups.

        The updating=True makes sure the selection is re-evaluated at each frame.
        Keep in mind that AtomGroup always sorts the atoms by atom indices.
        """
        groups = {}

        # Ligand scaffold (used for alignment) and full ligand (used to select neighbors).
        groups['scaffold'] = universe.select_atoms(ligand_scaffold_selection)
        groups['ligand'] = universe.select_atoms(f'same resid as ({ligand_scaffold_selection})')

        # Water and oxygen/hydrogen neighbor atoms.
        groups['oxygen'] = universe.select_atoms(f'{water_selection} and element O and around {cutoff} group ligand',
                                                 ligand=groups['ligand'], updating=True)
        groups['water'] = universe.select_atoms('same resid as group water_oxygens',
                                                water_oxygens=groups['oxygen'], updating=True)
        groups['hydrogen'] = universe.select_atoms('(same resid as group water_oxygens) and (element H)',
                                                   water_oxygens=groups['oxygen'], updating=True)
        return groups


    def _solve_assignment(positions1, positions2, dimensions):
        """Solve the linear sum assignment problem given the positions."""
        distance_matrix = MDAnalysis.analysis.distances.distance_array(positions1, positions2, box=dimensions)
        row_ind, col_ind = scipy.optimize.linear_sum_assignment(distance_matrix)

        # Check that each atom is uniquely assigned.
        assert np.all(row_ind == np.arange(len(row_ind)))
        assert len(np.unique(row_ind)) == len(row_ind)
        assert len(np.unique(col_ind)) == len(col_ind)

        return distance_matrix, row_ind, col_ind


    # Load the frames that must be matched against the reference for this repeat.
    matched_universe = MDAnalysis.Universe(
        os.path.join(repeat_dir_path, 'eq.tpr'),
        os.path.join(repeat_dir_path, 'traj.trr')
    )
    fix_universe_elements(matched_universe)

    # Select the relevant atom groups from the reference and matched universe.
    # We take a larger buffer in the matched than in the reference so that there
    # are at least as many neighbor atoms as in the reference.
    ref_atom_groups = _get_groups(ref_universe, neighbor_distance_cutoff, ligand_scaffold_selection, water_selection)
    matched_atom_groups = _get_groups(matched_universe, neighbor_distance_cutoff+2., ligand_scaffold_selection, water_selection)

    # MDAnalysis.analysis.distances.distance_array takes a "box" arguments but
    # based on quick tests does not seem to support PBCs. To avoid problems, we
    # translate the ligand and all the atoms for which we need to compute distances
    # to the center of the box.
    ref_universe.trajectory.add_transformations(
        MDAnalysis.transformations.unwrap(ref_atom_groups['ligand']),
        MDAnalysis.transformations.center_in_box(ref_atom_groups['ligand']),
        MDAnalysis.transformations.wrap(ref_atom_groups['water']),
    )

    # In the matched universe, we need to put also the environment atoms close to
    # the ligand to compute the environment-ligand distances used to select the
    # reference frame atoms.
    matched_neighbor_atom_group = matched_universe.select_atoms(
        'index ' + ' '.join([str(i) for i in environment_atom_indices]) + ' or group neighbor_waters',
        neighbor_waters=matched_atom_groups['water'],
        updating=True,
    )
    matched_universe.trajectory.add_transformations(
        MDAnalysis.transformations.unwrap(matched_atom_groups['ligand']),
        MDAnalysis.transformations.center_in_box(matched_atom_groups['ligand']),
        MDAnalysis.transformations.wrap(matched_neighbor_atom_group),
    )

    # This makes sure the reference universe is set to the reference frame.
    # This should not change throughout the function and is important for
    # MDAnalysis.analysis.align.alignto to work correctly.
    ref_ts = ref_universe.trajectory[ref_frame_idx]

    # Useful dimensions.
    n_matched_frames = len(matched_universe.trajectory)
    n_matched_atoms = len(ref_atom_groups['water'])
    n_matched_oxygens = len(ref_atom_groups['oxygen'])
    n_scaffold_atoms = len(matched_atom_groups['scaffold'])

    # The distances between environment and ligand atoms.
    environment_ligand_distances = np.empty((n_matched_frames, len(environment_atom_indices), n_scaffold_atoms))

    # The RMSD of the assigned oxygen atoms against the reference frame.
    matched_water_atoms_rmsd = np.empty((n_matched_frames,))
    ts_distances = np.empty((n_matched_atoms,))

    # Matched atom indices for each frame.
    matched_water_atom_indices = np.empty((n_matched_frames, n_matched_atoms), dtype=int)

    # Go through the entire trajectory.
    for frame_idx, ts in enumerate(matched_universe.trajectory):
        if (frame_idx+1) % 100 == 0:
            print(f'\rSolving water assignment problem for frame {frame_idx+1}/{len(matched_universe.trajectory)}', end='')
        assert len(matched_atom_groups['water']) >= n_matched_atoms

        # Align the current frame to the reference structure. This modifies the
        # positions of matched_universe in place.
        MDAnalysis.analysis.align.alignto(matched_atom_groups['scaffold'], ref_atom_groups['scaffold'])

        # First, match the oxygen atoms against the reference ones. We match the
        # hydrogens in a second pass to reduce the dimensionality of the problem.
        oxy_distance_matrix, oxy_row_ind, oxy_col_ind = _solve_assignment(
            positions1=ref_atom_groups['oxygen'].positions,
            positions2=matched_atom_groups['oxygen'].positions,
            dimensions=ref_ts.dimensions,
        )
        matched_water_atom_indices[frame_idx, :n_matched_oxygens] = matched_atom_groups['oxygen'].ix[oxy_col_ind]
        ts_distances[:n_matched_oxygens] = oxy_distance_matrix[oxy_row_ind, oxy_col_ind]

        # Match water hydrogens for each matched water molecule (2 by 2 assignment problem).
        for ref_oxy_idx, matched_oxy_idx in zip(oxy_row_ind, oxy_col_ind):
            # Isolate the indices of the bonded hydrogens. We exploit that atoms are
            # sorted in the topology and by AtomGroup to match them correctly.
            ref_start, ref_end = 2*ref_oxy_idx, 2*ref_oxy_idx+2
            ref_hydro_atom_indices = ref_atom_groups['hydrogen'].ix[ref_start:ref_end]
            match_start, match_end = 2*matched_oxy_idx, 2*matched_oxy_idx+2
            matched_hydro_atom_indices = matched_atom_groups['hydrogen'].ix[match_start:match_end]

            # Compute the hydrogen distance matrix and solve the assignment problem.
            hydro_distance_matrix, hydro_row_ind, hydro_col_ind = _solve_assignment(
                positions1=ref_ts.positions[ref_hydro_atom_indices],
                positions2=ts.positions[matched_hydro_atom_indices],
                dimensions=ref_ts.dimensions,
            )
            matched_water_atom_indices[frame_idx, n_matched_oxygens+ref_start:n_matched_oxygens+ref_end] = matched_atom_groups['hydrogen'].ix[match_start:match_end][hydro_col_ind]
            ts_distances[n_matched_oxygens+ref_start:n_matched_oxygens+ref_end] = hydro_distance_matrix[hydro_row_ind, hydro_col_ind]

        # Compute water-water RMSD.
        matched_water_atoms_rmsd[frame_idx] = np.sqrt(np.mean(ts_distances**2))

        # Compute the positions of the distance atom indices after exchanging waters.
        exchanged_positions = ts.positions.copy()
        exchanged_positions[ref_atom_groups['water'].ix] = ts.positions[matched_water_atom_indices[frame_idx]]

        # Compute environment-ligand distances.
        MDAnalysis.analysis.distances.distance_array(
            exchanged_positions[environment_atom_indices],
            ts.positions[matched_atom_groups['scaffold'].ix],
            box=ts.dimensions,
            result=environment_ligand_distances[frame_idx],
        )
    print()

    # Sort matched oxygens and hydrogens to match reference atom indices order.
    unsorted_indices = np.concatenate([ref_atom_groups['oxygen'].ix, ref_atom_groups['hydrogen'].ix])
    sorter = np.argsort(unsorted_indices)
    matched_water_atom_indices = matched_water_atom_indices[:, sorter]

    return unsorted_indices[sorter], matched_water_atom_indices, matched_water_atoms_rmsd, environment_ligand_distances


def select_reference_frame_atoms(
    universe,
    atom_indices,
    atom_fluctuations,
    ligand_selection,
    solvent_selection,
    neighbor_distance_cutoff,
    step,
    ref_solvent_atom_indices,
    matched_solvent_atom_indices,
    n_max_atoms=10,
):
    """Return the indices of the origin and axes atoms determining the relative frame of reference.

    We select them as the three non-collinear heavy atoms that minimize the fluctuations,
    e.g., the (rototranslational invariant) distances to the ligand's scaffold.

    Parameters
    ----------
    atom_indices : numpy.ndarray
        Shape (n_atoms,). The atom indices from which to select the reference atoms.
    atom_fluctuations : numpy.ndarray
        Shape (n_atoms,). The fluctuations of each atoms. The smallest the fluctuation,
        the higher priority will be given to the atom for the selection.
    ligand_selection : str
        The MDAnalysis selection string to select the ligand. This is used to center
        the atoms in the periodic box for testing collinearity.
    step : int
        How many frames to skip to subsample the trajectory when testing collinearity.
    ref_solvent_atom_indices : numpy.ndarray
        Shape (n_matched_solvent_atoms,). The reference indices for solvent atom matching.
    matched_solvent_atom_indices : numpy.ndarray
        Shape (n_frames, n_matched_solvent_atoms). The atom indices matched to the reference.
    n_max_atoms : int, optional
        Maximum number of atoms to consider combinatorially for the selection of
        the 3 atoms before raising an error.

    Returns
    -------
    origin_atom_idx : int
    axes_atoms_indices : numpy.ndarray[int]
        Pair of atom indices for the axis and plane atoms.

    """
    import itertools

    # Order atoms by stability (i.e., less fluctuations).
    atom_order = np.argsort(atom_fluctuations)
    ordered_atom_indices = atom_indices[atom_order]

    # Select the first n_max_atoms heavy atoms.
    ordered_atom_indices = np.array([i for i in ordered_atom_indices.tolist() if universe.atoms[i].element != 'H'])
    ordered_atom_indices = ordered_atom_indices[:n_max_atoms]

    # We need at least 3 atoms to select from.
    if len(ordered_atom_indices) < 3:
        raise RuntimeError('Cannot find at least 3 stable conditioning atoms.')

    # Go through the trajectory and save the positions of all the considered atoms.
    # Make sure all the neighbor atoms are within the same PBC image before getting
    # the positions.
    ligand_atom_group = universe.select_atoms(ligand_selection)
    neighbor_selection_str = f'({solvent_selection}) and around {neighbor_distance_cutoff+2} ({ligand_selection})'
    neighbor_atom_group = universe.select_atoms(neighbor_selection_str, updating=True)
    universe.trajectory.add_transformations(
        MDAnalysis.transformations.unwrap(ligand_atom_group),
        MDAnalysis.transformations.center_in_box(ligand_atom_group),
        MDAnalysis.transformations.wrap(neighbor_atom_group),
    )

    # We don't avoid the first frame here even if its identical for all repeats
    # to keep the same policy checked in MixedMAFMap.
    atoms_positions = []
    for frame_idx in range(0, len(universe.trajectory), step):
        # We need to check collinearity after the solvent atoms have exchanged.
        positions = universe.trajectory[frame_idx].positions
        positions[ref_solvent_atom_indices] = positions[matched_solvent_atom_indices[frame_idx]]
        atoms_positions.append(positions[ordered_atom_indices])
    atoms_positions = torch.tensor(np.array(atoms_positions))

    # Select the most stable non-collinear combination of three atoms..
    for trial_indices in itertools.combinations(range(n_max_atoms), 3):
        # Check collinearity
        if not tfep.app.mixedmaf.is_collinear(atoms_positions[:, trial_indices]):
            break
    else:
        # For loop ran through and could not find any triplet of non-collinear atoms.
        raise RuntimeError('Cannot find 3 non-collinear atoms to determine the relative '
                           f'frame of reference among the {n_max_atoms} most stable')

    origin_atom_idx = ordered_atom_indices[trial_indices[0]]
    axes_atom_indices = ordered_atom_indices[list(trial_indices[1:])]
    return origin_atom_idx, axes_atom_indices


# =============================================================================
# POTENTIALS
# =============================================================================

class MockPotential(PotentialBase):
    """Mock potential to test TFEPMaps."""

    DEFAULT_ENERGY_UNIT = 'kcal'
    DEFAULT_POSITIONS_UNIT = 'angstrom'

    def forward(self, x, box_vectors):
        return x.sum(dim=1)


class SQMMMPotential(PotentialBase):

    DEFAULT_ENERGY_UNIT = 'kJ/mol'
    DEFAULT_POSITIONS_UNIT = 'angstrom'

    def __init__(self, top_input_file_path, parallelization_strategy):
        positions_unit = UNIT.angstrom
        energy_unit = UNIT.kJ/UNIT.mole

        super().__init__(positions_unit=positions_unit, energy_unit=energy_unit)

        self.register_buffer('ligand_dof_indices', None)  # Initialized in TFEPMap.setup()

        # If no GPU is available, we parallelize over CPUs.
        if torch.cuda.is_available():
            openmm_parallelization_strategy = None
        else:
            openmm_parallelization_strategy = parallelization_strategy

        self.mm = OpenMMPotential(
            system=top_input_file_path,  # Hack. The context is initialized in TFEPMap.setup().
            platform=configure_openmm_platform(),
            positions_unit=positions_unit,
            energy_unit=energy_unit,
            system_name='SQM',
            precompute_gradient=True,
            parallelization_strategy=openmm_parallelization_strategy,
        )
        self.qm = TBLitePotential(
            method='GFN1-xTB',
            numbers=None,  # This is also initialized in TFEPMap.setup()
            positions_unit=positions_unit,
            energy_unit=energy_unit,
            precompute_gradient=True,
            parallelization_strategy=parallelization_strategy,
            verbosity=0,
            return_nan_on_failure=True,
        )

    def forward(self, batch_positions, batch_cell):
        energy_mm = self.mm(batch_positions, batch_cell)
        energy_qm = self.qm(batch_positions[:, self.ligand_dof_indices])
        return energy_mm + energy_qm


def configure_mimic_potential(
        batch_size,
        n_tasks_per_node,
        n_cpus_per_task,
        parallelization_strategy,
        root_output_dir_path,
        structure_file_path,
        top_input_file_path,
        paths_format_kwargs,
        root_mimic_working_dir_path,
        cleanup_mimic_working_dir,
):
    """Create a MiMiCPotential object."""
    from tfep.potentials.mimic import MiMiCPotential, Cpmd, GmxMdrun, GmxGrompp

    # Load the atom map.
    with open(os.path.join(MIMIC_INPUT_DIR_PATH.format(**paths_format_kwargs), 'gmx_to_cpmd_atom_indices.json'), 'r') as f:
        # JSON saves keys always as strings. Convert them to integers.
        gromacs_to_cpmd_atom_indices = json.load(f)
        gromacs_to_cpmd_atom_indices = {int(k): v for k, v in gromacs_to_cpmd_atom_indices.items()}

    # Create SRunLauncher.
    srun_launcher = SRunLauncher(
        # Maximum time allocated to a single MiMiC execution before it's considered crashed and restarted.
        time='0-00:15:00',
        n_nodes=1,  # srun --nodes
        n_tasks=[n_tasks_per_node-1, 1],  # srun --ntasks
        n_cpus_per_task=n_cpus_per_task,
        multiprog=True,
    )

    # Configure CPMD/GROMACS potential energy function.
    # TODO: DO WE NEED TO SET MANUALLY SOMEWHERE THE NET CHARGE OR THE TOTAL NUMBER OF ELECTRONS IN THE CPMD INPUT?
    cpmd = Cpmd(
        os.path.join(MIMIC_INPUT_DIR_PATH.format(**paths_format_kwargs), 'cpmd.inp'),
        '/p/usersoftware/ias-5/ARCHIVE/CPMD/PP/',
        executable_path='cpmd.x',
    )
    mdrun = GmxMdrun(
        executable_path='gmx_mpi_d',
        tpr_input_file_path=None,
        default_file_name='gromacs',
        n_omp_threads_per_mpi_rank=n_cpus_per_task,
    )
    grompp = GmxGrompp(
        executable_path='gmx_mpi_d',
        mdp_input_file_path=os.path.join(MIMIC_MDP_DIR_PATH, f'state{state}.mdp'),
        structure_input_file_path=structure_file_path,
        top_input_file_path=top_input_file_path,
        index_input_file_path=os.path.join(MIMIC_INPUT_DIR_PATH.format(**paths_format_kwargs), 'index.ndx'),
        n_max_warnings=2,
    )

    # Create one working directory for each parallel MiMiC process. The
    # MiMiCPotential class requires the working directories to exist.
    mimic_working_dir_paths = []
    for i in range(batch_size):
        dir_path = os.path.join(root_mimic_working_dir_path, f'batch-{i}')
        mimic_working_dir_paths.append(dir_path)
        os.makedirs(dir_path, exist_ok=True)

    potential_energy_func = MiMiCPotential(
        cpmd_cmd=cpmd,
        mdrun_cmd=mdrun,
        grompp_cmd=grompp,
        gromacs_to_cpmd_atom_indices=gromacs_to_cpmd_atom_indices,
        launcher=srun_launcher,
        positions_unit=UNIT.angstrom,
        energy_unit=UNIT.kJ/UNIT.mole,
        working_dir_path=mimic_working_dir_paths,
        cleanup_working_dir=cleanup_mimic_working_dir,
        parallelization_strategy=parallelization_strategy,
        launcher_kwargs={'stdout': subprocess.PIPE},
        n_attempts=10,
        on_unconverged='nan',
        on_local_error='raise',
    )

    return potential_energy_func


def configure_openmm_platform():
    """Return and configure the OpenMM Platform."""
    import openmm
    if torch.cuda.is_available():
        platform = openmm.Platform.getPlatformByName('CUDA')
        platform.setPropertyDefaultValue('Precision', 'double')
    else:
        platform = openmm.Platform.getPlatformByName('CPU')
        n_cpus_per_task = os.getenv('SLURM_CPUS_PER_TASK')
        if n_cpus_per_task is not None:
            platform.setPropertyDefaultValue('Threads', n_cpus_per_task)
    return platform


def configure_openmm_system(top_file_path, universe, mlmm):
    """Create the System with the ML/MM potential.

    If ML/MM is True, the ligand is represented using an ML potential. Otherwise,
    the ligand is removed (since it is assumed to be modeled by QM).

    """
    import openmm
    import openmm.app
    import openmm.unit

    from openmmml import MLPotential

    # Load GROMACS topology file. MDAnalysis gives the box vectors in Angstroms
    # while OpenMM takes nanometers.
    top = openmm.app.GromacsTopFile(
        top_file_path,
        periodicBoxVectors=universe.trajectory[0].triclinic_dimensions / 10,
        includeDir=os.path.join(SCRIPT_DIR_PATH, 'topol_shared'),
    )

    # Create MM system.
    system = top.createSystem(
        nonbondedMethod=openmm.app.PME,
        nonbondedCutoff=1.1*openmm.unit.nanometer,
        constraints=None,
        rigidWater=False,
        switchDistance=1.*openmm.unit.nanometer,
        ewaldErrorTolerance=1e-5,
    )

    # OpenMM positions must have whole molecules, but GROMACS cuts bonds across
    # boundary conditions in the trr files. MDAnalysis has an unwrap() transform
    # to fix it but it's very slow. Instead we turn on boundary conditions in OpenMM.
    forces = system.getForces()
    for force in forces:
        if force.__class__.__name__ in {'HarmonicBondForce', 'HarmonicAngleForce', 'PeriodicTorsionForce'}:
            force.setUsesPeriodicBoundaryConditions(True)
        elif isinstance(force, openmm.NonbondedForce):
            force.setExceptionsUsePeriodicBoundaryConditions(True)

    # Set treatments of the ligand atoms.
    ligand_atoms = universe.select_atoms('resname MOL')
    ligand_atom_indices = [a.ix.tolist() for a in ligand_atoms]
    if mlmm:
        # Create ML system.
        system = MLPotential('ani2x').createMixedSystem(top.topology, system, ligand_atom_indices)
    else:
        ligand_atom_indices_set = set(ligand_atom_indices)

        # Remove all ligand-ligand interactions.
        forces = system.getForces()
        force_indices_to_remove = []
        for force_idx, force in enumerate(forces):
            # Bonds.
            if isinstance(force, openmm.HarmonicBondForce):
                copied_force = openmm.HarmonicBondForce()
                copied_force.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
                for bond_idx in range(force.getNumBonds()):
                    pars = force.getBondParameters(bond_idx)
                    # Add the interaction only if all particles belong to the ligand.
                    if not all([particle_idx in ligand_atom_indices_set for particle_idx in pars[:2]]):
                        copied_force.addBond(*pars)

            # Angles.
            elif isinstance(force, openmm.HarmonicAngleForce):
                copied_force = openmm.HarmonicAngleForce()
                copied_force.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
                for angle_idx in range(force.getNumAngles()):
                    pars = force.getAngleParameters(angle_idx)
                    # Add the interaction only if all particles belong to the ligand.
                    if not all([particle_idx in ligand_atom_indices_set for particle_idx in pars[:3]]):
                        copied_force.addAngle(*pars)

            # Torsions.
            elif isinstance(force, openmm.PeriodicTorsionForce):
                copied_force = openmm.PeriodicTorsionForce()
                copied_force.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
                for torsion_idx in range(force.getNumTorsions()):
                    pars = force.getTorsionParameters(torsion_idx)
                    # Add the interaction only if all particles belong to the ligand.
                    if not all([particle_idx in ligand_atom_indices_set for particle_idx in pars[:4]]):
                        copied_force.addTorsion(*pars)

            # Nonbonded.
            elif isinstance(force, openmm.NonbondedForce):
                # For the Nonbonded, we remove the ligand-ligand interactions by
                # adding a bunch of exceptions. Note that with this implementation
                # we remove also the ligand-ligand PME interactions, which we don't
                # want but its effect is negligible.
                for i, particle1 in enumerate(ligand_atom_indices[:-1]):
                    for particle2 in ligand_atom_indices[i+1:]:
                        force.addException(particle1, particle2, 0.0, 0.0, 0.0, replace=True)
                # Do not remove this force.
                continue

            # Do not modify this force.
            else:
                continue

            # Update system.
            system.addForce(copied_force)
            force_indices_to_remove.append(force_idx)

        # Remove the old forces with the ligand-ligand interactions.
        for force_idx in reversed(force_indices_to_remove):
            system.removeForce(force_idx)

    return system


# =============================================================================
# OTHER UTILS
# =============================================================================

# TODO: THIS REQUIRES CHANGES TO MiMicPy AND THE PATH TO THE FORCEFIELD TO WORK (SEE DOCSTRING)
def create_gmx_to_cpmd_atom_indices_map(
        cpmd_input_file_path,
        gromacs_top_file_path,
        output_json_file_path,
):
    """
    As of today (Jan 18), there is a bug in mimicpy.CpmdScript.gmx_to_cpmd_idx()
    where the indices of the atoms of the QM region are not mapped correctly. To
    make this work I had to patch mimicpy.CpmdScript.gmx_to_cpmd_idx() locally
    with a bugfix. Moreover, mimicpy does not support topology files for free
    energy calculations. I had to modify the Itp.__read_atoms() method in
    mimicpy/topology/itp.py to not raise an error with lines with more than 8
    columns (columns 9, 10, and 11 are typeB, chargeB, massB parameters for
    stateB).

    WARNING: Even so, this gives only the atomtypes of state A, even when running
    state B. The atom types affect the order of the order of the atoms in CPMD so
    we'll have to modify MiMiCPy to be state-aware as well.

    This requires gromacs and GMXLIB to be defined. On JURECA, you can do

    source /p/usersoftware/ias-5/MODULES/JURECA-DC/gromacs-2020.4+plumed-2.6.2.sh
    export GMXLIB='/p/usersoftware/ias-5/BIN/JURECA-DC/gromacs-2020.4+plumed/share/gromacs'

    Also, all the topology files and the amber99sb-star-ildn-mut.ff folder must
    be in the same folder as topol_amber/water.top. We might avoid copying the
    amber99sb-star-ildn-mut.ff folder if we install in in the same path pointed
    by GMXLIB.

    Parameters
    ----------
    cpmd_input_file_path : str
        Example: "mimic/p38/lig_p38a_2g/protein/cpmd.inp".
    gromacs_top_file_path : str
        Example: "p38/calculations/lig_p38a_2g/topology/topol_amber.top"
    output_json_file_path : str
        Example: "mimic/p38/lig_p38a_2g/protein/gmx_to_cpmd_atom_indices.json"

    """
    import mimicpy

    # Find the atom map.
    cpmd = mimicpy.CpmdScript.from_file(cpmd_input_file_path)
    top = mimicpy.Top(gromacs_top_file_path, buffer=1000)
    mimicpy_atom_indices_map = cpmd.gmx_to_cpmd_idx(top)

    # The indices from mimicpy is 1-based. We need the indices to be 0-based.
    tfep_atom_indices_map = {gmx_idx-1: cpmd_idx-1 for gmx_idx, cpmd_idx in mimicpy_atom_indices_map.items()}

    # Save on disk.
    with open(output_json_file_path, 'w') as f:
        json.dump(tfep_atom_indices_map, f)



# =============================================================================
# TFEP MAP
# =============================================================================

def fix_universe_elements(universe):
    """Fix the element names of the atoms in the universe."""
    special_types = {
        'amber99_338': 'Na',
        'amber99_333': 'Cl',
    }

    # Infer atom elements from types.
    atom_elements = []
    for atom in universe.atoms:
        try:
            element = special_types[atom.type]
        except KeyError:
            # Make sure the system doesn't have dummy atoms.
            assert 'DUM' not in atom.type
            element = atom.type[0].upper()
        atom_elements.append(element)
    universe.del_TopologyAttr('element')
    universe.add_TopologyAttr('element', atom_elements)


class PermutationFlow(torch.nn.Module):
    """Wraps a flow and runs it with permuted atoms before restoring the correct order."""

    def __init__(self, flow, ref_solvent_atom_indices, matched_solvent_atom_indices, permute_back):
        super().__init__()

        self.flow = flow
        self.permute_back = permute_back

        # Store water atom indices to exchange.
        self.register_buffer('ref_solvent_dof_indices', atom_to_flattened_indices(
            torch.as_tensor(ref_solvent_atom_indices)))
        self.register_buffer('matched_solvent_dof_indices', atom_to_flattened_indices(
            torch.as_tensor(matched_solvent_atom_indices)))

    def forward(self, x, trajectory_sample_index):
        # Shape (batch_size, n_water_atoms).
        matched_solvent_dof_indices = self.matched_solvent_dof_indices[trajectory_sample_index]

        # Put the neighbor waters in the DOF indices mapped by the flow.
        x_copy = x.clone()
        x_copy[:, self.ref_solvent_dof_indices] = torch.gather(x, dim=1, index=matched_solvent_dof_indices)

        # Forward.
        result = self.flow(x_copy)

        # Check if we want only the partial result.
        if not self.permute_back:
            return result

        # Put back the mapped waters to their DOF indices.
        y = result[0]
        y = torch.scatter(y, dim=1, index=matched_solvent_dof_indices, src=y[:, self.ref_solvent_dof_indices])
        # Restore the original positions of the mapped DOF indices.
        y[:, self.ref_solvent_dof_indices] = x[:, self.ref_solvent_dof_indices]

        return y, *result[1:]


class TFEPMap(tfep.app.mixedmaf.MixedMAFMap):
    """Extend MixedMAFMap to automatically determine conditioning and origin/axes atoms."""

    MAPPED_ATOMS_SELECTION = 'resname MOL'

    def __init__(
            self,
            potential_energy_func: torch.nn.Module,
            topology_file_path: str,
            coordinates_file_path: str | Sequence[str],
            batch_size: int,
            tfep_logger_dir_path: str,
            preprocess_file_path: str,
            dataloader_num_workers: int,
    ):
        """Constructor.

        Parameters
        ----------
        potential_energy_func : torch.nn.Module
            A PyTorch module encapsulating the target potential energy function.
        topology_file_path : str
            The path to the topology file. The file can be in `any format supported
            by MDAnalysis <https://docs.mdanalysis.org/stable/documentation_pages/topology/init.html#supported-topology-formats>`__
            which is automatically detected from the file extension.
        coordinates_file_path : str or Sequence[str]
            The path(s) to the trajectory file(s). If a sequence of files is given,
            the trajectories are concatenated into a single large dataset. The
            file(s) can be in `any format supported by MDAnalysis <https://docs.mdanalysis.org/stable/documentation_pages/coordinates/init.html#id2>`__
            which is automatically detected from the file extension.
        batch_size : int
            The batch size.
        tfep_logger_dir_path : str
            The path where to save TFEP-related information (potential energies,
            sample indices, etc.).
        preprocess_file_path : str
            The path where the preprocess analysis is saved.
        dataloader_num_workers : int
            Number of parallel ``DataLoader`` workers used to load batches from
            the disk.

        """
        # Configure multiple dataloaders.
        if dataloader_num_workers > 0:
            dataloader_kwargs = dict(
                num_workers=dataloader_num_workers,
                worker_init_fn=set_worker_default_dtype,
                pin_memory=True,
                persistent_workers=True,
            )
        else:
            dataloader_kwargs = None

        # Read in conditioning, origin, axes, and water atom indices.
        cached_atom_indices = np.load(preprocess_file_path)

        # Init.
        super().__init__(
            potential_energy_func=potential_energy_func,
            topology_file_path=topology_file_path,
            coordinates_file_path=coordinates_file_path,
            temperature=TEMPERATURE,
            batch_size=batch_size,
            # Mapped/conditioning atoms must be sorted.
            mapped_atoms=np.sort(cached_atom_indices['mapped_atom_indices']),
            conditioning_atoms=np.sort(cached_atom_indices['conditioning_atom_indices']),
            origin_atom=cached_atom_indices['origin_atom_idx'],
            axes_atoms=cached_atom_indices['axes_atom_indices'],
            tfep_logger_dir_path=tfep_logger_dir_path,
            dataloader_kwargs=dataloader_kwargs,
            n_maf_layers=6,
        )

        # This is used to initialize the permutation flow in create_partial_flow().
        self._ref_solvent_atom_indices = cached_atom_indices['ref_solvent_atom_indices']
        self._matched_solvent_atom_indices = cached_atom_indices['matched_solvent_atom_indices']

    def create_partial_flow(self, flow: torch.nn.Module, return_partial: bool = False) -> torch.nn.Module:
        """Override TFEPMapBase.create_partial_flow()."""
        flow = super().create_partial_flow(flow, return_partial)
        flow = PermutationFlow(
            flow=flow,
            ref_solvent_atom_indices=self._ref_solvent_atom_indices,
            matched_solvent_atom_indices=self._matched_solvent_atom_indices,
            permute_back=not return_partial,
        )
        return flow

    def forward(self, batch):
        """Override TFEPMapBase.forward()."""
        return self._flow(batch['positions'], batch['trajectory_sample_index'])

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)

        # Configure OpenMM potential.
        if isinstance(self._potential_energy_func, OpenMMPotential):
            # The OpenMM Context needs to be created on the device used.
            self._potential_energy_func.system = configure_openmm_system(
                self._potential_energy_func.system,  # This is now the path to the top file.
                self.dataset.universe,
                mlmm=True,
            )
        elif isinstance(self._potential_energy_func, SQMMMPotential):
            # Create a new System for the full system minus the ligand.
            self._potential_energy_func.mm.system = configure_openmm_system(
                self._potential_energy_func.mm.system,  # This is now the path to the top file.
                self.dataset.universe,
                mlmm=False,
            )
            # Find the ligand's atoms.
            ligand_atoms = self.dataset.universe.select_atoms('resname MOL')
            ligand_atom_indices = [a.ix.tolist() for a in ligand_atoms]
            self._potential_energy_func.ligand_dof_indices = atom_to_flattened_indices(torch.tensor(ligand_atom_indices))

            # Convert element symbols to numbers for tblite.
            element_to_number = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}
            ligand_elements = [a.element.upper() for a in ligand_atoms]
            numbers = np.array([element_to_number[x] for x in ligand_elements])
            self._potential_energy_func.qm.numbers = numbers

    def create_universe(self):
        universe = super().create_universe()
        fix_universe_elements(universe)
        ligand_atom_group = universe.select_atoms('resname MOL')
        not_ligand_atom_group = universe.select_atoms('not resname MOL')
        universe.trajectory.add_transformations(
            MDAnalysis.transformations.unwrap(ligand_atom_group),
            MDAnalysis.transformations.center_in_box(ligand_atom_group),
            MDAnalysis.transformations.wrap(not_ligand_atom_group),
        )
        return universe

    def create_dataset(self):
        # Remove the first 2ns from each repeat.
        dataset = super().create_dataset()

        # This assumes that each repeat is 12ns long and that we save every 5ps.
        n_samples_per_repeat = 2401
        assert len(dataset) % n_samples_per_repeat == 0
        n_repeats = len(dataset) // n_samples_per_repeat

        # The first indices to take for each repeat.
        first_idx = round(2000 / 5) + 1  # 2ns / 5 ps
        repeat_start_indices = [n_samples_per_repeat*i + first_idx for i in range(n_repeats)]

        # Append last index of last repeat to simplify the for loop.
        repeat_start_indices.append(len(dataset.universe.trajectory) + first_idx)
        indices = []
        for repeat_idx, repeat_start_idx in enumerate(repeat_start_indices[:-1]):
            repeat_indices = range(repeat_start_idx, repeat_start_indices[repeat_idx+1]-first_idx)
            indices.extend(list(repeat_indices))

        # Subsample dataset.
        dataset = tfep.io.TrajectorySubset(dataset, indices)

        logger.info('Found a total of ' + str(len(dataset)) + ' samples')
        return dataset

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self._flow.parameters(), lr=0.0001)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.997)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1,
            }
        }


# =============================================================================
# MAIN
# =============================================================================

def run_train(ligand, phase, potential='dft', output_dir_name='tfep', debug=False, seed=None):
    """Train the normalizing flow and saves all the single-point potential energies."""
    # Use double throughout since the NN is not the bottleneck in memory/speed.
    set_worker_default_dtype(worker=None)
    torch.multiprocessing.set_start_method('forkserver')

    # Whether to accellerate ML potential on GPU.
    use_gpu = (potential in {'ml', 'sqm'}) and torch.cuda.is_available()

    # Kwargs dictionary to be passed to format() to determine various file/directory paths.
    format_kwargs = dict(ligand=ligand, phase=phase)

    # Configure calculation depending on whether we are in debug mode or not.
    if not debug:
        # Training batch size.
        batch_size = 32

        # Perform a single-epoch training.
        max_epochs = 1
        max_steps = -1

        # Whether MiMiC working directory is deleted at the end of execution.
        cleanup_mimic_working_dir = potential == 'dft'

        # Type of profiling run by PyTorch Lightning.
        # See https://lightning.ai/docs/pytorch/stable/tuning/profiler.html
        profiler = None

        # Whether to run multiple instances of MiMiC to compute single-point
        # energies and forces serially or in parallel.
        serial = False if potential in {'dft', 'sqm'} else True
    else:
        # Debug configuration.
        batch_size = 1
        max_epochs = None
        max_steps = 1
        cleanup_mimic_working_dir = False
        profiler = 'simple'
        serial = True
        output_dir_name = 'debug-'+output_dir_name

    # Root output directory where energies, checkpoints, and logs are saved.
    root_output_dir_path = ROOT_TFEP_OUTPUT_DIR_PATH.format(output_dir_name=output_dir_name, **format_kwargs)

    # If we don't find SLURM variables we assume we're running locally and
    # run two tasks (1 for GROMACS and 1 for CPMD) on a single node.
    n_cpus_per_task = int(os.getenv('SLURM_CPUS_PER_TASK', 2))
    n_nodes = int(os.getenv('SLURM_JOB_NUM_NODES', 1))
    n_tasks = int(os.getenv('SLURM_NTASKS', 2))

    n_tasks_per_node = n_tasks // n_nodes
    assert n_tasks % n_nodes == 0
    assert batch_size % n_nodes == 0

    # Set pytorch number of threads for intraop parallelism. We run pytorch always
    # on a single node and use the parallel node to run MiMiC through srun.
    n_cpus_per_node = n_cpus_per_task * n_tasks_per_node
    torch.set_num_threads(n_cpus_per_node)

    # All structure files should have the same topology information. We take that
    # of the NVT simulation. The coordinates are read from the trajectory files.
    structure_file_path = os.path.join(LIGAND_DIR_PATH, 'eq_nvt', '{phase}', 'eqnvtout.gro').format(**format_kwargs)

    # Find all repeats and order them by repeat index.
    repeat_dir_paths = list(glob.glob(SIMULATION_REPEATS_DIR_PATH.format(repeat_idx='*', **format_kwargs)))
    repeat_dir_paths.sort(key=lambda x: int(x.split('-')[-1]))

    # We aggregate the trajectories of all repeats.
    trajectory_file_paths = []
    for repeat_dir_path in repeat_dir_paths:
        trajectory_file_paths.append(os.path.join(repeat_dir_path, 'traj.trr'))

    # Collect various paths to input files/directories.
    if phase == 'water':
        top_input_file_path = os.path.join(TOPOLOGY_DIR_PATH.format(**format_kwargs), 'topol_water.top')
    else:
        top_input_file_path = os.path.join(TOPOLOGY_DIR_PATH.format(**format_kwargs), 'topol_amber.top')

    # We create one parallel process responsible to launch a MiMiC process per node.
    if potential == 'dft':
        n_processes = n_nodes
    else:
        assert n_nodes == 1
        n_processes = n_tasks
    with create_parallelization_strategy(n_processes, batch_size, serial=serial) as parallelization_strategy:
        if potential == 'mock':
            potential_energy_func = MockPotential()
        elif potential == 'ml':
            # This makes sense only on GPU at the moment, otherwise we need a parallelization strategy.
            assert use_gpu
            potential_energy_func = OpenMMPotential(
                system=top_input_file_path,  # Hack. The context is initialized in TFEPMap.setup().
                platform=configure_openmm_platform(),
                positions_unit=UNIT.angstrom,
                energy_unit=UNIT.kJ/UNIT.mole,
                system_name='ML/MM',
                precompute_gradient=True,
            )
        elif potential == 'sqm':
            potential_energy_func = SQMMMPotential(
                top_input_file_path=top_input_file_path,
                parallelization_strategy=parallelization_strategy,
            )
        elif potential == 'dft':
            root_mimic_working_dir_path = os.path.join(root_output_dir_path, 'tmp_mimic_workdir')
            potential_energy_func = configure_mimic_potential(
                batch_size,
                n_tasks_per_node,
                n_cpus_per_task,
                parallelization_strategy,
                root_output_dir_path,
                structure_file_path,
                top_input_file_path,
                format_kwargs,
                root_mimic_working_dir_path,
                cleanup_mimic_working_dir,
            )

        # Create the model.
        tfep_map = TFEPMap(
            potential_energy_func=potential_energy_func,
            # Pass tpr file which also has information about bonds.
            topology_file_path=os.path.join(repeat_dir_paths[0], 'eq.tpr'),
            coordinates_file_path=trajectory_file_paths,
            batch_size=batch_size,
            tfep_logger_dir_path=os.path.join(root_output_dir_path, 'tfep_logs'),
            preprocess_file_path=os.path.join(root_output_dir_path, 'preprocess.npz'),
            dataloader_num_workers=1,
        )

        # Train.
        checkpoint_callback = lightning.pytorch.callbacks.ModelCheckpoint(
            dirpath=root_output_dir_path,  # Where to save checkpoints.
            save_last=True,  # Always create file 'last.ckpt' symbolic link to actual checkpoint.
            every_n_train_steps=10,  # Save checkpoint every 10 steps.
            save_on_train_epoch_end=True,  # Save checkpoint at the end of an epoch.
        )
        trainer = lightning.Trainer(
            accelerator='cuda' if use_gpu else 'cpu',
            # With MiMiC on multiple nodes, run PyTorch on a single node.
            strategy='auto' if use_gpu else 'single_device',
            logger=True,  # Lightning logging (e.g., loss function).
            callbacks=[checkpoint_callback],
            max_epochs=max_epochs,
            max_steps=max_steps,
            log_every_n_steps=1,  # Log at every training step.
            gradient_clip_val=2000,  # Clip gradients.
            profiler=profiler,
            default_root_dir=root_output_dir_path,  # Where to save logs (if different from ModelCheckpoint).
        )
        trainer.fit(tfep_map, ckpt_path='last')

    # Remove working dir path.
    if cleanup_mimic_working_dir:
        shutil.rmtree(root_mimic_working_dir_path)


def run_preprocess(
        ligand,
        phase,
        output_dir_name='tfep',
        mapped_distance_cutoff=3.5,
        conditioning_distance_cutoff=6.0,
        only_reference_conditioning=True,
        max_n_samples=5*1024,  # Same number used to check collinearity in MixedMAFMap
        stability_threshold=0.5,
        ligand_selection='resname MOL',
        water_selection='resname SOL',
):
    """Find matched waters and conditioning atoms.

    Parameters
    ----------
    stability_threshold : float
        Stability threshold to choose protein neighbor atoms.

    """
    import networkx as nx

    # Kwargs dictionary to be passed to format() to determine various file/directory paths.
    format_kwargs = dict(ligand=ligand, phase=phase)

    # Find all repeats and order them by repeat index.
    repeat_dir_paths = list(glob.glob(SIMULATION_REPEATS_DIR_PATH.format(repeat_idx='*', **format_kwargs)))
    repeat_dir_paths.sort(key=lambda x: int(x.split('-')[-1]))

    # We aggregate the trajectories of all repeats.
    trajectory_file_paths = []
    for repeat_dir_path in repeat_dir_paths:
        trajectory_file_paths.append(os.path.join(repeat_dir_path, 'traj.trr'))

    # Create the universe.
    universe = MDAnalysis.Universe(
        os.path.join(repeat_dir_paths[0], 'eq.tpr'),
        *trajectory_file_paths
    )
    fix_universe_elements(universe)

    # We determine the neighbor only based on max_n_samples frames to avoid reading
    # the entire trajectory from disk.
    max_n_samples = min(len(universe.trajectory), max_n_samples)
    step = int(np.ceil(len(universe.trajectory) / max_n_samples))

    # --------------------------------------------------- #
    # Step 1: Determine the mapped and conditioning atoms #
    # --------------------------------------------------- #
    # TODO: FOR SOLVENT, WE CONSIDER ONLY WATER RIGHT NOW. EXTEND THIS TO IONS?
    # We map and condition the map based on the ligand's neighbor atoms from the
    # protein and the water. Water molecules exchange so we select the most commonly
    # observed number of waters within the distance cutoff and a reference
    # configuration that will be used to match the water molecules for all other
    # frames (which is done in step 2).
    (mapped_protein_atom_indices, conditioning_protein_atom_indices,
     mapped_ref_water_atom_indices, conditioning_ref_water_atom_indices,
     water_ref_frame_idx) = find_ligand_neighbors(
        universe,
        len(trajectory_file_paths),
        step,
        stability_threshold,
        mapped_distance_cutoff,
        conditioning_distance_cutoff,
        ligand_selection,
        water_selection
    )

    # We never map heavy backbone protein atoms.
    if len(mapped_protein_atom_indices) > 0:
        conditioning_protein_atom_indices = np.concatenate([
            np.array([i for i in mapped_protein_atom_indices.tolist() if universe.atoms[i].name in {'N', 'CA', 'C'}], dtype=int),
            conditioning_protein_atom_indices,
        ])
        mapped_protein_atom_indices = np.array([i for i in mapped_protein_atom_indices.tolist()
                                                if universe.atoms[i].name not in {'N', 'CA', 'C'}])

    # Select mapped and conditioning atoms.
    mapped_atom_indices = np.concatenate([
        mapped_protein_atom_indices,
        universe.select_atoms(ligand_selection).ix,
        mapped_ref_water_atom_indices,
    ])
    conditioning_atom_indices = np.concatenate([
        conditioning_protein_atom_indices,
        conditioning_ref_water_atom_indices,
    ])

    # Log the environment mapped/conditioning atom indices.
    logger.info(f'Mapped protein atoms ({len(mapped_protein_atom_indices)}): {mapped_protein_atom_indices}')
    logger.info(f'Conditioning protein atoms ({len(conditioning_protein_atom_indices)}): {conditioning_protein_atom_indices}')
    logger.info(f'Mapped reference frame water atoms ({len(mapped_ref_water_atom_indices)}): {mapped_ref_water_atom_indices}')
    logger.info(f'Conditioning reference frame water atoms ({len(conditioning_ref_water_atom_indices)}): {conditioning_ref_water_atom_indices}')
    logger.info(f'Reference frame idx: {water_ref_frame_idx}')

    # --------------------------- #
    # Step 2: Match solvent atoms #
    # --------------------------- #
    # We match the solvent atoms of all frames to those of the reference one.
    # Pass to match_waters() all constant arguments.
    task = functools.partial(
        match_waters,
        # For some reason, if we don't copy, the thread pool sometimes crashes when sending the universe.
        ref_universe=universe.copy(),
        ref_frame_idx=water_ref_frame_idx,
        ligand_scaffold_selection='(name C or name C1 or name C2 or name C3 or name C4 or name C5 or name C6 or name C7) and resname MOL',
        water_selection=water_selection,
        neighbor_distance_cutoff=conditioning_distance_cutoff,
        environment_atom_indices=conditioning_atom_indices,
    )

    # Process repeats in parallel.
    n_repeats = len(repeat_dir_paths)
    mp_context = torch.multiprocessing.get_context('forkserver')
    process_indices = mp_context.Queue()
    for process_idx in range(n_repeats):
        process_indices.put(process_idx)
    with mp_context.Pool(n_repeats, initializer=set_global_srun_options, initargs=(process_indices,)) as pool:
        result = pool.map(task, repeat_dir_paths)
    ref_water_atom_indices, matched_water_atom_indices, matched_waters_rmsd, conditioning_ligand_distances = zip(*result)

    # The reference atom indices found by the different workers should be identical.
    assert np.all([np.all(ref_water_atom_indices[0] == x) for x in ref_water_atom_indices[1:]])
    ref_water_atom_indices = ref_water_atom_indices[0]

    # From tuple[np.ndarray] to np.ndarray.
    matched_water_atom_indices = np.concatenate(matched_water_atom_indices)
    matched_waters_rmsd = np.concatenate(matched_waters_rmsd)
    conditioning_ligand_distances = np.concatenate(conditioning_ligand_distances)

    # Shape (n_environment_atoms,n_ligand_atoms). Variance is across frames.
    conditioning_ligand_distances_std = conditioning_ligand_distances.std(axis=0)

    # To print the statistics on the assigned atoms RMSDs, remove the reference frame (which is always 0).
    matched_waters_rmsd_noref = np.concatenate([matched_waters_rmsd[:water_ref_frame_idx],
                                                matched_waters_rmsd[water_ref_frame_idx+1:]])
    logger.info(f'min/max mean/std assigned water rmsd: {np.min(matched_waters_rmsd_noref)}/{np.max(matched_waters_rmsd_noref)} {np.mean(matched_waters_rmsd_noref)}/{np.std(matched_waters_rmsd_noref)}')
    logger.info(f'min/max mean/std environment-ligand distance std: {np.min(conditioning_ligand_distances_std)}/{np.max(conditioning_ligand_distances_std)} {np.mean(conditioning_ligand_distances_std)}/{np.std(conditioning_ligand_distances_std)}')

    # --------------------------------------- #
    # Step 3: Choose relative reference frame #
    # --------------------------------------- #

    # Choose the three conditioning atoms determining the relative frame of reference for the mapping.
    origin_atom_idx, axes_atom_indices = select_reference_frame_atoms(
        universe,
        atom_indices=conditioning_atom_indices,
        atom_fluctuations=conditioning_ligand_distances_std.mean(axis=-1),  # Mean across ligand atoms.
        ligand_selection=ligand_selection,
        solvent_selection=water_selection,
        neighbor_distance_cutoff=conditioning_distance_cutoff,
        step=step,
        ref_solvent_atom_indices=ref_water_atom_indices,
        matched_solvent_atom_indices=matched_water_atom_indices,
    )
    logger.info(f'Selected origin atom: {origin_atom_idx}')
    logger.info(f'Selected axes atoms: {axes_atom_indices}')

    # Do we want only the reference frame atoms as conditioning?
    if only_reference_conditioning:
        conditioning_atom_indices = np.concatenate([
            np.expand_dims(origin_atom_idx, axis=0),
            axes_atom_indices,
        ])
        logger.info('Selecting only reference frame atoms as conditioning.')

    # Log number of connected fragments among the selected atoms using.
    for label, indices in [
        ('mapped', mapped_atom_indices),
        ('mapped+conditioning', np.concatenate([mapped_atom_indices, conditioning_atom_indices])),
    ]:
        group = MDAnalysis.AtomGroup(indices, universe)
        graph = nx.Graph()
        graph.add_nodes_from(group)
        graph.add_edges_from([bond for bond in group.bonds
                              if (bond.atoms[0] in group and bond.atoms[1] in group)])
        logger.info(f'Number of fragments in {label} atoms: {nx.number_connected_components(graph)}')

    # Save everything.
    out_dir_path = ROOT_TFEP_OUTPUT_DIR_PATH.format(output_dir_name=output_dir_name, **format_kwargs)
    os.makedirs(out_dir_path, exist_ok=True)
    np.savez(
        os.path.join(out_dir_path, 'preprocess.npz'),
        mapped_atom_indices=mapped_atom_indices,
        conditioning_atom_indices=conditioning_atom_indices,
        origin_atom_idx=origin_atom_idx,
        axes_atom_indices=axes_atom_indices,
        ref_solvent_frame_idx=water_ref_frame_idx,
        ref_solvent_atom_indices=ref_water_atom_indices,
        matched_solvent_atom_indices=matched_water_atom_indices,
        matched_solvent_rmsd=matched_waters_rmsd,
        conditioning_ligand_distances_std=conditioning_ligand_distances_std,
    )


def run_estimate(ligand, phase, output_dir_name='tfep'):
    """Compute the free energy."""
    # Kwargs dictionary to be passed to format() to determine various file/directory paths.
    format_kwargs = dict(ligand=ligand, phase=phase)

    # Read the data in the TFEP cache (DFT potentials).
    tfep_logger_dir_path = os.path.join(ROOT_TFEP_OUTPUT_DIR_PATH.format(output_dir_name=output_dir_name, **format_kwargs), 'tfep_logs')
    tfep_logger = tfep.io.TFEPLogger(tfep_logger_dir_path)
    data = tfep_logger.read_train_tensors(epoch_idx=0, remove_nans='potential')

    # Read the reference potentials from the GROMACS output files.
    ref_potentials = read_reference_potentials(ligand, phase)

    # Filter out the reference potentials that have not been computed.
    ref_potentials = ref_potentials[data['trajectory_sample_index']]

    # Potentials and log_det_Js in the tfep cache are stored in in units of kT
    # while energies in GROMACS are stored in kJ/mol.
    kT = KT.to(UNIT.kJ/UNIT.mol).magnitude
    target_potentials = data['potential'] * kT
    mapped_potentials = target_potentials - data['log_det_J'] * kT

    # Log so that we now how many energy calculations have not converged.
    print('Found', len(target_potentials), 'valid samples to compute the DF.')

    # Compute the generalized work.
    work = mapped_potentials - ref_potentials

    # Compute the free energy and work statistics with the whole dataset.
    fep_estimator = functools.partial(tfep.analysis.fep_estimator, kT=kT)
    df = fep_estimator(work)

    # Compute some statistics.
    potential_err = work - df
    rmse = torch.sqrt((potential_err**2).mean())
    mae = torch.abs(potential_err).mean()

    slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(
        ref_potentials.detach().numpy(), mapped_potentials.detach().numpy())

    result = {
        'df': {'true': df},  # There will be also bootstrap statistics here.
        'slope': slope,
        'intercept': intercept,
        'r_value': r_value,
        'r_value**2': r_value**2,
        'rmse': rmse,
        'mae': mae,
        'std target': torch.std(target_potentials),
        'std mapped': torch.std(mapped_potentials),
        'std reference': torch.std(ref_potentials),
        'std work': torch.std(work),
    }

    # Bootstrap.
    # result['bootstrap_sample_size'] = [10, 20, 50, 100, 200, 500, 1000, len(work)]
    result['bootstrap_sample_size'] = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, len(work)]
    result['df']['bootstrap'] = tfep.analysis.bootstrap(
        data=work,
        statistic=fep_estimator,
        n_resamples=5000,
        bootstrap_sample_size=result['bootstrap_sample_size'],
        take_first_only=True,
        batch=1000,
        bayesian=True,
    )


    # Convert all tensors to lists/floats using recursion before serializing.
    def tensor_to_python(_x):
        if isinstance(_x, dict):
            for k, v in _x.items():
                _x[k] = tensor_to_python(v)
        elif isinstance(_x, list):
            for i, v in enumerate(_x):
                _x[i] = tensor_to_python(v)
        else:
            try:
                _x = _x.tolist()
            except AttributeError:
                pass
        return _x

    result = tensor_to_python(result)

    from pprint import pprint
    pprint(result)
    print()

    # Save everything on disk.
    os.makedirs(tfep_logger_dir_path, exist_ok=True)
    with open(os.path.join(tfep_logger_dir_path, 'analysis.json'), 'w') as f:
        json.dump(result, f)



if __name__ == '__main__':
    # The arguments passed through the command line overwrite the SLURM variables.
    import argparse

    # Main parser.
    parser = argparse.ArgumentParser()

    # Parent parsers for shared arguments.
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument('--ligand', type=str, dest='ligand',
                        help='The name of the ligand (e.g., "p38a_2g".')
    parent_parser.add_argument('--phase', type=str, dest='phase',
                        help='The phase to reweight (i.e., "protein" or "water")')
    parent_parser.add_argument('--seed', type=int, dest='seed',
                               help='The seed for numpy and pytorch.')
    parent_parser.add_argument('--outdir', type=str, dest='output_dir_name', default='tfep',
                               help='The name of the folder where to save/read the results of the calculation (e.g., "tfep").')

    # Sub commands.
    subparsers = parser.add_subparsers(required=True, dest='subprogram')
    parser_preprocess = subparsers.add_parser('preprocess', parents=[parent_parser],
                                              help='preprocess the trajectory before training.')
    parser_train = subparsers.add_parser('train', parents=[parent_parser],
                                         help='train the NN and evaluate the target potentials')
    parser_estimate = subparsers.add_parser('estimate', parents=[parent_parser],
                                            help='estimate the free energy from the "train" results.')

    # preprocess-only arguments.
    parser_preprocess.add_argument('--mapcut', type=float, dest='mapped_distance_cutoff',
                                   help='Distance cutoff from the ligand used to select mapped atoms.')
    parser_preprocess.add_argument('--condcut', type=float, dest='conditioning_distance_cutoff',
                                   help='Distance cutoff from the ligand used to select conditioning atoms.')
    parser_preprocess.add_argument('--onlyref', dest='only_reference_conditioning', action='store_true',
                                   help='Use only the reference frame atoms as conditioning atoms.')

    # train-only arguments.
    parser_train.add_argument('--potential', type=str, dest='potential',
                              help='One between "mock", "dft", "sqm", and "ml". The potential energy function.')
    parser_train.add_argument('--debug', dest='debug', action='store_true',
                              help='Set the training to run a single DFT calculation using a serial strategy and with profiling.')

    # Parse.
    args = parser.parse_args()

    # Make sure the experiment is reproducible.
    if args.seed:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    del args.seed

    # Execute subprogram.
    subprogram = args.subprogram
    del args.subprogram
    if subprogram == 'preprocess':
        run_preprocess(**vars(args))
    elif subprogram == 'train':
        run_train(**vars(args))
    else:
        run_estimate(**vars(args))
