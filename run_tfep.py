#!/usr/bin/env python

# =============================================================================
# MODULE DOCSTRING
# =============================================================================

"""
Run TFEP on the alchemical calculations.

Examples:

    python run_tfep.py train --edge p38a_2g_p38a_2f --state A --phase protein --potential dft

For debugging training

    python run_tfep.py train --edge p38a_2g_p38a_2f --state A --phase protein --potential mock --debug

For computing (after training the free energy correction)

    python run_tfep.py estimate --edge p38a_2g_p38a_2f --state A --phase protein

"""


# =============================================================================
# GLOBAL IMPORTS
# =============================================================================

import collections
from collections.abc import Sequence
import contextlib
import glob
import json
import os
import shutil
import subprocess
from typing import Optional

import lightning
import logging
import MDAnalysis
import MDAnalysis.transformations
import numpy as np
import pint
import scipy.stats
import torch

from tfep.app import MixedMAFMap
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

# Contain all MD and TFEP output for an edge.
EDGE_DIR_PATH = os.path.join(SCRIPT_DIR_PATH, 'p38', 'calculations', 'edge_{edge}')

# Include gromacs topology files for the edge.
TOPOLOGY_DIR_PATH = os.path.join(EDGE_DIR_PATH, 'topology')

# Equilibrium MD data for a given edge, state, phase, and repeat.
SIMULATION_DIR_PATH = os.path.join(EDGE_DIR_PATH, 'eq', 'state{state}_{phase}')
SIMULATION_REPEATS_DIR_PATH = os.path.join(SIMULATION_DIR_PATH, 'repeat-{repeat_idx}')

# Holds GROMACS mdp file (which are the same for all systems) used by MiMiC.
MIMIC_MDP_DIR_PATH = os.path.join(SCRIPT_DIR_PATH, 'mimic')

# Holds the CPMD input and index files for a given edge, state, and phase.
MIMIC_INPUT_DIR_PATH = os.path.join(MIMIC_MDP_DIR_PATH, 'p38', 'edge_{edge}', 'state{state}_{phase}')

# Root directory where the TFEP output is saved.
ROOT_TFEP_OUTPUT_DIR_PATH = os.path.join(EDGE_DIR_PATH, 'tfep', 'state{state}_{phase}')
ROOT_TFEP_OUTPUT_DIR_PATH_DEBUG = os.path.join(EDGE_DIR_PATH, 'tfep-debug', 'state{state}_{phase}')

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
    node_idx = queue.get()
    SRunLauncher.GLOBAL_SRUN_OPTIONS['relative_node_idx'] = node_idx
    SRunLauncher.GLOBAL_SRUN_OPTIONS['cpu_bind'] = 'threads'
    SRunLauncher.GLOBAL_SRUN_OPTIONS['distribution'] = 'block:block:fcyclic'


@contextlib.contextmanager
def create_parallelization_strategy(n_nodes, batch_size, serial=False):
    """Used to seamlessly handle Pool and Serial parallelization strategies."""
    if serial:
        yield SerialStrategy()
    else:
        # We use a Queue to associate each Pool process to a node.
        mp_context = torch.multiprocessing.get_context('forkserver')
        node_indices = mp_context.Queue()
        for node_idx in range(n_nodes):
            node_indices.put(node_idx)

        # Create a pool of parallel processes that will launch several instances of MiMiC.
        with mp_context.Pool(batch_size, initializer=set_global_srun_options, initargs=(node_indices,)) as pool:
            yield ProcessPoolStrategy(pool)


# =============================================================================
# SETUP POTENTIALS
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

        self.mm = OpenMMPotential(
            openmm_context=top_input_file_path,  # Hack. The context is initialized in TFEPMap.setup().
            positions_unit=positions_unit,
            energy_unit=energy_unit,
            precompute_gradient=True,
        )
        self.qm = TBLitePotential(
            method='GFN2-xTB',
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


def configure_openmm_context(top_file_path, universe, mlmm):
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

    # Set treatments of the ligand atoms (except for dummy atoms).
    ligand_atoms = universe.select_atoms('resname MOL')
    ligand_atom_indices = [a.ix.tolist() for a in ligand_atoms if not a.type.startswith('DUM')]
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

    # Configure platform.
    if torch.cuda.is_available():
        platform = openmm.Platform.getPlatformByName('CUDA')
        platform.setPropertyDefaultValue('Precision', 'double')
    else:
        platform = openmm.Platform.getPlatformByName('CPU')

    # Create context.
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(1.0*openmm.unit.femtoseconds),
        platform,
    )

    return context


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
        Example: "mimic/p38/edge_p38a_2g_p38a_2f/stateA_protein/cpmd.inp".
    gromacs_top_file_path : str
        Example: "p38/calculations/edge_p38a_2g_p38a_2f/topology/topol_amber.top"
    output_json_file_path : str
        Example: "mimic/p38/edge_p38a_2g_p38a_2f/stateA_protein/gmx_to_cpmd_atom_indices.json"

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

def find_close_stable_atoms(
        central_atoms_selection: str,
        universe: MDAnalysis.Universe,
        max_n_frames: Optional[int],
        distance_threshold: pint.Quantity = 3. * UNIT.angstrom,
        stability_threshold: float = 0.75,
) -> torch.Tensor:
    """Return the indices of the atoms that are stably close to other atoms.

    These are selected as the atoms that are within distance_threshold Angstrom
    from any of the central atoms for at least stability_threshold% of the
    trajectory.

    Parameters
    ----------
    central_atoms_selection : str
        The MDAnalysis selection string for the central atoms.
    universe : MDAnalysis.Universe
        The MDAnalysis Universe object holding the trajectory.
    max_n_frames : int or None
        Maximum number of frames to read from the trajectory to determine the
        stability of the atoms.
    distance_threshold : pint.Quantity, optional
        The distance threshold to be considered neighbor atoms.
    stability_threshold : float, optional
        A number between 0.0 and 1.0 representing the percentage of the frames
        in which the atom should be close to any mapped atom to be included in
        the conditioning atoms.

    """
    distance_threshold_angstrom = distance_threshold.to(UNIT.angstrom).magnitude

    # Select atoms that are close (within 3 Angstrom) to the mapped atoms.
    central_atoms_group = universe.select_atoms(central_atoms_selection)
    neighbor_atom_group = universe.select_atoms(
        f'around {distance_threshold_angstrom} group central',
        updating=True, central=central_atoms_group,
    )

    # We select up to ~500 frames to speed this up.
    step = max(1, int(len(universe.trajectory) / max_n_frames))

    # Count occurrences in which the atoms where close.
    n_frames = 0
    atom_counts = collections.Counter()
    for ts in universe.trajectory[::step]:
        atom_counts.update(neighbor_atom_group.ix)
        n_frames += 1

    # Select the ones staying closed to the mapped for at least 75% of the time.
    atom_indices, atom_counts = zip(*atom_counts.most_common())
    atom_counts = np.array(atom_counts) / n_frames
    last_atom_idx = np.searchsorted(-atom_counts, -stability_threshold)

    return atom_indices, last_atom_idx


class TFEPMap(MixedMAFMap):
    """Extend MixedMAFMap to automatically determine conditioning and origin/axes atoms."""

    MAPPED_ATOMS_SELECTION = 'resname MOL'

    def __init__(
            self,
            potential_energy_func: torch.nn.Module,
            topology_file_path: str,
            coordinates_file_path: str | Sequence[str],
            batch_size: int,
            tfep_logger_dir_path: str,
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
        dataloader_num_workers : int
            Number of parallel ``DataLoader`` workers used to load batches from
            the disk.

        """
        if dataloader_num_workers > 0:
            dataloader_kwargs = dict(
                num_workers=dataloader_num_workers,
                worker_init_fn=set_worker_default_dtype,
                pin_memory=True,
                persistent_workers=True,
            )
        else:
            dataloader_kwargs = None

        super().__init__(
            potential_energy_func=potential_energy_func,
            topology_file_path=topology_file_path,
            coordinates_file_path=coordinates_file_path,
            temperature=TEMPERATURE,
            batch_size=batch_size,
            mapped_atoms=self.MAPPED_ATOMS_SELECTION,
            conditioning_atoms=None,  # Determined automatically in determine_atom_indices.
            origin_atom=None,  # Determined automatically in determine_atom_indices.
            axes_atoms=None,  # Determined automatically in determine_atom_indices.
            tfep_logger_dir_path=tfep_logger_dir_path,
            dataloader_kwargs=dataloader_kwargs,
            # auto_reference_frame=False,  # default
            n_maf_layers=6,
        )

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)

        # Configure OpenMM potential.
        if isinstance(self._potential_energy_func, OpenMMPotential):
            # The OpenMM Context needs to be created on the device used.
            self._potential_energy_func.openmm_context = configure_openmm_context(
                self._potential_energy_func.openmm_context,  # This is now the path to the top file.
                self.dataset.universe,
                mlmm=True,
            )
        elif isinstance(self._potential_energy_func, SQMMMPotential):
            # Create a new System for the full system minus the ligand.
            self._potential_energy_func.mm.openmm_context = configure_openmm_context(
                self._potential_energy_func.mm.openmm_context,  # This is now the path to the top file.
                self.dataset.universe,
                mlmm=False,
            )
            # Find the ligand's atoms.
            ligand_atoms = self.dataset.universe.select_atoms('resname MOL')
            ligand_atom_indices = [a.ix.tolist() for a in ligand_atoms if not a.type.startswith('DUM')]
            self._potential_energy_func.ligand_dof_indices = atom_to_flattened_indices(torch.tensor(ligand_atom_indices))

            # Convert element symbols to numbers for tblite.
            element_to_number = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}
            ligand_elements = [a.element.upper() for a in ligand_atoms if not a.type.startswith('DUM')]
            numbers = np.array([element_to_number[x] for x in ligand_elements])
            self._potential_energy_func.qm.numbers = numbers

    def create_universe(self):
        universe = super().create_universe()

        special_types = {
            'DUM_f': 'F',
            'DUM_ha': 'H',
            'DUM_hn': 'H',
            'amber99_338': 'Na',
            'amber99_333': 'Cl',
        }

        # Infer atom elements from types.
        atom_elements = []
        for atom in universe.atoms:
            try:
                element = special_types[atom.type]
            except KeyError:
                element = atom.type[0].upper()
            atom_elements.append(element)
        universe.del_TopologyAttr('element')
        universe.add_TopologyAttr('element', atom_elements)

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

    def determine_atom_indices(self):
        """Extends base class to automatically determine conditioning and reference atoms

        The conditioning atoms are selected as the protein atoms within 3 Angstrom
        of any mapped atom for at least 75% of the trajectory.

        Similarly, the origin, axis, and plane atoms are selected as the three
        conditioning atoms that remain within 3 Angstrom from any mapped atom
        for the longest time (the origin atom the most stable and the plane atom
        the least among the three).

        """
        # Select atoms that are close (within 3 Angstrom) to the mapped atoms.
        atom_indices, last_atom_idx = find_close_stable_atoms(
            central_atoms_selection=self.MAPPED_ATOMS_SELECTION,
            universe=self.dataset.universe,
            max_n_frames=500,
            distance_threshold=3.*UNIT.angstrom,
            stability_threshold=0.75,
        )

        # We need at least three stable atoms to determine the reference atoms.
        if last_atom_idx < 2:
            raise RuntimeError('Cannot find at least 3 stable conditioning atoms.')

        # super().determine_atom_indices will read conditioning and reference atoms from self.hparams.
        self.hparams.conditioning_atoms = sorted(atom_indices[:last_atom_idx])

        # Select the three most stable atoms as reference atoms.
        self.hparams.origin_atom = atom_indices[0]
        self.hparams.axes_atoms = atom_indices[1:3]

        # Log the selected conditioning atom indices.
        logger.info('Selected conditioning atoms: {}'.format(self.hparams.conditioning_atoms))
        logger.info('Selected origin atom: {}'.format(self.hparams.origin_atom))
        logger.info('Selected axes atoms: {}'.format(self.hparams.axes_atoms))

        # Resolve all atom indices.
        super().determine_atom_indices()


# =============================================================================
# MAIN
# =============================================================================

def train_tfep_map(edge, state, phase, potential='dft', debug=False, seed=None):
    """Train the normalizing flow and saves all the single-point potential energies."""
    # Use double throughout since the NN is not the bottleneck in memory/speed.
    set_worker_default_dtype(worker=None)
    torch.multiprocessing.set_start_method('forkserver')

    # Whether to accellerate ML potential on GPU.
    use_gpu = (potential in {'ml', 'sqm'}) and torch.cuda.is_available()

    # Kwargs dictionary to be passed to format() to determine various file/directory paths.
    format_kwargs = dict(edge=edge, state=state, phase=phase)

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

        # Root output directory where energies, checkpoints, and logs are saved.
        root_output_dir_path = ROOT_TFEP_OUTPUT_DIR_PATH.format(**format_kwargs)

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
        root_output_dir_path = ROOT_TFEP_OUTPUT_DIR_PATH_DEBUG.format(**format_kwargs)
        serial = True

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
    structure_file_path = os.path.join(EDGE_DIR_PATH, 'eq_nvt', 'state{state}_{phase}', 'eqnvtout.gro').format(**format_kwargs)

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
    with create_parallelization_strategy(n_nodes, batch_size, serial=serial) as parallelization_strategy:
        if potential == 'mock':
            potential_energy_func = MockPotential()
        elif potential == 'ml':
            potential_energy_func = OpenMMPotential(
                openmm_context=top_input_file_path,  # Hack. The context is initialized in TFEPMap.setup().
                positions_unit=UNIT.angstrom,
                energy_unit=UNIT.kJ/UNIT.mole,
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
            topology_file_path=os.path.join(SIMULATION_DIR_PATH.format(**format_kwargs), 'eq.tpr'),
            coordinates_file_path=trajectory_file_paths,
            batch_size=batch_size,
            tfep_logger_dir_path=os.path.join(root_output_dir_path, 'tfep_logs'),
            dataloader_num_workers=0,
        )

        # Train.
        checkpoint_callback = lightning.pytorch.callbacks.ModelCheckpoint(
            dirpath=root_output_dir_path,  # Where to save checkpoints.
            save_last=True,  # Always create file 'last.ckpt' symbolic link to actual checkpoint.
            every_n_train_steps=10,  # Save checkpoint every 10 steps. (TODO: Check how long it takes to save a checkpoint)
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
            profiler=profiler,
            default_root_dir=root_output_dir_path,  # Where to save logs (if different from ModelCheckpoint).
        )
        trainer.fit(tfep_map, ckpt_path='last')

    # Remove working dir path.
    if cleanup_mimic_working_dir:
        shutil.rmtree(root_mimic_working_dir_path)


def run_tfep_analysis(edge, state, phase):
    """Compute the free energy."""
    ref_energy_col_idx = 1  # Column of the XVG corresponding to the potential energy.
    # TODO: DOUBLE CHECK THIS. IT MIGHT BE DIFFERENT FOR PROTEIN AND WATER.
    gmx_energy_potential_idx = 10  # Index selecting "Potential" with gmx energy.

    # Kwargs dictionary to be passed to format() to determine various file/directory paths.
    format_kwargs = dict(edge=edge, state=state, phase=phase)

    # Read the data in the TFEP cache (DFT potentials).
    tfep_cache_dir_path = os.path.join(ROOT_TFEP_OUTPUT_DIR_PATH.format(**format_kwargs), 'tfep_logs')
    tfep_cache = tfep.io.TFEPLogger(tfep_cache_dir_path)
    data = tfep_cache.read_train_tensors(epoch_idx=0, remove_nans='potential')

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

            # echo 10 | gmx_mpi_d energy -f ener.edr -o ener.xvg
            echo_cmd = ["echo", str(gmx_energy_potential_idx)]
            gmx_energy_cmd = ['gmx_mpi_d', 'energy', '-f', edr_file_path, '-o', ref_potentials_file_path]
            with subprocess.Popen(echo_cmd, stdout=subprocess.PIPE) as p1:
                with subprocess.Popen(gmx_energy_cmd, stdin=p1.stdout) as p2:
                    p2.communicate()

        # Read all the reference potentials from the XVG.
        with open(ref_potentials_file_path, 'r') as f:
            repeat_ref_potentials = np.loadtxt(f, usecols=ref_energy_col_idx, comments=['#', '@'])
        ref_potentials.append(torch.from_numpy(repeat_ref_potentials))

    # Transform into a single array.
    ref_potentials = torch.cat(ref_potentials)

    # Filter out the reference potentials that have not been computed.
    ref_potentials = ref_potentials[data['trajectory_sample_index']]

    # Potentials and log_det_Js in the tfep cache are stored in in units of kT
    # while energies in GROMACS are store in kJ/mol.
    kT = KT.to(UNIT.kJ/UNIT.mol).magnitude
    target_potentials = data['potential'] * kT
    mapped_potentials = target_potentials - data['log_det_J'] * kT

    # Log so that we now how many energy calculations have not converged.
    print('Found', len(target_potentials), 'valid samples to compute the DF.')

    # Compute the generalized work.
    work = mapped_potentials - ref_potentials

    # Compute the free energy and work statistics with the whole dataset.
    df = tfep.analysis.fep_estimator(work, kT=kT)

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
    result['bootstrap_sample_size'] = [10, 20, 50, 100, 200, 500, 1000, len(work)]
    result['df']['bootstrap'] = tfep.analysis.bootstrap(
        data=work,
        statistic=tfep.analysis.fep_estimator,
        n_resamples=5000,
        bootstrap_sample_size=result['bootstrap_sample_size'],
        take_first_only=True,
        batch=1000,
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
    os.makedirs(tfep_cache_dir_path, exist_ok=True)
    with open(os.path.join(tfep_cache_dir_path, 'analysis.json'), 'w') as f:
        json.dump(result, f)



if __name__ == '__main__':
    # The arguments passed through the command line overwrite the SLURM variables.
    import argparse

    # Main parser.
    parser = argparse.ArgumentParser()

    # Parent parsers for shared arguments.
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument('--edge', type=str, dest='edge',
                        help='The name of the edge (e.g., "p38a_2g_p38a_2f".')
    parent_parser.add_argument('--state', type=str, dest='state',
                        help='The alchemical state to reweight (i.e., "A" or "B").')
    parent_parser.add_argument('--phase', type=str, dest='phase',
                        help='The phase to reweight (i.e., "protein" or "water")')
    parent_parser.add_argument('--seed', type=int, dest='seed',
                               help='The seed for numpy and pytorch.')

    # Sub commands.
    subparsers = parser.add_subparsers(required=True, dest='subprogram')
    parser_train = subparsers.add_parser('train', parents=[parent_parser],
                                         help='train the NN and evaluate the target potentials')
    parser_estimate = subparsers.add_parser('estimate', parents=[parent_parser],
                                         help='estimate the free energy from the "train" results.')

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
    if subprogram == 'train':
        train_tfep_map(**vars(args))
    else:
        run_tfep_analysis(**vars(args))
