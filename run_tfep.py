#!/usr/bin/env python

# =============================================================================
# MODULE DOCSTRING
# =============================================================================

"""
Run TFEP on the alchemical calculations.

"""


# =============================================================================
# GLOBAL IMPORTS
# =============================================================================

import collections
import json
import multiprocessing
import os
import shutil
import subprocess

import MDAnalysis
import numpy as np
import pint
import torch
import torch.utils.data

from tfep.io.dataset import TrajectoryDataset, TrajectorySubset
from tfep.io.cache import TFEPCache
from tfep.loss import BoltzmannKLDivLoss
from tfep.nn import flows
from tfep.potentials.mimic import PotentialMiMiC, Cpmd, GmxMdrun, GmxGrompp
from tfep.utils.cli import SRunLauncher
from tfep.utils.misc import atom_to_flattened_indices
from tfep.utils.parallel import ProcessPoolStrategy

# TODO: USE logging MODULE for all the print statements.


# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

# Various hardcoded paths and directory names.
GMX = 'gmx_mpi_d'
SCRIPT_DIR_PATH = os.path.dirname(os.path.realpath(__file__))

EQ_SUBDIR_NAME = 'eq'
MIMIC_DIR_NAME = 'mimic'
SETUP_SUBDIR_NAME = 'setup'
TOP_SUBDIR_NAME = 'topology'
TFEP_SUBDIR_NAME = 'tfep'
FEP_SUBDIR_NAME = 'fep'

UNIT = pint.UnitRegistry()


# =============================================================================
# UTILS
# =============================================================================

def atom_indices_from_selection(universe, selection):
    """Return None if selection is None."""
    if selection is None:
        return None
    atom_group = universe.select_atoms(selection)
    return atom_group.ix


# =============================================================================
# ANALYSIS
# =============================================================================

def tfep(work, axis=-1):
    # TODO: RATHER THAN CONVERTING BACK AND FORTH TENSOR <-> NUMPY HERE, ADAPT bootstrap() TO WORK DIRECTLY WITH TENSORS.
    is_numpy = isinstance(work, np.ndarray)
    # If we need to vectorize the calculation, make sure this is a tensor.
    if not isinstance(work, torch.Tensor):
        work = torch.tensor(work)
    df = - torch.logsumexp(-work, dim=axis)
    if is_numpy:
        df = df.detach().numpy()
    return df


def bootstrap(data, statistic, *, vectorized=True, paired=False, axis=0,
              confidence_level=0.95, n_resamples=9999, batch=None,
              method='BCa', random_state=None):
    r"""
    This is copy-pasted from https://github.com/scipy/scipy/blob/v1.7.1/scipy/stats/_bootstrap.py
    on Oct 18, 2021 and modified so that the mean of the bootstrap distribution
    is returned together with standard deviation and CI.
    """
    from scipy.stats._bootstrap import (
        _bootstrap_iv,
        _bootstrap_resample,
        _bca_interval,
        _percentile_along_axis,
    )

    # Input validation
    args = _bootstrap_iv(data, statistic, vectorized, paired, axis,
                         confidence_level, n_resamples, batch, method,
                         random_state)
    data, statistic, vectorized, paired, axis = args[:5]
    confidence_level, n_resamples, batch, method, random_state = args[5:]

    theta_hat_b = []

    batch_nominal = batch or n_resamples

    for k in range(0, n_resamples, batch_nominal):
        batch_actual = min(batch_nominal, n_resamples-k)
        # Generate resamples
        resampled_data = []
        for sample in data:
            resample = _bootstrap_resample(sample, n_resamples=batch_actual,
                                           random_state=random_state)
            resampled_data.append(resample)

        # Compute bootstrap distribution of statistic
        theta_hat_b.append(statistic(*resampled_data, axis=-1))
    theta_hat_b = np.concatenate(theta_hat_b, axis=-1)

    # Calculate percentile interval
    alpha = (1 - confidence_level)/2
    if method == 'bca':
        interval = _bca_interval(data, statistic, axis=-1, alpha=alpha,
                                 theta_hat_b=theta_hat_b, batch=batch)
        percentile_fun = _percentile_along_axis
    else:
        interval = alpha, 1-alpha

        def percentile_fun(a, q):
            return np.percentile(a=a, q=q, axis=-1)

    # Calculate confidence interval of statistic
    ci_l = percentile_fun(theta_hat_b, interval[0]*100)
    ci_u = percentile_fun(theta_hat_b, interval[1]*100)
    if method == 'basic':  # see [3]
        theta_hat = statistic(*data, axis=-1)
        ci_l, ci_u = 2*theta_hat - ci_u, 2*theta_hat - ci_l

    return dict(
        confidence_interval=dict(low=ci_l, high=ci_u),
        standard_deviation=np.std(theta_hat_b, ddof=1, axis=-1),
        mean=np.mean(theta_hat_b, axis=-1)
    )


# =============================================================================
# TFEP MAP
# =============================================================================

class TFEPMap(torch.nn.Module):

    def __init__(
            self,
            universe,
            mapped_atoms_selection='all',
            conditioning_atoms_selection='auto',
            fixed_atoms_selection='auto',
            n_maf_layers=4,
            **kwargs
    ):
        super().__init__()

        # Determine the indices of the conditioning and fixed DOFs.
        translated_atom_idx, axis_atom_idx, plane_atom_idx, conditioning_indices, fixed_indices = self._determine_indices(
            universe, mapped_atoms_selection, conditioning_atoms_selection, fixed_atoms_selection)

        # Determine the number of dofs that go through the MAF flow.
        dimension_in = universe.atoms.n_atoms * 3
        if fixed_indices is not None:
            dimension_in -= len(fixed_indices)

        # Remove the translational and rotational DOFs.
        dimension_in -= 6

        # Build flow.
        flow = self._build_flow(n_maf_layers, dimension_in, conditioning_indices, **kwargs)

        # Add rotational invariance.
        flow = flows.OrientedFlow(
            flow,
            axis_point_idx=axis_atom_idx,
            plane_point_idx=plane_atom_idx,
        )

        # Add translational invariance.
        flow = flows.CenteredCentroidFlow(
            flow,
            space_dimension=3,
            subset_point_indices=[translated_atom_idx],
        )

        # Fix degrees of freedom.
        if fixed_indices is not None:
            flow = flows.PartialFlow(
                flow,
                fixed_indices=fixed_indices
            )

        self.flow = flow

    def forward(self, x):
        """Return the mapped configuration and log absolute Jacobian."""
        return self.flow(x)

    def inverse(self, y):
        return self.flow.inverse(y)

    @classmethod
    def _determine_indices(
            cls, universe, mapped_atoms_selection, conditioning_atoms_selection, fixed_atoms_selection):
        # Determine the conditioning, fixed, and translational degrees of freedom.
        mapped_atoms_group = None

        # Check that input parameters are ok.
        if ((conditioning_atoms_selection == 'auto' or fixed_atoms_selection == 'auto') and
                    mapped_atoms_selection != 'all'):
            # We need at least the mapped atoms.
            if mapped_atoms_selection is None:
                raise ValueError("Cannot determine automatically conditioning and "
                                 "fixed indices if 'mapped_atoms_selection' is None.")
            mapped_atoms_group = universe.select_atoms(mapped_atoms_selection)

        # First determine the conditioning DOFs. The remaining one are fixed.
        if conditioning_atoms_selection != 'auto':
            conditioning_indices = atom_indices_from_selection(universe, conditioning_atoms_selection)
        elif (mapped_atoms_selection == 'all') or (conditioning_atoms_selection is None):
            conditioning_indices = None
        else:
            # We select all atoms that remain within 3 Angstrom to the mapped
            # atoms for at least 75% of the time in the trajectory.
            atom_counts = collections.Counter()
            atom_group = universe.select_atoms(
                'around 3 group mapped', updating=True, mapped=mapped_atoms_group)

            # We select up to ~200 frames to speed this up.
            step = max(1, int(len(universe.trajectory) / 200))

            # Count occurrences in which the atoms where close.
            n_frames = 0
            for ts in universe.trajectory[::step]:
                atom_counts.update(atom_group.ix)
                n_frames += 1

            # Select the ones staying closed to the mapped for at least 75% of the time.
            atom_indices, atom_counts = zip(*atom_counts.most_common())
            atom_counts = np.array(atom_counts) / n_frames
            last_atom_idx = np.searchsorted(-atom_counts, -0.75)

            if last_atom_idx == 0:
                conditioning_indices = None
            else:
                conditioning_indices = np.sort(atom_indices[:last_atom_idx])

            # Log the selected conditioning atom indices.
            print('Selected the following conditioning indices:',
                  str(conditioning_indices.tolist()), flush=True)

        # Determine the fixed DOFs.
        if fixed_atoms_selection != 'auto':
            fixed_indices = atom_indices_from_selection(universe, fixed_atoms_selection)

            # Make sure the indices do not overlap.
            if ((conditioning_indices is not None) and (fixed_indices is not None) and
                        len(set(conditioning_indices).intersection(set(fixed_indices))) > 0):
                raise ValueError("'conditioning_atoms_selection' and 'fixed_atoms_selection'"
                                 " must not overlap.")
        elif (mapped_atoms_selection == 'all') or (fixed_atoms_selection is None):
            fixed_indices = None
        else:
            # First remove the mapped ones.
            mapped_atom_indices_set = set(mapped_atoms_group.ix)
            fixed_indices = np.array([i for i in range(universe.atoms.n_atoms)
                                      if i not in mapped_atom_indices_set])

            # Now remove conditioning.
            if conditioning_indices is not None:
                fixed_indices = np.setdiff1d(fixed_indices, conditioning_indices, assume_unique=True)

        # The mapped atom indices are those that are left.
        if mapped_atoms_group is not None:
            mapped_indices = mapped_atoms_group.ix.tolist()
        else:
            all_atoms_set = set(range(universe.atoms.n_atoms))

            non_mapped_atoms_set = set()
            if conditioning_indices is not None:
                non_mapped_atoms_set.update(set(conditioning_indices))
            if fixed_indices is not None:
                non_mapped_atoms_set.update(set(fixed_indices))

            mapped_indices = sorted(all_atoms_set.difference(non_mapped_atoms_set))

        # We arbitrarily pick the atom fixed to remove the translational
        # and rotational degrees of freedom as the first mapped atoms.
        translated_atom_idx = mapped_indices[0]
        axis_atom_idx = mapped_indices[1]
        plane_atom_idx = mapped_indices[2]
        mapped_indices = mapped_indices[3:]

        # axis/plane atom indices are relative to the atom indices AFTER
        # the translational degrees of freedom have been removed.
        axis_atom_idx -= 1
        plane_atom_idx -= 1

        # The constrained atom indices are relative to the atom indices AFTER
        # the fixed indices have been removed.
        if fixed_indices is not None:
            first_larger_idx = np.searchsorted(fixed_indices, translated_atom_idx)
            translated_atom_idx -= first_larger_idx

            # TODO: THIS ASSUMES ALL mapped_indices ARE CONSECUTIVE.
            axis_atom_idx -= first_larger_idx
            plane_atom_idx -= first_larger_idx

            # Transform from atom to flattened shape.
            fixed_indices = atom_to_flattened_indices(fixed_indices)

        # Finally, the conditioning_indices must point to the indices of the DOFs
        # AFTER fixed and translational indices have been removed.
        if conditioning_indices is not None:
            # This is array of all the DOFs that are passed to the flow inside PartialFlow.
            # TODO: THIS ASSUMES ALL mapped_indices ARE CONSECUTIVE AND THUS axis_atom_idx AND plan_atom_idx DON'T CHANGE THE RESULT.
            concatenated = np.concatenate((conditioning_indices, mapped_indices))
            conditioning_indices = np.argsort(np.argsort(concatenated))[:len(conditioning_indices)]

            # Transform from atom to flattened shape.
            conditioning_indices = atom_to_flattened_indices(conditioning_indices)

        return translated_atom_idx, axis_atom_idx, plane_atom_idx, conditioning_indices, fixed_indices

    @classmethod
    def _build_flow(cls, n_maf_layers, dimension_in, conditioning_indices, **kwargs):
        # Build MAF layers.
        maf_layers = []
        for layer_idx in range(n_maf_layers):
            maf_layers.append(flows.MAF(
                dimension_in,
                conditioning_indices=conditioning_indices,
                **kwargs
            ))
        return flows.SequentialFlow(*maf_layers)


# =============================================================================
# TFEP TRAINER
# =============================================================================

class TFEPTrainer:
    """
    Utility class to train a TFEPMap.

    Has the following features:
    - Run the training and cache the potential energies and log Jacobians.
    - Saving a checkpoint at every step in the same folder used by tfep_cache.
    - Resuming from a previous checkpoint (even mid-batch).

    """

    LATEST_MAP_FILE_NAME = 'latest_map.pth'
    TRAINER_CHECKPOINT_FILE_NAME = 'trainer_checkpoint.pth'

    def __init__(
            self,
            tfep_map,
            potential_energy_func,
            tfep_cache,
            checkpoints_dir_path,
            optimizer=None,
            max_n_epochs=1,
            save_model_step_interval=0,
    ):
        # Mutable default arguments.
        if optimizer is None:
            optimizer = torch.optim.Adam(tfep_map.parameters())

        self.tfep_map = tfep_map
        self.potential_energy_func = potential_energy_func
        self.tfep_cache = tfep_cache
        self.checkpoints_dir_path = checkpoints_dir_path
        self.optimizer = optimizer
        self.max_n_epochs = max_n_epochs
        self.save_model_step_interval = save_model_step_interval

        self.current_epoch_idx = 0
        self.current_batch_idx = 0
        self._loss = BoltzmannKLDivLoss()

    @classmethod
    def from_checkpoint(
            cls,
            tfep_map,
            potential_energy_func,
            tfep_cache,
            checkpoints_dir_path,
            optimizer=None,
            max_n_epochs=None,
    ):
        tfep_map_checkpoint_file_path = cls.get_tfep_map_checkpoint_file_path(checkpoints_dir_path)
        trainer_checkpoint_file_path = cls.get_trainer_checkpoint_file_path(checkpoints_dir_path)

        # Load the tfep_map parameters.
        tfep_map.load_state_dict(torch.load(tfep_map_checkpoint_file_path))

        # Load state the trainer state.
        trainer_state = torch.load(trainer_checkpoint_file_path)

        # Resume optimizer.
        if optimizer is None:
            optimizer = torch.optim.Adam(tfep_map.parameters())
        optimizer.load_state_dict(trainer_state['optimizer'])

        # max_n_epochs overwrites the saved one.
        if max_n_epochs is None:
            max_n_epochs = trainer_state['max_n_epochs']

        # Instantiate the trainer and update current epoch/batch.
        trainer = cls(tfep_map, potential_energy_func, tfep_cache, checkpoints_dir_path, optimizer, max_n_epochs)
        trainer.current_epoch_idx = trainer_state['current_epoch_idx']
        trainer.current_batch_idx = trainer_state['current_batch_idx']
        trainer.save_model_step_interval = trainer_state['save_model_step_interval']

        return trainer

    @classmethod
    def get_tfep_map_checkpoint_file_path(self, checkpoints_dir_path):
        return os.path.join(checkpoints_dir_path, self.LATEST_MAP_FILE_NAME)

    @classmethod
    def get_trainer_checkpoint_file_path(self, checkpoints_dir_path):
        return os.path.join(checkpoints_dir_path, self.TRAINER_CHECKPOINT_FILE_NAME)

    def fit(self, data_loader):
        # Set training mode.
        self.tfep_map.train()

        # Create checkpoint directory.
        os.makedirs(self.checkpoints_dir_path, exist_ok=True)

        # If we are resuming, we still load the epochs/batches up to the current
        # one so that if the same seed was used the experiment was reproducible.
        # TODO: This doesn't work if a different seed was used. I see these solutions:
        # TODO:     1) Save and store the seed at each epoch/batch and reuse it (doesn't work if flow has random component).
        # TODO:     2) Clone dataloader on the subset of dataset_sample_index not yet performed for this epoch (not reproducible, also can't find API for this, although it might be possible with batch_sampler).
        # TODO:     3) Mix the two: Save and re-seed when you restart so that you can regenerate exactly the same iterations for reproducibility.
        n_batches = len(data_loader)
        for epoch_idx in range(self.max_n_epochs):
            for batch_idx, batch_data in enumerate(data_loader):
                # Skip epochs/batches that already ran.
                if (epoch_idx < self.current_epoch_idx) and (batch_idx < self.current_batch_idx):
                    continue

                # Log progress.
                print(f'Starting epoch {epoch_idx+1}/{self.max_n_epochs}, '
                      f'batch {batch_idx+1}/{n_batches}', flush=True)

                # Propagate and compute potentials and loss.
                x = batch_data['positions']
                box_vectors = batch_data['dimensions'][:,:3]
                y, log_det_J = self.tfep_map(x)
                potential_y = self.potential_energy_func(y, box_vectors)
                loss = self._loss(potential_y, log_det_J)

                # Backpropagation.
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Log potentials.
                self.tfep_cache.save_train_tensors(
                    tensors={
                        'dataset_sample_index': batch_data['dataset_sample_index'],
                        'trajectory_sample_index': batch_data['trajectory_sample_index'],
                        'potential': potential_y,
                        'log_det_J': log_det_J,
                    },
                    epoch_idx=epoch_idx,
                    batch_idx=batch_idx,
                )

                # Save checkpoint.
                self.current_batch_idx += 1
                if batch_idx == n_batches-1:
                    # Increment epoch idx before saving a checkpoint so that we'll
                    # resume from the next one.
                    self.current_epoch_idx += 1
                self.save_checkpoint()

                # Save network parameters.
                if self.save_model_step_interval > 0:
                    if batch_idx % self.save_model_step_interval == 0:
                        model_name = f'epoch-{epoch_idx}-batch-{batch_idx}.pth'
                        model_file_path = os.path.join(self.checkpoints_dir_path, model_name)
                        torch.save(self.tfep_map.state_dict(), model_file_path)

        print('Training completed!', flush=True)

    def save_checkpoint(self):
        # Save latest flow separately so that we can simply load it for evaluation.
        torch.save(self.tfep_map.state_dict(), self._tfep_map_checkpoint_file_path)

        # Trainer and optimizer parameters.
        trainer_checkpoint = {
            'current_epoch_idx': self.current_epoch_idx,
            'current_batch_idx': self.current_batch_idx,
            'max_n_epochs': self.max_n_epochs,
            'save_model_step_interval': self.save_model_step_interval,
            'optimizer': self.optimizer.state_dict(),
        }
        torch.save(trainer_checkpoint, self._trainer_checkpoint_file_path)

    @property
    def _tfep_map_checkpoint_file_path(self):
        return self.get_tfep_map_checkpoint_file_path(self.checkpoints_dir_path)

    @property
    def _trainer_checkpoint_file_path(self):
        return self.get_trainer_checkpoint_file_path(self.checkpoints_dir_path)


# =============================================================================
# MAIN
# =============================================================================

def set_global_relative_node_idx(queue):
    node_idx = queue.get()
    SRunLauncher.GLOBAL_SRUN_OPTIONS['relative_node_idx'] = node_idx


def train_and_eval(edge, phase, state, repeat_idx, standard_fep=False, seed=0):
    # This controls whether the MiMiC output folders is deleted.
    # Set to False for debug (but run only 1 batch).
    cleanup_working_dir = True

    # Make sure the experiment is reproducible.
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Use double throughout since the NN is not the bottleneck in memory/speed.
    torch.set_default_dtype(torch.float64)

    # Find paths to input files.
    state_phase = 'state' + state + '_' + phase
    repeat_dir_name = 'repeat-' + str(repeat_idx)
    edge_dir_path = os.path.join(SCRIPT_DIR_PATH, 'p38', 'calculations', 'edge_'+edge)
    mimic_dir_path = os.path.join(SCRIPT_DIR_PATH, 'mimic', 'p38', 'edge_'+edge, state_phase)

    # Reference simulation trajectory files.
    structure_file_path = os.path.join(edge_dir_path, EQ_SUBDIR_NAME, state_phase, repeat_dir_name, 'eqout.gro')
    # trajectory_file_path = os.path.join(edge_dir_path, EQ_SUBDIR_NAME, state_phase, repeat_dir_name, 'traj_comp.xtc')  # TODO: FIX ME
    trajectory_file_path = os.path.join(edge_dir_path, EQ_SUBDIR_NAME, state_phase, repeat_dir_name, 'traj.trr')

    # TFEP log folder.
    if standard_fep:
        tfep_cache_dir_path = os.path.join(edge_dir_path, FEP_SUBDIR_NAME, state_phase, repeat_dir_name)
    else:
        tfep_cache_dir_path = os.path.join(edge_dir_path, TFEP_SUBDIR_NAME, state_phase, repeat_dir_name)
    checkpoints_dir_path = os.path.join(tfep_cache_dir_path, 'checkpoints')

    # MiMiC input files.
    mdp_input_file_path = os.path.join(SCRIPT_DIR_PATH, 'mimic', 'state'+state+'.mdp')
    if phase == 'water':
        top_input_file_path = os.path.join(edge_dir_path, TOP_SUBDIR_NAME, 'topol_water.top')
    else:
        top_input_file_path = os.path.join(edge_dir_path, TOP_SUBDIR_NAME, 'topol_amber.top')
    index_input_file_path = os.path.join(mimic_dir_path, 'index.ndx')
    cpmd_template_file_path = os.path.join(mimic_dir_path, 'cpmd.inp')
    root_working_dir_path = os.path.join(tfep_cache_dir_path, 'tmp')

    # Load the trajectory dataset.
    universe = MDAnalysis.Universe(structure_file_path, trajectory_file_path)
    dataset = TrajectoryDataset(universe=universe)
    dataset.subsample(
        # start=2068.0 * UNIT.picoseconds,  # Used for the 6ns trajectories.
        start=2050.0 * UNIT.picoseconds,  # Used for the 102ns trajectories.
    )

    # Initialize the data loader.
    data_loader = torch.utils.data.DataLoader(
        dataset,
        # batch_size=1,  # TODO: FIX ME
        # batch_size=12,  # Used for the 6ns trajectories.
        batch_size=16,  # Used for the 102ns trajectories.
        shuffle=not standard_fep,
    )

    # Configure srun command to launch a single MiMiC execution on SLURM.
    # For some reason GROMACS crashes it it gets a full node so we run each mimic
    # run on a single node and assign 1 task to GROMACS and all the rest to CPMD.
    n_cpus_per_task = int(os.getenv('SLURM_CPUS_PER_TASK'))
    n_nodes = int(os.getenv('SLURM_JOB_NUM_NODES'))
    n_tasks = int(os.getenv('SLURM_NTASKS'))
    # n_cpus_per_task = 4  # TODO: FIX ME
    # n_nodes = data_loader.batch_size
    # n_tasks = 32 * n_nodes
    assert n_tasks % n_nodes == 0
    n_tasks_per_node = n_tasks // n_nodes

    # Create SRunLauncher.
    assert data_loader.batch_size % n_nodes == 0
    srun_launcher = SRunLauncher(
        time='0-00:15:00',
        n_nodes=[1, 1],  # srun --nodes
        n_tasks=[n_tasks_per_node-1, 1],  # srun --ntasks
        multiprog=False
    )

    # PotentialMiMiC requires the working dir to exist.
    working_dir_path = []
    for i in range(data_loader.batch_size):
        dir_path = os.path.join(root_working_dir_path, 'batch-'+str(i))
        working_dir_path.append(dir_path)
        os.makedirs(dir_path, exist_ok=True)

    # Configure CPMD/GROMACS potential energy function.
    cpmd = Cpmd(
        cpmd_template_file_path,
        '/p/project/cias-5/ippoliti/PROGRAMS/ARCHIVE/CPMD/PP/',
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
        mdp_input_file_path=mdp_input_file_path,
        structure_input_file_path=structure_file_path,
        top_input_file_path=top_input_file_path,
        index_input_file_path=index_input_file_path,
        n_max_warnings=2,
    )

    # Initialize TFEPCache where to save potential energies.
    tfep_cache = TFEPCache(save_dir_path=tfep_cache_dir_path, data_loader=data_loader)

    # We use a Queue to associate each Pool process to a node.
    node_indices = multiprocessing.Queue()
    for node_idx in range(n_nodes):
        node_indices.put(node_idx)

    # from tfep.utils.parallel import SerialStrategy  # TODO: FIX ME
    with multiprocessing.Pool(data_loader.batch_size, initializer=set_global_relative_node_idx, initargs=(node_indices,)) as pool:
        potential_energy_func = PotentialMiMiC(
            cpmd_cmd=cpmd,
            mdrun_cmd=mdrun,
            grompp_cmd=grompp,
            launcher=srun_launcher,
            positions_unit=UNIT.angstrom,
            energy_unit=UNIT.kJ/UNIT.mole,
            working_dir_path=working_dir_path,
            cleanup_working_dir=cleanup_working_dir,
            # parallelization_strategy=SerialStrategy(),  # TODO: FIX ME
            parallelization_strategy=ProcessPoolStrategy(pool),
            launcher_kwargs={'stdout': subprocess.PIPE},
            n_attempts=10,
            on_unconverged='nan',
            on_local_error='raise',
        )
        # potential_energy_func=lambda x, y: torch.ones(len(x))  # TODO: FIX ME

        if standard_fep:
            evaluate_potentials(
                potential_energy_func,
                tfep_cache,
                data_loader.dataset,
                data_loader.batch_size,
                global_step=0
            )
        else:
            # Create the normalizing flow model.
            model = TFEPMap(
                universe=dataset.universe,
                mapped_atoms_selection='resname MOL',
                conditioning_atoms_selection=None if phase == 'water' else 'auto',
            )

            # Shared TFEPTrainer options for starting/resuming.
            trainer_kwargs = dict(
                tfep_map=model,
                potential_energy_func=potential_energy_func,
                tfep_cache=tfep_cache,
                checkpoints_dir_path=checkpoints_dir_path,
            )

            # Resume/instantiate trainer.
            checkpoint_file_path = TFEPTrainer.get_trainer_checkpoint_file_path(checkpoints_dir_path)
            max_n_epochs = 4  # TODO: FIX ME
            if os.path.isfile(checkpoint_file_path):
                trainer = TFEPTrainer.from_checkpoint(
                    # max_n_epochs=max_n_epochs,  # TODO: FIX ME
                    **trainer_kwargs
                )
            else:
                trainer = TFEPTrainer(
                    max_n_epochs=max_n_epochs,
                    save_model_step_interval=10,
                    **trainer_kwargs
                )

            # Train the NN.
            trainer.fit(data_loader)

    # Remove working dir path.
    if cleanup_working_dir:
        shutil.rmtree(root_working_dir_path)


def evaluate_potentials(potential_energy_func, tfep_cache, dataset, batch_size, global_step, flow=None):
    """Evaluate and store the potentials in the cache for all samples in the data loader."""
    if flow is not None:
        flow.eval()

    # Check if we have already computed some potentials.
    current_data = tfep_cache.read_eval_tensors(step_idx=global_step, as_numpy=True)
    if 'trajectory_sample_index' in current_data:
        # Identify the indices of the dataset that still needs to be computed.
        computed_traj_indices_set = set(current_data['trajectory_sample_index'])
        to_compute_dataset_indices = [i for i, v in enumerate(dataset.trajectory_sample_indices)
                                      if v not in computed_traj_indices_set]

        # Create a subset of the dataset.
        dataset = TrajectorySubset(dataset, to_compute_dataset_indices)

    # Create data_loader.
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)

    # Compute all potentials.
    for batch_idx, batch_data in enumerate(data_loader):
        print('Starting batch {}/{}'.format(batch_idx+1, len(data_loader)), flush=True)

        x = batch_data['positions']
        box_vectors = batch_data['dimensions'][:,:3]

        # Apply map.
        if flow is not None:
            x, log_det_J = flow(x)

        # Compute the potential.
        potentials = potential_energy_func(x, box_vectors)

        # Store everything in the cache. It doesn't make sense to store
        # dataset_sample_index here since after resuming and taking a subset
        # they don't correspond to the indices in the dataset.
        tensors = {
            'trajectory_sample_index': batch_data['trajectory_sample_index'],
            'potential': potentials,
        }
        if flow is not None:
            tensors['log_det_J'] = log_det_J

        tfep_cache.save_eval_tensors(step_idx=global_step, tensors=tensors)

    print('Evaluation completed!', flush=True)


def run_fep_analysis(edge, phase, state, repeat_idx, standard_fep=False):
    """Compute the free energy."""
    ref_energy_col_idx = 1  # Column of the XVG corresponding to the potential energy.
    gmx_energy_potential_idx = 10  # Index selecting "Potential" with gmx energy.

    # Find paths to input files.
    state_phase = 'state' + state + '_' + phase
    repeat_dir_name = 'repeat-' + str(repeat_idx)
    edge_dir_path = os.path.join(SCRIPT_DIR_PATH, 'p38', 'calculations', 'edge_'+edge)

    # Reference simulation trajectory files.
    structure_file_path = os.path.join(edge_dir_path, EQ_SUBDIR_NAME, state_phase, repeat_dir_name, 'eqout.gro')
    trajectory_file_path = os.path.join(edge_dir_path, EQ_SUBDIR_NAME, state_phase, repeat_dir_name, 'traj_comp.xtc')
    ref_energies_file_path = os.path.join(edge_dir_path, EQ_SUBDIR_NAME, state_phase, repeat_dir_name, 'ener.xvg')

    # TFEP log folder.
    if standard_fep:
        tfep_cache_dir_path = os.path.join(edge_dir_path, FEP_SUBDIR_NAME, state_phase, repeat_dir_name)
    else:
        tfep_cache_dir_path = os.path.join(edge_dir_path, TFEP_SUBDIR_NAME, state_phase, repeat_dir_name)

    # Convert ener.edr to ener.xvg if necessary.
    if not os.path.isfile(ref_energies_file_path):
        edr_file_path = os.path.splitext(ref_energies_file_path)[0] + '.edr'

        # echo 10 | gmx_mpi_d energy -f ener.edr -o ener.xvg
        echo_cmd = ["echo", str(gmx_energy_potential_idx)]
        gmx_energy_cmd = ['gmx_mpi_d', 'energy', '-f', edr_file_path, '-o', ref_energies_file_path]
        with subprocess.Popen(echo_cmd, stdout=subprocess.PIPE) as p1:
            with subprocess.Popen(gmx_energy_cmd, stdin=p1.stdout) as p2:
                p2.communicate()

    # Load the trajectory with associated reference energies.
    universe = MDAnalysis.Universe(structure_file_path, trajectory_file_path)
    universe.trajectory.add_auxiliary(
        auxname='ref_energy',
        auxdata=MDAnalysis.auxiliary.XVG.XVGReader(ref_energies_file_path)
    )

    # Read the data in the cache.
    tfep_cache = TFEPCache(tfep_cache_dir_path)
    if standard_fep:
        data = tfep_cache.read_eval_tensors(step_idx=0, sort_by='trajectory_sample_index', remove_nans='potential')
    else:
        data = tfep_cache.read_train_tensors(epoch_idx=2, remove_nans='potential')

    # Read all the reference energies.
    trajectory_indices = data['trajectory_sample_index'].tolist()
    ref_energies = torch.empty_like(data['potential'])
    for i, ts in enumerate(universe.trajectory[trajectory_indices]):
        ref_energies[i] = ts.aux['ref_energy'][ref_energy_col_idx]

    # Log so that we now how many energy calculations have not converged.
    print('Found', len(trajectory_indices), 'valid samples to compute the DF.')

    # Compute the generalized work.
    if standard_fep:
        work = data['potential'] - ref_energies
    else:
        work = data['potential'] - data['log_det_J'] - ref_energies

    # Compute the statistic with the whole dataset.
    result = {'true': tfep(work)}

    # bootstrap() expects a 2D array of data.
    work = work.unsqueeze(dim=0)

    # Bootstrap.
    result.update(bootstrap(
        data=work,
        statistic=tfep,
        vectorized=True,
        n_resamples=2000,
        axis=-1,
    ))

    # Convert all tensors to lists before serializing.
    for k, v in result.items():
        try:
            result[k] = v.tolist()
        except AttributeError:
            pass

    # Save everything on disk.
    with open(os.path.join(tfep_cache_dir_path, 'analysis.json'), 'w') as f:
        json.dump(result, f)



if __name__ == '__main__':
    # The arguments passed through the command line overwrite the SLURM variables.
    import argparse
    parser = argparse.ArgumentParser()

    # Options for both standard and targeted reweighting.
    parser.add_argument('--edge', type=str, dest='edge',
                        help='The name of the edge (e.g., "p38a_2g_p38a_2f".')
    parser.add_argument('--phase', type=str, dest='phase',
                        help='The phase to reweight (i.e., "protein" or "water")')
    parser.add_argument('--state', type=str, dest='state',
                        help='The alchemical state to reweight (i.e., "A" or "B").')
    parser.add_argument('--repeat', type=int, dest='repeat_idx',
                        help='The repeat index (i.e., zero-based) used for reweighting.')
    parser.add_argument('--fep', dest='standard_fep', action='store_true',
                        help='Runs the standard FEP without training a flow')
    parser.add_argument('--df', dest='compute_df', action='store_true',
                        help='Use the cached potential to compute the free energy difference.')
    args = parser.parse_args()

    compute_df = args.compute_df
    del args.compute_df

    if compute_df:
        run_fep_analysis(**vars(args))
    else:
        train_and_eval(**vars(args))
