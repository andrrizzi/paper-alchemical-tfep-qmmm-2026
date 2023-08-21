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

import logging
import MDAnalysis
import numpy as np
import pint
import scipy.stats
import torch

import tfep.analysis
import tfep.io
import tfep.loss
from tfep.nn import flows
from tfep.potentials.mimic import PotentialMiMiC, Cpmd, GmxMdrun, GmxGrompp
from tfep.utils.cli import SRunLauncher
from tfep.utils.misc import atom_to_flattened_indices
from tfep.utils.parallel import ProcessPoolStrategy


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

# Configure logging.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Thermodynamic variable of the simulation.
TEMPERATURE = 300.0 * UNIT.kelvin
KT = TEMPERATURE * UNIT.molar_gas_constant


# =============================================================================
# ANALYSIS UTILS
# =============================================================================

def tfep_estimator(work, dim=-1):
    n_samples = torch.tensor(work.shape[dim])
    return - torch.logsumexp(-work - torch.log(n_samples), dim=dim)


# =============================================================================
# UTILS
# =============================================================================

def set_global_relative_node_idx(queue):
    node_idx = queue.get()
    SRunLauncher.GLOBAL_SRUN_OPTIONS['relative_node_idx'] = node_idx


# =============================================================================
# TFEP MAP
# =============================================================================

# TODO: MOVE THIS TO TFEP PACKAGE AND TEST (especially _determine_indices).
# TODO: FIX THE PROBLEM IN _determine_indices ABOUT CONSECUTIVE mapped_indices ASSUMPTION.

def _atom_indices_from_selection(universe, selection):
    """Return None if selection is None."""
    if selection is None:
        return None
    atom_group = universe.select_atoms(selection)
    return atom_group.ix


class TFEPMap(torch.nn.Module):
    """Normalizing flow encapsulating best practices for TFEP.

    The flow is a :class:`tfep.nn.flows.MAF` which is wrapped by

    1. :class:`~tfep.nn.flows.PartialFlow` that reduces the number of mapped degrees
       of freedom.
    2. A :class:`~tfep.nn.flows.CenteredCentroidFlow` that removes the translational
       degrees of freedom by centering frame of reference on the first mapped atom.
    3. A :class:`~tfep.nn.flows.OrientedFlow` that remove the rotational degrees
       of freedom by fixing the orientation of the frame of reference so that the
       second mapped atom lies on the z-axis and the third mapped atom on the xy
       plane.

    The atoms that are not mapped can either be fixed or conditioning. The
    difference is that the atom coordinates of the second type are passed to the
    input, and while they are not altered, they affect the output.

    By default, the class selects as conditioning atoms those that are not mapped
    but are within 3 Angstrom from the mapped atoms for at least 75% of the trajectory.
    All other atoms are fixed. This default behavior can be overridden, and the
    selection of the fixed and conditioning atoms can be done using the powerful
    ``MDAnalysis`` atom selection syntax.

    Parameters
    ----------
    universe : MDAnalysis.Universe
        An MDAnalysis ``Universe`` object encapsulating both the topology and
        the trajectory. This information is used
    mapped_atoms_selection : str or None, optional
        The selection of atoms to be mapped using the MDAnalysis atom selection
        syntax. If ``None``, then the mapped atoms are defined as all those that
        are neither fixed nor conditioning. By default the string ``'all'`` is
        passed and all atoms are mapped.
    conditioning_atoms_selection : str or None, optional
        The selection of atoms to be used as conditioning atoms using the MDAnalysis
        atom selection syntax. If the string ``'auto'`` is passed and all non-mapped
        atoms that are within 3 Angstrom of the mapped ones for at least 75% of
        the simulation are defined as conditioning. In this case ``mapped_atoms_selection``
        cannot be ``None``.
    fixed_atoms_selection : str, optional
        The selection of atoms to be used as fixed atoms using the MDAnalysis
        atom selection syntax. If the string ``'auto'`` is passed the fixed atoms
        are defined as all atoms that are neither mapped nor conditioning. In
        this case ``mapped_atoms_selection`` cannot be ``None``.
    n_maf_layers : int, optional
        The number of MAF layers.
    **kwargs
        Other keyword arguments for the MAF layers.

    """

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
        translated_atom_idx, axis_atom_idx, plane_atom_idx, mapped_atom_indices, conditioning_indices, fixed_indices = self._determine_indices(
            universe, mapped_atoms_selection, conditioning_atoms_selection, fixed_atoms_selection)

        # Determine the number of dofs that go through the MAF flow.
        dimension_in = universe.atoms.n_atoms * 3
        if fixed_indices is not None:
            dimension_in -= len(fixed_indices)
        # Remove the translational and rotational DOFs.
        dimension_in -= 6

        # Build the MAF flow.
        flow = self._build_maf_flow(
            n_maf_layers, dimension_in, conditioning_indices,
            **kwargs
        )

        # Fix translational/rotational DOFs and remove fixed indices.
        self.flow = self._build_partial_flow(
            flow, translated_atom_idx, axis_atom_idx, plane_atom_idx, fixed_indices)

    def eval(self):
        super().eval()
        self.flow.regularization = False

    def forward(self, x):
        """Return the mapped configuration and log absolute Jacobian."""
        return self.flow(x)

    def inverse(self, y):
        """Run the flow in the reversed direction."""
        return self.flow.inverse(y)

    @classmethod
    def _build_maf_flow(cls, n_maf_layers, dimension_in, conditioning_indices, **kwargs):
        # Build MAF layers.
        maf_layers = []
        for layer_idx in range(n_maf_layers):
            even_layer = layer_idx%2 == 0
            degrees_in = 'input' if even_layer else 'reversed'

            maf_layers.append(flows.MAF(
                dimension_in,
                conditioning_indices=conditioning_indices,
                degrees_in=degrees_in,
                **kwargs
            ))
        return flows.SequentialFlow(*maf_layers)

    @classmethod
    def _build_partial_flow(cls, flow, translated_atom_idx, axis_atom_idx, plane_atom_idx, fixed_indices):
        """Encapsulate the flow in layers that map only a subset of the DOFs."""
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

        return flow

    @classmethod
    def _determine_indices(
            cls, universe, mapped_atoms_selection, conditioning_atoms_selection, fixed_atoms_selection):
        """Return the translational, rotational, conditioning, and fixed degrees of freedom.

        The conditioning, and fixed indices are returned in flattened format
        (i.e., they refer to the degrees of freedom), while for the others the
        atom index is returned.

        """
        # Conditioning and fixed DOFs are determined automatically as all the
        # atoms that are not mapped, so if they are set to 'auto' mapped_atoms_selection
        # cannot be None.
        if ((conditioning_atoms_selection == 'auto' or fixed_atoms_selection == 'auto') and
                    mapped_atoms_selection is None):
            raise ValueError("Cannot determine automatically neither conditioning "
                             "nor fixed indices if 'mapped_atoms_selection' is None.")

        # Select the AtomGroup with the atoms that must be mapped.
        if (mapped_atoms_selection != 'all') and (mapped_atoms_selection is not None):
            mapped_atoms_group = universe.select_atoms(mapped_atoms_selection)
        else:
            mapped_atoms_group = None

        # First determine the conditioning DOFs. The remaining one are fixed.
        if (mapped_atoms_selection == 'all') or (conditioning_atoms_selection is None):
            conditioning_indices = None
        elif conditioning_atoms_selection != 'auto':
            conditioning_indices = _atom_indices_from_selection(universe, conditioning_atoms_selection)
        else:
            # We select all atoms that remain within 3 Angstrom to the mapped
            # atoms for at least 75% of the time in the trajectory.
            atom_counts = collections.Counter()
            atom_group = universe.select_atoms(
                'around 3 group mapped', updating=True, mapped=mapped_atoms_group)

            # We select up to ~500 frames to speed this up.
            step = max(1, int(len(universe.trajectory) / 500))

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
            logger.info('Selected the following conditioning indices: {}'.format(
                conditioning_indices.tolist()))

        # Determine the fixed DOFs.
        if mapped_atoms_selection == 'all':
            fixed_indices = None
        elif fixed_atoms_selection != 'auto':
            fixed_indices = _atom_indices_from_selection(universe, fixed_atoms_selection)

            # Make sure the indices do not overlap.
            if ((conditioning_indices is not None) and (fixed_indices is not None) and
                        len(set(conditioning_indices).intersection(set(fixed_indices))) > 0):
                raise ValueError("'conditioning_atoms_selection' and 'fixed_atoms_selection'"
                                 " must not overlap.")
        else:
            # First remove the mapped atoms.
            mapped_atom_indices_set = set(mapped_atoms_group.ix)
            fixed_indices = np.array([i for i in range(universe.atoms.n_atoms)
                                      if i not in mapped_atom_indices_set])

            # Now remove conditioning.
            if conditioning_indices is not None:
                fixed_indices = np.setdiff1d(fixed_indices, conditioning_indices, assume_unique=True)

            # If after removing the conditioning DOFs there are
            # no atoms left simply set fixed_indices to None.
            if len(fixed_indices) == 0:
                fixed_indices = None

        # Determine the mapped atoms.
        if mapped_atoms_group is not None:
            # The mapped atoms were selected with the MDAnalysis syntax.
            mapped_atom_indices = mapped_atoms_group.ix.tolist()
        elif mapped_atoms_selection == 'all':
            mapped_atom_indices = list(range(universe.atoms.n_atoms))
        else:
            # The mapped atom indices are those that are neither fixed nor conditioning.
            all_atoms_set = set(range(universe.atoms.n_atoms))

            non_mapped_atoms_set = set()
            if conditioning_indices is not None:
                non_mapped_atoms_set.update(set(conditioning_indices))
            if fixed_indices is not None:
                non_mapped_atoms_set.update(set(fixed_indices))

            mapped_atom_indices = sorted(all_atoms_set.difference(non_mapped_atoms_set))

        # We arbitrarily pick the atom fixed to remove the translational
        # and rotational degrees of freedom as the first mapped atoms.
        translated_atom_idx = mapped_atom_indices[0]
        axis_atom_idx = mapped_atom_indices[1]
        plane_atom_idx = mapped_atom_indices[2]

        # The code below assumes translated, axis, and plane atoms are consecutive.
        assert axis_atom_idx == translated_atom_idx + 1
        assert plane_atom_idx == translated_atom_idx + 2

        # axis/plane atom indices are relative to the atom indices AFTER
        # the translational degrees of freedom have been removed.
        axis_atom_idx -= 1
        plane_atom_idx -= 1

        # The constrained atom indices are relative to the atom indices AFTER
        # the fixed indices have been removed.
        if fixed_indices is not None:
            first_larger_idx = np.searchsorted(fixed_indices, translated_atom_idx)
            translated_atom_idx -= first_larger_idx

            # TODO: THIS ASSUMES translated/axis/plane_atoms ARE CONSECUTIVE.
            axis_atom_idx -= first_larger_idx
            plane_atom_idx -= first_larger_idx

            # Transform from atom to flattened shape.
            fixed_indices = atom_to_flattened_indices(fixed_indices)

        # The conditioning_indices must point to the indices of the DOFs AFTER
        # fixed and translational indices have been removed.
        if conditioning_indices is not None:
            # This is array of all the DOFs that are passed to the flow inside PartialFlow.
            # TODO: THIS ASSUMES translated/axis/plane atoms ARE CONSECUTIVE AND THUS axis_atom_idx AND plan_atom_idx DON'T CHANGE THE RESULT.
            concatenated = np.concatenate((conditioning_indices, mapped_atom_indices[3:]))
            conditioning_indices = np.argsort(np.argsort(concatenated))[:len(conditioning_indices)]

            # Transform from atom to flattened shape.
            conditioning_indices = atom_to_flattened_indices(conditioning_indices)

        return translated_atom_idx, axis_atom_idx, plane_atom_idx, mapped_atom_indices, conditioning_indices, fixed_indices


# =============================================================================
# TFEP TRAINER
# =============================================================================

# TODO: MOVE THIS TO TFEP PACKAGE AND TEST (reproducibility on resuming)
class TFEPTrainer:
    """
    Utility class to train a normalizing flow map for TFEP.

    The class offers the following facilities:

    - Running the training loop and saving the potential energies and log Jacobians
      evaluated for the loss function in a :class:`~tfep.io.TFEPCache`.
    - Saving checkpoints at each step and flow models at regular intervals.
    - Resuming from a previous checkpoint, even if in the middle of an epoch.

    By default we place the checkpoints in the same directory used for the tfep
    cache.

    Parameters
    ----------
    flow : torch.nn.Module
        The normalizing flow to train.
    potential_energy_func : torch.nn.Module
        A PyTorch module encapsulating the target potential energy function
        (e.g. :class:`tfep.potentials.psi4.PotentialPsi4`).
    kT : float
        The value of the thermal energy in the same units returned by
        ``potential_energy_func``.
    tfep_cache : tfep.io.TFEPCache
        The database used to cache the potential energies and Jacobians computed
        during training.
    checkpoints_dir_path : str, optional
        The directory where checkpoints and flow models must be saved. If not
        passed, the directory is placed in the same folder used for ``tfep_cache``.
    optimizer : torch.optim.Optimizer, optional
        The optimizer used for the parameter optimization. If not passed a default
        ``torch.optim.AdamW`` optimizer is used.
    max_n_epochs : int or None
        The number of epochs to run. If resuming from an existing checkpoint,
        this can be None as it is restored from the checkpoint.
    loss : Callable
        A loss function taking as input the potentials and log|detJ| (both in
        units of kT and with shape ``(batch_size,)`` and a batch as returned by
        the ``data_loader`` and returning the value of the loss function.
    save_checkpoint_step_interval : int
        The number of steps between two saved models. On resuming, this is ignored
        and its value is loaded from the checkpoint.
    save_model_step_interval : int or None
        The number of steps between two saved models. On resuming, this is ignored
        and its value is loaded from the checkpoint. If smaller than 1, only the
        latest model is saved. Note that this does not control the checkpoint
        frequency.

    """

    LATEST_MAP_FILE_NAME = 'latest_map.pth'
    TRAINER_CHECKPOINT_FILE_NAME = 'trainer_checkpoint.pth'
    DEFAULT_CHECKPOINTS_DIR_NAME = 'checkpoints'

    def __init__(
            self,
            flow,
            potential_energy_func,
            kT,
            tfep_cache,
            checkpoints_dir_path=None,
            optimizer=None,
            scheduler=None,
            max_n_epochs=1,
            loss=None,
            save_checkpoint_step_interval=1,
            save_model_step_interval=0,
    ):
        self.flow = flow
        self.potential_energy_func = potential_energy_func
        self.kT = kT
        self.tfep_cache = tfep_cache

        if checkpoints_dir_path is None:
            checkpoints_dir_path = self._default_checkpoint_dir_path
        self.checkpoints_dir_path = os.path.abspath(checkpoints_dir_path)

        if optimizer is None:
            optimizer = self.create_default_optimizer()
        self.optimizer = optimizer

        self.scheduler = scheduler
        self.max_n_epochs = max_n_epochs
        self.save_checkpoint_step_interval = save_checkpoint_step_interval
        self.save_model_step_interval = save_model_step_interval

        self.current_epoch_idx = 0
        self.current_batch_idx = 0
        if loss is None:
            self._loss = tfep.loss.BoltzmannKLDivLoss()
        else:
            self._loss = loss
        self._base_seed = None

        # Check if a checkpoint exist.
        checkpoint_file_path = self.trainer_checkpoint_file_path
        if os.path.isfile(checkpoint_file_path):
            logger.info('Resuming from {}'.format(checkpoint_file_path))
            self._load_checkpoint(max_n_epochs, save_model_step_interval, save_checkpoint_step_interval)

    @property
    def flow_checkpoint_file_path(self):
        """The path to the file storing the checkpoint for the flow model state."""
        return os.path.join(self.checkpoints_dir_path, self.LATEST_MAP_FILE_NAME)

    @property
    def trainer_checkpoint_file_path(self):
        """The path to the file storing the checkpoint for the trainer state."""
        return os.path.join(self.checkpoints_dir_path, self.TRAINER_CHECKPOINT_FILE_NAME)

    def fit(self, data_loader):
        """Run the training on the given data."""
        # Set training mode.
        self.flow.train()

        # Create checkpoint directory.
        os.makedirs(self.checkpoints_dir_path, exist_ok=True)

        # It is important to be able resume mid-batch. Both because evaluating QM
        # potential can be expensive, and also to collect full epochs of these potentials.
        # To do this, we save the seed used to generate the first epoch, and then
        # at the i-th epoch we reseed using first_seed+i+1. This way, whatever
        # random operation happens before or after the DataLoader generates a
        # permutation does not affect the input.
        n_batches = len(data_loader)
        for epoch_idx in range(self.current_epoch_idx, self.max_n_epochs):
            # Now reseed for reproducibility of the batch.
            if self._base_seed is None:
                self._base_seed = torch.seed()
            torch.manual_seed(self._base_seed+epoch_idx+1)

            # Go through all batches until we find the current one.
            for batch_idx, batch_data in enumerate(data_loader):
                if batch_idx < self.current_batch_idx:
                    continue

                # Log progress.
                logger.info(f'Starting epoch {epoch_idx+1}/{self.max_n_epochs}, '
                            f'batch {batch_idx+1}/{n_batches}')

                # Forward. Continuous flows also return a regularization term.
                x = batch_data['positions']
                y, log_det_J = self.flow(x)

                # Compute potentials and loss.
                try:
                    potential_y = self.potential_energy_func(y, batch_data['dimensions'][:,:3])
                except KeyError:
                    # There are no box vectors.
                    potential_y = self.potential_energy_func(y)

                # Convert potentials to units of kT.
                potential_y = potential_y / self.kT
                loss = self._loss(potential_y, log_det_J)

                # Backpropagation.
                self.optimizer.zero_grad()
                loss.backward()

                # Optimization step.
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step(loss)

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

                # Log loss.
                self.tfep_cache.save_train_metrics(
                    tensors={'loss': loss},
                    epoch_idx=epoch_idx,
                    batch_idx=batch_idx,
                )

                # Save checkpoint.
                self.current_batch_idx += 1
                if batch_idx == n_batches-1:
                    # Increment epoch idx before saving a checkpoint so that we'll
                    # resume from the next one.
                    self.current_epoch_idx += 1

                # Save the checkpoint.
                step_idx = epoch_idx * n_batches + batch_idx
                if step_idx % self.save_checkpoint_step_interval == 0:
                    self.save_checkpoint()

                # Save network parameters.
                if (self.save_model_step_interval > 0) and (step_idx % self.save_model_step_interval == 0):
                    model_name = f'epoch-{epoch_idx}-batch-{batch_idx}.pth'
                    model_file_path = os.path.join(self.checkpoints_dir_path, model_name)
                    torch.save(self.flow.state_dict(), model_file_path)

        logger.info('Training completed!')

    def create_default_optimizer(self):
        """Create the default optimizer (currently AdamW)."""
        return torch.optim.AdamW(self.flow.parameters())

    def save_checkpoint(self):
        """Save the state of the model and the trainer for later resuming."""
        # Save latest flow separately so that we can simply load it for evaluation.
        torch.save(self.flow.state_dict(), self.flow_checkpoint_file_path)

        # Trainer and optimizer parameters.
        trainer_checkpoint = {
            'optimizer': self.optimizer.state_dict(),
            'max_n_epochs': self.max_n_epochs,
            'save_model_step_interval': self.save_model_step_interval,
            'save_checkpoint_step_interval': self.save_checkpoint_step_interval,
            'current_epoch_idx': self.current_epoch_idx,
            'current_batch_idx': self.current_batch_idx,
            'base_seed': self._base_seed,
        }
        if self.scheduler is not None:
            trainer_checkpoint['scheduler'] = self.scheduler.state_dict()
        torch.save(trainer_checkpoint, self.trainer_checkpoint_file_path)

    @property
    def _default_checkpoint_dir_path(self):
        """By default we place the checkpoints in the same directory used for the tfep cache."""
        return os.path.join(os.path.dirname(self.tfep_cache.save_dir_path), self.DEFAULT_CHECKPOINTS_DIR_NAME)

    def _load_checkpoint(self, max_n_epochs, save_model_step_interval, save_checkpoint_step_interval):
        """Load the state of the flow, trainer, and optimizer."""
        # Load the flow parameters.
        self.flow.load_state_dict(torch.load(self.flow_checkpoint_file_path))

        # Load state the trainer state.
        trainer_state = torch.load(self.trainer_checkpoint_file_path)

        # Resume optimizer.
        self.optimizer.load_state_dict(trainer_state['optimizer'])

        # Resume scheduler.
        if 'scheduler' in trainer_state:
            self.scheduler.load_state_dict(trainer_state['scheduler'])

        # max_n_epochs passed in __init__ overwrites the saved one.
        if self.max_n_epochs is None:
            self.max_n_epochs = trainer_state['max_n_epochs']
        elif self.max_n_epochs < trainer_state['max_n_epochs']:
            raise ValueError(f"Passed max_n_epochs={max_n_epochs} but the flow has been "
                             f"trained already for {trainer_state['max_n_epochs']} epochs")

        # Update attributes that cannot currently be changed on resuming.
        self.current_epoch_idx = trainer_state['current_epoch_idx']
        self.current_batch_idx = trainer_state['current_batch_idx']
        self.save_model_step_interval = trainer_state['save_model_step_interval']
        self.save_checkpoint_step_interval = trainer_state['save_checkpoint_step_interval']
        self._base_seed = trainer_state['base_seed']


# =============================================================================
# ANALYSIS
# =============================================================================

# TODO: MOVE THIS TO TFEP PACKAGE.
def evaluate_potentials(
        potential_energy_func,
        kT,
        tfep_cache,
        dataset,
        batch_size,
        global_step,
        flow=None
):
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
        dataset = tfep.io.TrajectorySubset(dataset, to_compute_dataset_indices)

    # Create data_loader.
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)

    # Compute all potentials.
    for batch_idx, batch_data in enumerate(data_loader):
        logger.info('Starting batch {}/{}'.format(batch_idx+1, len(data_loader)))

        x = batch_data['positions']
        box_vectors = batch_data['dimensions'][:,:3]

        # Apply map.
        if flow is not None:
            x, log_det_J = flow(x)

        # Compute the potential.
        potentials = potential_energy_func(x, box_vectors)

        # Store units in units of kT.
        potentials = potentials / kT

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

    logger.info('Evaluation completed!')


# =============================================================================
# MAIN
# =============================================================================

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
    dataset = tfep.io.TrajectoryDataset(universe=universe)
    dataset.subsample(
        # start=2068.0 * UNIT.picoseconds,  # Used for the 6ns trajectories.
        start=2050.0 * UNIT.picoseconds,  # Used for the 1}{02ns trajectories.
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
    tfep_cache = tfep.io.TFEPCache(save_dir_path=tfep_cache_dir_path, data_loader=data_loader)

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

        # Convert kT to the units returned by potential_energy_func.
        kT = KT.to(potential_energy_func.energy_unit).magnitude

        if standard_fep:
            evaluate_potentials(
                potential_energy_func,
                kT,
                tfep_cache,
                data_loader.dataset,
                data_loader.batch_size,
                global_step=0
            )
        else:
            # Create the normalizing flow model.
            flow = TFEPMap(
                universe=dataset.universe,
                mapped_atoms_selection='resname MOL',
                conditioning_atoms_selection=None if phase == 'water' else 'auto',
            )

            # Configure trainer.
            trainer = TFEPTrainer(
                flow=flow,
                potential_energy_func=potential_energy_func,
                kT=kT,
                tfep_cache=tfep_cache,
                # max_n_epochs=4,
                save_model_step_interval=10,
            )

            # Train the network.
            trainer.fit(data_loader)

    # Remove working dir path.
    if cleanup_working_dir:
        shutil.rmtree(root_working_dir_path)


def run_tfep_analysis(edge, phase, state, repeat_idx, standard_fep=False):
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
    tfep_cache = tfep.io.TFEPCache(tfep_cache_dir_path)
    if standard_fep:
        data = tfep_cache.read_eval_tensors(step_idx=0, sort_by='trajectory_sample_index', remove_nans='potential')
    else:
        data = tfep_cache.read_train_tensors(epoch_idx=0, remove_nans='potential')

    # Read all the reference energies.
    trajectory_indices = data['trajectory_sample_index'].tolist()
    data['ref_potential'] = torch.empty_like(data['potential'])
    for i, ts in enumerate(universe.trajectory[trajectory_indices]):
        data['ref_potential'][i] = ts.aux['ref_energy'][ref_energy_col_idx]

    # log_det_Js are stored in in units of kT.
    kT = KT.to(UNIT.kJ/UNIT.mol).magnitude

    target_potentials = data['potential']
    ref_potentials = data['ref_potential']
    if standard_fep:
        mapped_potentials = target_potentials
    else:
        mapped_potentials = target_potentials - data['log_det_J'] * kT

    # Log so that we now how many energy calculations have not converged.
    print('Found', len(target_potentials), 'valid samples to compute the DF.')

    # Compute the generalized work.
    work = mapped_potentials - ref_potentials

    # Compute the free energy and work statistics with the whole dataset.
    df = tfep_estimator(work)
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
        statistic=tfep_estimator,
        n_resamples=5000,
        bootstrap_sample_size=result['bootstrap_sample_size']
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
    print('\nstandard_fep =', standard_fep)
    pprint(result)
    print()

    # Save everything on disk.
    os.makedirs(tfep_cache_dir_path, exist_ok=True)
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
        run_tfep_analysis(**vars(args))
    else:
        train_and_eval(**vars(args))
