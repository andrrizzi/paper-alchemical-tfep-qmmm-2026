#!/usr/bin/env python

# =============================================================================
# MODULE DOCSTRING
# =============================================================================

"""
Setup and launches the endpoint and the relative alchemical transformation edges of the PMX JACS dataset.

The setup follows the steps in the following tutorial:

    http://pmx.mpibpc.mpg.de/summerSchool2020_tutorial2/index.html

The only difference is that a cubic box rather than a dodecahedral box is used
because MiMiC does not support triclinic boxes.

"""


# =============================================================================
# GLOBAL IMPORTS
# =============================================================================

import contextlib
import glob
import os
import shutil
import subprocess
import sys


# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

# The number of repeats for each alchemical calculation.
N_REPEATS = 25

# Various hardcoded paths and directory names.
GMX = 'gmx_mpi_d'

SCRIPT_DIR_PATH = os.path.dirname(os.path.realpath(__file__))

SETUP_SUBDIR_NAME = 'setup'
TOPOLOGY_SUBDIR_NAME = 'topology'
MIN_SUBDIR_NAME = 'min'
EQ_NVT_SUBDIR_NAME = 'eq_nvt'
EQ_SUBDIR_NAME = 'eq'
TI_SUBDIR_NAME = 'ti'

SLURM_TEMPLATE_DIR_NAME = 'slurm_templates'

# Options for sbatch optimized for the water/protein phase on JUWELS.
# SBATCH_WATER_OPTS = {
#     '--nodes': 1,
#     '--cpus-per-task': 24,
#     '--ntasks-per-node': 2,
# }
# SBATCH_PROTEIN_OPTS = {
#     '--nodes': 1,
#     '--cpus-per-task': 6,
#     '--ntasks-per-node': 8,
# }

# Options for sbatch optimized for the water/protein phase on JURECA.
SBATCH_WATER_OPTS = {
    '--nodes': 1,
    '--cpus-per-task': 2,
    '--ntasks-per-node': 64,
}
SBATCH_PROTEIN_OPTS = {
    '--nodes': 1,
    '--cpus-per-task': 4,
    '--ntasks-per-node': 32,
}

# Number of expected solvent molecules for each system. We keep them constant
# to enable the calculation of relative free energy differences between molecules
# at the force field level with TBAR from the endpoint simulations (without dummy).
N_SOLVENT_MOLS = {
    'p38a': {
        'protein': {'SOL': 35612, 'NaJ': 109, 'ClJ': 104},
        'water': {'SOL': 2786, 'NaJ': 8, 'ClJ': 8},
        'n_crystallographic_waters': 5,
    },
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

@contextlib.contextmanager
def temporary_cd(dir_path):
    if dir_path is None:
        yield
    else:
        old_dir_path = os.getcwd()
        os.chdir(dir_path)
        try:
            yield
        finally:
            os.chdir(old_dir_path)


def concatenate_pdbs(output_pdb_file_path, *input_pdb_file_paths):
    """Merge the PDB files one after another into a single one.

    The concatenation removes all records except for the ATOM
    records.

    """
    with open(output_pdb_file_path, 'w') as out_f:
        for input_file_path in input_pdb_file_paths:
            with open(input_file_path, 'r') as in_f:
                for line in in_f:
                    if 'ATOM' in line:
                        out_f.write(line)


def run_command(cmd, work_dir_path=None, preceding_process=None, log_file_name=None):
    """A utility that runs the command, optionally with a log file, and analyze the return code."""
    with temporary_cd(work_dir_path):
        # Configure stdin.
        if preceding_process is None:
            stdin = subprocess.PIPE
        else:
            stdin = preceding_process.stdout

        # Configure stdout.
        if log_file_name is None:
            stdout = subprocess.PIPE
        else:
            stdout = open(log_file_name, 'a')

        # Run the command.
        try:
            process = subprocess.Popen(cmd, stdout=stdout, stderr=stdout, stdin=stdin)
            result = process.communicate()
        finally:
            # Close the log file.
            if log_file_name is not None:
                stdout.close()

    # Analyze the return code.
    if process.returncode != 0:
        raise RuntimeError('Error when executing the command "{}"\n\n{}'.format(cmd, result[1]))


# =============================================================================
# GMX COMMANDS
# =============================================================================

def run_gmx_subprogram(
        program_name, options,
        flag_options=None, path_options=(),
        working_dir_path_option=None,
        preceding_process=None,
        log_file_name=None,
):
    """Run a GMX subprogram.

    Parameters
    ----------
    program_name : str
        The name of the subprogram (e.g., ``'editconf'``).
    options : dict
        A dictionary of options for the command line. For example
        ``{'-f': 'merged.pdb'}``.
    flag_options : Dict[str, bool], optional
        If given, these are flag options to be passed. If the
        option is ``False`` the flag ``"noOPTION"`` is passed
        to the command line.
    path_options : List[str], optional
        A list of options including paths that need to be
        converted into absolute paths before proceding. If
        not provided, all paths are passed to the subprogram
        as provided. The options don't have to include the
        initial dash character.
    working_dir_path_option : str, optional
        An option defining the path to a file into a directory that
        have to be used as the working directory when executing the
        subprogram. The options don't have to include the initial
        dash character. If not provided, the working directory is
        not modified.
    preceding_process : subprocess.Popen, optional
        If given, the stdout of this process will be used as the
        stdin of the gmx command. This is useful, for example, to
        implement commands like "echo 4 | gmx genion ...".
    log_file_name : str, optional
        If provided, the output and stderr are saved in a file with
        this name in the working directory.

    """
    cmd = [GMX, program_name]

    # Handle mutable default argument.
    if flag_options is None:
        flag_options = {}

    # Do not modify the passed argument.
    if (len(path_options) > 0) or (working_dir_path_option is not None):
        options = options.copy()

    # Convert paths to absolute paths.
    for opt in path_options:
        if options[opt] is not None:
            options[opt] = os.path.abspath(options[opt])

    # Check if the command must be executed in another directory.
    if working_dir_path_option is not None:
        work_dir_path, file_name = os.path.split(options[working_dir_path_option])
        options[working_dir_path_option] = file_name
    else:
        # Passing None to temporary_cd avoid any working dir change.
        work_dir_path = None

    # Add options.
    for opt, val in options.items():
        if val is not None:
            cmd.extend(['-' + opt, str(val)])

    # Add boolean flags.
    for opt, val in flag_options.items():
        if val is True:
            cmd.append('-' + opt)
        elif val is False:
            cmd.append('-no' + opt)

    # Call command.
    run_command(
        cmd,
        work_dir_path=work_dir_path,
        preceding_process=preceding_process,
        log_file_name=log_file_name
    )


def editconf(input_file_path, output_file_path, box_type=None, distance=None, log_file_name=None):
    """Run the editconf gmx subprogram.

    By default, the function cds into the directory of the output file.

    Examples
    --------
    This creates a pdb file which is identical to merged.pdb but it
    places it in a dodecahedron box which is distance 1.5 nm from the
    solute

    >>> editconf(
    ...     input_file_path='merged.pdb',
    ...     output_file_path='stateA_water/box.pdb',
    ...     box_type='dodecahedron',
    ...     distance=1.5
    ... )

    See Also
    --------
    https://manual.gromacs.org/documentation/current/onlinehelp/gmx-editconf.html

    """
    run_gmx_subprogram(
        program_name='editconf',
        options={
            'f': input_file_path,
            'o': output_file_path,
            'bt': box_type,
            'd': distance,
        },
        path_options=['f', 'o'],
        working_dir_path_option='o',
        log_file_name=log_file_name
    )


def genion(
        tpr_file_path, topology_file_path, output_structure_file_path,
        positive_ion_name=None, negative_ion_name=None, concentration=None,
        neutralize=None, solvent_group_idx=None, log_file_name=None
):
    """Run the genion gmx subprogram.

    By default, the function cds into the directory of the output file.

    Examples
    --------
    This replaces random solvent molecules with monoatomic ions parametrized
    according to Joung and Cheatham to neutralize and reach a 150 mM salt
    concentration. The function modifies the top_water.top file to reflect
    the changes. The solvent group is selected with ``solvent_group_idx``.

    >>> genion(
    ...     tpr_file_path='stateA_water/water.tpr',
    ...     topology_file_path='top_water.top',
    ...     output_structure_file_path='stateA_water/ions.pdb',
    ...     positive_ion_name='NaJ',
    ...     negative_ion_name='ClJ',
    ...     concentration=0.15,
    ...     neutralize=True,
    ...     solvent_group_idx=4,
    ... )

    See Also
    --------
    https://manual.gromacs.org/documentation/current/onlinehelp/gmx-genion.html

    """
    # Create an "echo" command used as stdin for gmx.
    if solvent_group_idx is not None:
        preceeding_process = subprocess.Popen(['echo', str(solvent_group_idx)],
                                              stdout=subprocess.PIPE)
    else:
        preceeding_process = None

    run_gmx_subprogram(
        program_name='genion',
        options={
            's': tpr_file_path,
            'p': topology_file_path,
            'o': output_structure_file_path,
            'pname': positive_ion_name,
            'nname': negative_ion_name,
            'conc': concentration
        },
        flag_options={
            'neutral': neutralize
        },
        path_options=['s', 'p', 'o'],
        working_dir_path_option='o',
        preceding_process=preceeding_process,
        log_file_name=log_file_name
    )


def grompp(
        structure_file_path, mdp_file_path, topology_file_path, output_trp_file_path,
        restraint_positions_file_path=None, maxwarn=None, log_file_name=None
):
    """Run the grompp gmx subprogram.

    By default, the function cds into the directory of the output file.

    Examples
    --------
    This creates a new portable tpr file to run the simulation from the
    given input files

    >>> grompp(
    ...     structure_file_path='stateA_water/water.pdb',
    ...     mdp_file_path='mdp/emA.mdp',
    ...     topology_file_path='top_water.top',
    ...     output_tpr_file_path='stateA_water/water.tpr',
    ...     maxwarn=2
    ... )

    See Also
    --------
    https://manual.gromacs.org/documentation/current/onlinehelp/gmx-grompp.html

    """
    run_gmx_subprogram(
        program_name='grompp',
        options={
            'c': structure_file_path,
            'f': mdp_file_path,
            'p': topology_file_path,
            'o': output_trp_file_path,
            'r': restraint_positions_file_path,
            'maxwarn': maxwarn,
        },
        path_options=['c', 'f', 'p', 'o', 'r'],
        working_dir_path_option='o',
        log_file_name=log_file_name
    )


def solvate(input_file_path, output_file_path, solvent, topology_file_path, max_n_waters=None, log_file_name=None):
    """Run the solvate gmx subprogram.

    By default, the function cds into the directory of the output file.

    Examples
    --------
    This creates a new pdb file in which the box in the structure file
    is filled with SPC water

    >>> solvate(
    ...     input_file_path='stateA_water/box.pdb',
    ...     solvent='spc216.gro',
    ...     output_file_path='stateA_water/water.pdb',
    ...     topology_file_path='top_water.top',
    ... )

    See Also
    --------
    https://manual.gromacs.org/documentation/current/onlinehelp/gmx-solvate.html

    """
    run_gmx_subprogram(
        program_name='solvate',
        options={
            'cp': input_file_path,
            'o': output_file_path,
            'cs': solvent,
            'p': topology_file_path,
            'maxsol': max_n_waters,
        },
        path_options=['cp', 'o', 'p'],
        working_dir_path_option='o',
        log_file_name=log_file_name
    )


def trjconv(
        input_traj_file_path, tpr_file_path, output_structure_file_path,
        first_frame_time=None, frame_step=None, pbc_treatment=None,
        unit_cell_representation=None, separate_frames=None,
        selected_group_idx=None, log_file_name=None
):
    """Run the trjconv gmx subprogram.

    By default, the function cds into the directory of the output file
    ``output_structure_file_path``.

    By default the whole system is extracted. The selected group can
    be controlled with ``selected_group_idx``.

    Examples
    --------
    This extracts all the frames in the trajectory starting from the frame
    at 1ps of simulation. The function separates all frames into different
    files called frameX.gro (where 'X' is the frame index). It also centers
    the center of mass of molecules in the box, and puts all atoms at the
    closest distance from the center of the box.

    >>> trjconv(
    ...     input_traj_file_path='stateA_water/traj_comp.xtc',
    ...     tpr_file_path='stateA_water/eq.tpr',
    ...     output_structure_file_path='stateA_water/frame.gro',
    ...     first_frame_time=1,
    ...     pbc_treatment='mol',
    ...     unit_cell_representation='compact',
    ...     separate_frames=True
    ... )

    See Also
    --------
    https://manual.gromacs.org/documentation/current/onlinehelp/gmx-trjconv.html

    """
    # Create an "echo" command used as stdin for gmx.
    if selected_group_idx is not None:
        preceeding_process = subprocess.Popen(['echo', str(selected_group_idx)],
                                              stdout=subprocess.PIPE)
    else:
        preceeding_process = None

    run_gmx_subprogram(
        program_name='trjconv',
        options={
            'f': input_traj_file_path,
            's': tpr_file_path,
            'o': output_structure_file_path,
            'b': first_frame_time,
            'skip': frame_step,
            'pbc': pbc_treatment,
            'ur': unit_cell_representation,
        },
        flag_options={
            'sep': separate_frames
        },
        path_options=['f', 's', 'o'],
        working_dir_path_option='o',
        preceding_process=preceeding_process,
        log_file_name=log_file_name
    )


# =============================================================================
# SETUP FUNCTIONS
# =============================================================================

def _create_topology_directory(topology_dir_path):
    """Create a temporary directory where all the topology files are stored in a single folder.

    The protein itp files are shared for all edges so this
    functions copies those files in the temporary directory.

    """
    file_names = ['topol_Protein_chain_A.itp', 'topol_Protein.itp', 'posre_Protein_chain_A.itp', 'posre_Protein.itp']

    # Check if we have already created it.
    if os.path.isdir(os.path.join(topology_dir_path, file_names[-1])):
        return

    # Create the main directory.
    os.makedirs(topology_dir_path, exist_ok=True)

    # Copy the protein topology files.
    protein_dir_path = os.path.join(SCRIPT_DIR_PATH, 'p38', 'protein_amber')
    for file_name in file_names:
        shutil.copyfile(os.path.join(protein_dir_path, file_name),
                        os.path.join(topology_dir_path, file_name))


def _setup_phase(
        phase_subdir_path,  # e.g. "p38/calculations/lig_p38a_2g/setup/water"
        ligand_pdb_path,  # e.g., "p38/ligands_gaff2/lig_p38a_2g/mol_gmx.pdb"
        protein_dir_path,  # e.g., "p38/protein_amber"
        topology_file_path,  # e.g., "p38/calculations/lig_p38a_2g/topology/topol_water.top"
        mdp_file_path,
        box_distance, # e.g., 1.5 (nanometer)
        concentration,  # e.g., 0.15
        max_n_waters,  # e.g., 100000
):
    """Create the setup files for a single phase (water or protein).

    Return the total number of molecules for each compound, i.e. the [ molecules ]
    section in the top file, as a dictionary.

    """
    # Create directory where to store the setup for the two phases of the calculation.
    os.makedirs(phase_subdir_path, exist_ok=True)

    # Place the ligand (and the protein) in a box.
    if 'water' in phase_subdir_path:
        editconf(
            input_file_path=ligand_pdb_path,
            output_file_path=os.path.join(phase_subdir_path, 'box.pdb'),
            box_type='cubic',
            distance=box_distance,
            log_file_name='box.log'
        )

        solvent_group_idx = 4
    else:
        # Merge the protein with the ligand and the crystallographic water.
        concatenate_pdbs(
            os.path.join(phase_subdir_path, 'protein_ligand.pdb'),
            os.path.join(protein_dir_path, 'protein.pdb'),
            ligand_pdb_path,
            os.path.join(protein_dir_path, 'water.pdb')
        )
        editconf(
            input_file_path=os.path.join(phase_subdir_path, 'protein_ligand.pdb'),
            output_file_path=os.path.join(phase_subdir_path, 'box.pdb'),
            box_type='cubic',
            distance=box_distance,
            log_file_name='box.log'
        )

        solvent_group_idx = 15

    # Solvate.
    solvate(
        input_file_path=os.path.join(phase_subdir_path, 'box.pdb'),
        solvent='spc216.gro',
        output_file_path=os.path.join(phase_subdir_path, 'water.pdb'),
        topology_file_path=topology_file_path,
        max_n_waters=max_n_waters,
        log_file_name='water.log'
    )

    # Add ions. This requires creating a temporary tpr file with grompp.
    grompp(
        structure_file_path=os.path.join(phase_subdir_path, 'water.pdb'),
        mdp_file_path=mdp_file_path,
        topology_file_path=topology_file_path,
        output_trp_file_path=os.path.join(phase_subdir_path, 'water.tpr'),
        maxwarn=2,
        log_file_name='ions.log'
    )
    genion(
        tpr_file_path=os.path.join(phase_subdir_path, 'water.tpr'),
        topology_file_path=topology_file_path,
        output_structure_file_path=os.path.join(phase_subdir_path, 'ions.pdb'),
        positive_ion_name='NaJ',
        negative_ion_name='ClJ',
        concentration=concentration,
        neutralize=True,
        solvent_group_idx=solvent_group_idx,
        log_file_name='ions.log'
    )

    # Parse the final topology file.
    with open(topology_file_path, 'r') as f:
        lines = f.readlines()

    # Skip until the [ molecules ] section.
    for line_idx, line in enumerate(lines):
        if line.strip().startswith('[ molecules ]'):
            first_line_idx = line_idx + 2
            break

    # Parse molecules.
    molecules = {}
    for line in lines[first_line_idx:]:
        line = line.strip().split()
        if len(line) == 2:
            mol_name, n_mols = line
            try:
                molecules[mol_name] += int(n_mols)
            except KeyError:
                molecules[mol_name] = int(n_mols)
    return molecules


def setup_system(system_dir_path):
    """Setup the GROMACS input files for an endpoint or an edge of the relative alchemical binding calculation.

    Whether an endpoint or an edge is setup depends on the name of the ``system_dir_path``
    folder. For example, if it is ``*/edge_p38a_2g_p38a_2f``, an edge is set up.
    If it is ``*/lig_p38a_2g``, an endpoint calculation is set up.

    This creates 2 subfolders in ``system_dir_path``:

    - A ``TOPOLOGY_SUBDIR_NAME`` directory including all the topology files of
      the protein (from ``p38/protein_amber``), and the water-phase topology
      (copied from the ``topol_shared`` directory).
    - A ``SETUP_SUBDIR_NAME`` with the subfolders ``(stateA_)water`` and
      ``(stateA_)protein`` containing the solvated structures. The ``stateA_``
      prefix is added only when setting up an edge.

    These files are used as input for the other calculations.

    Parameters
    ----------
    system_dir_path : str
        The path where to save the setup files for the edge
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f', '*/lig_p38a_2g').

    """
    # Paths to various directories.
    system_setup_dir_path = os.path.join(system_dir_path, SETUP_SUBDIR_NAME)
    topology_dir_path = os.path.join(system_dir_path, TOPOLOGY_SUBDIR_NAME)
    main_dir_path = os.path.dirname(os.path.dirname(system_dir_path))  # e.g., "p38/".
    protein_dir_path = os.path.join(main_dir_path, 'protein_amber')

    system_name = os.path.basename(os.path.normpath(system_dir_path))  # e.g., "edge_p38a_2g_p38a_2f" or "lig_p38a_2g".
    protein_name = system_name.split('_')[1]
    is_edge = system_name.startswith('edge_')
    if is_edge:
        ligand_dir_path = os.path.join(main_dir_path, 'transformations_gaff2', system_name)
        ligand_itp_path = os.path.join(ligand_dir_path, 'merged.itp')
        ligand_pdb_path = os.path.join(ligand_dir_path, 'mergedA.pdb')
        mdp_path = os.path.join('mdp', 'em_l0.mdp')
        prefix_subdir = 'stateA_'
    else:  # endpoint
        ligand_dir_path = os.path.join(main_dir_path, 'ligands_gaff2', system_name)
        ligand_itp_path = os.path.join(ligand_dir_path, 'MOL.itp')
        ligand_pdb_path = os.path.join(ligand_dir_path, 'mol_gmx.pdb')
        mdp_path = os.path.join('mdp', 'em.mdp')
        prefix_subdir = ''

    # Create a temporary directory with the topology files since
    # these will be modified by solvate and genion.
    _create_topology_directory(topology_dir_path)
    shutil.copyfile(os.path.join(ligand_dir_path, 'ffMOL.itp'), os.path.join(topology_dir_path, 'ffMOL.itp'))
    # Both topol_water.top and topol_amber.top expect a merged.itp file.
    shutil.copyfile(ligand_itp_path, os.path.join(topology_dir_path, 'merged.itp'))

    # Setup!
    for phase_name, top_file_name in zip(
            ['water', 'protein'],
            ['topol_water.top', 'topol_amber.top']
    ):
        phase_subdir_path = os.path.join(system_setup_dir_path, prefix_subdir + phase_name)
        target_n_solvent_mols = N_SOLVENT_MOLS[protein_name][phase_name]
        target_tot_n_solvent_mols = sum([n for n in target_n_solvent_mols.values()])

        # Where to find the main top file to copy in topology/.
        if phase_name == 'water':
            src_top_dir_path = os.path.join(SCRIPT_DIR_PATH, 'topol_shared')
            max_n_waters = target_tot_n_solvent_mols
        else:
            src_top_dir_path = protein_dir_path
            # Do not re-add crystallographic waters
            max_n_waters = target_tot_n_solvent_mols - N_SOLVENT_MOLS[protein_name]['n_crystallographic_waters']

        # Keep trying larger and larger boxes until we get the right number of solvent molecules.
        max_n_attempts = 10
        box_distance = 1.5
        concentration = 0.15
        for attempt_idx in range(max_n_attempts):
            # Copy top file (to be modified).
            shutil.copyfile(os.path.join(src_top_dir_path, top_file_name),
                            os.path.join(topology_dir_path, top_file_name))

            # Create a box.
            molecules = _setup_phase(
                phase_subdir_path=phase_subdir_path,
                ligand_pdb_path=ligand_pdb_path,
                protein_dir_path=protein_dir_path,
                topology_file_path=os.path.join(topology_dir_path, top_file_name),
                mdp_file_path=mdp_path,
                box_distance=box_distance,  # nanometer
                concentration=concentration,
                max_n_waters=max_n_waters,
            )

            # We don't care about keeping the number of solvent molecules
            # constant for standard alchemical calculations.
            if is_edge:
                break

            # Check if we got the correct number of solvent atoms.
            success = True
            tot_n_solvent_mols = 0
            for mol_name, n_mols in target_n_solvent_mols.items():
                success &= molecules[mol_name] == n_mols
                tot_n_solvent_mols += molecules[mol_name]
            if success:
                break

            # If we don't have enough solvent molecules, increase the box. Otherwise
            # it's the proportion between waters and ions that is incorrect so we play
            # with the ion concentration.
            assert tot_n_solvent_mols <= target_tot_n_solvent_mols
            if tot_n_solvent_mols < target_tot_n_solvent_mols:
                # Roughly, the number of solvent molecules (especially in water)
                # should go with the cube of the distance.
                side3 = (box_distance * 2)**3
                new_side3 = side3 / tot_n_solvent_mols * target_tot_n_solvent_mols
                box_distance = max(box_distance+0.002, new_side3**(1/3) / 2)
            elif molecules['SOL'] > target_n_solvent_mols['SOL']:
                # Increase ion concentration.
                concentration += 0.002
            else:
                # Decrease ion concentration.
                concentration -= 0.002

            # Clean up directory and retry with larger box.
            shutil.rmtree(phase_subdir_path)
            for file_path in glob.glob(os.path.join(topology_dir_path, '*' + top_file_name + '*')):
                os.remove(file_path)
            print('Attempt', attempt_idx+1, 'failed for', phase_subdir_path,
                  f'({molecules} solvent molecules instead of {target_n_solvent_mols}). '
                  f'Retrying with box distance {box_distance} and concentration {concentration}')
        else:
            raise RuntimeError('Failed ' + str(max_n_attempts) + ' for ' + phase_subdir_path)


def _iter_grompp_state_kwargs(
        mdp_prefix,  # e.g., "em" or "eq_nvt
        out_dir_path,  # e.g., "path/to/edge_p38a_2g_p38a_2f/min" or "path/to/lig_p38a_2g/min"
        in_dir_path,
        in_structure_file_name,
):
    """Run GROMPP to create the input files."""
    system_dir_path = os.path.dirname(out_dir_path)
    topology_dir_path = os.path.join(system_dir_path, TOPOLOGY_SUBDIR_NAME)

    # Configure edge or endpoint.
    system_name = os.path.basename(os.path.normpath(system_dir_path))
    is_edge = system_name.startswith('edge_')
    if is_edge:
        prefixes = ['stateA_', 'stateB_']
        mdp_file_names = [mdp_prefix+'_l0.mdp', mdp_prefix+'_l1.mdp']
        setup_subdir_prefix = 'stateA_'
    else:  # endpoint
        prefixes = ['']
        mdp_file_names = [mdp_prefix+'.mdp']
        setup_subdir_prefix = ''

    # Iterate over phases
    for prefix, mdp_file_name in zip(prefixes, mdp_file_names):
        for suffix, top_file_name in zip(
                ['water', 'protein'],
                ['topol_water.top', 'topol_amber.top']
        ):
            out_subdir_name = prefix + suffix
            setup_subdir_name = setup_subdir_prefix + suffix

            # Create output directory.
            os.makedirs(os.path.join(out_dir_path, out_subdir_name), exist_ok=True)

            # We performed a restrained minimization only for the protein.
            grompp_kwargs = dict(
                structure_file_path=os.path.join(in_dir_path, setup_subdir_name, in_structure_file_name),
                mdp_file_path=os.path.join('mdp', mdp_file_name),
                topology_file_path=os.path.join(topology_dir_path, top_file_name),
                output_trp_file_path=os.path.join(out_dir_path, out_subdir_name, mdp_prefix+'.tpr'),
                maxwarn=1,
                log_file_name=mdp_prefix+'.log'
            )

            yield grompp_kwargs


def create_min_input_files(system_dir_path):
    """Create the folder structure and the tpr files used for minimization.

    Whether an endpoint or an edge is setup depends on the name of the ``system_dir_path``
    folder. For example, if it is ``*/edge_p38a_2g_p38a_2f``, an edge is set up.
    If it is ``*/lig_p38a_2g``, an endpoint calculation is set up.

    This function creates a ``MIN_SUBDIR_NAME`` inside ``system_dir_path`` with one
    subfolder for each phase of the calculation. If an endpoint, it creates 2 subfolders:
    ``protein`` and ``water``. If an edge, it creates 4 subfolders: ``stateA_protein``,
    ``stateA_water``, ``stateB_protein``, ``stateB_water``.

    In each subfolder, the ``.tpr`` file necessary to run the minimization is
    created starting from the solvated structures in ``SETUP_SUBDIR_NAME``.
    For the protein phase, the minimization is restrained.

    This can be run with ``gmx_mpi mdrun -s em.tpr``. A template script for the
    SLURM submission can be found in ``slurm_templates/``.

    Parameters
    ----------
    system_dir_path : str
        The path where to save the input files
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f', '*/lig_p38a_2g').

    """
    for grompp_kwargs in _iter_grompp_state_kwargs(
        mdp_prefix='em',
        out_dir_path=os.path.join(system_dir_path, MIN_SUBDIR_NAME),
        in_dir_path=os.path.join(system_dir_path, SETUP_SUBDIR_NAME),
        in_structure_file_name='ions.pdb',
    ):
        # The protein minimization is performed with positional restraints.
        if 'protein' in grompp_kwargs['output_trp_file_path']:
            grompp_kwargs['restraint_positions_file_path'] = grompp_kwargs['structure_file_path']
        grompp(**grompp_kwargs)


def create_eq_nvt_input_files(system_dir_path):
    """Create the folder structure and the tpr files used for the initial NVT equilibration.

    Whether an endpoint or an edge is setup depends on the name of the ``system_dir_path``
    folder. For example, if it is ``*/edge_p38a_2g_p38a_2f``, an edge is set up.
    If it is ``*/lig_p38a_2g``, an endpoint calculation is set up.

    This function creates a ``EQ_NVT_SUBDIR_NAME`` inside ``system_dir_path`` with one
    subfolder for each phase of the calculation. If an endpoint, it creates 2 subfolders:
    ``protein`` and ``water``. If an edge, it creates 4 subfolders: ``stateA_protein``,
    ``stateA_water``, ``stateB_protein``, ``stateB_water``.

    In each subfolder, the ``.tpr`` file necessary to run the NVT equilibration is
    created starting from the minimized structures in ``MIN_SUBDIR_NAME``.

    This can be run with ``gmx_mpi mdrun -s eq_nvt.tpr``. A template script for the
    SLURM submission can be found in ``slurm_templates/``.

    Parameters
    ----------
    system_dir_path : str
        The path where to save the input files
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f', '*/lig_p38a_2g').

    """
    for grompp_kwargs in _iter_grompp_state_kwargs(
        mdp_prefix='eq_nvt',
        out_dir_path=os.path.join(system_dir_path, EQ_NVT_SUBDIR_NAME),
        in_dir_path=os.path.join(system_dir_path, MIN_SUBDIR_NAME),
        in_structure_file_name='emout.gro',
    ):
        grompp(**grompp_kwargs)


def create_eq_input_files(system_dir_path):
    """Create the folder structure and the tpr files used for the equilibrium phase.

    Whether an endpoint or an edge is setup depends on the name of the ``system_dir_path``
    folder. For example, if it is ``*/edge_p38a_2g_p38a_2f``, an edge is set up.
    If it is ``*/lig_p38a_2g``, an endpoint calculation is set up.

    This function creates a ``EQ_SUBDIR_NAME`` inside ``system_dir_path`` with one
    subfolder for each phase of the calculation. If an endpoint, it creates 2 subfolders:
    ``protein`` and ``water``. If an edge, it creates 4 subfolders: ``stateA_protein``,
    ``stateA_water``, ``stateB_protein``, ``stateB_water``.

    In each subfolder, it creates ``N_REPEATS`` subdirectories called ``repeat-X``
    holding the ``.tpr`` file necessary to run the NPT equilibrium phase starting
    from the equilibrated structure in ``EQ_NVT_SUBDIR_NAME``.

    Parameters
    ----------
    system_dir_path : str
        The path where to save the input files
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f', '*/lig_p38a_2g').

    """
    for grompp_kwargs in _iter_grompp_state_kwargs(
        mdp_prefix='eq',
        out_dir_path=os.path.join(system_dir_path, EQ_SUBDIR_NAME),
        in_dir_path=os.path.join(system_dir_path, EQ_NVT_SUBDIR_NAME),
        in_structure_file_name='eqnvtout.gro',
    ):
        # e.g., system_dir_path/eq/protein
        out_subdir_path = os.path.dirname(grompp_kwargs['output_trp_file_path'])

        # Initialize files for all repeats.
        for repeat_idx in range(N_REPEATS):
            # Create repeat subdirectory.
            repeat_dir_path = os.path.join(out_subdir_path, 'repeat-'+str(repeat_idx))
            os.makedirs(repeat_dir_path, exist_ok=True)

            # Save a separate tpr for each repeat since the random seed is set in the tpr file.
            grompp_kwargs['output_trp_file_path'] = os.path.join(repeat_dir_path, 'eq.tpr')
            grompp(**grompp_kwargs)


def create_ti_input_files(edge_dir_path):
    """Create the folder structure and the tpr files used for the nonequilibrium switching.

    This function, first runs gmx trjconv to extract the starting configurations
    from the equilibrium simulation. These are saved in individual ``.gro`` files
    inside, e.g., ``EQ_SUBDIR_NAME/stateA_protein/repeat-X/frames/frameY.gro``
    (where X and Y are the repeat and frame indices respectively).

    Then a ``TI_SUBDIR_NAME`` is created inside ``edge_dir_path``, and the ``.tpr``
    file used to generate the nonequilibrium trajectory is generated inside, e.g.,
    ``TI_SUBDIR_NAME/stateA_protein/repeat-X/frameY/`` using the ``frameY.gro``
    starting structure.

    The TPR file is used to start several replicates of the equilibrium phase with
    ``sbatch_ti()``.

    Parameters
    ----------
    edge_dir_path : str
        The path where to save the input files for the edge
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f').

    """
    # Save the results of the nonequilibrium switching in folder "ti".
    topology_dir_path = os.path.join(edge_dir_path, TOPOLOGY_SUBDIR_NAME)
    edge_eq_dir_path = os.path.join(edge_dir_path, EQ_SUBDIR_NAME)
    edge_ti_dir_path = os.path.join(edge_dir_path, TI_SUBDIR_NAME)

    for prefix, mdp_file_name in zip(
            ['stateA', 'stateB'],
            ['ti_l0_gmx2018.mdp', 'ti_l1_gmx2018.mdp']
    ):
        for suffix, top_file_name in zip(
                ['_water', '_protein'],
                ['topol_water.top', 'topol_amber.top']
        ):
            phase_subdir_name = prefix + suffix

            # First we need to extract the equilibrium structures for all repeats.
            # TODO: FIX ME - THIS IS FOR THE OLD NUMBER OF REPEATS AND SUBSAMPLING INTERVAL
            for eq_repeat_dir_path in glob.glob(os.path.join(edge_eq_dir_path, phase_subdir_name, 'repeat-*')):
                # Create a "frames" subfolder to store all the separate frames.
                eq_repeat_frames_dir_path = os.path.join(eq_repeat_dir_path, 'frames')
                os.makedirs(eq_repeat_frames_dir_path, exist_ok=True)

                # Run trjconv.
                trjconv(
                    input_traj_file_path=os.path.join(eq_repeat_dir_path, 'traj_comp.xtc'),
                    tpr_file_path=os.path.join(edge_eq_dir_path, phase_subdir_name, 'eq.tpr'),
                    output_structure_file_path=os.path.join(eq_repeat_frames_dir_path, 'frame.gro'),
                    first_frame_time=2000,  # Take first frame after 2 ns.
                    # frame_step=1,  # Take every frame in the trajectory. (this is for the 6ns simulation)
                    frame_step=200,  # Take every frame in the trajectory. (this is for the 102ns simulation)
                    pbc_treatment='mol',
                    unit_cell_representation='compact',
                    separate_frames=True,
                    selected_group_idx=0,  # Extract the entire system (group 0).
                    log_file_name='ti.log',
                )

                # Determine the corresponding directory name for the nonequilibrium switching results.
                repeat_name = os.path.basename(os.path.normpath(eq_repeat_dir_path))
                ti_repeat_dir_path = os.path.join(edge_ti_dir_path, phase_subdir_name, repeat_name)

                # Now we need to create one ".tpr" GROMACS input for each extracted equilibrium structure.
                for eq_frame_file_path in glob.glob(os.path.join(eq_repeat_frames_dir_path, 'frame*.gro')):
                    # Create a subfolder to store the results of the nonequilibrium
                    # switching starting from this particular frame.
                    frame_name = os.path.splitext(os.path.basename(eq_frame_file_path))[0]
                    ti_frame_dir_path = os.path.join(ti_repeat_dir_path, frame_name)
                    os.makedirs(ti_frame_dir_path, exist_ok=True)

                    # Run grompp.
                    grompp(
                        structure_file_path=eq_frame_file_path,
                        mdp_file_path=os.path.join('mdp', mdp_file_name),
                        topology_file_path=os.path.join(topology_dir_path, top_file_name),
                        output_trp_file_path=os.path.join(ti_frame_dir_path, 'ti.tpr'),
                        maxwarn=1,
                        log_file_name='ti.log'
                    )


# =============================================================================
# EXECUTE sbatch COMMAND ON CLUSTER
# =============================================================================

def _run_sbatch(sbatch_script_file_path, sbatch_options=None, log_file_name=None):
    """Run the sbatch command.

    The function cds into the directory where the slurm script is located
    before invoking sbatch.

    Parameters
    ----------
    sbatch_script_file_path : str
        The path to the slurm bash script.
    sbatch_options : Dict
        A dictionary where the keys are the sbatch options (including
        the dash characters) and the values are their values. All values
        are converted to strings inside the function.
    log_file_name : str, optional
        If provided, the output and stderr are saved in a file with this
        name in the working directory.

    """
    # Handle mutable default arguments.
    if sbatch_options is None:
        sbatch_options = {}

    # Obtain the working directory.
    work_dir_path, sbatch_script_file_name = os.path.split(sbatch_script_file_path)

    # Build the command.
    cmd = ['sbatch']
    for opt, value in sbatch_options.items():
        cmd.extend([opt, str(value)])
    cmd.append(sbatch_script_file_name)

    # Run.
    run_command(
        cmd,
        work_dir_path=work_dir_path,
        log_file_name=log_file_name
    )


def _iter_sbatch_states(simulation_dir_path, sbatch_script_name):
    """Shared logic to launch simulations.

    Parameters
    ----------
    simulation_dir_path : str
        E.g., 'p38/calculations/edge_p38a_2g_p38a_2f/min', '*/lig_p38a_2g/min'

    """
    # Path to various directories.
    system_dir_path = os.path.dirname(simulation_dir_path)
    slurm_template_file_path = os.path.join(SCRIPT_DIR_PATH, SLURM_TEMPLATE_DIR_NAME, sbatch_script_name)

    # Configure edge or endpoint.
    system_name = os.path.basename(os.path.normpath(system_dir_path))
    is_edge = system_name.startswith('edge_')
    if is_edge:
        state_prefixes = ['stateA_', 'stateB_']
    else:
        state_prefixes = ['']

    # Run all phases.
    for state in state_prefixes:
        for phase in ['protein', 'water']:
            phase_dir_path = os.path.join(simulation_dir_path, state+phase)
            slurm_script_file_path = os.path.join(phase_dir_path, sbatch_script_name)

            # Copy sbatch script to output folders.
            shutil.copyfile(slurm_template_file_path, slurm_script_file_path)

            if phase == 'water':
                sbatch_options = {'--export': 'ALL', **SBATCH_WATER_OPTS}
            else:
                sbatch_options = {'--export': 'ALL', **SBATCH_PROTEIN_OPTS}

            yield slurm_script_file_path, sbatch_options


def sbatch_min(system_dir_path):
    """Run the minimization for all phases.

    This copies the 'em-slurm.sh' SLURM script from the ``slurm_templates/``
    directory and invoke ``sbatch`` through the command line to start the
    calculations for all phases.

    Parameters
    ----------
    system_dir_path : str
        The path where to save the input files for the syste
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f', '*/lig_p38a_2g').

    """
    for sbatch_script_file_path, sbatch_options in _iter_sbatch_states(
        simulation_dir_path=os.path.join(system_dir_path, MIN_SUBDIR_NAME),
        sbatch_script_name='em-slurm.sh',
    ):
        _run_sbatch(sbatch_script_file_path, sbatch_options)


def sbatch_eq_nvt(system_dir_path):
    """Run the NVT equilibration for all phases.

    This copies the 'eq_nvt-slurm.sh' SLURM script from the ``slurm_templates/``
    directory and invoke ``sbatch`` through the command line to start the
    calculations for all phases.

    Parameters
    ----------
    system_dir_path : str
        The path where to save the input files for the syste
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f', '*/lig_p38a_2g').

    """
    for sbatch_script_file_path, sbatch_options in _iter_sbatch_states(
        simulation_dir_path=os.path.join(system_dir_path, EQ_NVT_SUBDIR_NAME),
        sbatch_script_name='eq_nvt-slurm.sh',
    ):
        _run_sbatch(sbatch_script_file_path, sbatch_options)


def sbatch_eq(system_dir_path):
    """Create a copy of the SLURM script that runs the equilibrium phase and execute sbatch for all repeats.

    This copies the 'eq-slurm.sh' SLURM script from the ``slurm_templates/``
    directory and invoke ``sbatch`` through the command line to start all the
    ``N_REPEAT`` repeat equilibrium calculations.

    Parameters
    ----------
    system_dir_path : str
        The path where to save the input files
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f', '*/lig_p38a_2g').

    """
    for sbatch_eq_script_file_path, sbatch_options in _iter_sbatch_states(
        simulation_dir_path=os.path.join(system_dir_path, EQ_SUBDIR_NAME),
        sbatch_script_name='eq-slurm.sh',
    ):
        for repeat_idx in range(N_REPEATS):
            # The sbatch file supports specifying the repeat subdirectory
            # through an environment variable so that we don't need to
            # copy the script in each repeat subdirectory.
            repeat_dir_name = 'repeat-' + str(repeat_idx)
            sbatch_options['--export'] += ',REPEATDIR=' + str(repeat_dir_name)

            # Start the job.
            _run_sbatch(sbatch_eq_script_file_path, sbatch_options)


def sbatch_ti(edge_dir_path):
    """Create a copy of the SLURM script that runs the nonequilibrium switching and execute sbatch for all repeats.

    This copies the 'ti-slurm.sh' SLURM script from the ``slurm_templates/``
    directory into, e.g., ``TI_SUBDIR_NAME/stateA_protein``. Then it invokes
    ``sbatch`` to start the nonequilibrium trajectories for all repeats and
    starting configuration.

    Parameters
    ----------
    edge_dir_path : str
        The path where to save the input files for the edge
        (e.g., 'p38/calculations/edge_p38a_2g_p38a_2f').

    """
    for sbatch_ti_script_file_path, sbatch_options in _iter_sbatch_states(
        simulation_dir_path=os.path.join(edge_dir_path, TI_SUBDIR_NAME),
        sbatch_script_name='ti-slurm.sh',
    ):
        phase_dir_path = os.path.dirname(sbatch_ti_script_file_path)

        # Get the repeat directories. Order them so that we can
        # match job arrays with the nonequilibrium switching.
        ti_repeat_dir_paths = sorted(glob.glob(os.path.join(phase_dir_path, 'repeat-*')))
        for ti_repeat_dir_path in ti_repeat_dir_paths:
            repeat_dir_name = os.path.basename(os.path.normpath(ti_repeat_dir_path))

            # Obtain all the starting frames directories and order them.
            ti_repeat_frame_dir_paths = glob.glob(os.path.join(ti_repeat_dir_path, 'frame*'))
            ti_repeat_frame_dir_paths.sort(key=lambda x: int(os.path.basename(os.path.normpath(x))[5:]))

            for ti_repeat_frame_dir_path in ti_repeat_frame_dir_paths:
                frame_dir_name = os.path.basename(os.path.normpath(ti_repeat_frame_dir_path))

                # The batch file supports specifying the repeat/frame subdirectory
                # through an environment variable so that we don't need to
                # copy the script in each repeat subdirectory.
                sbatch_options['--export'] += ',REPEATDIR={},FRAMEDIR={}'.format(repeat_dir_name, frame_dir_name)

                # Start the job.
                _run_sbatch(sbatch_ti_script_file_path, sbatch_options)


# =============================================================================
# MAIN
# =============================================================================

_setup_dispatch_table = {
    'system': setup_system,
    'min': create_min_input_files,
    'eqnvt': create_eq_nvt_input_files,
    'eq': create_eq_input_files,
    'ti': create_ti_input_files,
}

_sbatch_dispatch_table = {
    'min': sbatch_min,
    'eqnvt': sbatch_eq_nvt,
    'eq': sbatch_eq,
    'ti': sbatch_ti,
}


def main(program_name, system_dir_name, phase='all'):
    """Execute one of the following programs: setup, min, eq, switch."""
    system_dir_path = os.path.join(SCRIPT_DIR_PATH, 'p38', 'calculations', system_dir_name)

    # Setup input files.
    if program_name == 'setup':
        _setup_dispatch_table[phase](system_dir_path=system_dir_path)
    elif program_name == 'sbatch':
        _sbatch_dispatch_table[phase](system_dir_path=system_dir_path)


if __name__ == '__main__':
    main(*sys.argv[1:])
