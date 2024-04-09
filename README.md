## Manifest
- ``run_ff_calculations.py``: Driver script to setup and launch the classical alchemical calculation using the pmx workflow and the endpoints calculation (without dummy atoms) for each ligand used as reference for computing the FF -> QM/MM free energy correction.
- ``run_ff_calculations.sh``: Example SLURM script to run the classical force field calculations.
- ``run_tfep.py``: Run the TFEP calculation to compute the FF -> QM/MM free energy correction.
- ``mdp/``: The GROMACS input files.
- ``mimic/``: The MiMiC input files for the QM/MM calculations.
- ``p38/``: Input files for the calculations involving the p38 ligands. The driver scripts also save the results of the calculations here.
- ``slurm_templates/``: SLURM scripts used by ``run_ff_calculations.py`` to launch the force field calculations.
- ``topol_shared/``: Shared force field parameters.

## Input files
The input files to perform the alchemical calculation using the force fields were taken from ``pmx``. More precisely,
the following directories:
- ``mdp/``
- ``p38/protein_amber/``
- ``p38/transformation_gaff2/``
- ``p38/ligands_gaff2/``
- ``topol_shared/amber99sb-star-ildn-mut.ff/``

where copied from the ``pmx`` repository (at this repo commit: https://github.com/deGrootLab/pmx/tree/f53d851b74f94da92ff7b34b2d84896d1f2f6542).

The ``mdp`` files where modified only to include the directory ``topol_shared`` among those searched for forcefield
files and to log positions, energies, etc. with a different frequency. Moreover, ``mdp`` file of the equilibrium
simulation used to generate the starting configurations for the nonequilibrium switching trajectories (which here is
also used to train the normalizing flow) was modified as follows:
- The length of the simulation was extended from 6 ns to 102 ns.
- Constraints on bonds were removed since otherwise the reference distribution would not be accurate.
- The timestep was decreased from 2 fs to 0.5 fs (as consequence of no constraints on bonds).
