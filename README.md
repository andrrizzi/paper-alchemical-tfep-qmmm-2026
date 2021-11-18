The input files to perform the alchemical calculation using the force fields were taken from ``pmx``. More precisely,
the ``mdp``, ``p38/protein_amber``, ``p38/transformation_gaff2``, and ``topol_shared/amber99sb-star-ildn-mut.ff`` directories
where copied from the ``pmx`` repository (at this repo commit: https://github.com/deGrootLab/pmx/tree/f53d851b74f94da92ff7b34b2d84896d1f2f6542).

The ``mdp`` files where modified only to include the directory ``topol_shared`` among those searched for forcefield
files and to log positions, energies, etc. with a different frequency. Moroever, ``mdp`` file of the equilibrium
simulation used to generate the starting configurations for the nonequilibrium switching trajectories (which here is
also used to train the normalizing flow) was modified as follows:
- The length of the simulation was extended from 6 ns to 102 ns.
- Constraints on bonds were removed since otherwise the reference distribution would not be accurate.
- The timestep was decreased from 2 fs to 0.5 fs (as consequence of no constraints on bonds).
