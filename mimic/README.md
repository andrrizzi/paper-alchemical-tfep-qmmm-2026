Input files for MiMiC that are used as template to perform the reweighting.
- ``stateA(B).mdp``: These are the same GROMACS input file as ``../mdp/eq_l0(1).mdp`` but with the ``mimic`` integrator
  and with ``tcoupl``, ``pcoupl`` and ``constraints`` switched off to enable the QM calculations. These can be used for
  all protein and ligands in the datasets.
- ``p38/edge_p38a_L1_p38a_L2/stateA(B)_protein(water)/``: Include the ``index.ndx`` and the CPMD input script ``cpmd.inp``
  used as templates to set up the MiMiC calculations. The files are specific to the edge, phase (i.e., protein or water),
  and state (i.e., A or B) because both these files include the list of the QM atoms for MiMiC (which excludes the dummy
  atoms) and the atom map from GROMACS to CPMD in ``cpmd.inp``.
