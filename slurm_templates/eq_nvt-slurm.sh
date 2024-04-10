#!/bin/bash -x

#SBATCH --time=1-00:00:00

#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=4
#SBATCH --nodes=1

#SBATCH --job-name=eqnvt
#SBATCH --output=eqnvt.%j.out

#SBATCH --account=trp2020


# Load gromacs.
source /p/usersoftware/ias-5/MODULES/JURECA-DC/gromacs-2019.4+plumed-2.5.6.sh


# Run gromacs.
date
srun gmx_mpi mdrun -s eq_nvt.tpr -c eqnvtout.gro -v -ntomp ${SLURM_CPUS_PER_TASK}
date
