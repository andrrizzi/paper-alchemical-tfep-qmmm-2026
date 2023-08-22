#!/bin/bash -x

#SBATCH --time=0-04:00:00

#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=4
#SBATCH --nodes=1

#SBATCH --job-name=ti
#SBATCH --output=ti.%j.out

#SBATCH --account=trp2020


# Load gromacs.
source /p/usersoftware/ias-5/MODULES/JURECA-DC/gromacs-2019.4+plumed-2.5.6.sh


# The REPEATDIR and FRAMEDIR environment variables are used to determine for which
# repeat and frame the nonequilibrium switching should be started. You can use it with
# "sbatch --export=ALL,REPEATDIR='repeat-0',FRAMEDIR='frame0' ...".
date
cd ${REPEATDIR}/${FRAMEDIR}
srun gmx_mpi mdrun -s ti.tpr -c tiout.gro -v -ntomp ${SLURM_CPUS_PER_TASK}
date
