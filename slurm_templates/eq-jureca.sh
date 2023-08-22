#!/bin/bash -x

#SBATCH --time=1-00:00:00

#SBATCH --cpus-per-task=32
#SBATCH --ntasks-per-node=4
#SBATCH --nodes=1

#SBATCH --job-name=eq
#SBATCH --output=eq.%j.out

#SBATCH --account=trp2020


# Load gromacs.
source /p/usersoftware/ias-5/MODULES/JURECA-DC/gromacs-2019.4+plumed-2.5.6.sh


# The REPEATDIR environment variable can be used to implement repeats.
# You can use it with "sbatch --export=ALL,REPEATDIR='repeat-0' ...".
# If REPEATDIR is not specified, use the current directory.
if [ -z "${REPEATDIR}" ]; then
    TRPDIR=""
    REPEATDIR="./"
else
    TRPDIR="../"
fi

# Run gromacs in the repeat directory.
date
cd ${REPEATDIR}
srun gmx_mpi mdrun -s ${TRPDIR}eq.tpr -c eqout.gro -cpi state -v -ntomp ${SLURM_CPUS_PER_TASK}
date
