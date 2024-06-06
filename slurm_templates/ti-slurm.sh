#!/bin/bash -x

#SBATCH --time=0-04:00:00

#SBATCH --cpus-per-task=4  # THIS IS OVERWRITTEN BY THE OPTIONS IN run_ff_calculations.py
#SBATCH --ntasks-per-node=12  # THIS IS OVERWRITTEN BY THE OPTIONS IN run_ff_calculations.py
#SBATCH --nodes=1  # THIS IS OVERWRITTEN BY THE OPTIONS IN run_ff_calculations.py

#SBATCH --job-name=ti
#SBATCH --output=ti.%j.out

#SBATCH --account=mtfep2024


# Environment.
export OMP_PROC_BIND=true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}


# Load gromacs.
#source /p/usersoftware/ias-5/MODULES/JUWELS/mimic_15.03.2023+plumed-2.8.1.sh
source /p/usersoftware/ias-5/MODULES/JURECA-DC/mimic_06.05.2023.sh


# The REPEATDIR and FRAMEDIR environment variables are used to determine for which
# repeat and frame the nonequilibrium switching should be started. You can use it with
# "sbatch --export=ALL,REPEATDIR='repeat-0',FRAMEDIR='frame0' ...".
date
cd ${REPEATDIR}/${FRAMEDIR}
srun --cpu-bind=threads --distribution=block:block:fcyclic gmx_mpi_d mdrun -s ti.tpr -c tiout.gro -pin on -v -ntomp ${SLURM_CPUS_PER_TASK}
date
