#!/bin/bash -x

#SBATCH --time=0-02:00:00

#SBATCH --cpus-per-task=128
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1

#SBATCH --job-name=setup
#SBATCH --output=setup.%j.out

#SBATCH --account=trp2020


# Load gromacs.
source /p/usersoftware/ias-5/MODULES/JURECA-DC/gromacs-2020.4+plumed-2.6.2.sh

date

# Setup the calculations.
python run_alchemical_calculations.py setup system
#python run_alchemical_calculations.py setup min
#python run_alchemical_calculations.py setup eqnvt
#python run_alchemical_calculations.py setup eq
#python run_alchemical_calculations.py setup ti

# Run
#python run_alchemical_calculations.py sbatch eq
#python run_alchemical_calculations.py sbatch ti

# Analyze
#conda activate pmx
#cd p38/calculations/edge_p38a_2g_p38a_2f/analysis/water/repeat-0
#python ~/pmx/pmx/scripts/analyze_dhdl.py -fA ../../../ti/stateA_water/repeat-0/frame*/dhdl.xvg -fB ../../../ti/stateB_water/repeat-0/frame*/dhdl.xvg -t 298 > analysis.txt
#cd ../../protein/repeat-0
#python ~/pmx/pmx/scripts/analyze_dhdl.py -fA ../../../ti/stateA_protein/repeat-0/frame*/dhdl.xvg -fB ../../../ti/stateB_protein/repeat-0/frame*/dhdl.xvg -t 298 > analysis.txt
date
