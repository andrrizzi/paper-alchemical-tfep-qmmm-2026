# Load gromacs.
source /p/usersoftware/ias-5/MODULES/JURECA-DC/mimic_06.05.2023.sh
#source /p/usersoftware/ias-5/MODULES/JUWELS/mimic_15.03.2023+plumed-2.8.1.sh
deactivate
eval "$(conda shell.bash hook)"
source /p/project1/mtfep2024/arizzi/miniforge3/etc/profile.d/mamba.sh
mamba activate tfep


LIGANDS=(3fln 2j 2v 2g 2z 2l 3fly 2k 2aa 3flz 2u 2q 2n 2ee 3flq 2p 2x 2y 2f 3fmk 3fmh 2gg 2h 2o 2t 2ff 2c 2r 2i 3flw 2m 2e 2bb 2s)
DONE=(3fln 2j 2v 2g 2z 2l 3fly 2k 2f)
FROMMIN=(2n 2ee 3flq 2p 2x 2y 3fmk 3fmh 2gg 2h 2o 2t 2ff 2c 2r 2i 3flw 2m 2e 2bb 2s)
FROMEQ=()
INPROGRESS=(2aa 3flz)
LIGANDS=(2u 2q)

date

for lig in "${LIGANDS[@]}"; do
  SYSTEM_NAME=lig_p38a_${lig}
  echo ${SYSTEM_NAME}

  # Setup the calculations.
  #python run_ff_calculations.py setup ${SYSTEM_NAME} system

  # Minimization.
  #python run_ff_calculations.py setup ${SYSTEM_NAME} min
  #python run_ff_calculations.py sbatch ${SYSTEM_NAME} min

  # Equilibration NVT.
  #python run_ff_calculations.py setup ${SYSTEM_NAME} eqnvt
  #python run_ff_calculations.py sbatch ${SYSTEM_NAME} eqnvt

  # Equilibrium NPT.
  python run_ff_calculations.py setup ${SYSTEM_NAME} eq
  python run_ff_calculations.py sbatch ${SYSTEM_NAME} eq

  # Nonequilibrium switching.
  #python run_ff_calculations.py setup ${SYSTEM_NAME} ti
  #python run_ff_calculations.py sbatch ${SYSTEM_NAME} ti

done

# Analyze
#conda activate pmx
#cd p38/calculations/edge_p38a_2g_p38a_2f/analysis/water/repeat-0
#python ~/pmx/pmx/scripts/analyze_dhdl.py -fA ../../../ti/stateA_water/repeat-0/frame*/dhdl.xvg -fB ../../../ti/stateB_water/repeat-0/frame*/dhdl.xvg -t 298 > analysis.txt
#cd ../../protein/repeat-0
#python ~/pmx/pmx/scripts/analyze_dhdl.py -fA ../../../ti/stateA_protein/repeat-0/frame*/dhdl.xvg -fB ../../../ti/stateB_protein/repeat-0/frame*/dhdl.xvg -t 298 > analysis.txt

date
