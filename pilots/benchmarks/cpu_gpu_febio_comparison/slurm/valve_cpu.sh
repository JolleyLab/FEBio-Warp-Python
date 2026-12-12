#!/bin/bash
# FEBio CPU baseline for the two mitral valve inputs of the FEBio-Warp GPU work
# (Parametric_Mitral, project 153; P2Prolapse_Mitral, file 3572), on a whole
# EPYC 9755 node. The inputs are run as published except for one line: the
# linear solver, added inside <solver>. One run at a time.
# Usage: sbatch valve_cpu.sh                       (defaults below)
#        RUNS="pm:mkl_dss:16 p2:mkl_dss:32" sbatch valve_cpu.sh
#SBATCH --job-name=febio-valve-cpu
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=valve_cpu_%j.log
set -uo pipefail
R=$HOME/febio_bench
export LD_LIBRARY_PATH=$R/mkl2024/lib:$R/febio-install/lib:${LD_LIBRARY_PATH:-}
FEBIO=$R/febio-install/bin/febio4
IN=$R/valves/inputs
declare -A FILE=([pm]=Parametric_Mitral.feb [p2]=mitral_p2prolapse.feb)
RUNS=${RUNS:-"pm:mkl_dss:64 pm:pardiso:64 p2:mkl_dss:64 p2:pardiso:64"}
O=$R/valves/results/$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
{ hostname; date; lscpu | grep 'Model name'; $FEBIO -v 2>&1 | head -3; } > $O/node.txt 2>&1
for run in $RUNS; do
  IFS=: read -r case solver T <<< "$run"
  W=$O/${case}_${solver}_t$T; mkdir -p $W; cd $W
  f=${FILE[$case]}
  # FEBio 4.13 refuses <laugon>PENALTY</laugon> on the contact potential of the
  # published P2Prolapse input; 0 is PENALTY's value and the potential does not
  # use it (FEBio-Warp docs/design/deviations.md, row 5b).
  sed -e "s|</solver>|\t<linear_solver type=\"$solver\"/>\n\t\t</solver>|" \
      -e "s|<laugon>PENALTY</laugon>|<laugon>0</laugon>|" $IN/$f > $f
  grep -n "linear_solver" $f > solver_line.txt
  echo "== $case $solver t$T $(date +%T)"
  OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T /usr/bin/time -v $FEBIO -i $f -silent -noconfig > stdout.txt 2> time.txt
  echo "   exit $?  $(grep -E 'Elapsed \(wall' time.txt | sed 's/.*: //') wall"
  L=${f%.feb}.log
  grep -E "N O R M A L|E R R O R" $L | tail -1 | sed 's/^/   /'
  grep -E "Total elapsed time|time in linear solver|model update|evaluating residual|evaluating stiffness|IO-time" $L | tail -6 | sed 's/^/   /'
  grep -E "Number of time steps completed|Total number of equilibrium iterations|Total number of right hand evaluations|Total number of stiffness reformations" $L | tail -4 | sed 's/^/   /'
done
echo VALVE_CPU_DONE
