#!/bin/bash
# Parametric_Mitral with Steve's reworked contact potential (FEBio cuda branch
# 5a0c683a0, build_1217.sh) on a whole EPYC 9755 node, mkl_dss. Input: the
# published one with Steve's changes: tangent_scale 1, w_tol 0, R0_min 0.75,
# integration_rule 1 (higher-order). Steve reported 121 steps / 827 iterations.
# Usage: sbatch valve_steve_cpu.sh            (RUNS="64 64 8" by default: threads)
#SBATCH --job-name=febio-steve-cpu
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/home/weiss/febio_bench/valve_steve_cpu_%j.log
set -uo pipefail
R=$HOME/febio_bench
export LD_LIBRARY_PATH=$R/mkl2024/lib:$R/febio-install-1217/lib:${LD_LIBRARY_PATH:-}
FEBIO=$R/febio-install-1217/bin/febio4
IN=$R/valves/inputs/Parametric_Mitral.feb
RUNS=${RUNS:-"64 64 8"}
O=$R/valves/results/steve_cpu_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
{ hostname; date; lscpu | grep 'Model name'; git -C $R/FEBio-1217 log -1 --format="FEBio %h %ad %s" --date=short; } > $O/node.txt 2>&1
cat $O/node.txt
i=0
for T in $RUNS; do
  i=$((i+1)); W=$O/t${T}_r$i; mkdir -p $W; cd $W
  sed -e "s|</solver>|\t<linear_solver type=\"mkl_dss\"/>\n\t\t</solver>|" \
      -e "s|<tangent_scale>10</tangent_scale>|<tangent_scale>1</tangent_scale>|" \
      -e "s|<R0_min>0</R0_min>|<R0_min>0.75</R0_min>|" \
      -e "s|<w_tol>0.5</w_tol>|<w_tol>0</w_tol>\n\t\t\t<integration_rule>1</integration_rule>|" \
      $IN > Parametric_Mitral.feb
  diff $IN Parametric_Mitral.feb > edits.txt
  echo "== t$T run $i $(date +%T)"
  OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T /usr/bin/time -v $FEBIO -i Parametric_Mitral.feb -silent -noconfig > stdout.txt 2> time.txt
  echo "   exit $?  $(grep -E 'Elapsed \(wall' time.txt | sed 's/.*: //') wall"
  L=Parametric_Mitral.log
  grep -E "N O R M A L|E R R O R" $L | tail -1 | sed 's/^/   /'
  grep -E "Total elapsed time|time in linear solver|model update|evaluating residual|evaluating stiffness|IO-time" $L | tail -6 | sed 's/^/   /'
  grep -E "Number of time steps completed|Total number of equilibrium iterations|Total number of right hand evaluations|Total number of stiffness reformations" $L | tail -4 | sed 's/^/   /'
done
echo VALVE_STEVE_CPU_DONE
