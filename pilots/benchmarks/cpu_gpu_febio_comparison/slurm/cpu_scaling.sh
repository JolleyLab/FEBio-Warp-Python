#!/bin/bash
# FEBio CPU thread scaling on a whole general-cpu node (EPYC 9755 by default).
# Usage: sbatch cpu_scaling.sh            (threads: 4 8 16 32 64 128)
#        THREADS="8 16 32" sbatch cpu_scaling.sh
#SBATCH --job-name=febio-cpu-scaling
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=cpu_scaling_%j.log
set -euo pipefail
R=$HOME/febio_bench
export LD_LIBRARY_PATH=$R/mkl2024/lib:$R/febio-install/lib:${LD_LIBRARY_PATH:-}
FEBIO=$R/febio-install/bin/febio4
PY=$R/toolenv/bin/python
B=$R/scripts/febio_cube.py
THREADS=${THREADS:-"4 8 16 32 64 128"}
O=$R/results/cpu_scaling_$(hostname -s)_${SLURM_JOB_ID:-manual}; mkdir -p $O
{ hostname; date; lscpu | grep -E 'Model name|^CPU\(s\)|Socket|NUMA node\(s\)'; free -g | head -2
  scontrol show node $(hostname -s) | grep -E 'AllocTRES|CfgTRES'; } > $O/node.txt
export OMP_PROC_BIND=close OMP_PLACES=cores
for T in $THREADS; do
  for P in double single; do
    $PY $B --sizes 64 --threads $T --repeats 2 --linear-solver mkl_dss --solver-param precision=$P \
      --material neo-Hookean --plot-output --febio $FEBIO --workdir $O/lin_${P}_t$T --output $O/lin_${P}_t$T.json
  done
  $PY $B --sizes 48 --threads $T --repeats 1 --newton --steps 10 --stretch 0.5 --qn BFGS \
    --linear-solver mkl_dss --solver-param precision=double --material neo-Hookean --plot-output \
    --febio $FEBIO --workdir $O/nl_bfgs_double_t$T --output $O/nl_bfgs_double_t$T.json
done
echo CPU_SCALING_DONE
