#!/bin/bash
# Server-CPU nonlinear baseline: FEBio CPU (mkl_dss), BFGS and full Newton,
# double and single, on a whole EPYC 9755 node at its best thread count.
# Usage: sbatch cpu_nl.sh      (THREADS=64 by default; THREADS="64 128" for both)
#SBATCH --job-name=febio-cpu-nl
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=cpu_nl_%j.log
set -uo pipefail
R=$HOME/febio_bench
export LD_LIBRARY_PATH=$R/mkl2024/lib:$R/febio-install/lib:${LD_LIBRARY_PATH:-}
FEBIO=$R/febio-install/bin/febio4
PY=$R/toolenv/bin/python; B=$R/scripts/febio_cube.py
THREADS=${THREADS:-64}
NL_SIZES=${NL_SIZES:-"32 48"}
O=$R/results/cpu_nl_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
{ hostname; date; lscpu | grep 'Model name'; scontrol show node $(hostname -s) | grep -E 'CfgTRES|AllocTRES'; } > $O/node.txt
for T in $THREADS; do
  for QN in BFGS "full Newton"; do Q=$([ "$QN" = BFGS ] && echo bfgs || echo newton)
    for P in double single; do
      echo "== ${Q}_${P}_t$T $(date +%T)"
      $PY $B --sizes $NL_SIZES --threads $T --repeats 1 --newton --steps 10 --stretch 0.5 --qn "$QN" \
        --linear-solver mkl_dss --solver-param precision=$P --material neo-Hookean --plot-output \
        --febio $FEBIO --workdir $O/${Q}_${P}_t$T --output $O/${Q}_${P}_t$T.json 2>&1 | tail -2 | cut -c1-160
    done
  done
done
echo CPU_NL_DONE
