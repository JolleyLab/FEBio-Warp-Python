#!/bin/bash
# FEBio-Warp (branch JeffWeissUT/mkl-host-solver prototype) on the CPU with
# MKL PARDISO: "mkl-sym" (FEBio's symmetric indefinite) and "mkl" (general),
# whole EPYC 9755 node, MKL threads = $THREADS (default 64, FEBio's best).
#SBATCH --job-name=warp-mkl2
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=warp_mkl2_%j.log
set -uo pipefail
R=$HOME/febio_bench; W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
I=$R/results/gpu_bench_zagreus
T=${THREADS:-64}
export MKL_NUM_THREADS=$T OMP_NUM_THREADS=$T FEBIO_WARP_CPU_THREADS=$T KMP_BLOCKTIME=0
O=$R/results/warp_mkl2_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
cd $W
{ hostname; lscpu | grep 'Model name'; git log -1 --format=%h; git status --short; } > $O/node.txt
$WPY tools/measure_newton.py $I/warp_bfgs_cube_32.feb cpu input mkl-sym --preset febio --stop 0.1 > /dev/null 2>&1  # warm-up
for M in mkl-sym; do
  for Q in bfgs newton; do
    for N in 32 48; do
      echo "== ${M}_${Q}_$N $(date +%T)"
      $WPY tools/measure_newton.py $I/warp_${Q}_cube_$N.feb cpu input $M --preset febio --timing \
        --save $O/${M}_${Q}_$N.npz 2> $O/${M}_${Q}_$N.err | tail -1 > $O/${M}_${Q}_$N.json
      cut -c1-300 $O/${M}_${Q}_$N.json
    done
  done
done
echo WARP_MKL_DONE
