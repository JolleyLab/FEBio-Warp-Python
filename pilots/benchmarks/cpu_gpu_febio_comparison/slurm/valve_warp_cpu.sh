#!/bin/bash
# FEBio-Warp on the CPU of a whole EPYC 9755 node: Parametric_Mitral (project 153),
# smooth contact (--preset febio_warp), the input's BFGS, linear solver "mkl"
# (general MKL PARDISO of branch JeffWeissUT/mkl-host-solver; the cuDSS baseline's
# rule: a new analysis when the pattern changes). Warp's CPU kernels run on one
# thread; PARDISO on $THREADS. --timing, to see where the time goes outside the
# solver: its wall time includes the waits of the measurement.
# Usage: sbatch valve_warp_cpu.sh     (THREADS=64 by default)
#SBATCH --job-name=valve-warp-cpu
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=valve_warp_cpu_%j.log
set -uo pipefail
R=$HOME/febio_bench; W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
IN=$R/valves/inputs/Parametric_Mitral.feb
T=${THREADS:-64}
export MKL_NUM_THREADS=$T OMP_NUM_THREADS=$T FEBIO_WARP_CPU_THREADS=$T KMP_BLOCKTIME=0
O=$R/valves/results/warpcpu_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
cd $W
{ hostname; date; lscpu | grep 'Model name'; git log -1 --format=%h; git status --short; } > $O/node.txt
echo "== warm-up $(date +%T)"
$WPY tools/measure_newton.py $IN cpu input mkl --preset febio_warp --stop 0.0003 > $O/warmup.json 2> $O/warmup.err
tail -c 400 $O/warmup.json; echo
echo "== smooth_mkl $(date +%T)"
/usr/bin/time -v $WPY tools/measure_newton.py $IN cpu input mkl --preset febio_warp --timing --log \
  --save $O/smooth_mkl.npz 2> $O/smooth_mkl.err | tail -1 > $O/smooth_mkl.json
cut -c1-600 $O/smooth_mkl.json; grep -E "Elapsed \(wall|Maximum resident" $O/smooth_mkl.err
echo VALVE_WARP_CPU_DONE
