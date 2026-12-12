#!/bin/bash
# FEBio-Warp main on the CPU (device cpu, linear solver "sparse" = SciPy SuperLU,
# single-threaded). Full runs at 32^3; first load step only at 48^3 (--stop 0.1).
#SBATCH --job-name=warp-cpu
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --output=warp_cpu_%j.log
set -uo pipefail
R=$HOME/febio_bench; W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
I=$R/results/gpu_bench_zagreus          # stripped inputs made by gpu_bench.sh
O=$R/results/warp_cpu_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
cd $W
hostname > $O/node.txt; lscpu | grep 'Model name' >> $O/node.txt
m() {  # m <name> <input> [extra args]
  local name=$1 in=$2; shift 2
  echo "== $name $(date +%T)"
  /usr/bin/time -v $WPY tools/measure_newton.py $in cpu input sparse --preset febio "$@" \
     2> $O/$name.err | tail -1 > $O/$name.json
  cut -c1-220 $O/$name.json; grep -E "Maximum resident|Elapsed" $O/$name.err
}
m warmup_16 $I/warp_bfgs_cube_32.feb --stop 0.1 > /dev/null   # compile the CPU kernels
m bfgs_32   $I/warp_bfgs_cube_32.feb --save $O/bfgs_32.npz
m newton_32 $I/warp_newton_cube_32.feb --save $O/newton_32.npz
m bfgs_48_step1 $I/warp_bfgs_cube_48.feb --stop 0.1 --timing
echo WARP_CPU_DONE
