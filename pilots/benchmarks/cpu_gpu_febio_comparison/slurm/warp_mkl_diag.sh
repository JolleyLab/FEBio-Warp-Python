#!/bin/bash
# Why is the prototype's PARDISO factorization slower than FEBio's mkl_dss?
# 48^3 full Newton, first two load steps (6 factorizations, 1 analysis), mkl-sym,
# 64 MKL threads; MKL version and iparm variants.
#SBATCH --job-name=warp-mkl-diag
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=warp_mkl_diag_%j.log
set -uo pipefail
R=$HOME/febio_bench; W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
IN=$R/results/gpu_bench_zagreus/warp_newton_cube_48.feb
export MKL_NUM_THREADS=64 OMP_NUM_THREADS=64
M24=$R/mkl2024/lib
cd $W
v() {  # v <label> [env...]
  local label=$1; shift
  env "$@" $WPY tools/measure_newton.py $IN cpu input mkl-sym --preset febio --stop 0.2 --timing 2>/dev/null | tail -1 | \
    $WPY -c "import json,sys; r=json.loads(sys.stdin.read()); f=r['factorizations']; print(f\"{sys.argv[1]:28s} factorizations {f}  per-factor {r['mkl_seconds_factorization']/f:.2f} s  analysis {r['mkl_seconds_analysis']:.2f} s  solve {r['mkl_seconds_solve']:.2f} s  wall {r['wall']:.1f} s\")" "$label"
}
hostname
v warmup > /dev/null
v mkl2026_default
v mkl2026_iparm23_1            MKL_PARDISO_IPARM=23:1
v mkl2026_iparm23_10           MKL_PARDISO_IPARM=23:10
v mkl2024_default              MKL_RT=$M24/libmkl_rt.so.2 LD_LIBRARY_PATH=$M24
v mkl2024_iparm23_1            MKL_RT=$M24/libmkl_rt.so.2 LD_LIBRARY_PATH=$M24 MKL_PARDISO_IPARM=23:1
v mkl2024_iparm23_10           MKL_RT=$M24/libmkl_rt.so.2 LD_LIBRARY_PATH=$M24 MKL_PARDISO_IPARM=23:10
v mkl2026_unbound              OMP_PROC_BIND=false
echo WARP_MKL_DIAG_DONE
