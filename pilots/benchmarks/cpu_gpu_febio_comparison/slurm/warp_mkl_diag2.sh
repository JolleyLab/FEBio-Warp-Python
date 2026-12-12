#!/bin/bash
# Round 2: PARDISO solve-phase settings (iparm[23]=10 now default), MKL 2026.
#SBATCH --job-name=warp-mkl-diag2
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=warp_mkl_diag2_%j.log
set -uo pipefail
R=$HOME/febio_bench; W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
IN=$R/results/gpu_bench_zagreus/warp_newton_cube_48.feb
export MKL_NUM_THREADS=64 OMP_NUM_THREADS=64 KMP_BLOCKTIME=0
cd $W
v() { local label=$1; shift
  env "$@" $WPY tools/measure_newton.py $IN cpu input mkl-sym --preset febio --stop 0.2 --timing 2>/dev/null | tail -1 | \
    $WPY -c "import json,sys; r=json.loads(sys.stdin.read()); f=r['factorizations']; print(f\"{sys.argv[1]:26s} per-factor {r['mkl_seconds_factorization']/f:.2f} s  solve {r['mkl_seconds_solve']:.2f} s  analysis {r['mkl_seconds_analysis']:.2f} s  assembly {r.get('seconds_assembly',0):.2f} s  wall {r['wall']:.1f} s\")" "$label" || echo "$label FAILED"; }
hostname
v warmup > /dev/null
v default_23_10
v solve_24_0               MKL_PARDISO_IPARM=24:0
v solve_24_1               MKL_PARDISO_IPARM=24:1
v solve_24_2               MKL_PARDISO_IPARM=24:2
v refine_7_0               MKL_PARDISO_IPARM=7:0
v par_assembly_64          FEBIO_WARP_CPU_THREADS=64
echo DIAG2_DONE
