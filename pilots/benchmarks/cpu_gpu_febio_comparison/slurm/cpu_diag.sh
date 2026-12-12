#!/bin/bash
# Is our Linux FEBio slow on AMD? 48^3 linear double, 16 threads, one variable at a time.
#SBATCH --job-name=febio-cpu-diag
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --constraint=epyc_bergamo
#SBATCH --exclusive
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=cpu_diag_%j.log
set -uo pipefail
R=$HOME/febio_bench
export LD_LIBRARY_PATH=$R/mkl2024/lib:$R/febio-install/lib:${LD_LIBRARY_PATH:-}
FEBIO=${FEBIO:-$R/febio-install/bin/febio4}
PY=$R/toolenv/bin/python; B=$R/scripts/febio_cube.py
O=$R/results/cpu_diag_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
N=${N:-48}; T=${T:-16}
run() {  # run <label> [env assignments...]
  local label=$1; shift
  env "$@" $PY $B --sizes $N --threads $T --repeats 2 --linear-solver mkl_dss --solver-param precision=double \
     --material neo-Hookean --plot-output --febio $FEBIO --workdir $O/$label --output $O/$label.json > /dev/null 2>&1
  $PY -c "import json,sys; r=json.load(open(sys.argv[1])); r=r if isinstance(r,list) else r.get('rows',[r]); x=r[0]; print(f\"{sys.argv[2]:28s} total {x['total_elapsed_s']:7.2f}  linear {x['linear_solver_s']:7.2f}\")" $O/$label.json $label
}
hostname; lscpu | grep 'Model name'
run baseline_unpinned
run pinned_close_cores          OMP_PROC_BIND=close OMP_PLACES=cores
run pinned_spread               OMP_PROC_BIND=spread OMP_PLACES=cores
run mkl_avx512                  MKL_ENABLE_INSTRUCTIONS=AVX512
run mkl_avx2                    MKL_ENABLE_INSTRUCTIONS=AVX2
run mkl_dynamic_false           MKL_DYNAMIC=FALSE
# Which instruction set MKL picks (printed on its first BLAS call)
MKL_VERBOSE=1 $FEBIO -i $O/baseline_unpinned/cube_$N.feb -silent -noconfig 2>&1 | grep -m3 -iE "MKL_VERBOSE.*(oneMKL|Intel|ISA|AVX)" > $O/mkl_verbose.txt
cat $O/mkl_verbose.txt
echo CPU_DIAG_DONE
