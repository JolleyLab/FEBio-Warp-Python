#!/bin/bash
# Full GPU benchmark on one GPU node: FEBio GPU, same-core FEBio CPU cross-check,
# FEBio-Warp main. Cases run one at a time; finished cases are skipped, so a
# preempted and requeued job resumes where it stopped.
# A800:  sbatch --partition=preempt-gpu --qos=preemptible --constraint=a800 gpu_bench.sh
# H200:  sbatch --constraint=h200 gpu_bench.sh
#SBATCH --job-name=febio-gpu-bench
#SBATCH --account=common
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=gpu_bench_%j.log
set -uo pipefail
. $HOME/febio_bench/scripts/env_febio_gpu.sh
NODE=$(hostname -s)
O=$R/results/gpu_bench_$NODE; mkdir -p $O
T=${SLURM_CPUS_PER_TASK:-16}
LIN_SIZES=${LIN_SIZES:-"48 64"}
NL_SIZES=${NL_SIZES:-"32 48"}
export OMP_PROC_BIND=close OMP_PLACES=cores

# Record the node and who else is on it, at start and end.
snap() { { echo "== $1 $(date)"; nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu --format=csv
  scontrol show node $NODE | grep -E 'CfgTRES|AllocTRES'; lscpu | grep -E 'Model name|^CPU\(s\)'; } >> $O/node.txt; }
snap start

run() {  # run <name> <args...>: skip if the JSON exists
  local name=$1; shift
  [ -s $O/$name.json ] && { echo "skip $name"; return; }
  echo "== $name $(date +%T)"
  $PY $B --threads $T --material neo-Hookean --plot-output "$@" --workdir $O/$name --output $O/$name.json 2>&1 | tail -1 | cut -c1-200
}
GPU=(--gpu-monitor --febio $FEBIO --febio-arg=-import --febio-arg=$PLUGIN --febio-arg=-backend=cuda --linear-solver cudss --solver-param use_mt_layer=1)
CPU=(--febio $FEBIO --linear-solver mkl_dss)
NL=(--repeats 1 --newton --steps 10 --stretch 0.5)

# 1. FEBio GPU, linear (one solve), medians of 3
for N in $LIN_SIZES; do for P in double single; do
  run febio_gpu_lin_${P}_$N --sizes $N --repeats 3 --solver-param precision=$P "${GPU[@]}"
done; done
# 2. FEBio GPU, nonlinear
for QN in BFGS "full Newton"; do Q=$([ "$QN" = BFGS ] && echo bfgs || echo newton)
  for P in double single; do
    run febio_gpu_${Q}_$P --sizes $NL_SIZES --qn "$QN" --solver-param precision=$P "${NL[@]}" "${GPU[@]}"
done; done
# 3. FEBio CPU on the same cores (cross-check)
for N in $LIN_SIZES; do for P in double single; do
  run febio_cpu_lin_${P}_$N --sizes $N --repeats 2 --solver-param precision=$P "${CPU[@]}"
done; done
for QN in BFGS "full Newton"; do Q=$([ "$QN" = BFGS ] && echo bfgs || echo newton)
  for P in double single; do
    run febio_cpu_${Q}_$P --sizes $NL_SIZES --qn "$QN" --solver-param precision=$P "${NL[@]}" "${CPU[@]}"
done; done
snap middle

# 4. FEBio-Warp main on the GPU (cuDSS FP64 GENERAL), same nonlinear inputs
W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
for Q in bfgs newton; do
  for N in $NL_SIZES; do
    src=$O/febio_gpu_${Q}_double/cube_$N.feb; dst=$O/warp_${Q}_cube_$N.feb
    [ -f $src ] && $WPY - $src $dst <<'PYEOF'
import re, sys
s = open(sys.argv[1], encoding='ISO-8859-1').read()
s = re.sub(r'\s*<linear_solver type="[^"]*"(?:/>|>.*?</linear_solver>)', '', s, flags=re.S)
open(sys.argv[2], 'w', encoding='ISO-8859-1', newline='\n').write(s)
PYEOF
  done
  first=$(echo $NL_SIZES | cut -d' ' -f1)
  (cd $W && $WPY tools/measure_newton.py $O/warp_${Q}_cube_$first.feb cuda:0 input cudss --preset febio --stop 0.2 > /dev/null 2>&1) || true  # warm the kernel cache
  for N in $NL_SIZES; do
    [ -s $O/warp_${Q}_$N.json ] && { echo "skip warp_${Q}_$N"; continue; }
    echo "== warp_${Q}_$N $(date +%T)"
    (cd $W && $WPY tools/measure_newton.py $O/warp_${Q}_cube_$N.feb cuda:0 input cudss --preset febio --save $O/warp_${Q}_$N.npz 2>/dev/null | tail -1 > $O/warp_${Q}_$N.json)
    cut -c1-200 $O/warp_${Q}_$N.json
  done
done
snap end
echo GPU_BENCH_DONE
