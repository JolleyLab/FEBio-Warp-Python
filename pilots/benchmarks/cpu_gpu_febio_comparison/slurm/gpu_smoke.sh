#!/bin/bash
set -uo pipefail
. $HOME/febio_bench/scripts/env_febio_gpu.sh
O=$R/results/gpu_smoke_$(hostname -s); mkdir -p $O
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
GPU=(--material neo-Hookean --plot-output --gpu-monitor --febio $FEBIO --febio-arg=-import --febio-arg=$PLUGIN --febio-arg=-backend=cuda --linear-solver cudss --solver-param use_mt_layer=1)
for P in double single; do
  $PY $B --sizes 32 --threads 16 --repeats 1 --solver-param precision=$P "${GPU[@]}" --workdir $O/lin_$P --output $O/lin_$P.json 2>&1 | tail -2
done
grep -iE "cuda|cudss|plugin|import|error|warning" $O/lin_double/cube_32.log | head -15
