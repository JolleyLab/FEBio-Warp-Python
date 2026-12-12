#!/bin/bash
# Does the cuDSS threading layer load next to FEBio's Intel OpenMP? 48^3 single, mt off vs on.
set -uo pipefail
. $HOME/febio_bench/scripts/env_febio_gpu.sh
O=$R/results/mt_check_$(hostname -s); mkdir -p $O
export CUDSS_LOG_LEVEL=3 CUDSS_LOG_FILE=$O/cudss_%MT%.log
GPU=(--material neo-Hookean --plot-output --gpu-monitor --febio $FEBIO --febio-arg=-import --febio-arg=$PLUGIN --febio-arg=-backend=cuda --linear-solver cudss --solver-param precision=single)
for MT in 0 1; do
  CUDSS_LOG_FILE=$O/cudss_mt$MT.log $PY $B --sizes 48 --threads 16 --repeats 2 --solver-param use_mt_layer=$MT "${GPU[@]}" \
    --workdir $O/mt$MT --output $O/mt$MT.json > /dev/null 2>&1
  $PY -c "import json,sys; r=json.load(open(sys.argv[1])); r=r if isinstance(r,list) else r.get('rows',[r]); [print('mt=$MT', x['total_elapsed_s'], 'linear', x['linear_solver_s'], 'err', x.get('max_error_mm')) for x in r]" $O/mt$MT.json
  grep -iE "thread|mtlayer|fail|open lib" $O/cudss_mt$MT.log | sort | uniq -c | head -5
done
