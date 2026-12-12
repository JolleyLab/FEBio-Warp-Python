#!/bin/bash
# Parametric_Mitral on one H200: FEBio-Warp with FEBio's contact law ("febio-dev")
# and the exact material tangent (--preset febio --material-tangent exact), the
# mirror of FEBio's run with tangent_scale 1 (72.4 s, 191 steps, 2,557 iterations
# on the EPYC 9755). "cudss" (R0's rule), then one `febio_warp run` for the
# comparison with the stored FEBio reference.
# Usage: sbatch --dependency=afterany:<valve_gpu job> valve_gpu_exact.sh
#SBATCH --job-name=valve-gpu-exact
#SBATCH --account=common
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=valve_gpu_exact_%j.log
set -uo pipefail
R=$HOME/febio_bench; W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
IN=$R/valves/inputs/Parametric_Mitral.feb
REF=$W/references/model_repository/project_153_Parametric_Mitral.json
O=$R/valves/results/gpuexact_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
{ hostname; date; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; lscpu | grep 'Model name';
  cd $W; git log -1 --format=%h; git status --short; } > $O/node.txt 2>&1
cd $W
$WPY tools/measure_newton.py $IN cuda:0 input cudss --preset febio --material-tangent exact --stop 0.001 > /dev/null 2>&1  # warm-up
echo "== febiodev_exact_cudss $(date +%T)"
/usr/bin/time -v $WPY tools/measure_newton.py $IN cuda:0 input cudss --preset febio --material-tangent exact \
  --save $O/febiodev_exact_cudss.npz 2> $O/febiodev_exact_cudss.err | tail -1 > $O/febiodev_exact_cudss.json
cut -c1-400 $O/febiodev_exact_cudss.json; grep -E "Elapsed \(wall" $O/febiodev_exact_cudss.err
echo "== febio_warp run --preset febio --material-tangent exact $(date +%T)"
mkdir -p $O/run
/usr/bin/time -v $WPY -m febio_warp run $IN --preset febio --material-tangent exact --device cuda:0 --axial-force \
  -o $O/run/Parametric_Mitral.xplt > $O/run/run.out 2> $O/run/time.txt
echo "   exit $?  $(grep -E 'Elapsed \(wall' $O/run/time.txt | sed 's/.*: //') wall; retried steps $(grep -cE 'failed.*retrying' $O/run/run.out)"
$WPY tools/compare_with_reference.py $O/run $IN $REF 2>&1 | tail -6
echo VALVE_GPU_EXACT_DONE
