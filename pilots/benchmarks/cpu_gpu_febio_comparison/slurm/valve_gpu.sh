#!/bin/bash
# Parametric_Mitral (project 153) on one H200 of spartacus-12, one run at a time:
#  1. FEBio-Warp (main 975b445), tools/measure_newton.py, the input's BFGS:
#     - smooth contact (--preset febio_warp), as Matt's rows: R0 "cudss" and
#       "cudss-lazy", 3 repeats each;
#     - FEBio's contact law (--preset febio, contact "febio-dev" = FEBio
#       95d1998a, the law of our FEBio build): "cudss" and "cudss-lazy", once;
#     - one `febio_warp run --preset febio` for the comparison with the
#       stored FEBio reference.
#  2. FEBio GPU (FEBioCUDA plugin, cudss): a smoke test, double then single.
# Usage: sbatch valve_gpu.sh
#SBATCH --job-name=valve-gpu
#SBATCH --account=common
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=valve_gpu_%j.log
set -uo pipefail
R=$HOME/febio_bench; W=$R/FEBio-Warp-main; WPY=$R/venv/bin/python
IN=$R/valves/inputs/Parametric_Mitral.feb
REF=$W/references/model_repository/project_153_Parametric_Mitral.json
O=$R/valves/results/gpu_$(hostname -s)_${SLURM_JOB_ID:-x}; mkdir -p $O
{ hostname; date; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES%%,*};
  lscpu | grep 'Model name'; cd $W; git log -1 --format=%h; git status --short; } > $O/node.txt 2>&1
cd $W
m() {  # m <name> <args of measure_newton after the input>
  local name=$1; shift
  echo "== $name $(date +%T)"
  /usr/bin/time -v $WPY tools/measure_newton.py $IN "$@" --save $O/$name.npz 2> $O/$name.err | tail -1 > $O/$name.json
  cut -c1-400 $O/$name.json; grep -E "Elapsed \(wall" $O/$name.err | sed 's/^\s*/   /'
}
$WPY tools/measure_newton.py $IN cuda:0 input cudss --preset febio_warp --stop 0.001 > /dev/null 2>&1   # warm the kernel cache
$WPY tools/measure_newton.py $IN cuda:0 input cudss --preset febio --stop 0.001 > /dev/null 2>&1
for r in a b c; do
  m smooth_cudss_$r      cuda:0 input cudss      --preset febio_warp
  m smooth_cudss_lazy_$r cuda:0 input cudss-lazy --preset febio_warp
done
m febiodev_cudss      cuda:0 input cudss      --preset febio
m febiodev_cudss_lazy cuda:0 input cudss-lazy --preset febio
echo "== febio_warp run --preset febio $(date +%T)"
mkdir -p $O/run_febiodev
/usr/bin/time -v $WPY -m febio_warp run $IN --preset febio --device cuda:0 --axial-force \
  -o $O/run_febiodev/Parametric_Mitral.xplt > $O/run_febiodev/run.out 2> $O/run_febiodev/time.txt
echo "   exit $?  $(grep -E 'Elapsed \(wall' $O/run_febiodev/time.txt | sed 's/.*: //') wall; retried steps $(grep -cE 'failed.*retrying' $O/run_febiodev/run.out)"
$WPY tools/compare_with_reference.py $O/run_febiodev $IN $REF 2>&1 | tail -15

# FEBio GPU smoke test
source $R/scripts/env_febio_gpu.sh
for P in double single; do
  G=$O/febio_gpu_$P; mkdir -p $G; cd $G
  sed -e "s|</solver>|\t<linear_solver type=\"cudss\"><precision>$P</precision><use_mt_layer>1</use_mt_layer></linear_solver>\n\t\t</solver>|" $IN > Parametric_Mitral.feb
  echo "== FEBio GPU cudss $P $(date +%T)"
  OMP_NUM_THREADS=14 timeout 3600 /usr/bin/time -v $FEBIO -i Parametric_Mitral.feb -import $PLUGIN -backend=cuda -silent -noconfig > stdout.txt 2> time.txt
  echo "   exit $?  $(grep -E 'Elapsed \(wall' time.txt | sed 's/.*: //') wall"
  grep -iE "error|not supported|unknown|invalid|N O R M A L|E R R O R" stdout.txt Parametric_Mitral.log 2>/dev/null | head -5 | sed 's/^/   /'
  grep -E "Total elapsed time|time in linear solver|Number of time steps completed|Total number of equilibrium iterations" Parametric_Mitral.log 2>/dev/null | tail -4 | sed 's/^/   /'
done
echo VALVE_GPU_DONE
