#!/bin/bash
# Parametric_Mitral with Steve's reworked contact potential on the FEBio GPU
# backend: FEBio 5a0c683a0 with FEBioCUDA main 3dfc5eb (his serialization-based
# restarts, none of our local commits), build_1217.sh, on the H200, cuDSS
# double, twice. Same input changes as valve_steve_cpu.sh; plot variables the
# GPU backend lacks and the <logfile> block removed, as in valve_gpu_main.sh.
# Usage: CPU=<valve_steve_cpu result run dir> sbatch valve_steve_gpu.sh
#   (the GPU displacements are compared with that run's plot file if given)
#SBATCH --job-name=febio-steve-gpu
#SBATCH --account=common
#SBATCH --partition=general-gpu
#SBATCH --nodelist=spartacus-12
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/weiss/febio_bench/valve_steve_gpu_%j.log
set -uo pipefail
R=$HOME/febio_bench
module load cuda/12.6.3 2>/dev/null
CUDSS=$R/cudss/libcudss-linux-x86_64-0.8.0.10_cuda12-archive
export LD_LIBRARY_PATH=$CUDSS/lib:$R/mkl2024/lib:$R/febio-install-1217/lib:${LD_LIBRARY_PATH:-}
export CUDSS_THREADING_LIB=$CUDSS/lib/libcudss_mtlayer_gomp.so
export OMP_NUM_THREADS=14
FEBIO=$R/febio-install-1217/bin/febio4
PLUGIN=$(find $R/FEBioCUDA-1217/cbuild -name libFEBioCUDA.so | head -1)
PY=$R/toolenv/bin/python
CMP=$R/valves/slurm/compare_xplt.py
IN=$R/valves/inputs/Parametric_Mitral.feb
O=$R/valves/results/steve_gpu_$(hostname -s)_$SLURM_JOB_ID; mkdir -p $O
git -C $R/FEBio-1217 log -1 --format="FEBio %h %s"
git -C $R/FEBioCUDA-1217 log -1 --format="FEBioCUDA %h %s"
echo "plugin $PLUGIN"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for r in d1 d2; do
  D=$O/pm_gpu_$r; mkdir -p $D; cd $D
  sed -e '/<var type="\(contact gap\|contact pressure\|Lagrange strain\|reaction forces\|truss stretch\)"\/>/d' \
      -e '/<logfile>/,/<\/logfile>/d' \
      -e "s|</solver>|\t<linear_solver type=\"cudss\"><precision>double</precision><use_mt_layer>1</use_mt_layer></linear_solver>\n\t\t</solver>|" \
      -e "s|<tangent_scale>10</tangent_scale>|<tangent_scale>1</tangent_scale>|" \
      -e "s|<R0_min>0</R0_min>|<R0_min>0.75</R0_min>|" \
      -e "s|<w_tol>0.5</w_tol>|<w_tol>0</w_tol>\n\t\t\t<integration_rule>1</integration_rule>|" \
      $IN > Parametric_Mitral.feb
  diff $IN Parametric_Mitral.feb > edits.txt
  echo "== $r $(date +%T)"
  /usr/bin/time -v timeout 3600 $FEBIO -i Parametric_Mitral.feb -import $PLUGIN -backend=cuda -silent -noconfig > stdout.txt 2> time.txt
  echo "   exit $?  $(grep -E 'Elapsed \(wall' time.txt | sed 's/.*: //') wall"
  L=Parametric_Mitral.log
  grep -E "N O R M A L|E R R O R" $L | tail -1 | sed 's/^/   /'
  grep -E "Total elapsed time|time in linear solver|model update|evaluating residual|evaluating stiffness|IO-time" $L | tail -6 | sed 's/^/   /'
  grep -E "Number of time steps completed|Total number of equilibrium iterations|Total number of stiffness reformations" $L | tail -3 | sed 's/^/   /'
  [ -n "${CPU:-}" ] && [ -f $D/Parametric_Mitral.xplt ] && $PY $CMP $CPU/Parametric_Mitral.xplt $D/Parametric_Mitral.xplt
done
echo VALVE_STEVE_GPU_DONE
