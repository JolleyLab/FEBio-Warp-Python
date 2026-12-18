#!/bin/bash
# Where the FEBio GPU backend's time goes on Parametric_Mitral (Steve's input,
# builds of build_1217.sh), on the H200:
#  1. with cudss_phase_shim.c preloaded: time per cuDSS phase (analysis,
#     factorization, solve), no profiler;
#  2. the same under Nsight Systems (CUDA API, GPU kernels, memory copies,
#     NVTX ranges from the shim), summarized with nsys stats.
# Usage: sbatch valve_steve_nsys.sh  (needs scripts/cudss_phase_shim.c)
#SBATCH --job-name=febio-steve-nsys
#SBATCH --account=common
#SBATCH --partition=general-gpu
#SBATCH --nodelist=spartacus-12
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/weiss/febio_bench/valve_steve_nsys_%j.log
set -uo pipefail
R=$HOME/febio_bench
module load cuda/12.6.3 2>/dev/null
CUDA_HOME=$(dirname $(dirname $(command -v nvcc)))
CUDSS=$R/cudss/libcudss-linux-x86_64-0.8.0.10_cuda12-archive
export LD_LIBRARY_PATH=$CUDSS/lib:$R/mkl2024/lib:$R/febio-install-1217/lib:${LD_LIBRARY_PATH:-}
export CUDSS_THREADING_LIB=$CUDSS/lib/libcudss_mtlayer_gomp.so
export OMP_NUM_THREADS=14
FEBIO=$R/febio-install-1217/bin/febio4
PLUGIN=$R/FEBioCUDA-1217/cbuild/lib/libFEBioCUDA.so
IN=$R/valves/inputs/Parametric_Mitral.feb
O=$R/valves/results/steve_nsys_$(hostname -s)_$SLURM_JOB_ID; mkdir -p $O; cd $O
gcc -O2 -shared -fPIC -I$CUDA_HOME/include $R/scripts/cudss_phase_shim.c -o libcudss_shim.so -ldl || exit 1
nsys --version
prep() {
  sed -e '/<var type="\(contact gap\|contact pressure\|Lagrange strain\|reaction forces\|truss stretch\)"\/>/d' \
      -e '/<logfile>/,/<\/logfile>/d' \
      -e "s|</solver>|\t<linear_solver type=\"cudss\"><precision>double</precision><use_mt_layer>1</use_mt_layer></linear_solver>\n\t\t</solver>|" \
      -e "s|<tangent_scale>10</tangent_scale>|<tangent_scale>1</tangent_scale>|" \
      -e "s|<R0_min>0</R0_min>|<R0_min>0.75</R0_min>|" \
      -e "s|<w_tol>0.5</w_tol>|<w_tol>0</w_tol>\n\t\t\t<integration_rule>1</integration_rule>|" \
      $IN > $1/Parametric_Mitral.feb
}
summ() {
  L=$1/Parametric_Mitral.log
  grep -E "N O R M A L|E R R O R" $L | tail -1
  grep -E "serialization|reforming stiffness|evaluating stiffness|evaluating residual|model update|QN updates|time in linear solver|Total elapsed time" $L | tail -8
  grep -E "Number of time steps completed|Total number of equilibrium iterations|Total number of stiffness reformations|Total calls to linear solver" $L | tail -4
}

echo "== 1. shim only $(date +%T)"
mkdir -p shim; prep shim; cd shim
CUDSS_SHIM_OUT=$O/shim/phases.txt LD_PRELOAD=$O/libcudss_shim.so /usr/bin/time -v \
  $FEBIO -i Parametric_Mitral.feb -import $PLUGIN -backend=cuda -silent -noconfig > stdout.txt 2> time.txt
echo "exit $?  $(grep -E 'Elapsed \(wall' time.txt | sed 's/.*: //') wall"
cat phases.txt; summ .
cd $O

echo "== 2. nsys $(date +%T)"
mkdir -p nsys; prep nsys; cd nsys
CUDSS_SHIM_OUT=$O/nsys/phases.txt LD_PRELOAD=$O/libcudss_shim.so \
  nsys profile -o pm --force-overwrite true --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  $FEBIO -i Parametric_Mitral.feb -import $PLUGIN -backend=cuda -silent -noconfig > stdout.txt 2> nsys_err.txt
echo "exit $?"; cat phases.txt; summ .
for r in nvtx_sum cuda_api_sum cuda_gpu_kern_sum cuda_gpu_mem_time_sum osrt_sum; do
  echo "---- $r"; nsys stats -q --force-export=true --report $r --format column pm.nsys-rep 2>&1 | head -28
done
echo VALVE_STEVE_NSYS_DONE
