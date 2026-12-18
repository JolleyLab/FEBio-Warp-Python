#!/bin/bash
# FEBio cuda branch 5a0c683a0 and FEBioCUDA main 3dfc5eb (December 17: Steve's
# reworked contact potential and serialization-based restarts), built in their
# own trees (git worktrees FEBio-1217, FEBioCUDA-1217) so the December 12-14
# builds stay usable. Same options as build_febio.sh and build_febiocuda.sh.
#SBATCH --job-name=build-1217
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/weiss/febio_bench/build_1217_%j.log
set -euo pipefail
R=$HOME/febio_bench
M=$R/mkl2024
F=$R/FEBio-1217
cd $F
git log -1 --format="FEBio commit %h %ad %s" --date=short
export LD_LIBRARY_PATH=$M/lib:${LD_LIBRARY_PATH:-}
cmake -S . -B cbuild -DCMAKE_BUILD_TYPE=Release \
  -DUSE_MKL=ON -DMKLROOT=$M -DMKL_INC=$M/include -DMKL_LIB_DIR=$M/lib \
  -DMKL_OMP_LIB=$M/lib/libiomp5.so \
  -DUSE_HYPRE=OFF -DUSE_SUPERLU_MT=OFF -DUSE_MMG=OFF -DUSE_LEVMAR=OFF -DUSE_NLOPT=OFF -DUSE_FFTW=OFF \
  -DCMAKE_INSTALL_PREFIX=$R/febio-install-1217
cmake --build cbuild -j $SLURM_CPUS_PER_TASK
cmake --install cbuild
echo BUILD_FEBIO_DONE

module load cuda/12.6.3
CUDSS=$R/cudss/libcudss-linux-x86_64-0.8.0.10_cuda12-archive
cd $R/FEBioCUDA-1217
git log -1 --format="FEBioCUDA commit %h %ad %s" --date=short
cmake -S . -B cbuild -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$(command -v nvcc) \
  -DCMAKE_CUDA_ARCHITECTURES="80;89;90" \
  -DFEBio_DIR=$F -DFEBio_BUILD_DIR=$F/cbuild \
  -DFECUDA_CUDSS_ROOT=$CUDSS -Dcudss_DIR=$CUDSS/lib/cmake/cudss
cmake --build cbuild -j $SLURM_CPUS_PER_TASK
find cbuild -name "*.so"
echo BUILD_FEBIOCUDA_DONE
