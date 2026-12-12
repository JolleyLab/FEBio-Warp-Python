#!/bin/bash
# Step 3: FEBioCUDA plugin against the FEBio build tree, CUDA 12.6, cuDSS 0.8 (CUDA 12).
#SBATCH --job-name=build-febiocuda
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=build_febiocuda_%j.log
set -euo pipefail
R=$HOME/febio_bench
module load cuda/12.6.3
CUDSS=$R/cudss/libcudss-linux-x86_64-0.8.0.10_cuda12-archive
cd $R/FEBioCUDA
git log -1 --format="FEBioCUDA commit %h %ad %s" --date=short
nvcc --version | tail -2
cmake -S . -B cbuild -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$(command -v nvcc) \
  -DCMAKE_CUDA_ARCHITECTURES="80;89;90" \
  -DFEBio_DIR=$R/FEBio-cuda -DFEBio_BUILD_DIR=$R/FEBio-cuda/cbuild \
  -DFECUDA_CUDSS_ROOT=$CUDSS -Dcudss_DIR=$CUDSS/lib/cmake/cudss
grep -E "^(CMAKE_CUDA_ARCHITECTURES|cudss_DIR|FEBio_)" cbuild/CMakeCache.txt
cmake --build cbuild -j ${SLURM_CPUS_PER_TASK:-3}
find cbuild -name "*.so" -newer CMakeLists.txt
echo BUILD_FEBIOCUDA_DONE
