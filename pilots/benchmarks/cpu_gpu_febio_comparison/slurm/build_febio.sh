#!/bin/bash
#SBATCH --job-name=build-febio
#SBATCH --account=common
#SBATCH --partition=general-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=build_febio_%j.log
# Step 2: FEBio (cuda branch) with MKL from a home-directory pip prefix.
set -euo pipefail
R=$HOME/febio_bench
M=$R/mkl2024   # MKL 2024.2: 2025+ removed mkl_dcsrtrsv (used by FEBio ILU preconditioners)
cd $R/FEBio-cuda
git log -1 --format="FEBio commit %h %ad %s" --date=short
export LD_LIBRARY_PATH=$M/lib:${LD_LIBRARY_PATH:-}
cmake -S . -B cbuild -DCMAKE_BUILD_TYPE=Release \
  -DUSE_MKL=ON -DMKLROOT=$M -DMKL_INC=$M/include -DMKL_LIB_DIR=$M/lib \
  -DMKL_OMP_LIB=$M/lib/libiomp5.so \
  -DUSE_HYPRE=OFF -DUSE_SUPERLU_MT=OFF -DUSE_MMG=OFF -DUSE_LEVMAR=OFF -DUSE_NLOPT=OFF -DUSE_FFTW=OFF \
  -DCMAKE_INSTALL_PREFIX=$R/febio-install
grep -E "^(MKL|USE_)" cbuild/CMakeCache.txt
cmake --build cbuild -j ${SLURM_CPUS_PER_TASK:-3}
cmake --install cbuild
ls $R/febio-install/bin $R/febio-install/lib | head -40
echo BUILD_FEBIO_DONE
