#!/bin/bash
# Step 1: FEBio-Warp main (975b445) + benchmark pilots in a venv, CUDA 13 wheels.
set -euo pipefail
R=$HOME/febio_bench; cd $R
[ -d FEBio-Warp-main ] || git clone -q https://github.com/JolleyLab/FEBio-Warp-Python FEBio-Warp-main
git -C FEBio-Warp-main checkout -q 975b445
# The pilots (febio_cube.py etc.) live on the benchmark branch
[ -d FEBio-Warp-bench ] || git clone -q -b JeffWeissUT/cpu-gpu-febio-benchmarks https://github.com/JolleyLab/FEBio-Warp-Python FEBio-Warp-bench
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
pip install -q --upgrade pip
pip install -q -e "FEBio-Warp-main[gpu-cu13,pilots]"
python - <<'PY'
import warp, nvmath, cupy, numpy, scipy, glob, os
import nvidia.cu13 as c
print("warp", warp.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__, "cupy", cupy.__version__)
d = os.path.dirname(c.__file__)
print("cudss libs:", sorted(os.path.basename(p) for p in glob.glob(d + "/**/libcudss*.so*", recursive=True)))
PY
echo SETUP_WARP_DONE
