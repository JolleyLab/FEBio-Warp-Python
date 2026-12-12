# Source in bash: environment for FEBio + FEBioCUDA on the SCI cluster.
R=$HOME/febio_bench
module load cuda/12.6.3 2>/dev/null
CUDSS=$R/cudss/libcudss-linux-x86_64-0.8.0.10_cuda12-archive
export LD_LIBRARY_PATH=$CUDSS/lib:$R/mkl2024/lib:$R/febio-install/lib:${LD_LIBRARY_PATH:-}
export CUDSS_THREADING_LIB=$CUDSS/lib/libcudss_mtlayer_gomp.so
FEBIO=$R/febio-install/bin/febio4
PLUGIN=$R/FEBioCUDA/cbuild/lib/libFEBioCUDA.so
PY=$R/toolenv/bin/python
B=$R/scripts/febio_cube.py
