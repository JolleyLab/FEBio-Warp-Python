#!/usr/bin/env bash
# Build FEBio Studio's Python module, fbs, for the tests that load plot files
# with FEBio Studio's own reader (tests/test_febio_studio_plot_files.py).
#
# fbs is not on PyPI or conda. This builds it from FEBio Studio's source the
# way FEBio Studio's own ci/Linux/buildPython.sh does: the project in PyLib/
# with PY_EXTERNAL, which compiles FEBio Studio's libraries and FEBio's into
# one module for an ordinary Python. It needs git, cmake, make, a C++17
# compiler and zlib; no Qt and no display. Nothing is copied into this
# repository and FEBio Studio is not changed. About 10 minutes on 12 cores,
# 200 MB for the build and 200 MB for the sources.
#
#   tools/build_fbs.sh [work directory]          default: ~/febio
#   FBS_PYTHON=/path/to/python tools/build_fbs.sh
#       the Python to build for; default: the one of this repository's
#       environment (uv run python). The module only loads in the same
#       minor version of Python it was built for.
#   FEBIO_STUDIO_COMMIT=<hash> FEBIO_COMMIT_FOR_FBS=<hash> tools/build_fbs.sh
#
# Prints the folder to put in FEBIO_WARP_FBS_MODULE:
#   FEBIO_WARP_FBS_MODULE=<folder> uv run -m unittest discover -s tests -p 'test_febio_studio*.py' -v
#
# The two commits belong together. FEBio Studio's master branch builds
# against FEBio's master branch (the 4.13 release); against FEBio's develop
# commit that tools/build_febio.sh uses for references, it stops at
# FSCore/Archive.h (vec2d changed in FEBio in between). Keep them in step
# with tests/studio_support.py, which names them in its skip message.
set -euo pipefail

STUDIO_COMMIT="${FEBIO_STUDIO_COMMIT:-68380947421350c9a7dcb592f282a882fcbad02b}"  # master, 3.2.0, August 11, 2026
FEBIO_COMMIT="${FEBIO_COMMIT_FOR_FBS:-32ae206ff4881dfb54f62296cd1558e58ed9fcc6}"   # master, 4.13.0, August 3, 2026
PYBIND11_TAG="v2.13.6"
WORK="${1:-$HOME/febio}"
PYTHON="${FBS_PYTHON:-$(uv run python -c 'import sys; print(sys.executable)')}"

fetch() { # folder, repository, commit or tag
    if [ ! -d "$1/.git" ]; then
        git init -q "$1"
        git -C "$1" remote add origin "$2"
    fi
    git -C "$1" fetch -q --depth 1 origin "$3"
    git -C "$1" checkout -q FETCH_HEAD
}

mkdir -p "$WORK"
fetch "$WORK/FEBioStudio" https://github.com/febiosoftware/FEBioStudio.git "$STUDIO_COMMIT"
fetch "$WORK/FEBio-master-for-fbs" https://github.com/febiosoftware/FEBio.git "$FEBIO_COMMIT"
fetch "$WORK/pybind11" https://github.com/pybind/pybind11.git "$PYBIND11_TAG"

BUILD="$WORK/fbs-build"
# Configure after the sources are in place: the project lists its source
# files when it is configured.
cmake -S "$WORK/FEBioStudio/PyLib" -B "$BUILD" \
    -DPYBIND11_DIR="$WORK/pybind11" \
    -DFEBioDir="$WORK/FEBio-master-for-fbs" \
    -DPYTHON_EXECUTABLE="$PYTHON" \
    -DUSE_TETGEN=OFF > "$BUILD.cmake.log"
make -C "$BUILD" -j"${FBS_JOBS:-$(nproc)}" > "$BUILD.make.log" 2>&1

"$PYTHON" -c "import sys; sys.path.insert(0, '$BUILD/lib'); import fbs; fbs.post.ReadPlotFile" >&2
echo "$BUILD/lib"
