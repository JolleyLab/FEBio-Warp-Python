#!/usr/bin/env bash
# Build FEBio from source, with MKL Pardiso, for reference runs. Needs git,
# cmake, make, a C++ compiler and MKL. About 40 minutes on two cores. The
# result is a source build, not an official release.
#
#   tools/build_febio.sh [work directory]        default: ~/febio
#   FEBIO_COMMIT=4.13.0 tools/build_febio.sh     FEBio 4.13.0, for the preset febio_4_13
#   FEBIO_COMMIT=<full hash> tools/build_febio.sh     another commit
#   MKLROOT=<folder> tools/build_febio.sh        the MKL to use: the folder that holds
#       include/mkl.h. Without it: <work directory>/mkl, then /opt/intel/oneapi/mkl/latest.
#   MKL_OMP_LIB=<path of libiomp5.so>            where it is not found beside MKL
#   FEBIO_STATIC_STDLIBS=OFF tools/build_febio.sh
#       where the static C++ runtime is not installed (the link then fails
#       with "cannot find -lstdc++"; on RHEL the package is libstdc++-static).
#       FEBio's default is ON. This changes how the runtime is linked only.
#
# Each commit has its own source and build folder, FEBio-<commit> and
# build-<commit> in the work directory, so no build writes over another's; a
# build that is there is not built again.
# There is no build without MKL: FEBio then falls back to its skyline solver,
# which refuses a non-symmetric stiffness and is several times slower.
#
# Prints the MKL version and, last, the path of the febio4 binary. Use it as
#   FEBIO_BIN=<path> python references/small_problems/make_references.py ...
# Which commit is for what: docs/design/verification.md, section 4.
set -euo pipefail

DEVELOP=a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4
V4_13_0=e4df3f8ea6d1cc3e2128d342778859000bbf5609

die() {
    printf '%s\n' "$@" >&2
    exit 1
}

USAGE="Usage: [FEBIO_COMMIT=4.13.0 | FEBIO_COMMIT=<full hash>] tools/build_febio.sh [work directory]"
[ $# -le 1 ] || die "One argument at most, the work directory; got $#." "$USAGE"
if [[ "${1:-}" =~ ^(-.*|develop|[0-9]+(\.[0-9]+)+|[0-9a-f]{7,40})$ ]]; then
    die "'$1' is not a work directory. The commit is given by FEBIO_COMMIT." "$USAGE"
fi
COMMIT="${FEBIO_COMMIT:-$DEVELOP}"
[ "$COMMIT" = "4.13.0" ] && COMMIT="$V4_13_0"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || die "FEBIO_COMMIT is '$COMMIT': give 4.13.0 or a full 40-digit commit hash."
STATIC_STDLIBS="${FEBIO_STATIC_STDLIBS:-ON}"
mkdir -p "${1:-$HOME/febio}"
WORK="$(cd "${1:-$HOME/febio}" && pwd)"
SRC="$WORK/FEBio-${COMMIT:0:8}"
BUILD="$WORK/build-${COMMIT:0:8}"
BIN="$BUILD/bin/febio4"

# Stops unless the binary is linked with MKL, finds its libraries and starts.
check_binary() {
    local libs again="Delete $BUILD before another try."
    libs="$(ldd "$BIN" 2>&1)" || die "$BIN is not a complete program." "$again"
    [[ "$libs" == *libmkl_core* ]] || die "$BIN is not linked with MKL." "$again"
    [[ "$libs" != *"not found"* ]] ||
        die "$BIN does not find its libraries:" "$(grep "not found" <<< "$libs")" "$again"
    "$BIN" -info < /dev/null > /dev/null 2>&1 || die "$BIN does not start." "$again"
}

if [ -e "$BIN" ]; then
    check_binary
    die "This commit is built already: $BIN" \
        "To build it again, with another MKL for example, name another work directory: tools/build_febio.sh <folder>"
fi

# --- MKL, found before anything is fetched ---
MKL_HELP="FEBio is built with MKL Pardiso here. Set MKLROOT to an MKL that has include/mkl.h, or
install one where this script looks:
  uv venv $WORK/mkl
  uv pip install --python $WORK/mkl/bin/python mkl-devel==2023.2.0 intel-openmp==2023.2.0"

if [ -n "${MKLROOT:-}" ]; then
    ROOTS=("$MKLROOT")
else
    ROOTS=("$WORK/mkl" /opt/intel/oneapi/mkl/latest)
fi
MKL=""
for root in "${ROOTS[@]}"; do
    if [ -f "$root/include/mkl.h" ]; then
        MKL="$(cd "$root" && pwd)"
        break
    fi
done
[ -n "$MKL" ] || die "MKL not found: no include/mkl.h in ${ROOTS[*]}." "$MKL_HELP"
# FEBio calls mkl_dcsrtrsv, which later MKL releases no longer declare.
grep -qs mkl_dcsrtrsv "$MKL/include/mkl_spblas.h" ||
    die "The MKL in $MKL does not declare mkl_dcsrtrsv, which FEBio calls; 2023.2 does." "$MKL_HELP"

# The first of the files given that exists.
first_file() {
    local f
    for f in "$@"; do
        if [ -f "$f" ]; then
            printf '%s\n' "$f"
            return
        fi
    done
}

OMP="${MKL_OMP_LIB:-$(first_file "$MKL"/lib/libiomp5.so "$MKL"/lib/intel64/libiomp5.so \
    "$MKL"/../../compiler/latest/lib/libiomp5.so \
    "$MKL"/../../compiler/latest/linux/compiler/lib/intel64_lin/libiomp5.so)}"
[ -f "$OMP" ] || die "Intel's OpenMP library, libiomp5.so, was not found for the MKL in $MKL." \
    "Set MKL_OMP_LIB to its path." "$MKL_HELP"

# FEBio's CMake looks for lib<name>.a only, and the Python packages of MKL
# hold lib<name>.so.2 only: give it links to the shared libraries.
LINKS="$BUILD/mkl-links"
mkdir -p "$LINKS"
for name in mkl_intel_lp64 mkl_core mkl_intel_thread; do
    lib="$(first_file "$MKL/lib/lib$name.so.2" "$MKL/lib/intel64/lib$name.so.2" \
        "$MKL/lib/lib$name.so" "$MKL/lib/intel64/lib$name.so")"
    [ -n "$lib" ] || die "lib$name.so was not found in $MKL/lib." "$MKL_HELP"
    ln -sfn "$lib" "$LINKS/lib$name.a"
    ln -sfn "$lib" "$LINKS/lib$name.so"
done
echo "MKL $(sed -n 's/^#define INTEL_MKL_VERSION *//p' "$MKL/include/mkl_version.h") in $MKL"

# --- FEBio ---
if [ ! -d "$SRC/.git" ]; then
    git init -q "$SRC"
    git -C "$SRC" remote add origin https://github.com/febiosoftware/FEBio.git
fi
git -C "$SRC" fetch -q --depth 1 origin "$COMMIT"
git -C "$SRC" checkout -q FETCH_HEAD

# The folders of MKL and of its OpenMP library go in by linker flags: FEBio's
# CMakeLists.txt sets CMAKE_BUILD_RPATH itself.
RPATH="-Wl,-rpath,$(dirname "$(readlink -f "$LINKS/libmkl_core.so")") -Wl,-rpath,$(cd "$(dirname "$OMP")" && pwd)"
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DUSE_MKL=ON -DMKL_INC="$MKL/include" -DMKL_LIB_DIR="$LINKS" -DMKL_OMP_LIB="$OMP" \
    -DCMAKE_SHARED_LINKER_FLAGS="$RPATH" -DCMAKE_EXE_LINKER_FLAGS="$RPATH" \
    -DUSE_HYPRE=OFF -DUSE_MMG=OFF -DUSE_LEVMAR=OFF -DUSE_FFTW=OFF \
    -DUSE_ZLIB=OFF -DUSE_NLOPT=OFF -DUSE_SUPERLU_MT=OFF -DUSE_PDL=OFF \
    -DUSE_STATIC_STDLIBS="$STATIC_STDLIBS" \
    > "$BUILD/cmake.log" 2>&1 || die "$(tail -20 "$BUILD/cmake.log")" "cmake failed: $BUILD/cmake.log"
make -C "$BUILD" -j"$(nproc)" febio4 > "$BUILD/make.log" 2>&1 ||
    die "$(tail -20 "$BUILD/make.log")" "make failed: $BUILD/make.log"

check_binary
"$BIN" -info < /dev/null 2> /dev/null | head -2 || true
echo "$BIN"
