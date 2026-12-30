# Compatibility and support

What FEBio-Warp needs to run on a GPU, which NVIDIA libraries it uses, and how their versions
are chosen. The layout follows Warp's
[Compatibility & Support](https://nvidia.github.io/warp/v1.20/user_guide/compatibility.html) page.
Warp, cuDSS, nvmath-python and CuPy are NVIDIA's libraries; what is said of them here is from
their released documentation, linked, or was measured on the card named.

## GPU support

The `gpu` extra is the baseline: Warp, and NVIDIA cuDSS through nvmath-python and CuPy, all in
their CUDA 13 builds.

```bash
uv sync --extra dev --extra gpu
```

| Requirement | Value | Reference |
| --- | --- | --- |
| GPU | Compute capability 7.5 (Turing) or newer | Warp's PyPI wheels: "Warp packages built with CUDA Toolkit 13.x require an NVIDIA R580-series or newer driver and a Turing (`sm_75`) or newer GPU" ([Warp installation](https://nvidia.github.io/warp/v1.20/user_guide/installation.html)) |
| NVIDIA driver | R580 branch or newer | The same |
| Operating system | Linux or Windows; on macOS the CUDA libraries are left out and runs are on the CPU | `pyproject.toml` |

To see what an environment runs with (the cards and their compute capability, the driver,
Warp's CUDA version, and the versions of Warp, cuDSS, nvmath-python and CuPy):
`uv run -m febio_warp info`, or `info --json` for a run's record.

**Change of December 13, 2026.** `uv sync --extra gpu` now installs different packages than
before: the CUDA 13 libraries, which until then were the `gpu-cu13` extra. The CUDA 12
libraries, which were `gpu`, are now `gpu-cu12`. The versions did not change. An environment
built before this date with `--extra gpu` keeps its CUDA 12 libraries until it is synced again.

**`gpu-cu12`** has the CUDA 12 packages of the same libraries. It is for an older driver, an
older card, or a comparison with one. Its versions equal `gpu`'s, checked on a card of compute
capability 7.5 or newer when they move ([Version policy](#version-policy)). An environment
takes one of the two extras (`[tool.uv] conflicts` in `pyproject.toml`); the code is the same
for both.

**Cards below compute capability 7.5** (for example Pascal, such as the Tesla P100, `sm_60`).
Warp's wheel on PyPI is built with CUDA 13 and does not run on them: Warp stops with "Use a CUDA
12 build of Warp on this GPU", and a run with `device = "auto"` then says so and runs on the CPU.
Warp publishes a CUDA 12 build of each release on its GitHub Releases, with a `+cu12` version
suffix ([Warp installation](https://nvidia.github.io/warp/v1.20/user_guide/installation.html),
"Installing from GitHub Releases"); those builds need an R525 or newer driver. Install the
`gpu-cu12` extra, put Warp's `+cu12` wheel of the same version in place of PyPI's, and run without
syncing again (a sync restores PyPI's wheel):

```bash
uv sync --extra dev --extra gpu-cu12
uv pip install "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.20.1/warp_lang-1.20.1%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
uv run --no-sync -m febio_warp run examples/tpvr/small_deploy.toml
```

The version in the wheel's URL is the `warp-lang` version pinned in `pyproject.toml`. NVIDIA's
R580 driver branch is the last that supports GPUs below compute capability 7.5, and is supported
until mid-2028
([Navigating GPU Architecture Support](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers));
such a machine stays on that branch.

**Cards the code has been run on**, with the extra used:

| Card | Compute capability | Extra |
| --- | --- | --- |
| NVIDIA RTX 6000 Ada Generation | 8.9 | `gpu` (CUDA 12 libraries, before the change above) |
| Quadro RTX 8000 | 7.5 | `gpu` and `gpu-cu12` |
| Tesla P100 (PCIe, 16 GB) | 6.0 | `gpu-cu12` with Warp's `+cu12` wheel |

GitHub Actions runs the `ci` tier on the CPU, under Linux and under Windows, for every pull
request; under Windows also five test modules on paths, run files and round-off. The rest of the
suite is run under Linux only. Tests on a GPU are run locally by contributors
([tests](../tests/README.md#gpu-runs)). A GPU under Windows and cards below compute capability
7.5 are not covered by any automatic run.

## Libraries

| Library | What it is for here |
| --- | --- |
| [Warp](https://github.com/NVIDIA/warp) | The kernels: assembly of residuals and stiffness, contact, and the adjoint gradients, on the CPU or a CUDA device. In the `warp`, `gpu`, `gpu-cu12` and `dev` extras |
| [cuDSS](https://developer.nvidia.com/cudss) | The sparse direct solver on the device: the default linear solver (`"auto"`) of a run on a CUDA device (`solvers/linear/cudss.py`). Without it a GPU run solves on one CPU core with SciPy and says so |
| [nvmath-python](https://github.com/NVIDIA/nvmath-python) | The Python bindings through which cuDSS is called |
| [CuPy](https://cupy.dev/) | The device arrays handed to cuDSS, shared with Warp's without a copy |

The versions are not repeated here: they are pinned in `pyproject.toml` and recorded, with
everything they bring, in `uv.lock`.

## Version policy

- `gpu` follows the latest released versions of these libraries that work together and pass the
  tests.
- `gpu-cu12` has the same pins as `gpu`, checked on a card of compute capability 7.5 or newer
  when they move. Cards below 7.5 were last checked at `1a6b00f` (December 13, 2026, Tesla P100,
  the comprehensive tier) and are not checked per change; they are checked again on request, for
  example before a release, and reports from users of such cards are welcome. Warp is the same
  version in every extra: Warp publishes a `+cu12` build of each release.

The pins are exact, because `solvers/linear/cudss.py` uses parts of nvmath-python that are not
documented. They move in a pull request of their own, within two weeks of the weekly report
naming a newer release, or with a comment on the report's issue saying why not. Before it merges,
`tests/test_linear_solvers.py`, `tests/test_cudss_reuse.py` and `tests/test_valve_closure.py`
run on any GPU with each extra, `gpu-cu12` in an environment of its own
(`UV_PROJECT_ENVIRONMENT=/some/other/venv uv sync --extra dev --extra gpu-cu12`).
Warp's version is checked against the repository's use of it by the `warp-alignment` workflow
([WARP_ALIGNMENT](WARP_ALIGNMENT.md)).

**The gate for a move of the Warp, cuDSS, nvmath-python or CuPy pin**, and for a change to how
cuDSS is called. Since December 2026 the cuDSS settings are pinned and checked
([linear_solve.md](design/linear_solve.md), "Every cuDSS setting is pinned"), because cuDSS 1.0
changed a default (the matching) that made the valve runs 24 to 30 % longer (measured against the
matching off, December 19, 2026) and made a singular solve poison later ones (R11 of [restart.md](design/restart.md), section 13). The pull request that moves
a pin gives what rule 5 of the cuDSS rules asks ([linear_solve.md](design/linear_solve.md),
"Rules for every cuDSS solver"):

1. The read-back test, `tests/test_cudss_settings.py`, on a GPU with each extra. A release that
   changes a default or adds a parameter fails it until the table and `linear_solve.md` say what
   the new value is and why it is kept or pinned.
2. The four applications timed alone on one card, before and after the move, with the same
   checkout of everything else: `tools/time_applications.py run` on each, then `compare`. It
   gives the median wall time and analysis seconds of three runs each, and the counts (steps,
   iterations, reformations, factorizations, back-solves, failed steps, analyses), and flags a
   count that differs, a median wall time or analysis time slower than the spread of the runs
   before (but never more than 5 % of the median, so one slow run cannot hide a slowdown), and a
   run on a loaded host or one whose load is unknown (cuDSS's analysis runs on the host, so "alone" means the host too). Each flag is
   explained in the pull request; a slowdown beyond the spread, or counts that differ beyond the
   run-to-run variation of a GPU run, holds the move until the reason is known.
3. The comprehensive tier and the scoreboard compare on a GPU, as for any change to shared code
   ([testing](design/testing.md), section 8).

## Environment variables

| Variable | What it does | Where it is read |
| --- | --- | --- |
| `FEBIO_WARP_TEST_DEVICE` | The device the tests run on: `cpu` (the default), `cuda:0`, ... | `tests/support.py`; set by `tools/run_tests.py --device` |
| `FEBIO_WARP_TEST_LEVEL` | The test tier: `quick` (the default), `comprehensive` or `all` | `tests/support.py`; set by `tools/run_tests.py --tier` |
| `FEBIO_WARP_DEVICE` | The device of a run of the FEBio-style command (`febio-warp -i model.feb`) without `--device`: `cpu`, `cuda:0`, `auto`, ... Unset: Warp's current device. `python -m febio_warp run` does not read it | `src/febio_warp/febio_command.py` |
| `FEBIO_BIN` | The FEBio executable that makes a stored reference | `references/*/make_reference*.py`, `references/febio_suite/held_reference.py` (usage in `tools/build_febio.sh`) |
| `FEBIO_TEST_SUITE` | A checkout of the FEBio test suite; the tests that compare with its inputs are skipped without it | The tests that use the suite (`tests/test_*.py`) |
| `FEBIO_MODEL_REPOSITORY` | The folder of downloaded FEBio model repository projects | `src/febio_warp/runfile.py`, `src/febio_warp/remesh.py`, `tests/test_model_repository.py` |
| `WARP_CACHE_PATH` | Warp's kernel cache (read by Warp); recorded in the times file of `tools/run_tests.py` | Warp; `tools/run_tests.py` |
| `FEBIO_WARP_FBS_MODULE` | The folder of FEBio Studio's `fbs` Python module, for the tests that read plot files with FEBio Studio's reader | `tests/studio_support.py` |

## FEBio builds

FEBio, for new references and for comparisons, is built from source with MKL Pardiso by
`tools/build_febio.sh`, which says where it looks for MKL (`MKLROOT`). Which commit is for what is in
[verification.md](design/verification.md), section 4; the stored references state the build that
made them (`references/*/README.md`).
