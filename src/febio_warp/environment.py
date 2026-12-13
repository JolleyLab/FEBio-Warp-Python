# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""What this environment runs with: the cards, the driver and the libraries.

    python -m febio_warp info [--json]

`describe()` returns it as a dictionary, for a run's record; `report()` as
text. Versions are those of the installed distributions (importlib.metadata);
nothing is imported that the answer does not need, and a library that is
missing is reported as missing, not as an error. docs/compatibility.md says
what each library is for and what a card needs.
"""

import importlib.metadata as metadata
import importlib.util
import platform
import shutil
import subprocess

#: The distributions reported, by what they are for. Where a library has one
#: distribution per major version of CUDA, the one installed is reported.
LIBRARIES = {
    "febio_warp": ("febio-warp",),
    "numpy": ("numpy",),
    "scipy": ("scipy",),
    "warp": ("warp-lang",),
    "nvmath-python": ("nvmath-python",),
    "cudss": ("nvidia-cudss-cu13", "nvidia-cudss-cu12"),
    "cupy": ("cupy-cuda13x", "cupy-cuda12x"),
}

#: The compute capability below which Warp's CUDA 13 build does not run
#: (docs/compatibility.md).
CUDA13_MIN_COMPUTE_CAPABILITY = 7.5


def installed(*names: str) -> str | None:
    """The first of the distributions named that is installed, as "name version"."""
    for name in names:
        try:
            return f"{name} {metadata.version(name)}"
        except metadata.PackageNotFoundError:
            continue
    return None


def driver_version() -> str | None:
    """The NVIDIA driver's version (580.82.07, say), from nvidia-smi where it is on PATH."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.split()
    return lines[0] if lines else None


def describe() -> dict:
    """The environment as a dictionary: platform, libraries, Warp's CUDA and the cards."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {key: installed(*names) for key, names in LIBRARIES.items()},
        "driver": driver_version(),
        "warp_cuda_toolkit": None,
        "cuda_driver_api": None,
        "devices": [],
        "cudss_available": importlib.util.find_spec("nvmath") is not None
        and importlib.util.find_spec("cupy") is not None,
        "notes": [],
    }
    if importlib.util.find_spec("warp") is None:
        info["notes"].append('Warp is not installed: install the "warp" extra, or "gpu" for a GPU.')
        return info

    import warp as wp

    # Warp's greeting goes to stdout, where `info --json` writes; it is
    # printed at the INFO log level, so start Warp one level above.
    level = wp.config.log_level
    wp.config.log_level = max(level, wp.LOG_WARNING)
    try:
        wp.init()
    finally:
        wp.config.log_level = level
    if wp.is_cuda_available():
        info["warp_cuda_toolkit"] = ".".join(str(v) for v in wp.get_cuda_toolkit_version())
        info["cuda_driver_api"] = ".".join(str(v) for v in wp.get_cuda_driver_version())
    for device in wp.get_cuda_devices():
        cap = device.arch / 10.0
        info["devices"].append(
            {
                "alias": device.alias,
                "name": device.name,
                "compute_capability": f"{device.arch // 10}.{device.arch % 10}",
                "memory_gib": round(device.total_memory / 2**30, 1),
            }
        )
        toolkit = wp.get_cuda_toolkit_version()
        if toolkit[0] >= 13 and cap < CUDA13_MIN_COMPUTE_CAPABILITY:
            info["notes"].append(
                f"{device.alias} ({device.name}, compute capability {cap:.1f}) is below "
                f"{CUDA13_MIN_COMPUTE_CAPABILITY}, which this Warp build (CUDA {toolkit[0]}) needs: "
                "see docs/compatibility.md for the CUDA 12 build."
            )
    if info["devices"] and not info["cudss_available"]:
        info["notes"].append(
            'cuDSS is not installed, so a run on a GPU solves on one CPU core: install the "gpu" extra.'
        )
    return info


def report(info: dict | None = None) -> str:
    """The environment as text, one item per line."""
    info = describe() if info is None else info
    lines = [f"Python {info['python']} ({info['platform']})"]
    for key, value in info["libraries"].items():
        lines.append(f"{key + ':':15s}{value or 'not installed'}")
    lines.append(f"{'driver:':15s}{info['driver'] or 'unknown (nvidia-smi not found)'}")
    if info["warp_cuda_toolkit"]:
        lines.append(
            f"{'Warp CUDA:':15s}built with CUDA {info['warp_cuda_toolkit']}; "
            f"driver supports CUDA {info['cuda_driver_api']}"
        )
    if info["devices"]:
        for d in info["devices"]:
            lines.append(
                f"{d['alias'] + ':':15s}{d['name']}, compute capability {d['compute_capability']}, "
                f"{d['memory_gib']} GiB"
            )
    else:
        lines.append(f"{'devices:':15s}no CUDA device (runs on the CPU)")
    lines.append(f"{'linear solver:':15s}" + ("cuDSS on a CUDA device" if info["cudss_available"] else "SciPy (host)"))
    lines += [f"note: {n}" for n in info["notes"]]
    return "\n".join(lines)
