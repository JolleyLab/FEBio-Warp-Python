# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/check_warp_alignment.py: its reading of the NVIDIA library pins.

Without the network: the pins of the "gpu" extra as read from this
repository's pyproject.toml, and the rows reported for a newer release, an
equal one and one that could not be read.
"""

import importlib.util
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

# tools/ is not a package: load the script as a module.
_spec = importlib.util.spec_from_file_location("check_warp_alignment", ROOT / "tools" / "check_warp_alignment.py")
tool = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tool  # its dataclass looks its module up while the module runs
_spec.loader.exec_module(tool)


class LibraryPins(unittest.TestCase):
    def test_each_gpu_extra_pins_each_library(self):
        pins = tool.pinned_libraries((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        expected = {(extra, name) for extra, names in tool.NVIDIA_LIBRARIES.items() for name in names}
        self.assertEqual(set(pins), expected)
        for version in pins.values():
            self.assertRegex(version, r"^\d+(\.\d+)+$")

    def test_only_a_newer_release_is_a_difference_per_extra(self):
        # gpu-cu12 kept behind on nvmath-python: both extras are reported, each with its own pin.
        pins = {
            ("gpu", "nvmath-python"): "1.1.0",
            ("gpu", "cupy-cuda13x"): "14.2.0",
            ("gpu-cu12", "nvmath-python"): "1.0.1",
            ("gpu-cu12", "nvidia-cudss-cu12"): "0.8.0.10",
        }
        latest = {"nvmath-python": "1.2.0", "cupy-cuda13x": "14.2.0", "nvidia-cudss-cu12": None}
        differences, notes = tool.compare_libraries(pins, latest)
        self.assertEqual(
            differences,
            [
                ("nvmath-python in the `gpu` extra", "==1.1.0", "1.2.0 is available"),
                ("nvmath-python in the `gpu-cu12` extra", "==1.0.1", "1.2.0 is available"),
            ],
        )
        self.assertEqual(len(notes), 1)
        self.assertIn("nvidia-cudss-cu12", notes[0])


if __name__ == "__main__":
    unittest.main()
