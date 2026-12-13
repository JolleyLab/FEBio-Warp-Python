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
    def test_the_gpu_extra_pins_each_library(self):
        pins = tool.pinned_libraries((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(set(pins), set(tool.NVIDIA_LIBRARIES))
        for version in pins.values():
            self.assertRegex(version, r"^\d+(\.\d+)+$")

    def test_only_a_newer_release_is_a_difference(self):
        pins = {"nvmath-python": "1.0.1", "nvidia-cudss-cu13": "0.8.0.10", "cupy-cuda13x": "14.2.0"}
        latest = {"nvmath-python": "1.1.0", "nvidia-cudss-cu13": "0.8.0.10", "cupy-cuda13x": None}
        differences, notes = tool.compare_libraries(pins, latest)
        self.assertEqual([row[0].split()[0] for row in differences], ["nvmath-python"])
        self.assertEqual(differences[0][1:], ("==1.0.1", "1.1.0 is available"))
        self.assertEqual(len(notes), 1)
        self.assertIn("cupy-cuda13x", notes[0])


if __name__ == "__main__":
    unittest.main()
