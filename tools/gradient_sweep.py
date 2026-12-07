# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients of end displacements of a whole run: `febio_warp.sensitivity.sweep`, run from a checkout.

    uv run tools/gradient_sweep.py grad IN.feb OUT.json --preset PRESET --output SET_A

The same as `python -m febio_warp.sensitivity.sweep` (its docstring).
"""

from febio_warp.sensitivity.sweep import main

if __name__ == "__main__":
    main()
