# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Remesh the beam frame of a FEBio input: `febio_warp.remesh`, run from a checkout.

    uv run tools/remesh_frame.py in.feb out.feb --length 0.5
    uv run tools/remesh_frame.py --check tools/remeshed_tpvr_baseline.json [--out DIR]

The same as `python -m febio_warp.remesh` (its docstring).
"""

import sys

from febio_warp.remesh import main

if __name__ == "__main__":
    sys.exit(main())
