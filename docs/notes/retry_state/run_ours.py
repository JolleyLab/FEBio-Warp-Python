"""Runs a case here and prints the iterates. No change to the package:

    python run_ours.py retry_beam.feb [cpu|cuda:5] [keep]

With `keep`, the beam's `begin_time_step` is replaced, in this process only,
by what FEBio does at the pin after a failed attempt: nothing of the beam's
points is put back, so R_p of the retried time step is the rotation the
failed attempt ended with, and the curvature is that attempt's too.
"""

import sys

import numpy as np
import warp as wp

from febio_warp.analysis.steps import build_system, run
from febio_warp.elements import beam_domain
from febio_warp.io import read_feb

path = sys.argv[1]
device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
keep = "keep" in sys.argv[3:]
wp.config.quiet = True
np.set_printoptions(precision=13)

if keep:
    cls = beam_domain.BeamDomain

    def begin_time_step(self):
        # FEElasticBeamMaterialPoint::Update: m_Rp = m_Rt, m_Ri = identity.
        wp.copy(self.Rp, self.R)
        wp.copy(self.Ri, self._identity)

    cls.begin_time_step = begin_time_step
    cls.rollback = lambda self: None

system = build_system(read_feb(path), device=device)
try:
    results = run(system, log=print)
except Exception as err:  # the run stops as FEBio's does, after max_retries
    print("stopped:", err)
else:
    for s in results.states:
        rot = "" if s.rotation is None else f" tip rotation {np.asarray(s.rotation)[-1]}"
        print(f"state t={s.time:.9g} tip u {np.asarray(s.displacement)[-1]}{rot}")
