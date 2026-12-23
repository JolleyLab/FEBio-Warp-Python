# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The exit codes of `febio_warp run`, for a script or a batch that calls it.

    0   the run completed and every file asked for was written
    1   the input is not runnable (the coverage report is printed), or the
        run ended in an error (Python's own code for one)
    2   refused before the run: nothing was solved or written
    3   the run completed, and a file asked for was not written: a time of
        `keep` with no State, or the record of a run file. The plot file and
        log data are there; running it again would solve the same again

FEBio has 0 and 1 only.
"""

COMPLETED = 0
NOT_RUN = 2
FILE_MISSING = 3
