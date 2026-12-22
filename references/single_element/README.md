# Single-element references

Two FEBio spec 4.0 inputs, each one element, one material and prescribed nodal
displacements, used to exercise the whole path: read the input, build the
model, solve in Warp, write results. This follows Steve Maas's suggestion to
start from a small end-to-end example.

| Input | Element | Unknowns |
| --- | --- | --- |
| `hex8_neo_hookean.feb` | one hex8, `neo-Hookean`, mildly distorted | lateral displacement of the moved face (8) |
| `quad4_shell_neo_hookean.feb` | one quad4 `elastic-shell`, `neo-Hookean`, thickness 0.1 | in-plane y and back-face displacement of the moved edge (8) |

A third input, `hex8_pressure.feb`, is the gradient check case of the run path
template: one unit hex8, `neo-Hookean`, symmetry conditions on three faces and a
follower pressure on the top face. Its solution is homogeneous and has a closed
form (see `tests/test_run_path_pressure.py`). Its FEBio results in `febio/` are
from FEBio 4.13.0 built from source at commit `e4df3f8` by
an earlier `tools/build_febio.sh`, without MKL (same options as below). That build reproduces the
stored results of `hex8_neo_hookean.feb` exactly. FEBio's log reports 7, 9, 11
and 13 reformations for the four load steps.

`hex8_pressure_autostep.feb` is the same model with FEBio's automatic time
stepper and must points. `febio/hex8_pressure_autostep_steps.txt` lists the time
and iteration count of each converged step from the same build.

All use `max_ups` 0 (full Newton) and tolerances tighter than FEBio's defaults,
so each code converges well below the comparison tolerance.

## FEBio results in `febio/`

Produced by running these inputs unchanged in FEBio 4.13.0, built from source
at commit `552138d` with GCC, without Intel MKL (skyline linear solver). This is
a provisional build, not an official release; regenerate on a release build
before relying on these beyond this draft.

- `*.xplt`: FEBio's plot file (single precision).
- `*_nodes.txt`, `*_elements.txt`: FEBio log data, displacement and
  element-average stress, at the 12 significant digits FEBio prints.

To regenerate: `febio4 -i hex8_neo_hookean.feb` and the same for the shell, in
this folder, then move the outputs into `febio/`.

## FEBio-Warp results in `febio_warp/`

`*_warp.xplt`: the plot files FEBio-Warp writes for the same two inputs, kept
here so they can be opened in FEBio Studio next to FEBio's own. FEBio Studio's
reader loads them as it loads FEBio's (`tests/test_febio_studio_plot_files.py`);
they have not been opened in the FEBio Studio window yet. Read back with `read_xplt`, they match
FEBio's files in dictionary, nodes and state times; the files differ in size
by the length of the software name.

To regenerate: `python -m febio_warp run hex8_neo_hookean.feb -o
febio_warp/hex8_neo_hookean_warp.xplt`, and the same for the shell.
