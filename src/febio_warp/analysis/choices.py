# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The choices a run makes where FEBio-Warp can differ from FEBio, by area.

FEBio decides the inputs, the formulations and the outputs. In a few areas
this code has a form that suits a GPU and gradients better than FEBio's, and
FEBio's form beside it. Each such area has one argument of `build_system`
with FEBio's behavior as one of its values. This module is the one list of
them: the argument, the values, which is the default, which is FEBio's and
which is the one of the preset of this code.

    build_system(model)                          the defaults below
    build_system(model, contact="smooth")        the smooth contact potential
    build_system(model, **FEBIO)                 FEBio's value in every area
    build_system(model, **FEBIO_4_13)            FEBio 4.13.0's form where a choice exists
    build_system(model, **FEBIO_WARP)            the preset of this code

The rule (issue 70, with Steve Maas). An existing FEBio input is run as
FEBio would run it: a default differs from FEBio's value only where the
input is silent, the converged solution is the same, and the difference was
measured and written down (docs/design/deviations.md, "Defaults, and
FEBio's value for each"). No default does: the exact tangents
of mass damping and of the slide-line are FEBio's own since its commits
95263fa and e71ed38 (develop, after 4.13.0). FEBio 4.13.0, which the stored references were made
with, has the earlier forms; they stay as the values "febio-4.13", and
FEBIO_4_13 (`--preset febio_4_13`) asks for them, to follow the iteration
counts of those references. A formulation that differs substantially has a
name of its own (the contact type `smooth contact potential`). The settings
that suit this code, where they are not FEBio's, are a preset of the run,
FEBIO_WARP: `--preset febio_warp` on the command line. They are not written
into the input, which should not need to know which solver runs it.

Which settings a run uses is said where it is run: `describe` prints the
choices of a system, with the ones that change the model first, and the
coverage report of the system has a row for each value in use that is not
FEBio's.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    """One area with more than one form.

    Args:
        area: What it is about, in a word or two.
        argument: The keyword of `build_system`.
        default: The value used when the argument is not given.
        febio: The value that gives FEBio's behavior.
        febio_4_13: The value that gives the behavior of FEBio 4.13.0, where
            FEBio has changed since (FEBIO_4_13). The stored references and
            the iteration counts in the tests are of 4.13.0.
        values: Each value with one line on what it is.
        why: Why the default is what it is, with where it was measured.
        febio_warp: The value of the preset of this code, where that is not
            the default (FEBIO_WARP; a run asks for it).
        changes_model: The values that change the model, and so the
            converged solution, and not only the path to it. `describe`
            puts them first.
        retired: Earlier values that are refused, each with the message
            that says which values replace it, so that no call changes its
            behavior without being looked at.
        brief: Each value other than the default with a short clause for a
            reader, the table of docs/design/deviations.md, section 0
            (tools/render_registers.py).
        rows: The ids of the rows that describe the area's difference from
            FEBio, where it has one: an A id is a row of the register of
            additions, docs/design/beyond_febio.md; any other id is a row of
            docs/design/deviations.md.
    """

    area: str
    argument: str
    default: str
    febio: str
    values: dict
    why: str
    febio_warp: str | None = None
    febio_4_13: str | None = None
    changes_model: tuple = ()
    retired: dict | None = None
    brief: dict | None = None
    rows: tuple = ()


CHOICES = (
    Choice(
        area="contact potential",
        argument="contact",
        brief={
            "febio-4.13": "the law of FEBio 4.13.0, weights of the current surface",
            "smooth": "every contact potential as the smooth form",
        },
        rows=("5", "5a", "20a", "A8"),
        default="febio-dev",
        febio="febio-dev",
        febio_4_13="febio-4.13",
        febio_warp="smooth",
        changes_model=("smooth",),
        retired={
            "febio": (
                'contact="febio" is no longer a value: FEBio changed its contact potential after 4.13.0 '
                '(develop, commit 95d1998a). Say which law: "febio-dev" (FEBio\'s law since that '
                'commit, the default) or "febio-4.13" (the law of FEBio 4.13.0, which the stored references have)'
            ),
        },
        values={
            "febio-dev": (
                "the interfaces as the input has them: a contact potential is FEBio's FEContactPotential as on "
                "FEBio develop since its commit 95d1998a: the normal test w_tol, FEBio's contact "
                "points, and weights of the reference surface, so the force is the gradient of an energy and the "
                "stiffness its derivative for a fixed set of pairs, and R0_min a test of each point pair too (its "
                "commit f1a2b86); an edge-to-surface contact potential likewise "
                "FEBio's since its commit a2a2bdac, with R0_min as a distance. A smooth contact "
                "potential (FEBio-Warp only) is the smooth form"
            ),
            "febio-4.13": (
                "the same with the weights of FEBio through 4.13.0, for both interfaces: those of the current "
                "configuration, not differentiated, so the stiffness is not the derivative of the force; and R0_min "
                "decides on element pairs only. The laws of the stored references"
            ),
            "smooth": (
                "every contact potential of the input as the smooth form: no normal test w_tol; pairs excluded by "
                "neighbors and by reference distance; weights of the reference configuration; contact points by "
                "facet size; the pair list kept over iterates"
            ),
        },
        why=(
            "FEBio's law is the default, as FEBio develop has it since commit 95d1998a: weights of the reference "
            "surface (Steve Maas: the current weights of 4.13.0 were not differentiated, a bug). It changes the "
            "converged solution against FEBio 4.13.0 by 1e-3 to 1.8e-2 of the largest displacement on the small "
            "cases measured (docs/design/contact_in_run.md, section 8). The "
            "smooth form is another model, so it has a name of its own and has to be asked for. It is the form of "
            "the preset of this code: a smooth contact energy with an exact tangent, which gradients through "
            "closure need, and the open mitral input closes with it in 58 s on a Tesla P100, where the law of "
            "4.13.0 stops near time 0.0135 in this code as it does in FEBio 4.13.0 "
            "(findings/2026-12-01_mitral-closure-contact-forms.md)"
        ),
    ),
    Choice(
        area="contact step limit",
        argument="contact_step_limit",
        brief={"R_out": "for every contact potential, a step that moves a node farther than R_out is cut"},
        rows=("6",),
        default="febio",
        febio="febio",
        values={
            "febio": (
                "none for FEBio's interfaces (contact potential as FEBio's law, edge-to-surface contact "
                "potential): the line search decides the step, as in FEBio. The smooth form keeps its limit"
            ),
            "R_out": (
                "for every contact potential: a step in which a node moves farther than R_out in one iterate is "
                "rejected and cut, since beyond R_out a point can pass through a surface unseen"
            ),
        },
        why=(
            "FEBio has no such rule, and with a quasi-Newton strategy the rule cuts steps that FEBio's line search "
            "would shorten and take. On the open mitral input with FEBio's law neither value is the more robust "
            "(docs/design/deviations.md, row 6)"
        ),
    ),
    Choice(
        area="mass damping tangent",
        argument="damping_tangent",
        brief={
            "exact": "the derivative of the damping force on every domain and nothing in a static step, as the adjoint uses",
            "febio-4.13": "the stiffness of FEBio 4.13.0, C / dt per unit mass",
            "consistent": "that of 4.13.0 with one sign for every domain",
        },
        rows=("1",),
        default="febio",
        febio="febio",
        febio_4_13="febio-4.13",
        febio_warp="exact",
        values={
            "febio": (
                "FEBio's stiffness since its commit 95263fa (develop, after 4.13.0): C gamma / (beta dt) per "
                "unit mass, times alpha_f on solid and shell domains and not on trusses "
                "(FELinearTrussDomain::BodyForceStiffness), and added in a static step too"
            ),
            "exact": (
                "the derivative of the damping force, C gamma / (beta dt) times alpha_f per unit mass on every "
                "domain, and nothing in a static step; the tangent the adjoint always uses"
            ),
            "febio-4.13": (
                "the stiffness of FEBio through 4.13.0, C / dt per unit mass, with the sign of each domain as "
                "there (the shell domain opposite to the others)"
            ),
            "consistent": "the stiffness of FEBio 4.13.0 with one sign for every domain",
        },
        why=(
            "FEBio's value, so that a run takes FEBio's iterations and time steps. It differs from the "
            "derivative only where alpha_f < 1 on trusses and in a static step; there the derivative converges "
            "faster (damped chords at rhoi 0.5, C = 100: 65 iterations against FEBio's 406), so the preset of this code "
            'takes "exact" (docs/design/dynamics.md, decision D4)'
        ),
    ),
    Choice(
        area="slide-line tangent",
        argument="slide_line_tangent",
        brief={"febio-4.13": "the stiffness of FEBio 4.13.0, w eps (I - t t^T)"},
        rows=("8a",),
        default="exact",
        febio="exact",
        febio_4_13="febio-4.13",
        values={
            "exact": (
                "the second derivative of the constraint's energy, also where the secondary line moves or ends; "
                "FEBio's stiffness since its commit e71ed38 (develop, after 4.13.0)"
            ),
            "febio-4.13": (
                "ContactNodalStiffness of FEBio through 4.13.0, w eps (I - t t^T): the exact one in a special case"
            ),
        },
        why=(
            "FEBio's value since its commit e71ed38, and one tangent for Newton and for the adjoint. The same "
            "solution as with the stiffness of 4.13.0 in fewer iterations, 47 against 105 on the generated "
            "case, in FEBio as here (docs/design/shape_enforcement.md)"
        ),
    ),
    Choice(
        area="nonlinear strategy",
        argument="nonlinear",
        brief={
            "newton": "full Newton whatever the input asks",
            "reuse": "full Newton, an earlier tangent's factors preconditioning a Krylov solve (cuDSS)",
        },
        rows=("2",),
        default="input",
        febio="input",
        values={
            "input": (
                "what the input asks in qn_method, as FEBio runs it: BFGS or Broyden updates between reformations, "
                "FEBio's reformation rules"
            ),
            "newton": "full Newton: the tangent reformed and factored in every iteration, whatever the input asks",
            "reuse": (
                "full Newton with the factors of an earlier tangent as the preconditioner of a Krylov solve "
                'with the current one (the linear solver "cudss-reuse"; a CUDA device with cuDSS)'
            ),
        },
        why=(
            "FEBio's value: the solver settings of an input are followed unless a run asks for something else by "
            "name. On the two application inputs measured it is also faster than full Newton "
            "(docs/design/linear_solve.md, section 6 and decision L6)"
        ),
    ),
    Choice(
        area="material tangent",
        argument="material_tangent",
        brief={"exact": "the derivative of the stress, with no tangent_scale applied"},
        rows=("3",),
        default="febio",
        febio="febio",
        febio_warp="exact",
        values={
            "exact": "the derivative of the stress: a material's tangent_scale is not applied, whatever its value",
            "febio": (
                "FEBio's tangent: the exact one, and for a material with tangent_scale (isotropic Lee-Sacks) "
                "FEBio's scaled term in the tangent of the iteration; the adjoint keeps the exact one"
            ),
        },
        why=(
            "FEBio's value: a tangent_scale the input states is applied, and one it does not state is 1, with "
            "which the two tangents are one. Where it was measured the setting costs iterations (the shell patch: "
            "1,397 with the exact tangent and 1,702 with tangent_scale 2, tests/test_tangent_scale.py; "
            "the valve closure with 10: about ten iterations a step and nearly twice the time, "
            "docs/design/linear_solve.md, section 6), so a model of our own leaves it at 1"
        ),
    ),
    Choice(
        area="tension-only springs",
        argument="springs",
        brief={"smooth": "the slack corner rounded over spring_smoothing_length, which must be given"},
        rows=("A4",),
        default="febio",
        febio="febio",
        changes_model=("smooth",),
        values={
            "febio": "the springs as the input has them",
            "smooth": (
                "the corner at the slack length rounded over spring_smoothing_length, which must be given; "
                "for optimization"
            ),
        },
        why="FEBio's law is the default: rounding changes the model by a length only the user can choose",
    ),
    Choice(
        area="trusses in compression",
        argument="trusses",
        brief={
            "tension-only": "every linear truss carries nothing in compression",
            "smooth": "tension-only with the corner rounded over truss_smoothing_strain",
        },
        rows=("A2", "A3"),
        default="febio",
        febio="febio",
        changes_model=("tension-only", "smooth"),
        values={
            "febio": "the trusses as the input has them: FEBio's linear truss carries compression",
            "tension-only": (
                "every linear truss part carries nothing below a stretch of 1, as a chord does; the same "
                "while it is stretched"
            ),
            "smooth": (
                "tension-only with the corner at a stretch of 1 rounded over truss_smoothing_strain, which "
                "must be given; for optimization"
            ),
        },
        why=(
            "FEBio's law is the default: whether a truss is a chord that goes slack, and how far a corner "
            "may be rounded, are for the user to say (docs/design/trusses_and_springs.md, section 13)"
        ),
    ),
    Choice(
        area="beam points after a failed time step",
        argument="beam_retry",
        brief={"restored": "beam integration points return to the last converged state after a failed time step"},
        rows=("8l",),
        default="febio",
        febio="febio",
        changes_model=("restored",),
        values={
            "febio": (
                "the integration points of a linear-beam part keep the rotation and the curvature a failed attempt "
                "left, and the retried time step starts from them: FEBio does not write them to the dump it reads "
                "back after a failure (FEElasticBeamMaterialPoint has no Serialize, at e4df3f8 and on develop at "
                "a2a2bdac)"
            ),
            "restored": (
                "they return to the last converged state, as the nodes do. The same displacements in the cases measured (bending in one plane); the nodal "
                "rotations of a beam after a retry differ from FEBio's, which are off by what the failed attempt "
                "left, and a time step FEBio cannot recover after a failure can converge"
            ),
        },
        why=(
            "FEBio's behavior is the default, so that a run with retries follows FEBio's iterates, times and "
            "nodal rotations (E7 of the edge-to-surface sliding contact: all 31 states with it, 17 without). "
            "It looks like an omission in FEBio and is kept as FEBio has it until FEBio changes "
            "(docs/design/beams.md, 'A failed time step'; docs/design/deviations.md)"
        ),
    ),
    Choice(
        area="beam element",
        argument="beams",
        brief={"invariant": "every line2 beam part as this code's invariant-beam"},
        rows=("A20",),
        default="febio",
        febio="febio",
        febio_warp="invariant",
        changes_model=("invariant",),
        values={
            "febio": (
                "the beam parts as the input has them: FEBio's `linear-beam` element, and the `invariant-beam` "
                "element of this code only where the input names that domain type"
            ),
            "invariant": (
                "every line2 part with a beam material as the `invariant-beam` of this code (one section at the "
                "middle of the element, strains of the relative rotation of its nodes, a state that is a function "
                "of the nodal unknowns, so gradients pass through it). Not FEBio's element: the deployed shape "
                "differs from FEBio's by the error of each element at the mesh density. A line3 part keeps "
                "FEBio's element. A node may not turn through a whole turn"
            ),
        },
        why=(
            "FEBio's element is the default, so an input runs as FEBio runs it. The invariant beam is the frame "
            "of the preset of this code: FEBio's beam keeps a point "
            "rotation that depends on the iterates, by design, so no gradient passes through it "
            "(docs/design/beams.md, sections 6 and 12), and its two-node element is too stiff in bending on a "
            "coarse mesh"
        ),
    ),
    Choice(
        area="edge-to-surface sliding contact",
        argument="edge_contact",
        brief={"closest": "every edge-to-surface sliding contact as this code's closest-point form"},
        rows=("A22",),
        default="febio",
        febio="febio",
        febio_warp="closest",
        changes_model=("closest",),
        values={
            "febio": (
                "FEBio's interface (FEEdgeToSurfaceSlidingContact): a node of the edge is projected onto a facet "
                "and pushed along that facet's normal. Where a node rests on the edge between two facets that make "
                "a valley seen from the edge, the force jumps from one normal to the other as the node changes "
                "facet, and the residual has no root there: Newton stalls, whatever the time step"
            ),
            "closest": (
                "this code's `edge-to-surface sliding` (contact/edge_sliding.py) in its place: points along the "
                "edge, a penalty on the distance to the closest point of the surface, whose direction turns "
                "continuously across a valley between facets (at a ridge it jumps, as FEBio's does), and the exact "
                "tangent. Not FEBio's interface: Gauss points of the segments in place of the nodes, a quad4 facet "
                "as two triangles, a reach of the longest facet edge behind the surface, a rounded open rim (a point "
                "beyond its width is free), no friction"
            ),
        },
        why=(
            "FEBio's interface is the default, so an input runs as FEBio runs it. The closest-point form is "
            "that of this code's preset: on the remeshed baseline of model repository project 152 a wire node "
            "came to rest in the valley between two vessel facets and FEBio's form stalled there with either beam "
            "(docs/design/beams.md, 'Robustness'); a converged state of the continuous form is a root of the "
            "residual, which the adjoint needs"
        ),
    ),
    Choice(
        area="line search",
        argument="line_search",
        brief={
            "edge-contact": '"bracket" in a model with an edge-to-surface sliding contact, "febio" elsewhere',
            "bracket": "brackets the root of the work where the full step overshoots, to the same converged states",
        },
        default="febio",
        febio="febio",
        febio_warp="edge-contact",
        values={
            "febio": (
                "FEBio's (FELineSearch): from the full step down, the first step whose work along the increment "
                "is within lstol of the work at its start, by quadratic interpolation"
            ),
            "edge-contact": (
                "\"bracket\" in a model with an edge-to-surface sliding contact (FEBio's interface or this code's), "
                '"febio" in any other, including one whose edge contact is the edge-to-surface contact potential; '
                "the run says which it uses (`line_search_in_use`)"
            ),
            "bracket": (
                "the full step on FEBio's rule; where the work along it has the sign opposite to that at its start "
                "(the step overshoots), its root between the two is bracketed until the work is within half of "
                "that at the start (or lstol, if smaller); elsewhere FEBio's. A step below lsmin is not taken as "
                "converged; lstol 0 switches it off, as FEBio's. The step length only: the same converged states"
            ),
        },
        why=(
            "FEBio's search is the default, so a run follows FEBio's iterates. With FEBio's lstol of 0.9 a "
            "step that overshoots a wall the tangent does not see yet is cut to about a tenth at every "
            "iteration, and the residual falls by a tenth an iteration: a wire sliding into the valley between "
            "two facets ran out of reformations on a correct tangent, and passes with the bracket ("
            "docs/design/beams.md, 'Robustness'). The preset has it only where the model has an "
            'edge contact: it switches with edge_contact="closest", since FEBio\'s beam '
            "stalls in the same valley; elsewhere (a clip, a valve) the bracket makes a release path depend on "
            "rounding, and the preset keeps FEBio's search there"
        ),
    ),
    Choice(
        area="edge contact pattern",
        argument="contact_pattern",
        brief={
            "neighbours": 'the same values on a wider pattern, so that "cudss-lazy" keeps its analysis',
            "near": "the same, wider still, built only at a new analysis",
        },
        default="pairs",
        febio="pairs",
        values={
            "pairs": (
                "the blocks of the pairs in hand: each point (node) with a facet, by its facet's nodes, zero while "
                "it does not press. The values of FEBio's interface"
            ),
            "neighbours": (
                'the same values on a wider pattern, for the linear solver "cudss-lazy": zero blocks over a '
                "pressing point and the nodes of the facets around its facet, so a slide to the next facet keeps "
                "the analysis; the zero blocks of points more than a mean facet edge clear left out "
                "(contact/pattern.py). The same matrix, solves and run; with another solver only more fill"
            ),
            "near": (
                'as "neighbours", with the zero blocks for every point within a mean facet edge of the surface, '
                "pressing or not, and handed to the solver only when it makes a new analysis (contact/pattern.py). "
                'The same matrix, solves and run; with rigid bodies or eliminated constraints, "neighbours"'
            ),
        },
        why=(
            "the pattern of the pairs is what FEBio assembles. The wider one is a solver option, exact, and pays "
            'only with "cudss-lazy": on the baseline of model repository project 152, 0.37 of the wall time '
            'of "cudss" against 0.60 with the pairs\' pattern, the same steps, iterations and end state '
            "(findings/2026-12-07_cudss-lazy-neighbours.md). The adjoint gradient is the same with either pattern, "
            'on the CPU and with "cudss-lazy" (tests/test_contact_pattern.py, Gradients: within 1.5e-11 of the '
            "largest entry of each array). In no physics preset; every linear preset but fp64 has it "
            '(LINEAR_PRESETS). "near" is in no preset'
        ),
    ),
    Choice(
        area="hex8 and tet4 solids",
        argument="solids",
        brief={"warp.fem": "the same elements through warp.fem, the implementation that cross-checks"},
        default="dedicated",
        febio="dedicated",
        values={
            "dedicated": (
                "the kernels of the brick domain, as FEBio's elastic solid domain: hex8 with FEBio's eight "
                "points, tet4 with its one point (FE_TET4G1)"
            ),
            "warp.fem": "the same elements through warp.fem, the second implementation that cross-checks the first",
        },
        why=(
            "both follow FEBio's formulation and give the same residual, tangent and mass to round-off; the "
            "dedicated kernels also have FEBio's tangent_scale, material geometry at the integration point "
            "(prestrain constraints) and the strain outputs (docs/design/elements.md, section 3)"
        ),
    ),
)

#: The arguments of `build_system` that give FEBio's behavior in every area:
#: build_system(model, **FEBIO).
FEBIO = {c.argument: c.febio for c in CHOICES}
#: FEBio's behavior as of 4.13.0 (the pinned reference build, commit e4df3f8),
#: where FEBio has changed since: the stiffness of mass damping and of the
#: slide-line as they were before FEBio's commits 95263fa and e71ed38, and
#: the contact potentials. Not a replica of 4.13.0: a material is the same
#: with every preset, so Arruda-Boyce, the Yeoh tangent and the ranges of a
#: few constants are FEBio develop's (docs/design/deviations.md, rows 8ab,
#: 8i and 8ac). What a
#: comparison of iteration counts with a stored reference asks for:
#: build_system(model, **FEBIO_4_13), `--preset febio_4_13`.
FEBIO_4_13 = {c.argument: c.febio_4_13 or c.febio for c in CHOICES}
#: The defaults: what build_system(model) uses.
DEFAULTS = {c.argument: c.default for c in CHOICES}
#: The preset of this code: build_system(model, **FEBIO_WARP), or
#: `--preset febio_warp` of the runner. The values that suit this code where
#: they are not the defaults (each Choice's `febio_warp`): the smooth contact
#: potential, the exact tangents of the material and of mass damping, the
#: invariant beam, the closest-point edge contact, and the bracketing line
#: search where the model has an edge contact. Not "the best": which settings
#: are best depends on the model (Steve Maas, issue 70). The linear solve is
#: not in it: that is a linear preset (LINEAR_PRESETS).
FEBIO_WARP = {c.argument: c.febio_warp or c.default for c in CHOICES}
#: The model types of an edge-to-surface sliding contact: FEBio's interface
#: and this code's (contact/edge_to_surface_sliding.py, contact/edge_sliding.py).
EDGE_CONTACT_TYPES = ("edge-to-surface sliding contact", "edge-to-surface sliding")


def line_search_in_use(value: str, types) -> str:
    """The line search a run uses: `value`, the choice, except "edge-contact",
    which is "bracket" where `types` (the types of the model's contact and
    constraint records) has an edge-to-surface sliding contact and "febio"
    elsewhere."""
    if value != "edge-contact":
        return value
    return "bracket" if set(types) & set(EDGE_CONTACT_TYPES) else "febio"


#: The named sets a run can ask for.
PRESETS = {"febio": FEBIO, "febio_4_13": FEBIO_4_13, "febio_warp": FEBIO_WARP}

#: The settings of the linear solve that a linear preset sets, in the order
#: the run's log names them. `contact_pattern` is an argument of
#: `build_system`; the others are arguments of `run`. `analysis_gate` and
#: `pattern_pad` of "cudss-lazy" and `stagnation_fp64_after` of refine
#: "stagnation" are for exploration; `nd_nlevels`, the levels of cuDSS's
#: nested dissection, and `constrained_rows` of "cudss-lazy" change the
#: time of a solve and not its solution. A preset that does not list one
#: of these five leaves it unset (LINEAR_OPTIONAL_KEYS).
LINEAR_KEYS = (
    "linear_solver",
    "contact_pattern",
    "factor_dtype",
    "refine",
    "pivot",
    "symmetric",
    "analysis_gate",
    "pattern_pad",
    "stagnation_fp64_after",
    "nd_nlevels",
    "constrained_rows",
)
#: The keys of LINEAR_KEYS a preset may leave out: `expand` gives them as
#: None, not set, which `run` takes as their defaults (cudss.ANALYSIS_GATE
#: 0, cudss.PATTERN_PAD "none", cudss.STAGNATION_FP64_AFTER, cuDSS's own
#: levels, cudss.CONSTRAINED_ROWS "keep").
LINEAR_OPTIONAL_KEYS = ("analysis_gate", "pattern_pad", "stagnation_fp64_after", "nd_nlevels", "constrained_rows")
#: The named linear-solve bundles a run can ask for beside the physics preset
#: (`--linear-preset`, the run-file key `linear_preset`). None changes the
#: model or the converged solution: they choose how the tangent is factored
#: (docs/design/linear_solve.md, "Linear presets"). A run that names none
#: runs as before them: "auto", the contact pattern of its physics preset,
#: and the module's factor settings (FP64, no refinement unless changed).
#: The names are mechanical: a name reads as its keys ("-gated": an
#: analysis gate of 0.1 with the "keep_last" padding). Every preset keeps
#: cuDSS's own pivoting ("AUTO"); another (`pivot`) is given by itself, for
#: exploration. A name ending in "-symmetric" has the symmetric type (LDL^T,
#: `symmetric`), a checked claim that the model's stiffness is symmetric;
#: the others keep the general type (LU). What each is for, and its status,
#: is LINEAR_PRESET_INFO; docs/solver_options.md has the table rendered from
#: both (`presets_table`).
LINEAR_PRESETS = {
    "fp64": {
        "linear_solver": "auto",
        "contact_pattern": "pairs",
        "factor_dtype": "float64",
        "refine": 0,
        "pivot": "AUTO",
        "symmetric": False,
    },
    "fp64-lazy": {
        "linear_solver": "cudss-lazy",
        "contact_pattern": "neighbours",
        "factor_dtype": "float64",
        "refine": 0,
        "pivot": "AUTO",
        "symmetric": False,
    },
    "fp64-lazy-symmetric": {
        "linear_solver": "cudss-lazy",
        "contact_pattern": "neighbours",
        "factor_dtype": "float64",
        "refine": 0,
        "pivot": "AUTO",
        "symmetric": True,
    },
    "fp32-refine1": {
        "linear_solver": "cudss-lazy",
        "contact_pattern": "neighbours",
        "factor_dtype": "float32",
        "refine": 1,
        "pivot": "AUTO",
        "symmetric": False,
    },
    "fp32-auto": {
        "linear_solver": "cudss-lazy",
        "contact_pattern": "neighbours",
        "factor_dtype": "float32",
        "refine": "auto",
        "pivot": "AUTO",
        "symmetric": False,
    },
    "fp32-stagnation-symmetric": {
        "linear_solver": "cudss-lazy",
        "contact_pattern": "neighbours",
        "factor_dtype": "float32",
        "refine": "stagnation",
        "pivot": "AUTO",
        "symmetric": True,
    },
    "fp32-refine0-gated": {
        "linear_solver": "cudss-lazy",
        "contact_pattern": "neighbours",
        "factor_dtype": "float32",
        "refine": 0,
        "pivot": "AUTO",
        "symmetric": False,
        "analysis_gate": 0.1,
        "pattern_pad": "keep_last",
    },
    "fp32-refine0-gated-symmetric": {
        "linear_solver": "cudss-lazy",
        "contact_pattern": "neighbours",
        "factor_dtype": "float32",
        "refine": 0,
        "pivot": "AUTO",
        "symmetric": True,
        "analysis_gate": 0.1,
        "pattern_pad": "keep_last",
    },
}

#: The status a linear preset can have: "default", the solve of a run
#: without one; "supported", for results to report; "exploration only",
#: for measuring speed, a result made so not one to report.
LINEAR_PRESET_STATUSES = ("default", "supported", "exploration only")


@dataclass(frozen=True)
class LinearPresetInfo:
    """What a linear preset is for, beside its keys (LINEAR_PRESETS).

    Args:
        status: One of LINEAR_PRESET_STATUSES.
        when: When to use it, in a sentence.
    """

    status: str
    when: str


#: The status and use of each preset of LINEAR_PRESETS, in its order. The
#: speeds are those of tools/measure_newton.py on the three public mitral
#: inputs of examples/ (cuDSS 1.0.0), each setting with fp64's Newton
#: counts and an end state within 2e-12 mm of fp64's; not the gated ones,
#: whose factored matrix can differ from the tangent.
LINEAR_PRESET_INFO = {
    "fp64": LinearPresetInfo("default", "Results to report; runs on a CPU as well. A run without a preset solves so"),
    "fp64-lazy": LinearPresetInfo(
        "supported",
        "The same results, faster where contact changes the pattern often; 1.16-1.23 times as fast as fp64 on "
        "the public mitral inputs on a GPU with high FP64 throughput, 1.03-1.31 on GPUs with low",
    ),
    "fp64-lazy-symmetric": LinearPresetInfo(
        "supported",
        "fp64-lazy on a model with a symmetric stiffness; LDL^T can cost less than LU where factorization "
        "dominates the run (a large model). On the public mitral inputs the symmetric type alone was 0.95-1.01 "
        "times as fast as fp64, no gain. The run checks the matrix and refuses one that is not symmetric",
    ),
    "fp32-refine1": LinearPresetInfo(
        "exploration only",
        "Measuring speed. FP32 factors pay on GPUs with low FP64 throughput (1.22-1.36 times as fast as fp64 on "
        "the public mitral inputs), less on one with high (1.10-1.13, behind fp64-lazy); no gradients",
    ),
    "fp32-auto": LinearPresetInfo(
        "exploration only",
        "Measuring speed with the accuracy guarded; FP64 factors for the rest of the run where refinement stalls; "
        "no gradients",
    ),
    "fp32-stagnation-symmetric": LinearPresetInfo(
        "exploration only",
        "Measuring speed on a model with a symmetric stiffness; no gradients. Slower than fp64 on one of the "
        "public mitral inputs on every GPU measured",
    ),
    "fp32-refine0-gated": LinearPresetInfo(
        "exploration only",
        "Screening many forward runs fast where contact changes the pattern often: fewer analyses, by leaving "
        "small contact blocks out of the factored matrix; no gradients. Check the end state against fp64",
    ),
    "fp32-refine0-gated-symmetric": LinearPresetInfo(
        "exploration only",
        "fp32-refine0-gated on a model with a symmetric stiffness; LDL^T can cost less than LU where "
        "factorization dominates the run (a large model). The run checks the matrix and refuses one that is not "
        "symmetric",
    ),
}

#: The old names of presets, still accepted wherever a name is (the command
#: line, a run file, `expand`): each expands to the preset it names here,
#: and a run's line says both.
LINEAR_PRESET_ALIASES = {
    "fp32-copy-fp64-refine": "fp32-refine1",
    "fp32-copy-fp64-auto": "fp32-auto",
    "fp32-copy-fp64-stagnation-symmetric": "fp32-stagnation-symmetric",
}

#: The prefixes of the built-in names, which the name of a registered preset,
#: in any case, may not start with.
RESERVED_PREFIXES = ("fp32", "fp64")

#: The order of the statuses, highest first: a registered preset may not
#: claim one above its base's.
_STATUS_RANK = {status: rank for rank, status in enumerate(LINEAR_PRESET_STATUSES)}


def _exploration_only(values: dict) -> bool:
    """Whether the keys `values` (all of LINEAR_KEYS; one of
    LINEAR_OPTIONAL_KEYS may be absent or None, unset) make a solve that is
    exploration only by themselves: FP32 factors (and so a refinement rule,
    and `stagnation_fp64_after` with it), pivoting other than cuDSS's own
    "AUTO", or an `analysis_gate` of "cudss-lazy" above 0. The padding
    (`pattern_pad`) alone adds zero blocks only, and is not."""
    gate = values.get("analysis_gate")
    return values["factor_dtype"] == "float32" or values["pivot"] != "AUTO" or (gate is not None and gate > 0)


@dataclass(frozen=True)
class RegisteredPreset:
    """A linear preset added by `register_linear_preset`: a built-in preset
    with keys given over it.

    Args:
        base: The built-in preset it starts from (a key of LINEAR_PRESETS).
        overrides: ((key, value), ...) in the order of LINEAR_KEYS, a
            `refine` resolved where only `factor_dtype` was given.
        info: Its status and use.
    """

    base: str
    overrides: tuple
    info: LinearPresetInfo

    def describe(self) -> str:
        """`base + key=value, ...`, as a run's line says it."""
        if not self.overrides:
            return self.base
        said = ", ".join(f"{key}={_shown(value)}" for key, value in self.overrides)
        return f"{self.base} + {said}"


#: The presets added by name (register_linear_preset), by name.
_REGISTERED: dict[str, RegisteredPreset] = {}


def _shown(value) -> str:
    """A value of a key as a run file writes it: "text", true, 1."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return f'"{value}"' if isinstance(value, str) else str(value)


def _check_given(given: dict) -> None:
    """Raise ValueError for a key that is not one of LINEAR_KEYS, or a
    value that is not one of the area's (contact_pattern) or of cudss.PIVOTS
    (pivot), or a `symmetric` that is not a bool: the checks of a setting
    given by itself."""
    unknown = set(given) - set(LINEAR_KEYS)
    if unknown:
        raise ValueError(f"{sorted(unknown)} are not settings of the linear solve; they are {', '.join(LINEAR_KEYS)}")
    if "contact_pattern" in given:
        check("contact_pattern", given["contact_pattern"])
    if "pivot" in given:
        from ..solvers.linear.cudss import check_pivot

        check_pivot(given["pivot"])
    if "symmetric" in given:
        from ..solvers.linear.cudss import check_symmetric

        check_symmetric(given["symmetric"])
    if "analysis_gate" in given or "pattern_pad" in given:
        from ..solvers.linear import cudss

        cudss.check_gate(given.get("analysis_gate", cudss.ANALYSIS_GATE), given.get("pattern_pad", cudss.PATTERN_PAD))
    if "stagnation_fp64_after" in given:
        from ..solvers.linear.cudss import check_stagnation_fp64_after

        check_stagnation_fp64_after(given["stagnation_fp64_after"])
    if "nd_nlevels" in given:
        from ..solvers.linear.cudss import check_nd_nlevels

        check_nd_nlevels(given["nd_nlevels"])
    if "constrained_rows" in given:
        from ..solvers.linear.cudss import check_constrained_rows

        check_constrained_rows(given["constrained_rows"])


def register_linear_preset(name: str, base: str, overrides: dict | None = None, *, status: str, when: str) -> None:
    """Add a linear preset by name, for a package built on this one: a
    built-in preset with keys given over it, usable wherever a preset name
    is (`--linear-preset`, a run file's `linear_preset`, `expand`)::

        register_linear_preset(
            "myproject-reported",
            "fp64-lazy-symmetric",
            {"pivot": "NONE"},
            status="exploration only",
            when="the solve of the project's reported runs",
        )

    A run's line names it with what it stands for:
    `linear preset: myproject-reported = fp64-lazy-symmetric + pivot="NONE", exploration only → ...`.

    The package that registers it must be imported before the command line
    parses its arguments, for example by a wrapper of its own that imports
    it and then calls `febio_warp.__main__.main`. The stock
    `python -m febio_warp` loads no such package.

    Args:
        name: `<prefix>-<rest>`, not starting with "fp32" or "fp64" in any
            case (those of the built-in names), and not a built-in name or
            old name.
        base: A built-in preset (a key of LINEAR_PRESETS); an old name is
            taken as its new one.
        overrides: Keys of LINEAR_KEYS over the base, each checked as a
            setting given by itself is, and the factor options together.
            Each means what the same key given by itself means: a
            `factor_dtype` without a `refine` brings the refinement that goes
            with it (1 with "float32", 0 with "float64"), not the base's.
        status: "supported" or "exploration only", not above the base's
            status (default > supported > exploration only); "exploration
            only" where the keys make the solve so (FP32 factors, a `pivot`
            other than "AUTO" or an `analysis_gate` above 0). "default" is the solve of a run
            without a preset, `fp64`'s alone.
        when: When to use it, in a sentence.

    Registering a name again with the same content does nothing; with other
    content it raises ValueError, as every refusal here does."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+-[A-Za-z0-9_.-]*[A-Za-z0-9_]", name):
        raise ValueError(f"a registered linear preset is named <prefix>-<rest>, got {name!r}")
    if name.lower().startswith(RESERVED_PREFIXES):
        raise ValueError(
            f"linear preset {name!r}: names starting with {', '.join(RESERVED_PREFIXES)} are those of the "
            "built-in names; name it after the package or task that adds it"
        )
    if name in LINEAR_PRESETS or name in LINEAR_PRESET_ALIASES:
        raise ValueError(f"linear preset {name!r} is a built-in name")
    base = LINEAR_PRESET_ALIASES.get(base, base)
    if base not in LINEAR_PRESETS:
        raise ValueError(f"the base of linear preset {name!r} is {base!r}; it is one of {', '.join(LINEAR_PRESETS)}")
    if status not in LINEAR_PRESET_STATUSES:
        raise ValueError(f"status is {status!r}; it is one of {', '.join(LINEAR_PRESET_STATUSES)}")
    if status == "default":
        raise ValueError(
            f'linear preset {name!r}: status "default" is the solve of a run without a preset, fp64\'s alone; '
            'a registered preset is "supported" or "exploration only"'
        )
    if not isinstance(when, str) or not when.strip():
        raise ValueError(f"linear preset {name!r}: `when` says when to use it")
    overrides = dict(overrides or {})
    _check_given(overrides)
    from ..solvers.linear.cudss import check_factor_options, check_lazy_options, default_refine

    if "factor_dtype" in overrides and "refine" not in overrides:
        overrides["refine"] = default_refine(overrides["factor_dtype"])
    values = {**LINEAR_PRESETS[base], **overrides}
    if not isinstance(values["linear_solver"], str):
        raise ValueError(f"linear_solver is {values['linear_solver']!r}; it is the name of a method")
    check_factor_options(values["factor_dtype"], values["refine"])
    check_lazy_options(
        values["linear_solver"],
        values["refine"],
        values.get("analysis_gate"),
        values.get("pattern_pad"),
        values.get("stagnation_fp64_after"),
    )
    base_status = LINEAR_PRESET_INFO[base].status
    if _STATUS_RANK[status] < _STATUS_RANK[base_status]:
        raise ValueError(f'linear preset {name!r}: status "{status}" is above its base {base}\'s, "{base_status}"')
    if _exploration_only(values) and status != "exploration only":
        raise ValueError(
            f'linear preset {name!r}: its keys (FP32 factors, a pivot other than "AUTO" or an analysis_gate above '
            f'0) make it "exploration only", not "{status}"'
        )
    entry = RegisteredPreset(
        base, tuple((key, overrides[key]) for key in LINEAR_KEYS if key in overrides), LinearPresetInfo(status, when)
    )
    known = _REGISTERED.get(name)
    if known is not None and known != entry:
        raise ValueError(f"linear preset {name!r} is registered already, as {known.describe()}")
    _REGISTERED[name] = entry


def _unregister_linear_preset(name: str) -> None:
    """Remove a registered preset, for the tests."""
    _REGISTERED.pop(name, None)


def registered_linear_presets() -> dict:
    """The presets added by `register_linear_preset`, a new dict by name."""
    return dict(_REGISTERED)


def linear_preset_names() -> list:
    """Every name a run can ask for, at the time of the call: the built-in
    presets, the presets registered, then the old names."""
    return [*LINEAR_PRESETS, *_REGISTERED, *LINEAR_PRESET_ALIASES]


class _PresetNames:
    """The names of `linear_preset_names` as they are when asked, for the
    `choices` of a command line: a preset registered after the parser is
    made is accepted. Lists the current names, the old ones left out."""

    def __contains__(self, name) -> bool:
        return name in linear_preset_names()

    def __iter__(self):
        return iter([*LINEAR_PRESETS, *_REGISTERED])


#: The `choices` of `--linear-preset`, read when the arguments are parsed.
LINEAR_PRESET_CHOICES = _PresetNames()


def linear_preset_info(name: str) -> LinearPresetInfo:
    """The status and use of the preset `name` (an old name gives its new
    one's). Raises ValueError for a name that is not one."""
    if name in LINEAR_PRESET_ALIASES:
        name = LINEAR_PRESET_ALIASES[name]
    if name in LINEAR_PRESET_INFO:
        return LINEAR_PRESET_INFO[name]
    if name in _REGISTERED:
        return _REGISTERED[name].info
    raise ValueError(f"linear preset {name!r} is not one of {', '.join([*LINEAR_PRESETS, *_REGISTERED])}")


def expand(name: str) -> dict:
    """The settings of the linear preset `name`, a new dict with the keys of
    LINEAR_KEYS. For a call from Python, which gives them where they go::

        lp = expand("fp64-lazy")
        system = build_system(model, contact_pattern=lp["contact_pattern"])
        run(
            system,
            linear_solver=lp["linear_solver"],
            factor_dtype=lp["factor_dtype"],
            refine=lp["refine"],
            pivot=lp["pivot"],
            symmetric=lp["symmetric"],
            analysis_gate=lp["analysis_gate"],
            pattern_pad=lp["pattern_pad"],
            stagnation_fp64_after=lp["stagnation_fp64_after"],
            nd_nlevels=lp["nd_nlevels"],
            constrained_rows=lp["constrained_rows"],
        )

    A key of LINEAR_OPTIONAL_KEYS the preset does not list is None. An old name (LINEAR_PRESET_ALIASES) gives its new one's settings, a
    registered preset its base's with its keys over them. Raises ValueError
    for a name that is not one, with the names."""
    if name in LINEAR_PRESET_ALIASES:
        name = LINEAR_PRESET_ALIASES[name]
    if name in LINEAR_PRESETS:
        values = LINEAR_PRESETS[name]
    elif name in _REGISTERED:
        entry = _REGISTERED[name]
        values = {**LINEAR_PRESETS[entry.base], **dict(entry.overrides)}
    else:
        values = None
    if values is not None:
        return {key: values.get(key) for key in LINEAR_KEYS}
    raise ValueError(f"linear preset {name!r} is not one of {', '.join([*LINEAR_PRESETS, *_REGISTERED])}")


def preset_label(name: str) -> str:
    """The name of a preset as a run's line says it: an old name with its new
    one, a registered preset with what it stands for, and "exploration only"
    where that is its status."""
    if name in LINEAR_PRESET_ALIASES:
        label = f"{name} (now {LINEAR_PRESET_ALIASES[name]})"
    elif name in _REGISTERED:
        label = f"{name} = {_REGISTERED[name].describe()}"
    else:
        label = name
    if linear_preset_info(name).status == "exploration only":
        label += ", exploration only"
    return label


def presets_table() -> str:
    """The table of the built-in presets of docs/solver_options.md, in
    Markdown: Preset | Expands to | Status | When to use | Old name."""
    old = {new: old for old, new in LINEAR_PRESET_ALIASES.items()}
    lines = [
        "| Preset | Expands to | Status | When to use | Old name |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, values in LINEAR_PRESETS.items():
        info = LINEAR_PRESET_INFO[name]
        expands = ", ".join(f"`{key}={_shown(value)}`" for key, value in values.items())
        was = f"`{old[name]}`" if name in old else ""
        lines.append(f"| `{name}` | {expands} | {info.status} | {info.when} | {was} |")
    return "\n".join(lines)


@dataclass(frozen=True)
class LinearSettings:
    """The linear solve of a run as it was asked for (`linear_settings`).

    Args:
        preset: The linear preset named, or None.
        linear_solver: The linear solver asked for ("auto" stands for the
            method of the device, which `run` names).
        contact_pattern: The block pattern of an edge-to-surface sliding contact.
        factor_dtype: The precision of a cuDSS solver's factors; None: not
            given (the module's setting, FP64 unless changed).
        refine: The refinement steps of every cuDSS back-solve, "auto" or "stagnation";
            None: not given (1 with FP32 factors, 0 with FP64).
        overrides: The settings given one by one over the preset, as
            ((key, value), ...) in the order of LINEAR_KEYS; () without a preset.
        pivot: cuDSS's pivoting, a name of cudss.PIVOTS ("NONE": no
            pivoting, for exploration); None: not given (the module's
            setting, "AUTO" unless changed). After the others, so that
            the fields before it keep their places.
        symmetric: cuDSS's symmetric type (LDL^T) for a model with a
            symmetric stiffness; None: not given (GENERAL, LU).
        analysis_gate, pattern_pad: the analysis gate and padding of
            "cudss-lazy"; None: not given (0 and "none", exact).
        stagnation_fp64_after: the failed attempts of a time step after
            which refine "stagnation" retries it on FP64 factors; None: not
            given (cudss.STAGNATION_FP64_AFTER).
        nd_nlevels: the levels of cuDSS's nested dissection; None: not
            given (cuDSS's default).
        constrained_rows: "keep" or "leave_out", what "cudss-lazy" does with
            the rows of the constrained nodes; None: not given ("keep").
            The last five after the others, so that the fields before them
            keep their places.
    """

    preset: str | None
    linear_solver: str
    contact_pattern: str
    factor_dtype: str | None
    refine: int | str | None
    overrides: tuple = ()
    pivot: str | None = None
    symmetric: bool | None = None
    analysis_gate: float | None = None
    pattern_pad: str | None = None
    stagnation_fp64_after: int | None = None
    nd_nlevels: int | None = None
    constrained_rows: str | None = None

    def run_arguments(self) -> dict:
        """The arguments of `run`: linear_solver, factor_dtype, refine,
        pivot, symmetric, analysis_gate, pattern_pad,
        stagnation_fp64_after, nd_nlevels, constrained_rows."""
        return {
            "linear_solver": self.linear_solver,
            "factor_dtype": self.factor_dtype,
            "refine": self.refine,
            "pivot": self.pivot,
            "symmetric": self.symmetric,
            "analysis_gate": self.analysis_gate,
            "pattern_pad": self.pattern_pad,
            "stagnation_fp64_after": self.stagnation_fp64_after,
            "nd_nlevels": self.nd_nlevels,
            "constrained_rows": self.constrained_rows,
        }

    def check(self, nonlinear: str) -> None:
        """Raise ValueError where the Newton strategy `nonlinear` would set
        the linear solver aside without a word: nonlinear="reuse" solves with
        "cudss-reuse" whatever the run asks, so a linear preset beside it is
        refused unless "cudss-reuse" is given over it."""
        if nonlinear == "reuse" and self.preset is not None and self.linear_solver != "cudss-reuse":
            raise ValueError(
                f'nonlinear="reuse" solves with the linear solver "cudss-reuse", not the "{self.linear_solver}" '
                f'of the linear preset {self.preset}. Choose one: no linear preset with nonlinear="reuse", or '
                'nonlinear="newton" or "input" with the preset'
            )

    def check_factors(self, nonlinear: str) -> None:
        """Raise ValueError where `run` would refuse these settings before
        it solves on any device (warp_linear.check_cudss_factors): the
        factor options, the pivoting and the type against the method the
        run solves with, "cudss-reuse" under nonlinear="reuse", else the
        one asked for. "auto" is the device's method, which the run
        decides: only the factor options themselves are checked then
        (cudss.check_factor_options). For a run file, which is refused at
        `load` for what its run would refuse."""
        from ..solvers.linear import cudss
        from ..solvers.linear.warp_linear import check_cudss_factors

        method = "cudss-reuse" if nonlinear == "reuse" else self.linear_solver
        lazy = (
            self.analysis_gate,
            self.pattern_pad,
            self.stagnation_fp64_after,
            self.nd_nlevels,
            self.constrained_rows,
        )
        if method == "auto":
            options = cudss.resolve_factor_options(self.factor_dtype, self.refine)
            cudss.check_factor_options(*options)
            cudss.check_lazy_options(method, options[1], *lazy)
            return
        check_cudss_factors(method, self.factor_dtype, self.refine, self.pivot, self.symmetric, *lazy)


def linear_settings(
    preset: str | None = None, given: dict | None = None, contact_pattern: str = "pairs"
) -> LinearSettings:
    """The linear solve of a run from what it was asked for, by precedence:
    the physics preset < the linear preset < a setting given by itself.

    Args:
        preset: The linear preset named (an old name or a registered one
            too), or None.
        given: The settings given one by one (keys of LINEAR_KEYS); a value
            None is not given. Within a level the caller puts the command
            line over the run file.
        contact_pattern: The pattern of the physics preset (or the default),
            the one a run without a linear preset or a pattern given keeps.

    A precision given over a preset without a refinement takes the
    refinement that goes with it (1 with "float32", 0 with "float64"), not
    the preset's: FP32 factors without refinement are asked for by name.
    Raises ValueError for an unknown preset or key, or a value that is not
    one of the area's (contact_pattern) or of cudss.PIVOTS (pivot), or a
    `symmetric` that is not a bool."""
    given = {key: value for key, value in (given or {}).items() if value is not None}
    _check_given(given)
    if preset is None:
        values = {
            "linear_solver": "auto",
            "contact_pattern": contact_pattern,
            "factor_dtype": None,
            "refine": None,
            "pivot": None,
            "symmetric": None,
            "analysis_gate": None,
            "pattern_pad": None,
            "stagnation_fp64_after": None,
            "nd_nlevels": None,
            "constrained_rows": None,
        }
        overrides = ()
    else:
        values = expand(preset)
        if "factor_dtype" in given and "refine" not in given:
            values["refine"] = None
        overrides = tuple((key, given[key]) for key in LINEAR_KEYS if key in given)
    values.update(given)
    return LinearSettings(preset=preset, overrides=overrides, **values)


def linear_line(
    settings: LinearSettings,
    solver_in_use: str,
    factor_dtype: str | None,
    refine,
    registered: bool = False,
    pivot: str = "AUTO",
    symmetric: bool = False,
    analysis_gate: float = 0.0,
    pattern_pad: str = "none",
    stagnation_fp64_after: int | None = None,
    nd_nlevels: int | None = None,
    constrained_rows: str = "keep",
) -> str:
    """The one line of a run's log on its linear solve: the preset (with its
    new name, what a registered one stands for, and "exploration only" where
    that is its status; `preset_label`), what it stands for and the settings
    given over it, or the settings with "no
    linear preset". `solver_in_use` is the method the run solves with ("auto"
    as the device makes it, "cudss-reuse" with nonlinear="reuse"), said
    beside the one asked for where it is another; `factor_dtype` and
    `refine` are those in use, the defaults resolved, `pivot` the
    pivoting in use, said where it is not "AUTO" ("no pivoting"), and
    `symmetric` the type in use, said where it is the symmetric one
    ("symmetric LDL^T"), and the analysis gate, padding and count of
    "stagnation", dissection levels and identity rows in use, said where they are not the defaults
    (cudss.gate_label: "analysis gate 0.1, ..., exploration only").

    With `registered` (the solver in use was added by name,
    warp_linear.register) they are what that solver declares
    (warp_linear.registered_precision), and the line says so; a
    `factor_dtype` of None there says the precision is the registered
    solver's own, not declared, rather than the run's, which does not reach
    it."""
    solver = f'linear_solver "{settings.linear_solver}"'
    if solver_in_use != settings.linear_solver:
        solver += f' ("{solver_in_use}" in use)'
    if registered and factor_dtype is None:
        precision = "the registered solver's own precision (not declared)"
    else:
        precision = "FP32 factors" if factor_dtype == "float32" else "FP64 factors"
        precision += f', refine "{refine}"' if isinstance(refine, str) else f", refine {refine}"
        if not registered:
            from ..solvers.linear.cudss import gate_label, pivot_label, symmetric_label

            pivoting = pivot_label(pivot)
            gating = gate_label(analysis_gate, pattern_pad, stagnation_fp64_after, nd_nlevels, constrained_rows)
            # "exploration only" is said once: by the preset's label where it
            # is so, else by the pivoting before the gate.
            by_preset = settings.preset is not None and linear_preset_info(settings.preset).status == "exploration only"
            if by_preset:
                pivoting = pivoting.removesuffix(", exploration only")
            if by_preset or pivoting.endswith(", exploration only"):
                gating = gating.replace(", exploration only", "")
            precision += pivoting + symmetric_label(symmetric) + gating
        if registered:
            precision += " (as the registered solver declares)"
    body = f'{solver}, contact_pattern "{settings.contact_pattern}", {precision}'
    if settings.preset is None:
        return f"linear solve: {body} (no linear preset)"
    said = ", ".join(
        f'{key} "{value}"' if isinstance(value, str) else f"{key} {value}" for key, value in settings.overrides
    )
    return f"linear preset: {preset_label(settings.preset)} \u2192 {body} (overrides: {said or 'none'})"


def choice(argument: str) -> Choice:
    return next(c for c in CHOICES if c.argument == argument)


def check(argument: str, value: str) -> str:
    """`value` if it is one of the values of the area, else a ValueError that
    lists them."""
    c = choice(argument)
    if c.retired and value in c.retired:
        raise ValueError(c.retired[value])
    if value not in c.values:
        listed = ", ".join(f'"{v}"' for v in c.values)
        raise ValueError(f'{argument} must be one of {listed} (FEBio\'s: "{c.febio}"), got {value!r}')
    return value


def changes_model(chosen: dict | None = None) -> list:
    """The areas in which the values in use change the model, and so the
    converged solution: [(Choice, value)]."""
    chosen = {**DEFAULTS, **(chosen or {})}
    return [(c, chosen[c.argument]) for c in CHOICES if chosen[c.argument] in c.changes_model]


def describe(chosen: dict | None = None) -> str:
    """The areas as text, one per line: the value in use (the defaults when
    `chosen` is not given), and FEBio's value where it is another. The areas
    whose value changes the model come first and say so."""
    chosen = {**DEFAULTS, **(chosen or {})}
    lines = []
    for c in sorted(CHOICES, key=lambda c: chosen[c.argument] not in c.changes_model):
        value = chosen[c.argument]
        if value == c.febio:
            tail = "FEBio's"
        elif value == c.febio_4_13:
            tail = f"FEBio's through 4.13.0, changed in FEBio since; for FEBio's: {c.argument}=\"{c.febio}\""
        elif value in c.changes_model:
            tail = f"CHANGES THE MODEL, not FEBio's; for FEBio's: {c.argument}=\"{c.febio}\""
        else:
            tail = f"not FEBio's; for FEBio's: {c.argument}=\"{c.febio}\""
        lines.append(f'{c.area}: {c.argument}="{value}" ({tail}). {c.values[value]}')
    return "\n".join(lines)


def summary(chosen: dict | None = None, preset: str | None = None, unused: tuple = ()) -> str:
    """What a run prints before it starts: which set of settings is in use,
    by name (the defaults, or a preset, with any single setting changed from
    it), what differs from FEBio, and first of all whether the model itself
    is changed. Then `describe`, one line per area.

    Args:
        chosen: The values in use, `system.choices`; the defaults if not given.
        preset: The preset the run was asked for, a key of PRESETS, if any.
            Without it the values are named as a preset where they are
            exactly one, and as the defaults with changes otherwise.
        unused: The arguments of the areas the model has nothing of (a
            `contact` with no contact potential in the input): a value there
            that would change the model changes nothing, and gets no NOT
            FEBIO'S MODEL line. It is still listed among the values that are
            not FEBio's, since it is the value in use.
    """
    chosen = {**DEFAULTS, **(chosen or {})}
    named = {"the defaults": DEFAULTS, **{f"preset {name}": values for name, values in PRESETS.items()}}
    base = f"preset {preset}" if preset else next((n for n, v in named.items() if chosen == v), "the defaults")
    changed = ", ".join(f'{a}="{chosen[a]}"' for a in chosen if chosen[a] != named[base][a])
    if changed:
        base = f"{base}, with {changed}"
    earlier = [c for c in CHOICES if chosen[c.argument] == c.febio_4_13 != c.febio]
    other = [c for c in CHOICES if chosen[c.argument] not in (c.febio, c.febio_4_13)]
    lines = [f"Settings of this run: {base}."]
    if not other and not earlier:
        lines.append("FEBio's value in every area.")
    if earlier:
        lines.append(
            f"FEBio's value through 4.13.0, changed in FEBio since, in {len(earlier)} of {len(CHOICES)} areas: "
            f"{', '.join(c.area for c in earlier)}."
        )
    if other:
        lines.append(f"Not FEBio's value in {len(other)} of {len(CHOICES)} areas: {', '.join(c.area for c in other)}.")
    for c, value in changes_model(chosen):
        if c.argument in unused:
            continue
        lines.append(
            f"NOT FEBIO'S MODEL: {c.area}, {c.argument}=\"{value}\". Results differ from FEBio's by more than the "
            f'path of the iteration. For FEBio\'s: {c.argument}="{c.febio}".'
        )
    return "\n".join([*lines, describe(chosen)])
