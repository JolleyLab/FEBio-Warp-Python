"""Results of a run, on the host, keyed by FEBio's plot-variable names.

The output writers (XPLT, VTKHDF, VTK) take a Model and a Results; they do not
reach into the solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StateResult:
    """One output state.

    displacement        (N, 3) nodal displacement; for shells, the front face
    shell_displacement  (N, 3) back-face displacement (sx, sy, sz), or None
    stress              part name -> (E, 6) element-average Cauchy stress in
                        FEBio's order xx, yy, zz, xy, yz, xz. The average is
                        the plain mean over integration points, as FEBio's
                        plot variable "stress" (FEPlotElementStress).
    stress_points       part name -> (E, Q, 3, 3) stress at integration points
    lagrange_strain     part name -> (E, 6) element-average Green-Lagrange
                        strain, the same order and average: FEBio's plot
                        variable "Lagrange strain" and log Ex ... Exz
    principal_strain    part name -> (E, 3) mean over the integration points
                        of the principal Lagrange strains, descending:
                        FEBio's log variables E1, E2, E3
    principal_stress    part name -> (E, 3) mean over the integration points
                        of the principal Cauchy stresses, descending:
                        FEBio's log variables s1, s2, s3
    right_stretch       part name -> (E, 6) mean over the integration points
                        of the right stretch tensor U, the order of the
                        stress: FEBio's log variables Ux, Uy, Uz, Uxy, Uyz,
                        Uxz (for an element, U is the stretch, not a
                        displacement)
    relative_volume     part name -> (E,) mean over the integration points
                        of J = det F: FEBio's plot variable "relative
                        volume" and log variable J
    strain_energy_density
                        part name -> (E,) mean over the integration points
                        of the material's strain energy density: FEBio's
                        log variable sed (0 for `viscoelastic` and
                        `prestrain elastic`, as FEBio)
    dev_strain_energy_density
                        part name -> (E,) the same of the deviatoric strain
                        energy of an uncoupled material, 0 for a coupled
                        one: FEBio's log variable devsed
    element_strain_energy
                        part name -> (E,) integral of the strain energy
                        density over the reference volume of each element:
                        FEBio's plot variable "element strain energy"
    deformation_gradient
                        part name -> (E, 9) mean over the integration
                        points of F, row by row (xx, xy, xz, yx, ..., zz):
                        FEBio's log variables Fxx ... Fzz. At alpha_f below
                        1 the F of alpha_f x + (1 - alpha_f) x_n, as FEBio
                        stores it; the identity for a rigid part
    element_position    part name -> (E, 3) mean over the integration
                        points of their current position: FEBio's log
                        variables x, y, z of element_data (at alpha_f, as
                        F); for a rigid part the reference position, which
                        FEBio never updates there
    element_velocity, element_acceleration
                        part name -> (E, 3) mean over the integration
                        points of the velocity and acceleration of the
                        material point: FEBio's plot variables "velocity"
                        and "acceleration" (alpha_f v + (1 - alpha_f) v_n
                        and alpha_m a + (1 - alpha_m) a_n; zero in a static
                        step, and what the last dynamic step left in a
                        static step after one). Solid and shell parts that
                        are not rigid
    shell_thickness     shell part name -> (E, 4) current thickness at the
                        nodes of each element, the length of the current
                        director: FEBio's plot variable "shell thickness"
    truss_stretch       truss part name -> (E,) FEBio's "truss stretch"
    axial_force         truss part name -> (E,) axial force, tension positive.
                        Not a FEBio plot variable; it is the chord tension
    discrete            discrete set name -> {FEBio plot variable name: array}
                        for the springs of that set
    contact             contact interface name -> the interface's results.
                        For a contact potential: {"reference contact area": the
                        reference area of the contact points with a nonzero
                        force, over both surfaces (FEBio's value, from
                        current areas per surface, is in `surface`);
                        "pairs": active point pairs;
                        "energy": the contact potential energy; "intersecting
                        facet pairs"}. For a sliding-elastic interface: FEBio's
                        "contact gap" and "contact pressure" per primary facet,
                        and "active points"
    surface             surface name -> {FEBio variable name: values} for
                        the surfaces of contact interfaces: "contact gap"
                        and "contact pressure", (facets,), and "contact
                        area", one number
    """

    time: float
    displacement: np.ndarray
    shell_displacement: np.ndarray | None = None
    stress: dict = field(default_factory=dict)
    stress_points: dict = field(default_factory=dict)
    lagrange_strain: dict = field(default_factory=dict)
    principal_strain: dict = field(default_factory=dict)
    principal_stress: dict = field(default_factory=dict)
    right_stretch: dict = field(default_factory=dict)
    relative_volume: dict = field(default_factory=dict)
    shell_thickness: dict = field(default_factory=dict)
    strain_energy_density: dict = field(default_factory=dict)
    dev_strain_energy_density: dict = field(default_factory=dict)
    element_strain_energy: dict = field(default_factory=dict)
    deformation_gradient: dict = field(default_factory=dict)
    element_position: dict = field(default_factory=dict)
    element_velocity: dict = field(default_factory=dict)
    element_acceleration: dict = field(default_factory=dict)
    iterations: int = 0
    #: Time steps completed in the analysis step when the state was reached
    #: (FEBio's FEAnalysis::m_ntimesteps, the "Step" of a log data record);
    #: 0 for the state at time zero.
    time_step: int = 0
    #: Whether FEBio's plot file has the state, by the `plot_stride` of its
    #: step (PlotStride); a state it leaves out stays in `Results.states`.
    plotted: bool = True
    #: FEBio's nodal reaction forces (N, 3); set by the run path template.
    reaction_force: np.ndarray | None = None
    #: Nodal velocity (N, 3) in a dynamic step (FEBio's vx, vy, vz), else None.
    velocity: np.ndarray | None = None
    #: Nodal acceleration (N, 3) in a dynamic step (FEBio's FENode::m_at), else None.
    acceleration: np.ndarray | None = None
    #: FEBio's nodal rotation vectors (N, 3) of a model with beams, else None.
    rotation: np.ndarray | None = None
    #: Beam plot variables by part name: {"beam stress": (E, 3), ...}.
    beam: dict = field(default_factory=dict)
    truss_stretch: dict = field(default_factory=dict)
    axial_force: dict = field(default_factory=dict)
    discrete: dict = field(default_factory=dict)
    #: The results of each contact interface that acts, by its key of
    #: System.restart_keys: its name, and for the second and later
    #: interfaces of one name the name with " #2", " #3" and so on.
    contact: dict = field(default_factory=dict)
    surface: dict = field(default_factory=dict)
    #: Rigid bodies by material name: {"position": (3,), "quaternion": (4,),
    #: ...} (output/rigid_data.py, BODY_KEYS); FEBio's FERigidBody data.
    rigid: dict = field(default_factory=dict)
    #: Rigid connectors in FEBio's order of nonlinear constraints: [{"force",
    #: "moment", "translation", "rotation"}] (output/rigid_data.py).
    connectors: list = field(default_factory=list)


class TimeStepConverged(str):
    """The line a run says when a time step converges (`log` of
    analysis/steps.py, `run`), with what it says as attributes, for a log that
    writes it in other words (febio_command.py)."""

    def __new__(cls, time: float, iterations: int):
        line = super().__new__(cls, f"converged at time {time:.6g} in {iterations} iterations")
        line.time, line.iterations = time, iterations
        return line


class TimeStepFailed(str):
    """The line a run says when a time step fails and is tried again: the
    attempt's end time, why, the size of the retry, and its number of `max_retries`."""

    def __new__(cls, time: float, reason, dt: float, retry: int, max_retries: int):
        line = super().__new__(cls, f"step to time {time:g} failed ({reason}); retrying with dt {dt:g}")
        line.time, line.reason, line.dt = time, str(reason), dt
        line.retry, line.max_retries = retry, max_retries
        return line


@dataclass
class StepCounts:
    """The counts of one analysis step of a run (docs/design/run_path.md,
    section 3).

    step        the id of the step in the input
    time_steps  the time steps that converged (FEBio's m_ntimesteps)
    iterations  the Newton iterations of every attempt, failed ones too; one
                per iteration line of the log. FEBio's total of equilibrium
                iterations is that of the converged time steps, and of the
                last attempt of a run that fails: a retry reads the model
                back from before the attempt, its counters with it
                (FEAnalysis::Solve and Serialize)
    retries     the attempts that failed and were tried again with a
                smaller time step
    sizes_from_iterations
                the time step sizes the time stepper took from the iteration
                count of the time step before (TimeStepController.auto): not
                those that its dtmax, a dtmin above 0, a must point or the
                end of the step sets, nor those of a retry
    """

    step: int
    time_steps: int = 0
    iterations: int = 0
    retries: int = 0
    sizes_from_iterations: int = 0


class PlotStride:
    """Marks the states `plot_stride` leaves out of the plot file (`plotted`).

    FEBio (FEBioModel::WritePlot, FEBioLib/FEBioModel.cpp, at a2a2bdac): with
    PLOT_MAJOR_ITRS a converged time step is written when

        (m_ntimesteps - nmin) % plot_stride == 0

    or when it is a must point of the time stepper. m_ntimesteps counts the
    converged time steps of the analysis step, from 1 in each step; nmin is
    the first number of `plot_range` (0 by default; below zero it counts back
    from `time_steps`), also where a time stepper keeps the range itself from
    applying. When the run ends (CB_SOLVED) the state it ends with is written
    if the stride left it out; the end of an earlier step is not. The other
    plot levels do not read the stride. For a run that fails, FEBio's file can
    end otherwise (docs/design/deviations.md, row 8u).

    The last state added is marked as written until another time step
    converges, also one of a later step, so that the marks are those of a run
    that ends now: a partial plot file (`--dump`, a run that fails) has its
    last converged state.
    """

    def __init__(self):
        self.held = None  # the last state, if only its place writes it

    def time_step_converged(self):
        """A time step converged, whether the levels write it or not: the
        state before it is no longer the last one."""
        if self.held is not None:
            self.held.plotted = False
            self.held = None

    def start_step(self, control):
        """A new analysis step, with the Record of its <Control>.
        The last state stays held: this step may fail before it has one."""
        level = str(control.get("plot_level", "PLOT_MAJOR_ITRS")).strip()
        self.stride = int(control.get("plot_stride", 1)) if level == "PLOT_MAJOR_ITRS" else 1
        nmin = int(np.atleast_1d(control.get("plot_range", 0))[0])
        self.nmin = nmin if nmin >= 0 else int(control.get("time_steps", 10)) + nmin + 1

    def add(self, state, completed: int, must_point: bool):
        """A state of the step, after `completed` converged time steps."""
        self.time_step_converged()
        if (completed - self.nmin) % self.stride != 0 and not must_point:
            self.held = state


@dataclass
class Results:
    """The states of a run.

    states      the states the plot level of each step selects
                (analysis/steps.py, `run`), whatever its `plot_stride`
    log_states  the states the log data is written for, as the output level
                of each step selects them; None where they are the plotted
                states (output/logdata.py, `write_logfile`)
    iterations  the Newton iterations of every converged time step, in
                order, whatever the levels write: what a count of time
                steps or iterations against FEBio reads
    counts      a StepCounts per analysis step run, in order
    """

    states: list = field(default_factory=list)
    software: str = "FEBio-Warp"
    log_states: list | None = None
    iterations: list = field(default_factory=list)
    counts: list = field(default_factory=list)

    @property
    def plotted(self) -> list:
        """The states of the plot file: `states` without those that
        `plot_stride` leaves out."""
        return [s for s in self.states if s.plotted]

    @property
    def logged(self) -> list:
        """The states the log data is written for."""
        return self.states if self.log_states is None else self.log_states

    @property
    def times(self):
        return np.array([s.time for s in self.states])
