"""Coverage report: which features of a model FEBio-Warp can run.

Every feature in a Model is looked up by its FEBio name before any device
array is allocated. A model with a feature that is not yet supported does not
run; the report lists what is missing. Nothing is skipped silently.

Status values
    implemented         used as FEBio uses it
    no effect here      a setting FEBio-Warp reads but that does not change the
                        converged solution here (the note says why)
    not written         an output request that is not produced; the solution is
                        unaffected
    not yet supported   the model cannot run until this is added
"""

from dataclasses import dataclass, field

IMPLEMENTED = "implemented"
NO_EFFECT = "no effect here"
NOT_WRITTEN = "not written"
NOT_SUPPORTED = "not yet supported"


@dataclass
class Entry:
    category: str
    febio_name: str
    status: str
    where: str = ""
    note: str = ""


@dataclass
class CoverageReport:
    entries: list = field(default_factory=list)
    # model.activity.ActivityTable of the model, when it has several steps:
    # which records act in which step. Printed by `table` after the entries.
    activity: object | None = None

    def add(self, category, febio_name, status, where="", note=""):
        self.entries.append(Entry(category, str(febio_name), status, where, note))

    @property
    def runnable(self) -> bool:
        return not any(e.status == NOT_SUPPORTED for e in self.entries)

    def missing(self) -> list:
        return [e for e in self.entries if e.status == NOT_SUPPORTED]

    def table(self) -> str:
        rows = [("Category", "FEBio name", "Status", "Where", "Note")] + [
            (e.category, e.febio_name, e.status, e.where, e.note) for e in self.entries
        ]
        widths = [max(len(r[i]) for r in rows) for i in range(4)]
        lines = []
        for k, r in enumerate(rows):
            lines.append("  ".join(r[i].ljust(widths[i]) for i in range(4)) + ("  " + r[4] if r[4] else ""))
            if k == 0:
                lines.append("  ".join("-" * w for w in widths))
        verdict = "runnable" if self.runnable else "not yet runnable"
        steps = "\n\n" + self.activity.describe() if self.activity is not None else ""
        return "\n".join(lines) + steps + f"\n\nVerdict: {verdict}"


def curves_not_followed(record, followed, model) -> str:
    """Why the load curves (attribute `lc`) on the settings of `record` keep
    it from running, or "" if they do not.

    An inspector calls it with the tags whose curve its term follows. FEBio
    scales a parameter that may vary (FEParam::IsVolatile) by its curve at
    the start of each time step (FESolver::InitStep) and stops on a curve on
    any other (FEFileSection::ReadParameter, FEBioXML/FileImport.cpp), so a
    curve that is not followed is refused by name and never passed over. Of
    a followed tag, two cases are refused: a curve whose controller the
    input does not have, and, for a tag given more than once, a curve on an
    earlier entry when the last has none, which FEBio keeps and
    `Record.child` drops. With a curve on the last, that one holds in both.
    """
    curved = [c for c in record.children if "lc" in c.attrs]
    others = list(dict.fromkeys(c.tag for c in curved if c.tag not in followed))
    if others:
        those = f" (that of {', '.join(followed)} is)" if followed else ""
        return f"a load curve on {', '.join(others)} is not followed{those}: give a constant"
    known = {str(c.id) for c in model.load_controllers}
    for c in curved:
        if str(c.attrs["lc"]).strip() not in known:
            return f"a load curve on {c.tag}: no load controller with id {c.attrs['lc']!r}"
        if "lc" not in record.child(c.tag).attrs:
            return f"a load curve on {c.tag}, which is given twice, with no curve on the last: give it once"
    return ""


class CoverageError(RuntimeError):
    """Raised by compile when the model needs a feature that is not supported."""

    def __init__(self, report: CoverageReport):
        self.report = report
        missing = ", ".join(f"{e.category} {e.febio_name!r}" for e in report.missing())
        super().__init__(f"model is not yet runnable in FEBio-Warp: {missing}\n\n{report.table()}")


# Control settings and what this code does with them. Anything not listed is
# reported as not yet supported, so an unfamiliar setting cannot pass unseen.
# FEBio definitions: FEAnalysis, FENewtonSolver, FESolidSolver2
# (https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEAnalysis.cpp,
#  https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FENewtonSolver.cpp,
#  https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FESolidSolver2.cpp).
CONTROL_IMPLEMENTED = {"analysis", "time_steps", "step_size"}
CONTROL_NO_EFFECT = {
    "plot_zero_state": "the initial state is always written, as FEBio does with plot_range 0,-1, a time stepper, "
    "or several steps (FEBioModel::WritePlot; tests/test_output_levels.py)",
    "adaptor_re_solve": "no mesh adaptor",
}
SOLVER_IMPLEMENTED = {
    "reform_augment",
    "dtol",
    "etol",
    "rtol",
    "min_residual",
    "max_refs",
    "lstol",
    "lsmin",
    "lsiter",
    "ls_check_jacobians",
    # Symmetric storage: the terms with a non-symmetric stiffness give Newton
    # the lower triangle mirrored (contact/tied_elastic.py, sliding_pair.py,
    # constraints/rigid_system.py, rigid_lock.py).
    "symmetric_stiffness",
}
SOLVER_NO_EFFECT = {
    "equation_scheme": "matrix storage and equation order of FEBio's linear solver; the solve here (cuDSS or a sparse LU by default, a Warp iterative method on request) orders the equations itself",
    "equation_order": "matrix storage and equation order of FEBio's linear solver; the solve here (cuDSS or a sparse LU by default, a Warp iterative method on request) orders the equations itself",
    "optimize_bw": "matrix storage and equation order of FEBio's linear solver; the solve here (cuDSS or a sparse LU by default, a Warp iterative method on request) orders the equations itself",
    "check_zero_diagonal": "not checked",
    "zero_diagonal_tol": "not checked",
    "force_partition": "single partition",
    "rhoi": "static analysis",
    "alpha": "static analysis",
    "beta": "static analysis",
    "gamma": "static analysis",
    "logSolve": "0 only",
    "arc_length": "0 only",
    "arc_length_scale": "arc length is off",
}
# Settings of FEBio's quasi-Newton strategy. A run follows them unless it is
# built otherwise: nonlinear="input" (analysis/choices.py;
# solvers/nonlinear/newton.py) is what build_system uses when not told. A run
# built with another value is full Newton, which reforms the stiffness in
# every iteration and so has no use for them.
# The notes do not say "the default": in a report those words mark a default
# that is not FEBio's (tests/test_choices.py).
_WITH_INPUT = 'followed by a run, as in FEBio (nonlinear="input"); not by a run built as full Newton'
#: The values of `qn_method` that are built (solvers/nonlinear/newton.py).
#: The one list of them: the coverage report, `build_system` and the
#: strategy factory all read it.
QN_METHODS = ("BFGS", "Broyden", "full Newton", "modified Newton")
#: The settings inside `qn_method` with the types BFGS and Broyden, which alone
#: have any of these in FEBio (BFGSSolver.cpp, FEBroydenStrategy.cpp).
QN_SETTINGS = ("max_ups", "max_buffer_size", "cycle_buffer", "cmax")
SOLVER_WITH_INPUT = {
    "qn_method": ", ".join(QN_METHODS) + ", with " + ", ".join(QN_SETTINGS) + "; " + _WITH_INPUT,
    "reform_each_time_step": _WITH_INPUT,
    "diverge_reform": _WITH_INPUT,
    "max_residual": _WITH_INPUT,
}
