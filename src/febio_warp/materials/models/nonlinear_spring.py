"""FEBio's nonlinear spring, as used for chordae in the valve models.

FEBio material type : "nonlinear spring"  (a discrete material)
FEBio source        : https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FENonlinearSpring.cpp
Point function      : https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/PointCurve.cpp

The force along the spring is

    F = scale * f(s)

where f is a function given in the input file and s is a deformation measure
chosen by the `measure` parameter:

    elongation  s = L - L0          (default)
    strain      s = (L - L0) / L0
    stretch     s = L / L0

In the published valve models (Wu et al. 2022; Aslan et al., arXiv 2509.22865)
the chordae are these springs with a piecewise-linear f that is zero up to a
slack elongation and rises linearly beyond it, so the chord carries tension
only. The repository's mitral input defines eight such materials, for example

    <scale>60</scale> <measure>elongation</measure>
    <force type="point"> <interpolate>linear</interpolate> <extend>extrapolate</extend>
        <points> <pt>0,0</pt> <pt>4,0</pt> <pt>5,1</pt> </points> </force>

What is implemented
-------------------
- f as a point function with linear interpolation, and extension "constant" or
  "extrapolate". FEBio's other interpolation and extension modes are not
  implemented and raise.
- f as a `type="math"` function: an expression in one variable
  (model/math_expression.py, MathFunction), made into a Warp function that
  returns the value and the exact derivative (`nonlinear_spring_math`).
  FEBio takes the derivative symbolically (FEMathFunction::derive); the two
  agree to rounding. The expression is code, fixed when the model is built;
  the scale is the one float parameter.
- The three measures.
- The spring force vector and 3x3 stiffness block of
  FENonlinearSpringMaterial::Force and ::Stiffness.

Layout
------
The number of points, the measure and the extension are fixed when the model is
built, because they select code. The scale and the point coordinates are float
parameters:

    p = (scale, x0, y0, x1, y1, ...)

so materials with the same number of points share one kernel and differ by
their row of the parameter array (the mitral input needs one kernel for its
eight chord groups), and gradients with respect to the scale and to the slack
length are available from the tape.

Two differences from FEBio, both deliberate
-------------------------------------------
- The slope df/ds is the exact slope of the active segment. FEBio evaluates it
  by a central difference of the point curve (PointCurve::derive), which agrees
  to about 1e-7 away from a knot and returns the mean of the two slopes within
  1e-9 of the curve's span of a knot.
- At a knot the segment to the right is used, as FEBio's value() does.

FEBio does not implement a strain energy for this material
(FENonlinearSpringMaterial::StrainEnergy asserts), and none is provided here.
"""

import ast
import hashlib
from functools import cache
from typing import Any

import warp as wp

from ...model.math_expression import MathFunction, constant_exponent, constant_value
from ..uniaxial import UniaxialModel

MEASURES = ("elongation", "strain", "stretch")
EXTENSIONS = ("constant", "extrapolate")

SOURCE = "FEBioMech/FENonlinearSpring.cpp, FECore/PointCurve.cpp (FEBio develop)"


def make_point_function(n_points: int, extend: str = "extrapolate", offset: int = 0):
    """f(s) and df/ds for a piecewise-linear function through `n_points` points.

    The points are read from the parameter vector as p[offset + 2k] (abscissa)
    and p[offset + 2k + 1] (ordinate), k = 0 .. n_points - 1, with abscissae
    increasing. Mirrors PointCurve::value for LINEAR interpolation with the
    CONSTANT or EXTRAPOLATE extension.
    """
    if n_points < 2:
        raise ValueError("a point function needs at least two points")
    if extend not in EXTENSIONS:
        raise ValueError(f"extend must be one of {EXTENSIONS}, got {extend!r}")
    last = offset + 2 * (n_points - 1)
    constant = extend == "constant"

    @wp.func
    def value_and_slope(s: Any, p: Any):
        """f and the slope of the segment that holds s. Beyond the ends: the end
        segment carried on, or with "constant" the end value and slope 0.
        FEBio's slope is a finite difference (deviations.md, row 4)."""
        zero = s.dtype(0.0)
        # Active segment: the last one whose left end is not beyond s, or the
        # first segment when s lies before the first point. Chosen with
        # wp.where so the function has no data-dependent branch.
        x0 = p[offset]
        y0 = p[offset + 1]
        x1 = p[offset + 2]
        y1 = p[offset + 3]
        for k in range(2, n_points):
            xa = p[offset + 2 * (k - 1)]
            use = s >= xa
            x0 = wp.where(use, xa, x0)
            y0 = wp.where(use, p[offset + 2 * (k - 1) + 1], y0)
            x1 = wp.where(use, p[offset + 2 * k], x1)
            y1 = wp.where(use, p[offset + 2 * k + 1], y1)
        slope = (y1 - y0) / (x1 - x0)
        value = y0 + slope * (s - x0)
        if wp.static(constant):
            below = s < p[offset]
            above = s > p[last]
            value = wp.where(below, p[offset + 1], wp.where(above, p[last + 1], value))
            slope = wp.where(below or above, zero, slope)
        return value, slope

    return value_and_slope


@cache
def nonlinear_spring(n_points: int, measure: str = "elongation", extend: str = "extrapolate") -> UniaxialModel:
    """The FEBio nonlinear spring with a linear point function of `n_points` points.

    As a uniaxial model its "strain" is FEBio's deformation measure s and its
    "stress" is the spring force:

        update(s, p, committed) -> (F, dF/ds, committed)

    It has no history; the state vector has one unused entry.
    """
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")
    f = make_point_function(n_points, extend, offset=1)

    @wp.func
    def update(s: Any, p: Any, committed: Any):
        value, slope = f(s, p)
        return p[0] * value, p[0] * slope, committed

    names = ["scale"]
    for k in range(n_points):
        names += [f"x{k}", f"y{k}"]
    return UniaxialModel(
        name=f"nonlinear_spring_{measure}_{extend}_{n_points}",
        param_names=tuple(names),
        state_names=("unused",),
        update=update,
        initial_state=(0.0,),
        source=SOURCE,
        febio_type="nonlinear spring",
        options=(("measure", measure), ("extend", extend), ("n_points", n_points)),
    )


def _math_node(node):
    """A Warp function s -> (value, derivative) for one checked node of a
    math expression (model/math_expression.py): the forward mode of
    MathFunction.value_and_derivative, node by node, as closures."""
    c = constant_value(node)
    if c is not None:

        @wp.func
        def constant(s: Any):
            return s.dtype(c), s.dtype(0.0)

        return constant
    if isinstance(node, ast.Name):

        @wp.func
        def variable(s: Any):
            return s, s.dtype(1.0)

        return variable
    if isinstance(node, ast.UnaryOp):
        a = _math_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return a

        @wp.func
        def negate(s: Any):
            v, d = a(s)
            return -v, -d

        return negate
    if isinstance(node, ast.BinOp):
        return _math_binary(type(node.op), _math_node(node.left), _math_node(node.right), constant_exponent(node))
    return _math_call(node.func.id, _math_node(node.args[0]))


def _math_binary(op, a, b, exponent_is_constant):
    """The Warp function s -> (value, derivative) of `a op b`, by the sum,
    product, quotient and power rules."""
    if op is ast.Add:

        @wp.func
        def add(s: Any):
            va, da = a(s)
            vb, db = b(s)
            return va + vb, da + db

        return add
    if op is ast.Sub:

        @wp.func
        def sub(s: Any):
            va, da = a(s)
            vb, db = b(s)
            return va - vb, da - db

        return sub
    if op is ast.Mult:

        @wp.func
        def mul(s: Any):
            va, da = a(s)
            vb, db = b(s)
            return va * vb, da * vb + va * db

        return mul
    if op is ast.Div:

        @wp.func
        def div(s: Any):
            va, da = a(s)
            vb, db = b(s)
            return va / vb, (da * vb - va * db) / (vb * vb)

        return div
    if exponent_is_constant:
        # d(a^n) = n a^(n - 1) da: defined for a negative base and an
        # integer n, as C's pow is.

        @wp.func
        def power_constant(s: Any):
            va, da = a(s)
            n, unused = b(s)
            return wp.pow(va, n), n * wp.pow(va, n - s.dtype(1.0)) * da

        return power_constant

    @wp.func
    def power(s: Any):
        va, da = a(s)
        vb, db = b(s)
        value = wp.pow(va, vb)
        return value, value * (db * wp.log(va) + vb * da / va)

    return power


def _math_call(name, a):
    """The Warp function s -> (value, derivative) of name(a(s)), by the chain
    rule. "ln" is the natural logarithm and "log" base 10, as in FEBio."""
    one = 1.0
    if name == "exp":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            e = wp.exp(v)
            return e, e * d

    elif name == "ln":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.log(v), d / v

    elif name == "log":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.log10(v), d / (v * wp.log(s.dtype(10.0)))

    elif name == "sqrt":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            r = wp.sqrt(v)
            return r, d * s.dtype(0.5) / r

    elif name == "abs":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            sign = wp.where(v > s.dtype(0.0), s.dtype(one), wp.where(v < s.dtype(0.0), -s.dtype(one), s.dtype(0.0)))
            return wp.abs(v), sign * d

    elif name == "sin":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.sin(v), wp.cos(v) * d

    elif name == "cos":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.cos(v), -wp.sin(v) * d

    elif name == "tan":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            c = wp.cos(v)
            return wp.tan(v), d / (c * c)

    elif name == "asin":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.asin(v), d / wp.sqrt(s.dtype(one) - v * v)

    elif name == "acos":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.acos(v), -d / wp.sqrt(s.dtype(one) - v * v)

    elif name == "atan":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.atan(v), d / (s.dtype(one) + v * v)

    elif name == "sinh":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.sinh(v), wp.cosh(v) * d

    elif name == "cosh":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            return wp.cosh(v), wp.sinh(v) * d

    elif name == "tanh":

        @wp.func
        def f(s: Any):
            v, d = a(s)
            t = wp.tanh(v)
            return t, (s.dtype(one) - t * t) * d

    else:  # MathFunction checks the names first
        raise ValueError(f"function {name!r} is not read")
    return f


@cache
def nonlinear_spring_math(expression: str, measure: str = "elongation") -> UniaxialModel:
    """The FEBio nonlinear spring with a force function of type "math".

        F = scale * f(s),  dF/ds = scale * f'(s)

    with f the expression (model/math_expression.py, MathFunction) and f'
    its exact derivative, evaluated together in one Warp function. The one
    float parameter is the scale; the expression is fixed when the model is
    built, so springs with the same expression and measure share a kernel.
    A gradient with respect to the scale is available from the tape, and
    the tape differentiates f and f' as code.

    A power x^n with 1 <= n < 2 (x^1, x^1.5) has no tape derivative with
    respect to s at s = 0: it is NaN there, so a gradient with respect to a
    rest length is too. The force, the slope Newton uses and the gradient
    with respect to the scale are right. Write x, not x^1.
    """
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")
    function = MathFunction(expression)
    f = _math_node(function.tree)

    @wp.func
    def update(s: Any, p: Any, committed: Any):
        value, slope = f(s)
        return p[0] * value, p[0] * slope, committed

    digest = hashlib.sha1(expression.encode()).hexdigest()[:10]
    return UniaxialModel(
        name=f"nonlinear_spring_math_{measure}_{digest}",
        param_names=("scale",),
        state_names=("unused",),
        update=update,
        initial_state=(0.0,),
        source=SOURCE + ", FECore/FEFunction1D.cpp (FEMathFunction)",
        febio_type="nonlinear spring",
        options=(("measure", measure), ("force", "math"), ("math", expression)),
    )


def make_spring_function(model: UniaxialModel):
    """Force vector and 3x3 stiffness of one spring, as FEBio's discrete domain uses them.

        force_and_stiffness(r0, rt, p) -> (force along the spring, stiffness block, s)

    r0 and rt are the vectors from the first to the second node in the reference
    and current configurations. Mirrors FENonlinearSpringMaterial::Force and
    ::Stiffness, including the guard for a spring of zero current length.
    Assembly into nodal forces is the element's job.
    """
    update = model.update
    measure = model.option("measure", "elongation")
    is_strain = measure == "strain"
    is_stretch = measure == "stretch"

    @wp.func
    def force_and_stiffness(r0: Any, rt: Any, p: Any):
        """FENonlinearSpringMaterial::Force and ::Stiffness: F e, the internal
        force on the second node, positive in tension; its derivative
        K = (E - F/l) e (x) e + (F/l) 1 with E = dF/dl; and the measure s."""
        zero = r0.dtype(0.0)
        one = r0.dtype(1.0)
        L0 = wp.length(r0)
        Lt = wp.length(rt)
        s = Lt - L0
        ds = one
        if wp.static(is_strain):
            s = (Lt - L0) / L0
            ds = one / L0
        if wp.static(is_stretch):
            s = Lt / L0
            ds = one / L0
        F, dF, unused = update(s, p, wp.vector(zero, length=1))
        E = dF * ds
        collapsed = Lt == zero
        length = wp.where(collapsed, one, Lt)
        e = wp.where(collapsed, wp.vector(one, one, one), rt / length)
        F = wp.where(collapsed, zero, F)
        ratio = F / length
        K = (E - ratio) * wp.outer(e, e) + ratio * wp.identity(n=3, dtype=r0.dtype)
        return F * e, K, s

    return force_and_stiffness


_KERNELS = {}


def make_spring_kernel(model: UniaxialModel, dtype=wp.float64):
    """Kernel that evaluates a batch of springs from nodal positions."""
    key = (model, dtype)
    if key in _KERNELS:
        return _KERNELS[key]
    pvec = model.param_vector(dtype)
    vec3 = wp.types.vector(length=3, dtype=dtype)
    mat33 = wp.types.matrix(shape=(3, 3), dtype=dtype)
    fn = make_spring_function(model)

    def springs(
        X: wp.array(dtype=vec3),
        x: wp.array(dtype=vec3),
        nodes: wp.array2d(dtype=int),
        region: wp.array(dtype=int),
        params: wp.array(dtype=pvec),
        force: wp.array(dtype=vec3),
        stiffness: wp.array(dtype=mat33),
        measure: wp.array(dtype=dtype),
    ):
        i = wp.tid()
        a = nodes[i, 0]
        b = nodes[i, 1]
        f, K, s = fn(X[b] - X[a], x[b] - x[a], params[region[i]])
        force[i] = f
        stiffness[i] = K
        measure[i] = s

    kernel = wp.kernel(springs, module="unique")
    _KERNELS[key] = kernel
    return kernel
