# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A function given as a math expression: of time, as FEBio's load controller
of type "math" has it; of position and time, as a parameter of type "math"
has it (a pressure, for one); and of one variable, as FEBio's 1D function of
type "math" has it (the `force` of a nonlinear spring).

FEBio counterpart
    FEMathController, whose <math> is parsed by FEBio's own expression
    library (FECore/MathObject, MObjBuilder) into a function of the variable
    `t`, the current time, and of any model parameters its `var` entries name.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEMathController.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/MObjBuilder.cpp

    FEMathFunction (FECore/FEFunction1D.cpp), the 1D function: the one name
    of its expression that is not a model parameter is the variable, and its
    derivative is the expression's derivative taken symbolically
    (MathObject's derive), which a nonlinear spring uses for its stiffness.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEFunction1D.cpp

Read here
    Numbers; the variable (`t`; X, Y, Z and t; or for a 1D function any one
    name); the constants `pi` and `e` (MObjBuilder's); the operators + - * / and ^
    (power; a^b^c is (a^b)^c as in FEBio, MObjBuilder::power, not a^(b^c));
    parentheses; and the functions of one argument cos, sin, tan,
    acos, asin, atan, cosh, sinh, tanh, exp, ln (natural), log (base 10),
    sqrt and abs. That covers the expressions of the FEBio test suite that
    are functions of time alone (bt04, for one).

    `compile_point_function` reads the same with the variables X, Y, Z and
    t: FEMathExpression::Init adds those four, and FEMathExpression::value
    sets them to the reference position of the point (FEMaterialPoint::m_r0)
    and the current time. It evaluates on numpy arrays, one value per point.

Not read, and refused
    A `var` entry (a model parameter inside the expression), a second name
    in a 1D function (FEBio would look it up as a model parameter), and any
    other name or construct (in a parameter, FEBio would look the name up
    among the parameters of the owner, the global ones and the mesh data
    maps). The expression is parsed into a syntax tree and only the nodes
    listed above are evaluated: nothing else can run.

The derivative of a 1D function is evaluated with the value, node by node
(forward mode, `MathFunction.value_and_derivative`): the exact derivative,
as FEBio's symbolic one, to rounding. The same tree becomes a Warp function
in materials/models/nonlinear_spring.py.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable

import numpy as np

_FUNCTIONS = {
    "cos": math.cos,
    "sin": math.sin,
    "tan": math.tan,
    "acos": math.acos,
    "asin": math.asin,
    "atan": math.atan,
    "cosh": math.cosh,
    "sinh": math.sinh,
    "tanh": math.tanh,
    "exp": math.exp,
    "ln": math.log,
    "log": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
}
_NUMPY_FUNCTIONS = {
    "cos": np.cos,
    "sin": np.sin,
    "tan": np.tan,
    "acos": np.arccos,
    "asin": np.arcsin,
    "atan": np.arctan,
    "cosh": np.cosh,
    "sinh": np.sinh,
    "tanh": np.tanh,
    "exp": np.exp,
    "ln": np.log,
    "log": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
POINT_VARIABLES = ("X", "Y", "Z", "t")
_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}


class MathExpressionError(ValueError):
    """An expression this reader does not evaluate. The message says why."""


def compile_time_function(text: str) -> Callable:
    """The function t -> value of a math expression in `t`.

    Raises:
        MathExpressionError: If the expression has anything but what the
            module docstring lists.
    """
    tree = _parse_checked(text, ("t",))

    def value(t: float) -> float:
        return float(_evaluate(tree, {"t": float(t)}, _FUNCTIONS))

    return value


def _parse(text: str):
    source = str(text).strip().replace("^", "**")
    try:
        tree = ast.parse(source, mode="eval").body
    except SyntaxError as err:
        raise MathExpressionError(f"cannot parse {text!r}: {err.msg}") from None
    return _PowersFromTheLeft(source).visit(tree)


class _PowersFromTheLeft(ast.NodeTransformer):
    """a^b^c as (a^b)^c, which Python's parser reads as a^(b^c). A
    parenthesis of the input lies between the two operands and is kept.

    Args:
        source: The text the tree was parsed from.
    """

    def __init__(self, source: str):
        self.source = source

    def _chained(self, node) -> bool:
        """Whether the exponent of a power is a power without parentheses."""
        left, right = node.left, node.right
        if not (isinstance(right, ast.BinOp) and isinstance(right.op, ast.Pow)):
            return False
        between = ast.Pass(
            lineno=left.end_lineno,
            col_offset=left.end_col_offset,
            end_lineno=right.lineno,
            end_col_offset=right.col_offset,
        )
        return "(" not in ast.get_source_segment(self.source, between)

    def visit_BinOp(self, node):
        if not isinstance(node.op, ast.Pow):
            return self.generic_visit(node)
        operands = [node.left]
        while self._chained(node):
            node = node.right
            operands.append(node.left)
        operands.append(node.right)
        tree, *rest = [self.visit(n) for n in operands]
        for exponent in rest:
            tree = ast.copy_location(ast.BinOp(tree, ast.Pow(), exponent), exponent)
        return tree


def _parse_checked(text: str, names: tuple):
    """The syntax tree of an expression in the variables `names`."""
    tree = _parse(text)
    _check(tree, text, names)
    return tree


def point_function_names(text: str) -> set:
    """The variables of POINT_VARIABLES a math expression uses. Raises
    MathExpressionError as compile_point_function does."""
    tree = _parse_checked(text, POINT_VARIABLES)
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in POINT_VARIABLES}


def compile_point_function(text: str) -> Callable:
    """The function (X, Y, Z, t) -> value of a math expression in the
    reference position X, Y, Z and the time t, evaluated on numpy arrays
    (or numbers) element by element.

    Raises:
        MathExpressionError: If the expression has anything but what the
            module docstring lists.
    """
    tree = _parse_checked(text, POINT_VARIABLES)

    def value(X, Y, Z, t):
        env = {"X": np.asarray(X, float), "Y": np.asarray(Y, float), "Z": np.asarray(Z, float), "t": float(t)}
        shape = np.broadcast(env["X"], env["Y"], env["Z"]).shape
        return np.broadcast_to(np.asarray(_evaluate(tree, env, _NUMPY_FUNCTIONS), float), shape).copy()

    return value


def _check(node, text, names=("t",)) -> None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return
    if isinstance(node, ast.Name) and (node.id in names or node.id in _CONSTANTS):
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        _check(node.left, text, names)
        _check(node.right, text, names)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _check(node.operand, text, names)
        return
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and len(node.args) == 1
        and not node.keywords
    ):
        _check(node.args[0], text, names)
        return
    what = node.id if isinstance(node, ast.Name) else type(node).__name__
    raise MathExpressionError(
        f"{text!r}: {what!r} is not read (a function of {_listed(names)}, with pi, e and the usual functions)"
    )


def _listed(names) -> str:
    names = tuple(names)
    if not names:
        return "one variable"
    return f"{names[0]} alone" if len(names) == 1 else ", ".join(names)


def _evaluate(node, env: dict, functions: dict):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return _CONSTANTS[node.id] if node.id in _CONSTANTS else env[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_evaluate(node.left, env, functions), _evaluate(node.right, env, functions))
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, env, functions)
        return -operand if isinstance(node.op, ast.USub) else operand
    return functions[node.func.id](_evaluate(node.args[0], env, functions))


def _names(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - set(_FUNCTIONS)


class MathFunction:
    """A 1D function as FEBio's FEMathFunction reads it: one expression in
    one variable, whatever its name (FEBio takes the one name that is not a
    model parameter as the variable; `x` in the examples).

    Attributes:
        text: The expression as the input gives it.
        variable: The name of the variable, or None for a constant.
        tree: The checked syntax tree (only the nodes the module docstring
            lists), from which materials/models/nonlinear_spring.py makes
            its Warp function.

    Raises:
        MathExpressionError: If the expression has more than one variable,
            or anything else the module docstring does not list, or a
            constant part without a finite value (1/0, sqrt(-1)).
    """

    def __init__(self, text: str):
        self.text = str(text)
        self.tree = _parse(text)
        names = sorted(_names(self.tree) - set(_CONSTANTS))
        if len(names) > 1:
            raise MathExpressionError(
                f"{text!r}: names {names}: one is the variable, and FEBio looks the others up as model "
                "parameters, which are not read"
            )
        self.variable = names[0] if names else None
        _check(self.tree, text, (self.variable,) if self.variable else ())
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Constant, ast.UnaryOp, ast.BinOp, ast.Call)):
                try:
                    finite = math.isfinite(constant_value(node) or 0.0)
                except (ArithmeticError, ValueError, TypeError):
                    finite = False
                if not finite:
                    raise MathExpressionError(f"{text!r}: a constant part of it has no finite value")

    def value(self, x: float) -> float:
        return self.value_and_derivative(x)[0]

    def value_and_derivative(self, x: float) -> tuple:
        """(f(x), f'(x)), the derivative exact (forward mode)."""
        v, d = _dual(self.tree, float(x))
        return float(v), float(d)


def _dual(node, x: float) -> tuple:
    """(value, derivative with respect to the variable) of a checked node."""
    fixed = constant_value(node)
    if fixed is not None:
        return fixed, 0.0
    if isinstance(node, ast.Name):
        return x, 1.0
    if isinstance(node, ast.UnaryOp):
        v, d = _dual(node.operand, x)
        return (-v, -d) if isinstance(node.op, ast.USub) else (v, d)
    if isinstance(node, ast.BinOp):
        a, da = _dual(node.left, x)
        b, db = _dual(node.right, x)
        op = type(node.op)
        if op is ast.Add:
            return a + b, da + db
        if op is ast.Sub:
            return a - b, da - db
        if op is ast.Mult:
            return a * b, da * b + a * db
        if op is ast.Div:
            return a / b, (da * b - a * db) / (b * b)
        value = a**b
        if constant_exponent(node):
            # d(a^n) = n a^(n - 1) da, defined for a negative base.
            return value, (b * a ** (b - 1.0) * da if da != 0.0 else 0.0)
        return value, value * (db * math.log(a) + b * da / a)
    v, d = _dual(node.args[0], x)
    name = node.func.id
    slope = {
        "cos": lambda: -math.sin(v),
        "sin": lambda: math.cos(v),
        "tan": lambda: 1.0 / math.cos(v) ** 2,
        "acos": lambda: -1.0 / math.sqrt(1.0 - v * v),
        "asin": lambda: 1.0 / math.sqrt(1.0 - v * v),
        "atan": lambda: 1.0 / (1.0 + v * v),
        "cosh": lambda: math.sinh(v),
        "sinh": lambda: math.cosh(v),
        "tanh": lambda: 1.0 - math.tanh(v) ** 2,
        "exp": lambda: math.exp(v),
        "ln": lambda: 1.0 / v,
        "log": lambda: 1.0 / (v * math.log(10.0)),
        "sqrt": lambda: 0.5 / math.sqrt(v),
        "abs": lambda: math.copysign(1.0, v) if v != 0.0 else 0.0,
    }[name]
    return _FUNCTIONS[name](v), slope() * d


def constant_value(node) -> float | None:
    """The value of a checked node that does not depend on the variable, else
    None. x^0 is 1 for every x, as FEBio has it (MItem.cpp). FEBio's
    derivative of such a node is 0 (MDerive), whatever is inside it."""
    if _names(node) - set(_CONSTANTS):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and constant_value(node.right) == 0.0:
            return 1.0
        return None
    return float(_evaluate(node, {}, _FUNCTIONS))


def constant_exponent(node) -> bool:
    """Whether a power node's exponent has no variable in it."""
    return all(n.id in _CONSTANTS for n in ast.walk(node.right) if isinstance(n, ast.Name))
