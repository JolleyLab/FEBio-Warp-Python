# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A function of time given as a math expression, as FEBio's load controller
of type "math" has it; and a function of position and time, as a parameter
of type "math" has it (a pressure, for one).

FEBio counterpart
    FEMathController, whose <math> is parsed by FEBio's own expression
    library (FECore/MathObject, MObjBuilder) into a function of the variable
    `t`, the current time, and of any model parameters its `var` entries name.
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FEMathController.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/MObjBuilder.cpp

Read here
    Numbers; the variable `t`; the constant `pi`; the operators + - * / and ^
    (power); parentheses; and the functions of one argument cos, sin, tan,
    acos, asin, atan, cosh, sinh, tanh, exp, ln (natural), log (base 10),
    sqrt and abs. That covers the expressions of the FEBio test suite that
    are functions of time alone (bt04, for one).

    `compile_point_function` reads the same with the variables X, Y, Z and
    t: FEMathExpression::Init adds those four, and FEMathExpression::value
    sets them to the reference position of the point (FEMaterialPoint::m_r0)
    and the current time. It evaluates on numpy arrays, one value per point.

Not read, and refused
    A `var` entry (a model parameter inside the expression), and any other
    name or construct (in a parameter, FEBio would look the name up among
    the parameters of the owner, the global ones and the mesh data maps). The expression is parsed into a syntax tree and only
    the nodes listed above are evaluated: nothing else can run.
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
_CONSTANTS = {"pi": math.pi}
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
    tree = _parse(text, ("t",))

    def value(t: float) -> float:
        return float(_evaluate(tree.body, {"t": float(t)}, _FUNCTIONS))

    return value


def _parse(text: str, names: tuple):
    source = str(text).strip().replace("^", "**")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as err:
        raise MathExpressionError(f"cannot parse {text!r}: {err.msg}") from None
    _check(tree.body, text, names)
    return tree


def point_function_names(text: str) -> set:
    """The variables of POINT_VARIABLES a math expression uses. Raises
    MathExpressionError as compile_point_function does."""
    tree = _parse(text, POINT_VARIABLES)
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in POINT_VARIABLES}


def compile_point_function(text: str) -> Callable:
    """The function (X, Y, Z, t) -> value of a math expression in the
    reference position X, Y, Z and the time t, evaluated on numpy arrays
    (or numbers) element by element.

    Raises:
        MathExpressionError: If the expression has anything but what the
            module docstring lists.
    """
    tree = _parse(text, POINT_VARIABLES)

    def value(X, Y, Z, t):
        env = {"X": np.asarray(X, float), "Y": np.asarray(Y, float), "Z": np.asarray(Z, float), "t": float(t)}
        shape = np.broadcast(env["X"], env["Y"], env["Z"]).shape
        return np.broadcast_to(np.asarray(_evaluate(tree.body, env, _NUMPY_FUNCTIONS), float), shape).copy()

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
        f"{text!r}: {what!r} is not read (a function of {_listed(names)}, with pi and the usual functions)"
    )


def _listed(names) -> str:
    return "t alone" if tuple(names) == ("t",) else ", ".join(names)


def _evaluate(node, env: dict, functions: dict):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id] if node.id in env else _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_evaluate(node.left, env, functions), _evaluate(node.right, env, functions))
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, env, functions)
        return -operand if isinstance(node.op, ast.USub) else operand
    return functions[node.func.id](_evaluate(node.args[0], env, functions))
