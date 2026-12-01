# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A function of time given as a math expression, as FEBio's load controller
of type "math" has it.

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

Not read, and refused
    A `var` entry (a model parameter inside the expression), and any other
    name or construct. The expression is parsed into a syntax tree and only
    the nodes listed above are evaluated: nothing else can run.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable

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
_CONSTANTS = {"pi": math.pi}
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
    source = str(text).strip().replace("^", "**")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as err:
        raise MathExpressionError(f"cannot parse {text!r}: {err.msg}") from None
    _check(tree.body, text)

    def value(t: float) -> float:
        return float(_evaluate(tree.body, float(t)))

    return value


def _check(node, text) -> None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return
    if isinstance(node, ast.Name) and (node.id == "t" or node.id in _CONSTANTS):
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        _check(node.left, text)
        _check(node.right, text)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _check(node.operand, text)
        return
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and len(node.args) == 1
        and not node.keywords
    ):
        _check(node.args[0], text)
        return
    what = node.id if isinstance(node, ast.Name) else type(node).__name__
    raise MathExpressionError(
        f"{text!r}: {what!r} is not read (a function of t alone, with pi and the usual functions)"
    )


def _evaluate(node, t: float) -> float:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return t if node.id == "t" else _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_evaluate(node.left, t), _evaluate(node.right, t))
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, t)
        return -operand if isinstance(node.op, ast.USub) else operand
    return _FUNCTIONS[node.func.id](_evaluate(node.args[0], t))
