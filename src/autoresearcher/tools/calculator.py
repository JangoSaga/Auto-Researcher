"""Calculator tool — safe arithmetic evaluation.

WHY a dedicated tool instead of letting the LLM do math: language models are
unreliable at arithmetic. Offloading it to real code is the canonical example
of the ReAct principle — use a tool for what tools are good at.

We do NOT use eval(): that would execute arbitrary code the model emits. Instead
we parse the expression into an AST and walk only a whitelist of arithmetic
nodes, so `__import__('os').system(...)` and friends simply cannot run.
"""

from __future__ import annotations

import ast
import operator

from autoresearcher.tools.base import Tool

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric literals are allowed")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression, returning the result or an error.

    Returning an error string (rather than raising) is deliberate: the ReAct
    loop feeds it back to the model as an observation so it can self-correct.
    """
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval(tree.body))
    except Exception as exc:
        return f"ERROR: could not evaluate {expression!r}: {exc}"


calculator_tool = Tool(
    name="calculator",
    description=(
        "Evaluate a basic arithmetic expression using +, -, *, /, //, %, and **. "
        "Use this for ANY calculation instead of computing it yourself."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The arithmetic expression, e.g. '2 * (3 + 4) ** 2'.",
            }
        },
        "required": ["expression"],
    },
    func=calculate,
)
