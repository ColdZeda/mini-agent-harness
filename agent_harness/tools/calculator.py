"""calculator：四则运算。

不用 eval —— eval 能执行任意 Python 代码，一个「计算器」不该有这种权限。
这里用 ast 解析成语法树，只放行数字和四则运算符。
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from pydantic import BaseModel, Field

from .base import ToolContext, ToolError

_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# 防止 9**9**9 这类表达式把进程算死
_MAX_EXPONENT = 100
_MAX_ABS_RESULT = 10 ** 18


class CalculatorParams(BaseModel):
    """calculator 的参数。"""

    expression: str = Field(
        ...,
        description="四则运算表达式，例如 (12 + 8) * 3 / 4。只支持 + - * / // % ** 和括号",
        min_length=1,
        max_length=200,
    )


def _eval_node(node: ast.AST) -> float | int:
    """递归求值一个 AST 节点，只接受白名单里的节点类型。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolError(f"不支持的字面量：{value!r}")
        return value

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BINOPS:
            raise ToolError(f"不支持的运算符：{op_type.__name__}")

        left = _eval_node(node.left)
        right = _eval_node(node.right)

        if op_type is ast.Pow and abs(right) > _MAX_EXPONENT:
            raise ToolError(f"指数过大（上限 {_MAX_EXPONENT}）")

        try:
            result = _BINOPS[op_type](left, right)
        except ZeroDivisionError:
            raise ToolError("除数不能为 0") from None
        except (OverflowError, ValueError) as exc:
            raise ToolError(f"运算溢出：{exc}") from None

        if isinstance(result, (int, float)) and abs(result) > _MAX_ABS_RESULT:
            raise ToolError(f"结果超出允许范围（上限 {_MAX_ABS_RESULT}）")
        return result

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARYOPS:
            raise ToolError(f"不支持的一元运算符：{op_type.__name__}")
        return _UNARYOPS[op_type](_eval_node(node.operand))

    raise ToolError(f"不支持的语法：{type(node).__name__}")


def calculator(expression: str, *, ctx: ToolContext) -> str:
    """计算表达式，返回结果字符串。"""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"表达式语法错误：{exc.msg}") from None

    value = _eval_node(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{expression} = {value}"


NAME = "calculator"
DESCRIPTION = "计算四则运算表达式。需要精确算术时用它，不要自己心算。"
PARAMS = CalculatorParams
