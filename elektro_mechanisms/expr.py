"""The expression grammar: Python syntax, a smooth whitelist, one canonical form."""

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from types import CodeType
from typing import Any

#: Allowed functions and their arity. All are C-infinity on their domain.
FUNCTIONS: dict[str, int] = {
    "exp": 1,
    "log": 1,
    "sqrt": 1,
    "sin": 1,
    "cos": 1,
    "tanh": 1,
    "pow": 2,
    "softplus": 1,
    "sigmoid": 1,
    "exprel": 1,
}

#: Refused names, with what to write instead.
REFUSED: dict[str, str] = {
    "abs": "abs has a kink; square it or use sqrt(x**2 + eps)",
    "max": "max has a kink; write k*softplus((a-b)/k) + b",
    "min": "min has a kink; write a - k*softplus((a-b)/k)",
    "H": "a step is not differentiable; use sigmoid(x/k)",
    "floor": "floor is not differentiable",
    "ceil": "ceil is not differentiable",
    "random": "random draws do not belong in a mechanism; inputs are data",
    "fabs": "fabs has a kink",
}

_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_UNARY = (ast.USub, ast.UAdd)
_COMPARE = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


class ExpressionError(ValueError):
    """An expression outside the grammar."""


@dataclass(frozen=True)
class Expr:
    """A parsed expression: its canonical text and the names it reads."""

    text: str
    names: frozenset[str]
    condition: bool = False


def _canonical(node: ast.expr) -> ast.expr:
    """Every number as a float, so `1` and `1.0` hash the same."""
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Constant)
            and isinstance(sub.value, int | float)
            and not isinstance(sub.value, bool)
        ):
            sub.value = float(sub.value)
    return node


def _check(node: ast.AST, text: str, condition: bool, top: bool) -> None:
    def fail(why: str) -> None:
        raise ExpressionError(f"{why} in {text!r}")

    match node:
        case ast.Compare(left=left, ops=ops, comparators=comps):
            if not (condition and top):
                fail("a comparison is only allowed as a whole condition")
            if len(ops) != 1 or not isinstance(ops[0], _COMPARE):
                fail("a condition is exactly one of < <= > >=")
            _check(left, text, condition, False)
            _check(comps[0], text, condition, False)
        case ast.BinOp(left=left, op=op, right=right):
            if not isinstance(op, _BINOPS):
                fail(f"operator {type(op).__name__} is not allowed")
            _check(left, text, condition, False)
            _check(right, text, condition, False)
        case ast.UnaryOp(op=op, operand=operand):
            if not isinstance(op, _UNARY):
                fail(f"operator {type(op).__name__} is not allowed")
            _check(operand, text, condition, False)
        case ast.Constant(value=value):
            if isinstance(value, bool) or not isinstance(value, int | float):
                fail(f"constant {value!r} is not a number")
        case ast.Name(id=name):
            if name in REFUSED:
                fail(REFUSED[name])
            if name in FUNCTIONS:
                fail(f"function {name!r} used as a value")
        case ast.Call(func=ast.Name(id=fn), args=args, keywords=kw):
            if fn in REFUSED:
                fail(REFUSED[fn])
            if fn not in FUNCTIONS:
                fail(f"unknown function {fn!r}")
            if kw or len(args) != FUNCTIONS[fn]:
                fail(f"{fn} takes {FUNCTIONS[fn]} positional argument(s)")
            for a in args:
                _check(a, text, condition, False)
        case _:
            fail(f"{type(node).__name__} is not part of the grammar")
    if condition and top and not isinstance(node, ast.Compare):
        fail("a condition must be a comparison")


@cache
def parse(text: str, condition: bool = False) -> Expr:
    """Parse and check `text`; the result carries the canonical form."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"cannot parse {text!r}: {e.msg}") from None
    _check(tree.body, text, condition, True)
    body = _canonical(tree.body)
    names = frozenset(
        n.id
        for n in ast.walk(body)
        if isinstance(n, ast.Name) and n.id not in FUNCTIONS
    )
    return Expr(text=ast.unparse(body), names=names, condition=condition)


def canonical(text: str, condition: bool = False) -> str:
    return parse(text, condition).text


# ---------------------------------------------------------------- evaluation


class _Lower(ast.NodeTransformer):
    """Names → S["n"], functions → F["f"]."""

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return ast.Subscript(
            value=ast.Name(id="S", ctx=ast.Load()),
            slice=ast.Constant(node.id),
            ctx=ast.Load(),
        )

    def visit_Call(self, node: ast.Call) -> ast.expr:
        assert isinstance(node.func, ast.Name)
        fn = ast.Subscript(
            value=ast.Name(id="F", ctx=ast.Load()),
            slice=ast.Constant(node.func.id),
            ctx=ast.Load(),
        )
        return ast.Call(func=fn, args=[self.visit(a) for a in node.args], keywords=[])


@cache
def _code(text: str, condition: bool) -> CodeType:
    body = ast.parse(parse(text, condition).text, mode="eval")
    lowered = ast.fix_missing_locations(_Lower().visit(body))
    return compile(lowered, f"<expr {text}>", "eval")


def evaluate(
    expr: Expr | str,
    scope: Mapping[str, Any],
    functions: Mapping[str, Callable[..., Any]],
) -> Any:
    """Evaluate with `functions` from one backend (numpy_functions / jax_functions)."""
    e = parse(expr) if isinstance(expr, str) else expr
    return eval(
        _code(e.text, e.condition), {"S": scope, "F": functions, "__builtins__": {}}
    )  # noqa: S307


def numpy_functions() -> dict[str, Callable[..., Any]]:
    import numpy as np

    def softplus(x: Any) -> Any:
        return np.logaddexp(0.0, x)

    def sigmoid(x: Any) -> Any:
        return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x)))

    def exprel(x: Any) -> Any:
        x = np.asarray(x, dtype=float)
        small = np.abs(x) < 1e-6
        safe = np.where(small, 1.0, x)
        return np.where(small, 1.0 - x / 2.0, safe / np.expm1(safe))

    return {
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "sin": np.sin,
        "cos": np.cos,
        "tanh": np.tanh,
        "pow": np.power,
        "softplus": softplus,
        "sigmoid": sigmoid,
        "exprel": exprel,
    }


def jax_functions() -> dict[str, Callable[..., Any]]:
    import jax
    import jax.numpy as jnp

    def exprel(x: Any) -> Any:
        # Double where: the unused branch must not see 0/0, or its NaN gradient leaks.
        small = jnp.abs(x) < 1e-6
        safe = jnp.where(small, 1.0, x)
        return jnp.where(small, 1.0 - x / 2.0, safe / jnp.expm1(safe))

    return {
        "exp": jnp.exp,
        "log": jnp.log,
        "sqrt": jnp.sqrt,
        "sin": jnp.sin,
        "cos": jnp.cos,
        "tanh": jnp.tanh,
        "pow": jnp.power,
        "softplus": jax.nn.softplus,
        "sigmoid": jax.nn.sigmoid,
        "exprel": exprel,
    }


# ---------------------------------------------------------------- NMODL text


_CMP: dict[type[ast.cmpop], str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}
_OPS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
}


def to_nmodl(
    expr: Expr | str, rename: Mapping[str, str] | None = None, prefix: str = "em_"
) -> str:
    """NMODL text: `**`/pow → `^`, our smooth functions → generated FUNCTIONs `<prefix>name`."""
    e = parse(expr) if isinstance(expr, str) else expr
    rename = rename or {}
    builtin = {"exp", "log", "sqrt", "sin", "cos", "tanh"}

    def emit(node: ast.expr) -> str:
        match node:
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                sym = _CMP[type(op)]
                return f"{emit(left)} {sym} {emit(right)}"
            case ast.BinOp(left=left, op=ast.Pow(), right=right):
                return f"({emit(left)})^({emit(right)})"
            case ast.BinOp(left=left, op=op, right=right):
                sym = _OPS[type(op)]
                return f"({emit(left)} {sym} {emit(right)})"
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return f"(-{emit(operand)})"
            case ast.UnaryOp(operand=operand):
                return emit(operand)
            case ast.Constant(value=float() | int() as value):
                return repr(float(value))
            case ast.Name(id=name):
                return rename.get(name, name)
            case ast.Call(func=ast.Name(id="pow"), args=[a, b]):
                return f"({emit(a)})^({emit(b)})"
            case ast.Call(func=ast.Name(id=fn), args=args):
                name = fn if fn in builtin else f"{prefix}{fn}"
                return f"{name}({', '.join(emit(a) for a in args)})"
            case _:
                raise ExpressionError(f"cannot emit {ast.dump(node)}")

    return emit(ast.parse(e.text, mode="eval").body)
