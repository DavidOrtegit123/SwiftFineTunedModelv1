"""Turn a Python function's signature and its literal assertions into a Swift signature and Swift assertions (Round 6).

Offline and rule-based: no model writes any of it, and the Python is parsed, never run. Types come from the values in
the assertions plus the annotations. When a type stays open, mixes kinds or has no Swift equivalent, the task is
refused instead of guessed. Function and parameter names stay as in the source. Written for this project: the MultiPL-E
translator is not used, because its license bars the repository's contents from training data.

    t = translate(python_code, ["assert f([1, 2]) == 3", ...])   # raises Untranslatable(reason)
    t.signature, t.tests, t.kept, t.dropped
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, replace

UNKNOWN = ("unknown",)
SCALARS = {bool: ("Bool",), int: ("Int",), float: ("Double",), str: ("String",)}
NAMED = {"int": ("Int",), "float": ("Double",), "str": ("String",), "bool": ("Bool",), "None": ("optional", UNKNOWN)}
CONTAINERS = {"list": ("array", 1), "set": ("set", 1), "dict": ("dict", 2)}
SWIFT_KEYWORDS = frozenset(
    "actor any as associatedtype async await borrowing break case catch class consuming continue convenience default "
    "defer deinit do else enum extension fallthrough false fileprivate for func guard if import in indirect init inout "
    "internal is let mutating nil nonisolated open operator precedencegroup private protocol public repeat rethrows "
    "return self Self some static struct subscript super switch throw throws true try typealias var where while Any "
    "Type Protocol _".split())
# A different order of additions must not fail a right answer. Each value appears once per assertion, so the overlap
# screen can still compare test values.
CLOSE = "func closeEnough(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-9 * max(1, abs(b)) }"
ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}


class Untranslatable(ValueError):
    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


@dataclass(frozen=True)
class SwiftTask:
    name: str
    signature: str
    tests: str
    kept: int
    dropped: int
    params: tuple[tuple[str, tuple], ...] = ()  # (name, type) in order
    returns: tuple = UNKNOWN
    cases: tuple = ()  # (argument values in order, expected value) of each assertion with an exact result

    def call(self, args) -> str:
        return f"{self.name}({', '.join(f'{p}: {swift_literal(v, t)}' for (p, t), v in zip(self.params, args))})"


@dataclass(frozen=True)
class _Check:
    args: tuple
    kwargs: tuple
    expected: object
    tolerance: float | None = None


# ---------------------------------------------------------------- types

def infer(v: object) -> tuple:
    if v is None:
        return ("optional", UNKNOWN)
    if type(v) in SCALARS:
        if (type(v) is int and not -2**63 <= v < 2**63) or (type(v) is float and not math.isfinite(v)):
            raise Untranslatable("number_range")
        return SCALARS[type(v)]
    if isinstance(v, (list, set)):
        return ("array" if isinstance(v, list) else "set", unify_all(map(infer, v)))
    if isinstance(v, dict):
        return ("dict", unify_all(map(infer, v)), unify_all(map(infer, v.values())))
    if isinstance(v, tuple):
        if not 2 <= len(v) <= 6:  # Swift has no 1-tuple and compares at most 6 elements
            raise Untranslatable("tuple_size")
        return ("tuple", *map(infer, v))
    raise Untranslatable("unknown_type", type(v).__name__)


def unify_all(types) -> tuple:
    out = UNKNOWN
    for t in types:
        out = unify(out, t)
    return out


def unify(a: tuple, b: tuple) -> tuple:
    if a == b or b == UNKNOWN:
        return a
    if a == UNKNOWN:
        return b
    if "optional" in (a[0], b[0]):
        return ("optional", unify(a[1] if a[0] == "optional" else a, b[1] if b[0] == "optional" else b))
    if {a, b} == {("Int",), ("Double",)}:
        return ("Double",)
    if a[0] == b[0] and len(a) == len(b) and len(a) > 1:
        return (a[0], *map(unify, a[1:], b[1:]))
    raise Untranslatable("mixed_types", f"{a} and {b}")


def from_annotation(node: ast.AST | None) -> tuple:
    """The Swift type an annotation states, with `unknown` wherever it says nothing usable."""
    if isinstance(node, ast.Constant):
        if node.value is None:
            return NAMED["None"]
        try:
            return from_annotation(ast.parse(node.value, mode="eval").body) if isinstance(node.value, str) else UNKNOWN
        except SyntaxError:
            return UNKNOWN
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = node.id if isinstance(node, ast.Name) else node.attr
        if name.lower() in CONTAINERS:
            kind, n = CONTAINERS[name.lower()]
            return (kind, *[UNKNOWN] * n)
        return NAMED.get(name, UNKNOWN)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return unify(from_annotation(node.left), from_annotation(node.right))
    if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.Name, ast.Attribute)):
        name = (node.value.id if isinstance(node.value, ast.Name) else node.value.attr).lower()
        parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if name in CONTAINERS and len(parts) == CONTAINERS[name][1]:
            return (CONTAINERS[name][0], *map(from_annotation, parts))
        if name == "optional" and len(parts) == 1:
            return unify(NAMED["None"], from_annotation(parts[0]))
        if name == "union":
            return unify_all(map(from_annotation, parts))
        if name == "tuple" and 2 <= len(parts) <= 6 and not any(
                isinstance(p, ast.Constant) and p.value is Ellipsis for p in parts):
            return ("tuple", *map(from_annotation, parts))
    return UNKNOWN


def swift_type(t: tuple) -> str:
    kind = t[0]
    if kind == "unknown":
        raise Untranslatable("unknown_type")
    if kind in ("set", "dict") and _has_tuple(t[1]):
        raise Untranslatable("not_hashable")
    if kind == "optional":
        return f"{swift_type(t[1])}?"
    if kind == "array":
        return f"[{swift_type(t[1])}]"
    if kind == "set":
        return f"Set<{swift_type(t[1])}>"
    if kind == "dict":
        return f"[{swift_type(t[1])}: {swift_type(t[2])}]"
    if kind == "tuple":
        return f"({', '.join(map(swift_type, t[1:]))})"
    return kind


def _has_tuple(t: tuple) -> bool:
    return t[0] == "tuple" or any(_has_tuple(x) for x in t[1:])


def swift_literal(v: object, t: tuple) -> str:
    if t[0] == "optional":
        return "nil" if v is None else swift_literal(v, t[1])
    if t[0] == "Bool":
        return "true" if v else "false"
    if t[0] == "Double":
        return repr(float(v))
    if t[0] == "Int":
        return str(v)
    if t[0] == "String":
        return '"' + "".join(ESCAPES.get(c) or (c if c.isprintable() else f"\\u{{{ord(c):X}}}") for c in v) + '"'
    if t[0] == "dict":
        return "[" + (", ".join(f"{swift_literal(k, t[1])}: {swift_literal(x, t[2])}" for k, x in v.items()) or ":") + "]"
    if t[0] == "tuple":
        return "(" + ", ".join(map(swift_literal, v, t[1:])) + ")"
    items = v if isinstance(v, list) else sorted(v, key=repr)
    return "[" + ", ".join(swift_literal(x, t[1]) for x in items) + "]"


# ---------------------------------------------------------------- assertions

def _call(node: ast.AST) -> tuple[str, tuple, tuple] | None:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)) or any(k.arg is None for k in node.keywords):
        return None
    try:
        return (node.func.id, tuple(map(ast.literal_eval, node.args)),
                tuple((k.arg, ast.literal_eval(k.value)) for k in node.keywords))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def _parse_check(text: str) -> tuple[str, _Check] | None:
    """(function name, check) for a supported assertion, otherwise None."""
    try:
        body = ast.parse(text.strip()).body
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Assert):
        return None
    test = body[0].test
    if (c := _call(test)) is not None:
        return c[0], _Check(c[1], c[2], True)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and (c := _call(test.operand)) is not None:
        return c[0], _Check(c[1], c[2], False)
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return None
    left, op, right = test.left, test.ops[0], test.comparators[0]
    try:
        if isinstance(op, (ast.Eq, ast.Is)):
            if (c := _call(left)) is None:
                left, right = right, left
                c = _call(left)
            return (c[0], _Check(c[1], c[2], ast.literal_eval(right))) if c else None
        # abs(f(x) - expected) < tolerance
        if (isinstance(op, (ast.Lt, ast.LtE)) and isinstance(left, ast.Call) and isinstance(left.func, ast.Name)
                and left.func.id == "abs" and len(left.args) == 1 and isinstance(left.args[0], ast.BinOp)
                and isinstance(left.args[0].op, ast.Sub) and (c := _call(left.args[0].left)) is not None):
            return c[0], _Check(c[1], c[2], float(ast.literal_eval(left.args[0].right)), float(ast.literal_eval(right)))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    return None


def _assertion(call: str, expected: object, t: tuple, tolerance: float | None) -> str:
    want = swift_literal(expected, t)
    if tolerance is not None:
        return f"assert(abs({call} - ({want})) < {tolerance!r})"
    if t == ("Double",):
        return f"assert(closeEnough({call}, {want}))"
    if t[0] == "array" and _has_tuple(t):  # arrays of tuples have no ==
        return f"do {{ let want: {swift_type(t)} = {want}; assert({call}.elementsEqual(want) {{ $0 == $1 }}) }}"
    return f"do {{ let want: {swift_type(t)} = {want}; assert({call} == want) }}"


def _comparable(t: tuple) -> bool:
    if t[0] == "array" and t[1][0] == "tuple":
        t = t[1]
    return not any(map(_has_tuple, t[1:]))


# ---------------------------------------------------------------- the function

def _own_nodes(fn: ast.AST):
    """Every node of a function except the bodies of functions nested in it."""
    todo = list(ast.iter_child_nodes(fn))
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            todo.extend(ast.iter_child_nodes(n))


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    fns = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if not fns:
        raise Untranslatable("no_function", name)
    fn = fns[-1]
    if isinstance(fn, ast.AsyncFunctionDef) or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _own_nodes(fn)):
        raise Untranslatable("async_or_generator")
    if any(isinstance(n, ast.Raise) for n in ast.walk(tree)):  # the Swift signature does not throw
        raise Untranslatable("raises")
    return fn


def _bind(params: list[str], positional: int, defaults: dict[str, object], c: _Check) -> list[object]:
    given = dict(zip(params[:positional], c.args))
    kw = dict(c.kwargs)
    if len(c.args) > positional or set(kw) & set(given) or set(kw) - set(params):
        raise Untranslatable("arguments")
    given = {**defaults, **given, **kw}
    if set(given) != set(params):
        raise Untranslatable("arguments")
    return [given[p] for p in params]


def translate(code: str, tests: list[str]) -> SwiftTask:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        raise Untranslatable("bad_python")
    parsed = [_parse_check(t) for t in tests]
    found = [p for p in parsed if p is not None]
    if not found:
        raise Untranslatable("no_assertions")
    names = {n for n, _ in found}
    if len(names) > 1:
        raise Untranslatable("several_functions")
    fn = _find_function(tree, name := names.pop())
    a = fn.args
    if a.vararg or a.kwarg:
        raise Untranslatable("arguments")
    pos = a.posonlyargs + a.args
    nodes = pos + a.kwonlyargs
    params = [p.arg for p in nodes]
    if bad := sorted({name, *params} & SWIFT_KEYWORDS):
        raise Untranslatable("swift_keyword", bad[0])
    defaults = {}
    pairs = [*zip(params[len(pos) - len(a.defaults):len(pos)], a.defaults),
             *((p.arg, d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None)]
    for p, d in pairs:
        try:
            defaults[p] = ast.literal_eval(d)
        except (ValueError, TypeError, SyntaxError):
            pass  # a call that relies on it is refused in _bind

    rows = [(_bind(params, len(pos), defaults, c), c) for _, c in found]
    types = [unify_all([from_annotation(n.annotation), *(infer(r[i]) for r, _ in rows)]) for i, n in enumerate(nodes)]
    ret = unify_all([from_annotation(fn.returns), *(infer(c.expected) for _, c in rows)])
    if ret == ("optional", UNKNOWN):
        raise Untranslatable("no_result")
    signature = (f"func {name}({', '.join(f'{p}: {swift_type(t)}' for p, t in zip(params, types))})"
                 f" -> {swift_type(ret)}")
    if not _comparable(ret):
        raise Untranslatable("not_comparable")
    task = SwiftTask(name, signature, "", 0, len(tests) - len(found), tuple(zip(params, types)), ret,
                     tuple((tuple(r), c.expected) for r, c in rows if c.tolerance is None))
    lines = dict.fromkeys(_assertion(task.call(r), c.expected, ret, c.tolerance) for r, c in rows)
    helper = [CLOSE] if any("closeEnough(" in x for x in lines) else []
    return replace(task, tests="\n".join([*helper, *lines]), kept=len(lines))
