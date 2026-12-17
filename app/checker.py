"""SymPy step checker. No LLM in this file.

Given the (optional) question as line 0 and the student's confirmed lines, check each
consecutive pair of checkable statements and report the first broken transition.
Also checks the student's later actions for the tutor: corrected lines, probe values,
answers to new problems. Rules are documented in DECISIONS.md §3 and §5.
"""
from __future__ import annotations

import atexit
import multiprocessing as mp
import re
import threading
from dataclasses import asdict, dataclass, field

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    rationalize,
    standard_transformations,
)

from app.log import log_event

CHECKABLE = {"expr", "equation", "solutions"}
TIMEOUT_S = 5.0
PM = "±"

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
    rationalize,
)
# Letters SymPy would otherwise read as constants/functions (I = imaginary unit, etc.).
_LOCALS = {n: sp.Symbol(n) for n in ("E", "I", "S", "N", "Q", "O", "C")}
_NUM_RE = re.compile(r"(Integer|Rational|Float)\([^()]*\)")
_NUMBER_LITERAL = re.compile(r"-?\d+(\.\d+)?(/\d+)?")
_TRIAL = [sp.Integer(2), sp.Integer(3), sp.Integer(-1), sp.Rational(1, 2), sp.Integer(5), sp.Rational(-7, 3)]
_TABLE_VALUES = [sp.Integer(v) for v in (1, 3, 4, 5, -1, -2, 10)]


class Unsupported(Exception):
    """A statement SymPy can read but this checker deliberately does not judge."""


# ---------------------------------------------------------------- data types

@dataclass
class Line:
    sympy_expr: str
    kind: str = "expr"
    latex: str = ""
    confidence: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "Line":
        return cls(
            sympy_expr=(d.get("sympy_expr") or "").strip(),
            kind=d.get("kind") or "expr",
            latex=d.get("latex") or "",
            confidence=float(d.get("confidence", 1.0)),
        )


@dataclass
class Node:
    """One checkable statement. A written line can yield several nodes (chains)."""
    line: int          # 0 = question, 1.. = student lines
    kind: str          # "expr" or "eqset"
    text: str


@dataclass
class Probe:
    """A substitution the student can do by hand that exposes the broken step.

    compare    : two expressions that should be equal; values of each at `subs`.
    substitute : one equation; values of its two sides at the single value in `subs`.
    `required` marks the sides the student must actually work out (a side written as a
    bare number like "11" needs no work).
    """
    kind: str
    subs: dict[str, str]
    sides: list[str]
    values: list[str]
    required: list[bool]
    line: int


@dataclass
class Transition:
    src_line: int
    dst_line: int
    src: str
    dst: str
    status: str        # valid | broken | unchecked
    detail: str = ""
    kind: str = ""     # "expr" or "eqset"
    probe: Probe | None = None


@dataclass
class CheckResult:
    # all_valid  : every step checked and valid
    # broken     : at least one step proven wrong (wins over unchecked steps)
    # unverified : no step proven wrong, but at least one step could not be checked
    # empty      : nothing to check (no checkable lines)
    status: str
    transitions: list[Transition] = field(default_factory=list)
    first_broken: Transition | None = None
    error_type: str | None = None       # "copy" or None (slip vs misconception is decided later)
    skipped_lines: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- parsing

def _parse(text: str, evaluate: bool = True) -> sp.Expr:
    if PM in text:
        raise Unsupported("± is only allowed in equations and solution lines")
    return parse_expr(text, local_dict=dict(_LOCALS), transformations=_TRANSFORMS, evaluate=evaluate)


def _split_top(text: str) -> list[str]:
    """Split on top-level commas and the word 'or' (not inside brackets)."""
    text = re.sub(r"\s+or\s+", ",", text)
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _pm_variants(text: str) -> list[str]:
    if PM not in text:
        return [text]
    head, tail = text.split(PM, 1)
    return _pm_variants(head + "+" + tail) + _pm_variants(head + "-" + tail)


def _nodes_for(idx: int, line: Line) -> list[Node]:
    text = line.sympy_expr
    if line.kind not in CHECKABLE or not text:
        return []
    if line.kind == "expr":
        return [Node(idx, "expr", p.strip()) for p in text.split("=") if p.strip()]

    # equation / solutions
    parts = _split_top(text)
    if len(parts) > 1:
        return [Node(idx, "eqset", text)]
    sides = [s.strip() for s in text.split("=")]
    if len(sides) < 2:
        return [Node(idx, "eqset", text)]  # will be reported unchecked
    try:
        no_unknowns = all(not _parse(s).free_symbols for s in sides)
    except Exception:
        no_unknowns = False
    if no_unknowns:
        # "1/2 + 1/3 = 2/5" is a chain of numeric expressions, i.e. a truth claim.
        return [Node(idx, "expr", s) for s in sides]
    # "x = 7*8 = 54" -> "x = 7*8", "x = 54"
    return [Node(idx, "eqset", f"{sides[0]} = {s}") for s in sides[1:]]


def pretty(text: str) -> str:
    """SymPy's str() output in the notation a Class 10 student writes: x**2 + 6*x -> x^2 + 6x."""
    s = text.replace("**", "^")
    return re.sub(r"(\d)\*(?=[A-Za-z(])", r"\1", s)


# ---------------------------------------------------------------- pair checks

def _fmt(v) -> str:
    return str(v) if v.is_Rational else str(sp.N(v, 6))


def _value_at(e: sp.Expr, sub: dict):
    """Exact value of e at sub, or None if it isn't a finite real number."""
    try:
        v = sp.simplify(e.subs(sub))
        n = complex(sp.N(v))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if abs(n.imag) > 1e-12 or n.real != n.real or abs(n.real) == float("inf"):
        return None
    return v


def _differ(va, vb) -> bool:
    na, nb = float(sp.N(va)), float(sp.N(vb))
    return abs(na - nb) > 1e-9 * max(1.0, abs(na), abs(nb))


def _needs_work(side_text: str, value) -> bool:
    return side_text.replace(" ", "") != _fmt(value).replace(" ", "")


def _counterexample(a: sp.Expr, b: sp.Expr):
    """A substitution where a and b clearly differ: (sub, va, vb). This justifies 'broken'."""
    syms = sorted((a - b).free_symbols, key=str)
    for k in range(len(_TRIAL) if syms else 1):
        sub = {s: _TRIAL[(k + i) % len(_TRIAL)] for i, s in enumerate(syms)}
        va, vb = _value_at(a, sub), _value_at(b, sub)
        if va is not None and vb is not None and _differ(va, vb):
            return sub, va, vb
    return None


def _check_expr(a: Node, b: Node):
    ea, eb = _parse(a.text), _parse(b.text)
    if sp.simplify(ea - eb) == 0:
        return "valid", "", None
    cx = _counterexample(ea, eb)
    if not cx:
        return "unchecked", "SymPy could not prove these equal, and found no value where they differ", None
    sub, va, vb = cx
    at = ", ".join(f"{s} = {v}" for s, v in sub.items())
    detail = (f"at {at}: " if at else "") + f"{_fmt(va)} vs {_fmt(vb)}"
    probe = Probe(
        kind="compare",
        subs={str(s): str(v) for s, v in sub.items()},
        sides=[a.text, b.text],
        values=[_fmt(va), _fmt(vb)],
        required=[_needs_work(a.text, va), _needs_work(b.text, vb)],
        line=b.line,
    )
    return "broken", detail, probe


def _solution_set(text: str) -> tuple[sp.Symbol, sp.Set]:
    exprs = []
    for part in _split_top(text):
        for variant in _pm_variants(part):
            sides = variant.split("=")
            if len(sides) != 2:
                raise Unsupported(f"expected one '=' in '{variant}'")
            exprs.append(_parse(sides[0]) - _parse(sides[1]))
    syms = set().union(*(e.free_symbols for e in exprs))
    if len(syms) != 1:
        raise Unsupported(f"needs exactly one unknown, found {sorted(map(str, syms)) or 'none'}")
    var = syms.pop()
    result = sp.S.EmptySet
    for e in exprs:
        result = sp.Union(result, sp.solveset(e, var, domain=sp.S.Reals))
    return var, result


def _is_zero(e) -> bool:
    return sp.simplify(e) == 0


def _sets_equal(a: sp.Set, b: sp.Set) -> bool | None:
    if a == b:
        return True
    if isinstance(a, sp.FiniteSet) and isinstance(b, sp.FiniteSet):
        covered = lambda x, s: any(_is_zero(x - y) for y in s)  # noqa: E731
        return all(covered(x, b) for x in a) and all(covered(y, a) for y in b)
    if a.has(sp.ConditionSet) or b.has(sp.ConditionSet):
        return None
    simple = (sp.FiniteSet, sp.Interval, sp.Union, type(sp.S.EmptySet), type(sp.S.Reals))
    if isinstance(a, simple) and isinstance(b, simple):
        return False
    return None


def _single_equation(text: str) -> tuple[str, str] | None:
    """(lhs, rhs) if the text is exactly one equation with no ± or 'or'."""
    if PM in text or len(_split_top(text)) != 1:
        return None
    sides = text.split("=")
    return (sides[0].strip(), sides[1].strip()) if len(sides) == 2 else None


def _eq_probe(a: Node, b: Node, var: sp.Symbol, sa: sp.Set, sb: sp.Set) -> Probe | None:
    """One value that solves one line but not the other, put into a single equation.

    Prefer the student's new (wrong) solution, substituted into the earlier line: it
    shows that value doesn't satisfy it. If the student lost a root instead, use the
    lost root: it shows that value does satisfy it.
    """
    if not (isinstance(sa, sp.FiniteSet) and isinstance(sb, sp.FiniteSet)):
        return None
    extra = [v for v in sb if not any(_is_zero(v - w) for w in sa)]
    lost = [v for v in sa if not any(_is_zero(v - w) for w in sb)]
    candidates = sorted(extra, key=sp.default_sort_key) or sorted(lost, key=sp.default_sort_key)
    if not candidates:
        return None
    value = candidates[0]
    for node in (a, b):
        eq = _single_equation(node.text)
        if not eq:
            continue
        lhs, rhs = eq
        lv, rv = _value_at(_parse(lhs), {var: value}), _value_at(_parse(rhs), {var: value})
        if lv is None or rv is None:
            continue
        return Probe(
            kind="substitute",
            subs={str(var): str(value)},
            sides=[lhs, rhs],
            values=[_fmt(lv), _fmt(rv)],
            # A side that is just the unknown ("x") needs no work once its value is given.
            required=[s.strip() != str(var) and _needs_work(s, v) for s, v in ((lhs, lv), (rhs, rv))],
            line=node.line,
        )
    return None


def _check_eqset(a: Node, b: Node):
    va, sa = _solution_set(a.text)
    vb, sb = _solution_set(b.text)
    if va != vb:
        return "unchecked", f"different unknowns ({va} vs {vb})", None
    same = _sets_equal(sa, sb)
    if same is True:
        return "valid", "", None
    if same is False:
        return "broken", f"solutions {sa} became {sb}", _eq_probe(a, b, va, sa, sb)
    return "unchecked", "could not compare the solution sets", None


def _check_pair(a: Node, b: Node):
    if a.kind != b.kind:
        return "unchecked", "can't compare an expression with an equation", None
    if a.kind == "expr":
        return _check_expr(a, b)
    return _check_eqset(a, b)


# ---------------------------------------------------------------- worker process
# Everything that can run SymPy for an unbounded time goes through the worker.
# Worker functions catch their own exceptions and return plain data: some SymPy
# exceptions don't pickle cleanly, so none are allowed to cross the process boundary.

def _check_pair_in_worker(a: Node, b: Node):
    try:
        return _check_pair(a, b)
    except Unsupported as e:
        return "unchecked", str(e), None
    except Exception as e:  # noqa: BLE001 — a checker failure must never become a reported error
        return "unchecked", f"couldn't read this step ({type(e).__name__}: {e})", None


def _answer_in_worker(problem_text: str, problem_kind: str, answer: str) -> bool | None:
    try:
        if problem_kind in ("equation", "solutions"):
            var, target = _solution_set(problem_text)
            ans = answer if "=" in answer else f"{var} = {answer}"   # a bare "3" means x = 3
            for part in _split_top(ans):
                for variant in _pm_variants(part):
                    lhs, rhs = variant.split("=")
                    if _parse(lhs) != var or var in _parse(rhs).free_symbols:
                        return False                                  # must be solved for x
            return _sets_equal(target, _solution_set(ans)[1]) is True
        final = answer.split("=")[-1].strip()                         # "(x+4)^2 = x^2+8x+16" -> last part
        p, a = _parse(problem_text), _parse(final)
        if not p.free_symbols:
            return bool(_NUMBER_LITERAL.fullmatch(final)) and _is_zero(p - a)
        if not _is_zero(p - a):
            return False
        if sp.expand(p) != p:                                         # an "expand" problem
            return sp.expand(a) == a
        return a != p                                                 # must not just copy the problem
    except Exception:  # noqa: BLE001
        return None


def _problem_ok_in_worker(problem_text: str, problem_kind: str) -> bool:
    try:
        if problem_kind == "equation":
            _, s = _solution_set(problem_text)
            return isinstance(s, sp.FiniteSet) and len(s) > 0
        return problem_kind == "expr" and "=" not in problem_text and bool(_parse(problem_text) is not None)
    except Exception:  # noqa: BLE001
        return False


def _correct_in_worker(src: str, kind: str) -> str | None:
    try:
        if kind == "expr":
            v = _parse(src)
            target = sp.expand(v) if sp.expand(v) != v else sp.simplify(v)
            return f"{pretty(src)} = {pretty(str(target))}"
        var, s = _solution_set(src)
        if not isinstance(s, sp.FiniteSet):
            return None
        sols = " or ".join(f"{var} = {pretty(str(v))}" for v in sorted(s, key=sp.default_sort_key))
        return f"{pretty(src)}, so {sols}" if sols else f"{pretty(src)} has no real solution"
    except Exception:  # noqa: BLE001
        return None


def _table_in_worker(probe: Probe, count: int) -> list[Probe]:
    try:
        exprs = [_parse(s) for s in probe.sides]
        used = {sp.Rational(v) for v in probe.subs.values()}
        names = list(probe.subs)
        rows = []
        for val in _TABLE_VALUES:
            if val in used:
                continue
            sub = {sp.Symbol(n): val for n in names}
            values = [_value_at(e, sub) for e in exprs]
            if any(v is None for v in values):
                continue
            rows.append(Probe(probe.kind, {n: str(val) for n in names}, probe.sides,
                              [_fmt(v) for v in values],
                              [_needs_work(s, v) for s, v in zip(probe.sides, values)], probe.line))
            if len(rows) == count:
                break
        return rows
    except Exception:  # noqa: BLE001
        return []


def _square_in_worker(src: str) -> dict | None:
    """(a + b)^2 or (a - b)^2: the two terms, for the area model and the identity."""
    try:
        e = _parse(src)
        if not (isinstance(e, sp.Pow) and e.exp == 2 and isinstance(e.base, sp.Add) and len(e.base.args) == 2):
            return None
        a, b = sorted(e.base.args, key=lambda t: (not t.free_symbols, sp.default_sort_key(t)))
        minus = bool(b.could_extract_minus_sign())
        return {"a": str(a), "b": str(b), "a2": str(a**2), "b2": str(b**2), "ab": str(a * b),
                "minus": minus, "b_size": str(-b if minus else b), "base": str(e.base),
                "expanded": str(sp.expand(e))}
    except Exception:  # noqa: BLE001
        return None


def _equivalent_in_worker(a: str, b: str) -> bool:
    try:
        return _is_zero(_parse(a) - _parse(b))
    except Exception:  # noqa: BLE001
        return False


def _restates_in_worker(src: str, dst: str, kind: str, text: str) -> bool:
    """Does `text` say the student's wrong step again (equal to dst, not to src)?"""
    try:
        if kind == "expr":
            parts = [p for p in text.split("=") if p.strip()]
            for p in parts:
                e = _parse(p)
                if _is_zero(e - _parse(dst)) and not _is_zero(e - _parse(src)):
                    return True
            return False
        if "=" not in text:
            return False
        _, s_text = _solution_set(text)
        _, s_dst = _solution_set(dst)
        _, s_src = _solution_set(src)
        return _sets_equal(s_text, s_dst) is True and _sets_equal(s_text, s_src) is not True
    except Exception:  # noqa: BLE001
        return False


def _problem_key_in_worker(text: str, kind: str) -> str | None:
    """The same problem up to the letter used: (y+5)^2 and (x+5)^2 get one key."""
    try:
        if kind == "equation":
            lhs, rhs = text.split("=")
            e = _parse(lhs) - _parse(rhs)
        else:
            e = _parse(text)
        syms = sorted(e.free_symbols, key=str)
        if len(syms) == 1:
            e = e.subs(syms[0], sp.Symbol("x"))
        e = sp.expand(e)
        if kind == "equation" and e.free_symbols:
            lead = sp.Poly(e, *sorted(e.free_symbols, key=str)).LC()
            e = sp.expand(e / lead)
        return f"{kind}:{sp.srepr(e)}"
    except Exception:  # noqa: BLE001
        return None


def _noop() -> None:
    return None


class _Worker:
    """One persistent SymPy worker process.

    signal.alarm doesn't exist on Windows, and a thread can't be killed, so a timed-out
    simplify would keep burning CPU. Instead each check runs in a separate process;
    on timeout that process is terminated and the next check starts a fresh one.
    Checks are serialised by a lock (fine for a single-user demo).
    """

    def __init__(self) -> None:
        self._pool = None
        self._lock = threading.RLock()

    def _start(self) -> None:
        self._pool = mp.get_context("spawn").Pool(processes=1)
        # Process start + SymPy import can take seconds on Windows: don't count it against a check.
        self._pool.apply_async(_noop).get(timeout=120)

    def run(self, fn, args: tuple, timeout: float):
        with self._lock:
            if self._pool is None:
                self._start()
            job = self._pool.apply_async(fn, args)
            try:
                return job.get(timeout)
            except mp.TimeoutError:
                self.shutdown()
                raise

    def shutdown(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.terminate()
                self._pool.join()
                self._pool = None


_WORKER = _Worker()
atexit.register(_WORKER.shutdown)


def _run(fn, *args, default=None):
    """Run a worker function with the timeout; any failure returns `default`."""
    try:
        return _WORKER.run(fn, args, timeout=TIMEOUT_S)
    except Exception:  # noqa: BLE001 — timeout or dead worker
        _WORKER.shutdown()
        return default


def _safe_check(a: Node, b: Node):
    try:
        return _WORKER.run(_check_pair_in_worker, (a, b), timeout=TIMEOUT_S)
    except mp.TimeoutError:
        return "unchecked", f"SymPy timed out after {TIMEOUT_S:g}s", None
    except Exception as e:  # noqa: BLE001 — e.g. the worker process died; still never an error verdict
        _WORKER.shutdown()
        return "unchecked", f"checker worker failed ({type(e).__name__}: {e})", None


# ---------------------------------------------------------------- readability

def readable(line: Line) -> bool:
    """True if SymPy can parse every statement on the line (aux/text lines always pass).
    Used by the confirm screen to flag lines before anything is checked."""
    if line.kind not in CHECKABLE:
        return True
    nodes = _nodes_for(0, line)
    if not nodes:
        return False
    try:
        for node in nodes:
            if node.kind == "expr":
                if isinstance(_parse(node.text), tuple):
                    return False
                continue
            for part in _split_top(node.text):
                for variant in _pm_variants(part):
                    sides = variant.split("=")
                    if len(sides) != 2:
                        return False
                    _parse(sides[0])
                    _parse(sides[1])
    except Exception:  # noqa: BLE001 — any parse failure just means "flag for the student"
        return False
    return True


# ---------------------------------------------------------------- copy errors

def _shape(text: str) -> tuple[str, ...]:
    """Expression tree with every number masked, parsed without evaluation."""
    return tuple(_NUM_RE.sub("N", sp.srepr(_parse(s, evaluate=False))) for s in text.split("="))


def _same_shape(a: Node, b: Node) -> bool:
    try:
        return _shape(a.text) == _shape(b.text)
    except Exception:  # noqa: BLE001 — unreadable means "not a copy", never an error
        return False


# ---------------------------------------------------------------- whole solution

def _as_line(x) -> Line:
    return x if isinstance(x, Line) else Line.from_dict(x)


def check(lines: list, question: Line | dict | None = None, session_id: str | None = None) -> CheckResult:
    lines = [_as_line(ln) for ln in lines]
    if isinstance(question, dict):
        question = Line.from_dict(question)

    nodes: list[Node] = []
    skipped: list[int] = []
    if question is not None:
        nodes += _nodes_for(0, question)
    for i, line in enumerate(lines, start=1):
        line_nodes = _nodes_for(i, line)
        if not line_nodes:
            skipped.append(i)
        nodes += line_nodes

    transitions: list[Transition] = []
    first_pair: tuple[Node, Node] | None = None
    for a, b in zip(nodes, nodes[1:]):
        status, detail, probe = _safe_check(a, b)
        transitions.append(Transition(a.line, b.line, a.text, b.text, status, detail, a.kind, probe))
        if status == "broken" and first_pair is None:
            first_pair = (a, b)

    first_broken = next((t for t in transitions if t.status == "broken"), None)
    error_type = None
    if first_pair and first_pair[0].line == 0 and first_pair[1].line != 0 and _same_shape(*first_pair):
        error_type = "copy"

    if not transitions:
        status = "empty"
    elif first_broken:
        status = "broken"
    elif any(t.status == "unchecked" for t in transitions):
        status = "unverified"
    else:
        status = "all_valid"

    result = CheckResult(status, transitions, first_broken, error_type, skipped)
    log_event(
        "sympy_verdict",
        session_id=session_id,
        question=asdict(question) if question else None,
        lines=[asdict(ln) for ln in lines],
        result=result.to_dict(),
    )
    return result


# ---------------------------------------------------------------- student actions (tutor)

def check_fix(lines: list, question: Line | None, k: int, new_text: str, broken: Transition,
              session_id: str | None = None) -> bool:
    """Is `new_text` a valid replacement for line k?

    It must follow from the last statement before line k (the question, or earlier lines).
    If line k is the very first statement, it is compared with the student's own first
    statement of that line (the start of the broken chain).
    """
    lines = [_as_line(ln) for ln in lines]
    before: list[Node] = _nodes_for(0, question) if question else []
    for i, line in enumerate(lines[: k - 1], start=1):
        before += _nodes_for(i, line)
    if before:
        prev = before[-1]
    elif broken.src_line == k:
        prev = Node(k, broken.kind, broken.src)
    else:
        prev = None

    new_nodes = _nodes_for(k, Line(new_text, lines[k - 1].kind))
    verdicts = []
    if prev is not None and new_nodes:
        for a, b in zip([prev] + new_nodes, new_nodes):
            status, detail, _ = _safe_check(a, b)
            verdicts.append({"src": a.text, "dst": b.text, "status": status, "detail": detail})
    ok = bool(verdicts) and all(v["status"] == "valid" for v in verdicts)
    log_event("sympy_fix_check", session_id=session_id, line=k, new_text=new_text,
              verdicts=verdicts, accepted=ok)
    return ok


def check_answer(problem: Line, answer: str, session_id: str | None = None) -> bool:
    """Is `answer` a correct, finished answer to `problem`? SymPy decides; the LLM only wrote the problem."""
    ok = _run(_answer_in_worker, problem.sympy_expr, problem.kind, answer, default=None) is True
    log_event("sympy_answer_check", session_id=session_id, problem=asdict(problem), answer=answer, correct=ok)
    return ok


def problem_ok(problem: Line) -> bool:
    """Can SymPy check answers to this (LLM-proposed) problem?"""
    return bool(_run(_problem_ok_in_worker, problem.sympy_expr, problem.kind, default=False))


def correct_line(t: Transition) -> str | None:
    """The correct version of the broken step, for the teacher hand-off. Computed by SymPy."""
    return _run(_correct_in_worker, t.src, t.kind, default=None)


def numeric_table(probe: Probe, count: int) -> list[Probe]:
    """The same comparison at `count` new values (for the numeric rung)."""
    return _run(_table_in_worker, probe, count, default=[]) or []


def square_pattern(src: str) -> dict | None:
    """{a, b, a2, b2, ab, minus} if `src` is (a + b)^2 or (a - b)^2, else None."""
    return _run(_square_in_worker, src, default=None)


def equivalent(a: str, b: str) -> bool:
    return bool(_run(_equivalent_in_worker, a, b, default=False))


def restates_error(t: Transition, text: str) -> bool:
    """Is the student repeating their wrong step (the broken transition's dst)?"""
    return bool(_run(_restates_in_worker, t.src, t.dst, t.kind, text, default=False))


def problem_key(problem: Line) -> str | None:
    """A key that is equal for the same problem written with a different letter."""
    return _run(_problem_key_in_worker, problem.sympy_expr, problem.kind, default=None)


def values_match(probe: Probe, numbers: list[str]) -> bool:
    """Did the student report every value the probe asks them to work out?"""
    try:
        got = [sp.Rational(n) for n in numbers]
        for side_value, needed in zip(probe.values, probe.required):
            if needed:
                target = _parse(side_value)
                if not any(abs(float(sp.N(g - target))) < 1e-9 for g in got):
                    return False
        return any(probe.required)
    except Exception:  # noqa: BLE001
        return False
