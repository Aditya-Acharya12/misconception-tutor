"""Tutor state machine (DECISIONS.md §5).

Every transition is decided by a SymPy check on what the student entered, or by the
turn cap. The LLM never judges understanding: it only extracts maths from free text,
proposes hypotheses (which pick the first ladder rung), and words explanations.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from app import checker
from app.checker import CheckResult, Line, Probe, Transition, pretty
from app.llm import RUNGS, Hypothesis, LLMError, Problem, TutorLLM
from app.log import log_event

MAX_TURNS = 8
SLIP_PROMPT = "Take another look at line {k}. Is it right? If not, rewrite it."

SLIP_RECHECK, COPY_CHECK, PROBE, FIX_OWN = "SLIP_RECHECK", "COPY_CHECK", "PROBE", "FIX_OWN"
TRANSFER, MISCONCEPTION, LADDER = "TRANSFER", "MISCONCEPTION", "LADDER"
DONE, GIVE_UP = "DONE", "GIVE_UP"
TERMINAL = {DONE, GIVE_UP}

SESSIONS: dict[str, "Session"] = {}   # in memory only (DECISIONS.md §6)


@dataclass
class Session:
    id: str
    question: Line | None
    question_text: str
    lines: list[Line]
    state: str = ""
    turns: int = 0
    result: CheckResult | None = None
    broken: Transition | None = None
    k: int = 0                              # the line the student must fix
    original_line: str = ""
    pending_lines: list[Line] | None = None  # accepted fix, committed after the transfer problem
    hypotheses: list[Hypothesis] = field(default_factory=list)
    ladder: list[str] = field(default_factory=list)
    rung: int = 0
    rung_check: dict | None = None
    transfer: Problem | None = None
    resolutions: list[str] = field(default_factory=list)   # copy / slip / resolved / misconception_resolved
    path: list[str] = field(default_factory=list)          # every state entered, in order
    last_prompt: str = ""


# ---------------------------------------------------------------- reading a reply

_UNICODE = {"²": "^2", "³": "^3", "×": "*", "÷": "/", "−": "-", "–": "-"}
_MATH_WORDS = {"sqrt", "sin", "cos", "tan", "cot", "sec", "cosec", "csc", "log", "ln", "exp", "pi", "theta", "or"}
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def _normalise(text: str) -> str:
    for k, v in _UNICODE.items():
        text = text.replace(k, v)
    return text.strip()


def looks_like_maths(text: str) -> bool:
    """SymPy's parser would happily read "idk" as i*d*k, so a reply only counts as typed
    maths if every word in it is a single letter or a maths function name."""
    words = re.findall(r"[A-Za-z]+", text)
    if any(len(w) > 1 and w.lower() not in _MATH_WORDS for w in words):
        return False
    return bool(text) and bool(re.search(r"[0-9A-Za-z]", text))


def _parses(text: str) -> bool:
    if "," in text and "=" not in text:
        return False                       # "25, 13" is a list of values, not a line
    return checker.readable(Line(text, "equation" if "=" in text else "expr"))


class Reply:
    """What the student typed. Typed maths is used directly; free text goes to the LLM
    once, only to pull the maths out of it."""

    def __init__(self, text: str, llm: TutorLLM, asked: str):
        self.raw, self.text, self.llm, self.asked = text, _normalise(text), llm, asked
        self._items: list[str] | None = None
        self._line: str | None | bool = False

    def _llm_items(self) -> list[str]:
        if self._items is None:
            try:
                self._items = [_normalise(i) for i in self.llm.extract(self.raw, {"asked": self.asked})]
            except LLMError:
                self._items = []
        return self._items

    def line(self) -> str | None:
        if self._line is False:
            self._line = None
            if looks_like_maths(self.text) and _parses(self.text):
                self._line = self.text
            else:
                self._line = next((i for i in self._llm_items() if _parses(i)), None)
        return self._line

    def numbers(self) -> list[str]:
        return _NUMBER.findall(self.text) or [n for i in self._llm_items() for n in _NUMBER.findall(i)]

    def summary(self) -> dict:
        return {"line": self._line if self._line is not False else None,
                "llm_items": self._items, "numbers": _NUMBER.findall(self.text)}


# ---------------------------------------------------------------- wording helpers

def _subs(p: Probe) -> str:
    return ", ".join(f"{n} = {v}" for n, v in p.subs.items())


def _where(line: int) -> str:
    return "the question" if line == 0 else f"line {line}"


def _probe_question(p: Probe, k: int) -> str:
    sides = [pretty(s) for s in p.sides]
    if p.kind == "substitute":
        return (f"Let's test it. Put {_subs(p)} into {_where(p.line)}, {sides[0]} = {sides[1]}. "
                f"What does each side come to?")
    if not p.subs:
        if p.required == [True, False]:
            return f"Work out {sides[0]} as a single number. Is it the same as {sides[1]}?"
        return f"Work out {sides[0]} and {sides[1]}. What do you get for each?"
    return (f"Let's test line {k} with a number. Put {_subs(p)} into both sides: "
            f"what do you get for {sides[0]}, and for {sides[1]}?")


def _probe_result(p: Probe, k: int, lead: str = "Right") -> str:
    sides = [pretty(s) for s in p.sides]
    if all(p.required):
        shown = " and ".join(f"{s} = {v}" for s, v in zip(sides, p.values))
    else:   # one side is already a plain number (e.g. "11"): don't print "11 = 11"
        i = p.required.index(True)
        shown = f"{sides[i]} = {p.values[i]}, and the other side is {p.values[1 - i]}"
    differ = p.values[0] != p.values[1]
    if p.kind == "substitute":
        if differ:
            return f"{lead}: {shown}. They don't match, so {_subs(p)} doesn't work in {_where(p.line)}."
        return f"{lead}: {shown}. They match, so {_subs(p)} also works in {_where(p.line)}."
    return f"{lead}: {shown}. They're different, so line {k} can't be right."


# ---------------------------------------------------------------- the machine

class Tutor:
    def __init__(self, llm: TutorLLM):
        self.llm = llm

    # ---- public API
    def start(self, question: Line | None, lines: list[Line], question_text: str = "") -> tuple[Session, list[str]]:
        s = Session(id=uuid.uuid4().hex[:8], question=question,
                    question_text=question_text or (pretty(question.sympy_expr) if question else ""),
                    lines=list(lines))
        SESSIONS[s.id] = s
        msgs = self._recheck(s, first=True)
        log_event("tutor_turn", session_id=s.id, turn=0, state_before=None, reply=None,
                  state_after=s.state, messages=msgs)
        return s, msgs

    def reply(self, s: Session, text: str) -> list[str]:
        if s.state in TERMINAL:
            return ["This session has finished."]
        s.turns += 1
        before = s.state
        r = Reply(text, self.llm, s.last_prompt)
        msgs = getattr(self, f"_on_{s.state.lower()}")(s, r)
        if s.state not in TERMINAL and s.turns >= MAX_TURNS:
            msgs = self._give_up(s, turn_limit=True)
        log_event("tutor_turn", session_id=s.id, turn=s.turns, state_before=before, reply=text,
                  extracted=r.summary(), state_after=s.state, path=s.path, messages=msgs)
        return msgs

    # ---- helpers
    def _enter(self, s: Session, state: str, label: str | None = None) -> None:
        s.state = state
        s.path.append(label or state)

    def _say(self, s: Session, msgs: list[str]) -> list[str]:
        if msgs:
            s.last_prompt = msgs[-1]
        return msgs

    def _ctx(self, s: Session) -> dict:
        t = s.broken
        return {
            "question": s.question_text or "(word problem)",
            "lines": [pretty(ln.sympy_expr) or ln.latex for ln in s.lines],
            "src": pretty(t.src), "dst": pretty(t.dst), "k": s.k, "detail": t.detail,
            "hypotheses": [h.misconception for h in s.hypotheses],
        }

    def _accept_fix(self, s: Session, text: str | None) -> bool:
        if not text or not checker.check_fix(s.lines, s.question, s.k, text, s.broken, s.id):
            return False
        new = list(s.lines)
        new[s.k - 1] = Line(text, s.lines[s.k - 1].kind)
        s.pending_lines = new
        return True

    def _commit(self, s: Session, resolution: str) -> None:
        if s.pending_lines is not None:
            s.lines, s.pending_lines = s.pending_lines, None
        s.resolutions.append(resolution)

    # ---- whole-solution check: start, and after every resolved error
    def _recheck(self, s: Session, first: bool = False) -> list[str]:
        r = checker.check(s.lines, s.question, s.id)
        s.result = r
        if r.status == "broken":
            intro = [] if first else ["There's another step to look at."]
            return intro + self._start_break(s)
        self._enter(s, DONE)
        if r.status == "all_valid":
            msg = "Every step checks out." if first else "Every step checks out now. Well done!"
            if s.question is None:
                msg += " (I checked your algebra, not whether your equation matches the question.)"
            return self._say(s, [msg])
        if r.status == "unverified":
            lines = sorted({t.dst_line for t in r.transitions if t.status == "unchecked"})
            return self._say(s, [f"I found no errors, but I couldn't check line(s) {', '.join(map(str, lines))}, "
                                 f"so I can't say for sure that it's all correct."])
        return self._say(s, ["I couldn't find any maths to check."])

    def _start_break(self, s: Session) -> list[str]:
        t = s.result.first_broken
        s.broken, s.k = t, t.dst_line
        s.original_line = s.lines[s.k - 1].sympy_expr
        s.hypotheses, s.ladder, s.rung, s.rung_check, s.transfer, s.pending_lines = [], [], 0, None, None, None
        if s.result.error_type == "copy":
            self._enter(s, COPY_CHECK)
            return self._say(s, [f"Compare line {s.k} with the question: {s.question_text}. "
                                 f"Did you copy it exactly? If not, rewrite line {s.k}."])
        self._enter(s, SLIP_RECHECK)
        return self._say(s, [SLIP_PROMPT.format(k=s.k)])

    # ---- states
    def _on_copy_check(self, s: Session, r: Reply) -> list[str]:
        if self._accept_fix(s, r.line()):
            self._commit(s, "copy")
            return ["Yes, that matches the question now."] + self._recheck(s)
        return self._say(s, [f"Not yet. The question is: {s.question_text}. Rewrite line {s.k} so it matches exactly."])

    def _on_slip_recheck(self, s: Session, r: Reply) -> list[str]:
        if self._accept_fix(s, r.line()):
            self._commit(s, "slip")                       # unaided fix: done, no probe, no transfer
            return ["Yes, that's right."] + self._recheck(s)
        # can't fix, "idk", or "it's correct" (defends): all go to the probe
        self._enter(s, PROBE)
        p = s.broken.probe
        if p is None:
            return self._say(s, [f"{_where(s.broken.src_line).capitalize()} and line {s.k} should have the same "
                                 f"solutions, but they don't ({s.broken.detail}). Rewrite line {s.k}."])
        return self._say(s, [_probe_question(p, s.k)])

    def _on_probe(self, s: Session, r: Reply) -> list[str]:
        if self._accept_fix(s, r.line()):
            return ["That's right."] + self._start_transfer(s)
        p = s.broken.probe
        if p and checker.values_match(p, r.numbers()):
            self._enter(s, FIX_OWN)
            return self._say(s, [_probe_result(p, s.k), f"Now rewrite line {s.k}."])
        # defends the wrong line, wrong values, "idk", no maths
        return self._enter_misconception(s)

    def _on_fix_own(self, s: Session, r: Reply) -> list[str]:
        if self._accept_fix(s, r.line()):
            return ["That's right."] + self._start_transfer(s)
        return ["Not quite."] + self._fail_forward(s)

    def _on_transfer(self, s: Session, r: Reply) -> list[str]:
        answer = r.line()
        problem = Line(s.transfer.sympy_expr, s.transfer.kind)
        if answer and checker.check_answer(problem, answer, s.id):
            self._commit(s, "misconception_resolved" if s.ladder else "resolved")
            return ["Correct!"] + self._recheck(s)
        return ["Not quite."] + self._fail_forward(s)

    def _on_ladder(self, s: Session, r: Reply) -> list[str]:
        check = s.rung_check
        if check["type"] == "fix":
            if self._accept_fix(s, r.line()):
                return ["That's right."] + self._start_transfer(s)
            return ["Not quite."] + self._next_rung(s)
        if check["type"] == "values":
            passed = checker.values_match(check["probe"], r.numbers())
        else:
            answer = r.line()
            passed = bool(answer) and checker.check_answer(check["problem"], answer, s.id)
        if passed:
            self._enter(s, FIX_OWN)
            return self._say(s, ["Yes, that's right.",
                                 f"Now go back to line {s.k}: {pretty(s.original_line)}. Rewrite it."])
        return ["Not quite."] + self._next_rung(s)

    # ---- paths
    def _fail_forward(self, s: Session) -> list[str]:
        """A failed fix or transfer: start the misconception path, or move down the ladder if already on it."""
        return self._next_rung(s) if s.ladder else self._enter_misconception(s)

    def _enter_misconception(self, s: Session) -> list[str]:
        self._enter(s, MISCONCEPTION)
        try:
            s.hypotheses = self.llm.hypotheses(self._ctx(s))
        except LLMError:
            s.hypotheses = []
        first = next((h.first_rung for h in s.hypotheses if h.first_rung in RUNGS), "numeric")
        s.ladder = [first] + [r for r in RUNGS if r != first] + ["retry_own"]
        s.rung = 0
        return self._present_rung(s)

    def _next_rung(self, s: Session) -> list[str]:
        s.rung += 1
        if s.rung >= len(s.ladder):
            return self._give_up(s)
        return self._present_rung(s)

    def _present_rung(self, s: Session) -> list[str]:
        rung = s.ladder[s.rung]
        self._enter(s, LADDER, f"LADDER:{rung}")
        if rung == "retry_own":
            s.rung_check = {"type": "fix"}
            msgs = [f"Let's go back to your own working. Line {s.k} was: {pretty(s.original_line)}. Rewrite line {s.k}."]
        elif rung == "numeric":
            msgs = self._numeric_rung(s)
        else:
            msgs = self._llm_rung(s, rung)
        return self._say(s, msgs)

    def _numeric_rung(self, s: Session) -> list[str]:
        """Built by SymPy wherever possible: values at new points, checked by SymPy."""
        t, p = s.broken, s.broken.probe
        if p and p.kind == "compare" and p.subs:
            rows = checker.numeric_table(p, 3)
            if len(rows) >= 2:
                shown, ask = rows[:-1], rows[-1]
                sides = [pretty(x) for x in p.sides]
                table = [f"  {_subs(row)}: {sides[0]} = {row.values[0]}, but {sides[1]} = {row.values[1]}"
                         for row in shown]
                s.rung_check = {"type": "values", "probe": ask}
                return [f"Let's try more numbers in both sides of line {s.k}:", *table,
                        f"They keep coming out different. Your turn: put {_subs(ask)} into both sides. "
                        f"What do you get for each?"]
        if t.kind == "eqset":
            problem = Line(t.src, "equation")
            if checker.problem_ok(problem):
                msgs = [_probe_result(p, s.k, lead="Remember")] if p else []
                s.rung_check = {"type": "answer", "problem": problem}
                return msgs + [f"Which value makes {pretty(t.src)} true? Try a few numbers."]
        return self._llm_rung(s, "numeric")

    def _llm_rung(self, s: Session, rung: str) -> list[str]:
        try:
            content = self.llm.explain(rung, self._ctx(s))
        except LLMError:
            content = None
        msgs = [content.explanation] if content and content.explanation else []
        prob = content.check if content else None
        if prob and checker.problem_ok(Line(prob.sympy_expr, prob.kind)):
            s.rung_check = {"type": "answer", "problem": Line(prob.sympy_expr, prob.kind)}
            return msgs + [f"Try this one: {prob.text}"]
        # No usable check problem from the LLM: end the rung with a SymPy-built substitution
        # at a value the student hasn't been asked yet (a different one on each rung).
        p = s.broken.probe
        if p and p.kind == "compare" and p.subs:
            rows = checker.numeric_table(p, 4 + s.rung)   # the numeric rung uses rows 1–3
            if rows:
                s.rung_check = {"type": "values", "probe": rows[-1]}
                return msgs + [_probe_question(rows[-1], s.k)]
        if p and any(p.required):
            s.rung_check = {"type": "values", "probe": p}
            return msgs + [_probe_question(p, s.k)]
        s.rung_check = {"type": "fix"}
        return msgs + [f"Now try rewriting line {s.k}."]

    def _start_transfer(self, s: Session) -> list[str]:
        try:
            prob = self.llm.transfer(self._ctx(s))
        except LLMError:
            prob = None
        if prob and not checker.problem_ok(Line(prob.sympy_expr, prob.kind)):
            prob = None
        prob = prob or self._fallback_transfer(s)
        if prob is None:                                   # nothing SymPy can check: skip the transfer
            self._commit(s, "misconception_resolved" if s.ladder else "resolved")
            return self._recheck(s)
        s.transfer = prob
        self._enter(s, TRANSFER)
        return self._say(s, [f"Now try a new one on your own: {prob.text}"])

    def _fallback_transfer(self, s: Session) -> Problem | None:
        """The question with every number (except powers) increased by 1, e.g. (x+3)^2 -> (x+4)^2."""
        q = s.question
        if not q or q.kind not in ("expr", "equation"):
            return None
        text = re.sub(r"(?<![\^*\d.])(\d+)(?![\d.])", lambda m: str(int(m.group(1)) + 1), q.sympy_expr)
        if text == q.sympy_expr or not checker.problem_ok(Line(text, q.kind)):
            return None
        verb = "Solve" if q.kind == "equation" else "Work out"
        return Problem(f"{verb}: {pretty(text)}", text, q.kind)

    def _give_up(self, s: Session, turn_limit: bool = False) -> list[str]:
        self._enter(s, GIVE_UP)
        fix = checker.correct_line(s.broken)
        msgs = ["Let's stop here for now." if not turn_limit else "We've been at this a while, so let's pause."]
        if fix:
            msgs.append(f"Here is the correct step: {fix}")
        msgs.append("This is a good one to ask your teacher about. Show them your working and this conversation.")
        return self._say(s, msgs)
