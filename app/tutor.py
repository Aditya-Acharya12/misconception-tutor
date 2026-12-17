"""Tutor state machine (DECISIONS.md §5, with the changes in §9).

Every transition is decided by a SymPy check on what the student entered, or by the
turn cap. The LLM never judges understanding: it only extracts maths from free text
(when SymPy can't read the reply itself), proposes hypotheses (which pick the first
ladder rung), words the parallel-example rung, and proposes problems.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from app import checker
from app.checker import CheckResult, Line, Probe, Transition, pretty
from app.gemini import TIMEOUT_S, Background
from app.llm import RUNGS, Hypothesis, Problem, RungContent, TutorLLM
from app.log import log_event

MAX_TURNS = 8
PARALLEL_MAX_WORDS = 80
LLM_WAIT_S = TIMEOUT_S + 1       # how long a turn waits for a background (prefetched) LLM result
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
    fix_text: str | None = None              # the student's accepted rewrite of line k
    hypotheses: list[Hypothesis] = field(default_factory=list)
    ladder: list[str] = field(default_factory=list)
    rung: int = 0
    rung_check: dict | None = None
    transfer: Problem | None = None
    used_problems: set[str] = field(default_factory=set)   # problem keys already shown (no repeats)
    prefetch: dict[str, Background] = field(default_factory=dict)
    widget: dict | None = None               # structured content for the UI (the area model)
    resolutions: list[str] = field(default_factory=list)   # copy / slip / resolved / misconception_resolved
    path: list[str] = field(default_factory=list)          # every state entered, in order
    last_prompt: str = ""


# ---------------------------------------------------------------- notation

_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def superscripts(text: str) -> str:
    """x^2 -> x², for everything the student sees."""
    text = text.replace("**", "^")
    return re.sub(r"\^(\d+)", lambda m: m.group(1).translate(_SUPERSCRIPT), text)


# ---------------------------------------------------------------- reading a reply

_UNICODE = {"²": "^2", "³": "^3", "×": "*", "÷": "/", "−": "-", "–": "-", "·": "*"}
_MATH_WORDS = {"sqrt", "sin", "cos", "tan", "cot", "sec", "cosec", "csc", "log", "ln", "exp", "pi", "theta", "or"}
# Maths said in words ("x square plus 9"): SymPy can't read it, so only these go to the LLM.
_SPOKEN_MATHS = re.compile(
    r"\b(square|squared|cube|cubed|root|plus|minus|times|into|multiplied|multiply|divide|divided|"
    r"upon|equals?|power|half|barabar|guna)\b", re.I)
_SPLIT = re.compile(r"\b(?:and|but|aur|par|lekin)\b|[,;]", re.I)
_NOT_MATHS_LETTERS = {"I", "a", "A"}       # English words that look like a single variable
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


_FROM_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _normalise(text: str) -> str:
    """What students type or see (x², 7×8, −3, √9) -> what SymPy reads (x^2, 7*8, -3, sqrt(9))."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m.group(0).translate(_FROM_SUPERSCRIPT), text)
    for k, v in _UNICODE.items():
        text = text.replace(k, v)
    text = re.sub(r"√\s*(\d+|[A-Za-z])", r"sqrt(\1)", text).replace("√", "sqrt")
    return text.strip()


normalise = _normalise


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


def _maths_token(tok: str) -> bool:
    if not re.fullmatch(r"[0-9A-Za-z^*/+\-=().√±]+", tok):
        return False
    return all(len(w) == 1 or w.lower() in _MATH_WORDS for w in re.findall(r"[A-Za-z]+", tok))


def local_maths(text: str) -> list[str]:
    """The maths in a reply, found without the LLM: split on "and" / "but" / commas,
    then keep each run of maths-looking words ("x^2 + 9 is correct" -> "x^2 + 9")."""
    items = []
    for segment in _SPLIT.split(text):
        run: list[str] = []
        for tok in segment.split() + [""]:
            tok = tok.rstrip(".?!:")
            if tok and _maths_token(tok):
                run.append(tok)
                continue
            item = " ".join(run)
            run = []
            if not item or item in _NOT_MATHS_LETTERS or item.lower() in _MATH_WORDS:
                continue
            if _parses(item):
                items.append(item)
    return items


class Reply:
    """What the student typed. SymPy reads it first; the LLM is asked only when the
    maths is said in words, and only once per reply."""

    def __init__(self, text: str, llm: TutorLLM, asked: str):
        self.raw, self.text, self.llm, self.asked = text, _normalise(text), llm, asked
        self._items: list[str] | None = None
        self._llm: list[str] | None = None
        self._line: str | None | bool = False
        self.spoken = bool(_SPOKEN_MATHS.search(self.text))

    def _llm_items(self) -> list[str]:
        if self._llm is None:
            try:
                self._llm = [_normalise(i) for i in self.llm.extract(self.raw, {"asked": self.asked})]
            except Exception:  # noqa: BLE001 — LLMError, deadline: fall back to what SymPy read
                self._llm = []
        return self._llm

    def items(self) -> list[str]:
        if self._items is None:
            local = local_maths(self.text)
            self._items = (self._llm_items() or local) if self.spoken else local
        return self._items

    def line(self) -> str | None:
        if self._line is False:
            if not self.spoken and looks_like_maths(self.text) and _parses(self.text):
                self._line = self.text
            else:
                items = [i for i in self.items() if _parses(i)]
                self._line = next((i for i in items if re.search(r"[A-Za-z]", i)), items[0] if items else None)
        return self._line

    def numbers(self) -> list[str]:
        if self.spoken:
            return [n for i in self.items() for n in _NUMBER.findall(i)]
        return _NUMBER.findall(self.text)

    def summary(self) -> dict:
        return {"line": self._line if self._line is not False else None, "items": self._items,
                "llm_items": self._llm, "numbers": _NUMBER.findall(self.text)}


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


def _shown(p: Probe) -> str:
    sides = [pretty(s) for s in p.sides]
    if all(p.required):
        return " and ".join(f"{s} = {v}" for s, v in zip(sides, p.values))
    i = p.required.index(True)   # one side is already a plain number (e.g. "11"): don't print "11 = 11"
    return f"{sides[i]} = {p.values[i]}, and the other side is {p.values[1 - i]}"


def _probe_result(p: Probe, k: int, lead: str = "Right") -> str:
    shown = _shown(p)
    if p.kind == "substitute":
        if p.values[0] != p.values[1]:
            return f"{lead}: {shown}. They don't match, so {_subs(p)} doesn't work in {_where(p.line)}."
        return f"{lead}: {shown}. They match, so {_subs(p)} also works in {_where(p.line)}."
    return f"{lead}: {shown}. They're different, so line {k} can't be right."


def _probe_contradiction(p: Probe, k: int, wrong: str) -> str:
    """The student worked out the probe correctly but still says their wrong step is right:
    acknowledge their numbers, then state the contradiction. No "Right:" opener."""
    shown, wrong = _shown(p), pretty(wrong)
    if p.kind == "substitute":
        if p.values[0] != p.values[1]:
            return (f"You worked out {shown}. If {wrong} were right, both sides would match "
                    f"with {_subs(p)}. They don't, so {wrong} can't be right.")
        return (f"You worked out {shown}. So {_subs(p)} works in {_where(p.line)}, "
                f"but {wrong} leaves it out. Both can't be true.")
    return (f"You worked out {shown}. If line {k} were right, those two numbers would be the same. "
            f"They aren't, so {pretty(p.sides[0])} can't be equal to {wrong}.")


def _wrap(t: str) -> str:
    return t if re.fullmatch(r"[A-Za-z0-9]+", t) else f"({t})"


# ---------------------------------------------------------------- the machine

class Tutor:
    def __init__(self, llm: TutorLLM, prefetch: bool = True):
        self.llm = llm
        self.prefetch = prefetch

    # ---- public API
    def start(self, question: Line | None, lines: list[Line], question_text: str = "") -> tuple[Session, list[str]]:
        s = Session(id=uuid.uuid4().hex[:8], question=question,
                    question_text=question_text or (pretty(question.sympy_expr) if question else ""),
                    lines=list(lines))
        SESSIONS[s.id] = s
        if question is not None:
            self._mark_used(s, Problem("", question.sympy_expr, question.kind))
        msgs = self._out(s, self._recheck(s, first=True))
        log_event("tutor_turn", session_id=s.id, turn=0, state_before=None, reply=None,
                  state_after=s.state, messages=msgs)
        return s, msgs

    def reply(self, s: Session, text: str) -> list[str]:
        if s.state in TERMINAL:
            return ["This session has finished."]
        s.turns += 1
        s.widget = None
        before = s.state
        r = Reply(text, self.llm, s.last_prompt)
        msgs = getattr(self, f"_on_{s.state.lower()}")(s, r)
        if s.state not in TERMINAL and s.turns >= MAX_TURNS:
            msgs = self._give_up(s, turn_limit=True)
        msgs = self._out(s, msgs)
        log_event("tutor_turn", session_id=s.id, turn=s.turns, state_before=before, reply=text,
                  extracted=r.summary(), state_after=s.state, path=s.path, messages=msgs, widget=s.widget)
        return msgs

    # ---- helpers
    def _out(self, s: Session, msgs: list[str]) -> list[str]:
        msgs = [superscripts(m) for m in msgs]
        if msgs:
            s.last_prompt = msgs[-1]
        return msgs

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

    # ---- LLM results, fetched in the background as soon as a break is found
    def _prefetch(self, s: Session) -> None:
        """Start the hypotheses, the parallel-rung explanation and the transfer problem
        while the student is still answering the slip check (DECISIONS.md §9)."""
        s.prefetch = {}
        if not self.prefetch:
            return
        ctx = self._ctx(s)
        hyps = Background(self.llm.hypotheses, ctx)

        def parallel():
            try:
                found = hyps.result(LLM_WAIT_S)
            except Exception:  # noqa: BLE001
                found = []
            return self.llm.explain("parallel", {**ctx, "hypotheses": [h.misconception for h in found]})

        s.prefetch = {"hypotheses": hyps, "parallel": Background(parallel), "transfer": Background(self.llm.transfer, ctx)}

    def _fetched(self, s: Session, name: str, call):
        """The prefetched result if there is one, else a call now. Any failure or a missed
        deadline gives None, and the caller uses its SymPy fallback."""
        try:
            fut = s.prefetch.get(name)
            return fut.result(LLM_WAIT_S) if fut else call()
        except Exception:  # noqa: BLE001 — LLMError, DeadlineExceeded, anything: fall back
            return None

    # ---- practice problems never repeat
    def _key(self, p: Problem) -> str | None:
        return checker.problem_key(Line(p.sympy_expr, p.kind))

    def _mark_used(self, s: Session, p: Problem) -> None:
        key = self._key(p)
        if key:
            s.used_problems.add(key)

    def _usable(self, s: Session, p: Problem | None) -> bool:
        if p is None or not checker.problem_ok(Line(p.sympy_expr, p.kind)):
            return False
        key = self._key(p)
        return key is not None and key not in s.used_problems

    def _fresh_problem(self, s: Session, base: Line | None = None) -> Problem | None:
        """The question (or `base`) with its numbers (not powers) raised by 1, 2, 3...
        until it is a problem the student hasn't seen. E.g. (x+3)^2 -> (x+4)^2."""
        q = base or s.question
        if not q or q.kind not in ("expr", "equation"):
            return None
        for step in range(1, 10):
            text = re.sub(r"(?<![\^*\d.])(\d+)(?![\d.])", lambda m: str(int(m.group(1)) + step), q.sympy_expr)
            if text == q.sympy_expr:
                return None
            verb = "Solve" if q.kind == "equation" else ("Expand" if checker.square_pattern(text) else "Work out")
            p = Problem(f"{verb} {pretty(text)}", text, q.kind)
            if self._usable(s, p):
                return p
        return None

    # ---- accepting a fix
    def _accept_fix(self, s: Session, text: str | None) -> bool:
        if not text or not checker.check_fix(s.lines, s.question, s.k, text, s.broken, s.id):
            return False
        new = list(s.lines)
        new[s.k - 1] = Line(text, s.lines[s.k - 1].kind)
        s.pending_lines, s.fix_text = new, text
        return True

    def _commit(self, s: Session, resolution: str) -> None:
        if s.pending_lines is not None:
            s.lines, s.pending_lines = s.pending_lines, None
        s.resolutions.append(resolution)

    def _finish_or_recheck(self, s: Session) -> list[str]:
        """If the rewrite is already the correct final answer to the question, the session
        ends: a carried line after it doesn't need a slip check (DECISIONS.md §9)."""
        if s.question is not None and s.fix_text and checker.check_answer(s.question, s.fix_text, s.id):
            self._enter(s, DONE)
            return self._say(s, ["That's the right final answer to the question. Well done!"])
        return self._recheck(s)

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
        s.hypotheses, s.ladder, s.rung, s.rung_check, s.transfer = [], [], 0, None, None
        s.pending_lines, s.fix_text = None, None
        if s.result.error_type == "copy":
            self._enter(s, COPY_CHECK)
            return self._say(s, [f"Compare line {s.k} with the question: {s.question_text}. "
                                 f"Did you copy it exactly? If not, rewrite line {s.k}."])
        self._enter(s, SLIP_RECHECK)
        self._prefetch(s)
        return self._say(s, [SLIP_PROMPT.format(k=s.k)])

    # ---- states
    def _on_copy_check(self, s: Session, r: Reply) -> list[str]:
        if self._accept_fix(s, r.line()):
            self._commit(s, "copy")
            return ["Yes, that matches the question now."] + self._finish_or_recheck(s)
        return self._say(s, [f"Not yet. The question is: {s.question_text}. Rewrite line {s.k} so it matches exactly."])

    def _on_slip_recheck(self, s: Session, r: Reply) -> list[str]:
        if self._accept_fix(s, r.line()):
            self._commit(s, "slip")                       # unaided fix: done, no probe, no transfer
            return ["Yes, that's right."] + self._finish_or_recheck(s)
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
            defended = next((i for i in r.items() if checker.restates_error(s.broken, i)), None)
            first = _probe_contradiction(p, s.k, defended) if defended else _probe_result(p, s.k)
            return self._say(s, [first, f"Now rewrite line {s.k}."])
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
            return ["Correct!"] + self._finish_or_recheck(s)
        return ["Not quite."] + self._fail_forward(s)

    def _on_ladder(self, s: Session, r: Reply) -> list[str]:
        check = s.rung_check
        if check["type"] == "fix":
            if self._accept_fix(s, r.line()):
                return ["That's right."] + self._start_transfer(s)
            return ["Not quite."] + self._next_rung(s)
        if check["type"] == "area":
            if self._accept_fix(s, r.line()):              # went straight to the whole answer
                return ["That's right."] + self._start_transfer(s)
            passed = self._area_ok(check, r.items())
        elif check["type"] == "values":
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
        s.hypotheses = self._fetched(s, "hypotheses", lambda: self.llm.hypotheses(self._ctx(s))) or []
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
        elif rung == "visual":
            msgs = self._visual_rung(s)
        else:
            msgs = self._parallel_rung(s)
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
        content = self._fetched(s, "numeric", lambda: self.llm.explain("numeric", self._ctx(s)))
        msgs = [content.explanation] if content and self._explanation_ok(s, content, None) else []
        return msgs + self._practice(s, content.check if content else None)

    def _visual_rung(self, s: Session) -> list[str]:
        """No LLM. For (a+b)^2 and (a-b)^2: an area model of the student's own square, with
        the two middle pieces left for the student. Anything else: one short sentence and a
        SymPy-checked question (DECISIONS.md §9)."""
        t = s.broken
        sq = checker.square_pattern(t.src) if t.kind == "expr" else None
        if sq:
            a, b, a2, b2 = (superscripts(pretty(sq[k])) for k in ("a", "b", "a2", "b2"))
            s.widget = {"type": "area_model", "expression": superscripts(pretty(t.src)),
                        "side_a": a, "side_b": b, "cells": [[a2, "?"], ["?", b2]]}
            s.rung_check = {"type": "area", "ab": sq["ab"]}
            return [f"Picture {pretty(t.src)} as a square with sides {pretty(sq['base'])}. "
                    f"It splits into four pieces: {a2}, ?, ?, and {b2}. What goes in each ? piece?"]
        if t.kind == "eqset":
            intro = (f"Think of {_where(t.src_line)} as a balance: both sides must stay equal, "
                     f"so whatever you do to one side, you must do to the other.")
        else:
            intro = f"If line {s.k} were right, both sides would give the same number whatever value you put in."
        return [intro] + self._substitution_check(s)

    def _parallel_rung(self, s: Session) -> list[str]:
        sq = checker.square_pattern(s.broken.src) if s.broken.kind == "expr" else None
        content = self._fetched(s, "parallel", lambda: self.llm.explain("parallel", self._ctx(s)))
        if content and self._explanation_ok(s, content, sq):
            msgs = [content.explanation]
            if content.example:
                self._mark_used(s, Problem("", content.example, self._kind(s)))
        elif sq:
            msgs = self._worked_square(s)
        else:
            msgs = []
        return msgs + self._practice(s, content.check if content else None)

    def _kind(self, s: Session) -> str:
        return "expr" if s.broken.kind == "expr" else "equation"

    def _explanation_ok(self, s: Session, content: RungContent, sq: dict | None) -> bool:
        """Code-enforced limits on LLM wording (DECISIONS.md §9). A failure is logged and
        the rung uses its SymPy-built content instead."""
        text = content.explanation or ""
        problems = []
        if not text.strip():
            problems.append("empty")
        if len(text.split()) > PARALLEL_MAX_WORDS:
            problems.append(f"{len(text.split())} words")
        if "foil" in text.lower():
            problems.append("uses FOIL")
        if sq and not re.search(r"2\s*\*?\s*a\s*\*?\s*b", superscripts(text).replace("·", "")):
            problems.append("doesn't use the identity (no 2ab)")
        if content.example and not self._usable(s, Problem("", content.example, self._kind(s))):
            problems.append("worked example repeats a problem already used")
        if problems:
            log_event("llm_output_rejected", session_id=s.id, purpose="explain", reasons=problems, text=text)
        return not problems

    def _worked_square(self, s: Session) -> list[str]:
        """SymPy-built parallel example: the identity applied to a square the student hasn't seen."""
        base = Line(s.broken.src, "expr")
        example = self._fresh_problem(s, base)
        sq = checker.square_pattern(example.sympy_expr) if example else None
        if not sq:
            return []
        self._mark_used(s, example)
        a, b = pretty(sq["a"]), pretty(sq["b_size"])
        sign = "−" if sq["minus"] else "+"
        identity = f"(a {sign} b)^2 = a^2 {sign} 2ab + b^2"
        return [f"Use the identity {identity}. For {pretty(example.sympy_expr)}: a = {a}, b = {b}, so "
                f"{pretty(example.sympy_expr)} = {_wrap(a)}^2 {sign} 2·{_wrap(a)}·{b} + {_wrap(b)}^2 "
                f"= {pretty(sq['expanded'])}."]

    def _practice(self, s: Session, prob: Problem | None) -> list[str]:
        """The rung's check: the LLM's problem if SymPy can check it and it is new, else a
        fresh SymPy-built one, else a substitution at a new value."""
        if not self._usable(s, prob):
            prob = self._fresh_problem(s)
        if prob is not None:
            self._mark_used(s, prob)
            s.rung_check = {"type": "answer", "problem": Line(prob.sympy_expr, prob.kind)}
            return [f"Try this one: {prob.text}"]
        return self._substitution_check(s)

    def _substitution_check(self, s: Session) -> list[str]:
        """A SymPy-built question at a value the student hasn't been asked yet."""
        p = s.broken.probe
        if p and p.kind == "compare" and p.subs:
            rows = checker.numeric_table(p, 4 + s.rung)   # the numeric rung uses rows 1–3
            if rows:
                s.rung_check = {"type": "values", "probe": rows[-1]}
                return [_probe_question(rows[-1], s.k)]
        if p and any(p.required):
            s.rung_check = {"type": "values", "probe": p}
            return [_probe_question(p, s.k)]
        s.rung_check = {"type": "fix"}
        return [f"Now try rewriting line {s.k}."]

    def _area_ok(self, check: dict, items: list[str]) -> bool:
        """Each ? piece is ab; "6x" for both together is also accepted."""
        if not items:
            return False
        if all(checker.equivalent(i, check["ab"]) for i in items):
            return True
        return len(items) == 1 and checker.equivalent(items[0], f"2*({check['ab']})")

    def _start_transfer(self, s: Session) -> list[str]:
        prob = self._fetched(s, "transfer", lambda: self.llm.transfer(self._ctx(s)))
        if not self._usable(s, prob):
            prob = self._fresh_problem(s)
        if prob is None:                                   # nothing SymPy can check: skip the transfer
            self._commit(s, "misconception_resolved" if s.ladder else "resolved")
            return self._finish_or_recheck(s)
        self._mark_used(s, prob)
        s.transfer = prob
        self._enter(s, TRANSFER)
        return self._say(s, [f"Now try a new one on your own: {prob.text}"])

    def _give_up(self, s: Session, turn_limit: bool = False) -> list[str]:
        self._enter(s, GIVE_UP)
        fix = checker.correct_line(s.broken)
        msgs = ["Let's stop here for now." if not turn_limit else "We've been at this a while, so let's pause."]
        if fix:
            msgs.append(f"Here is the correct step: {fix}")
        msgs.append("This is a good one to ask your teacher about. Show them your working and this conversation.")
        return self._say(s, msgs)
