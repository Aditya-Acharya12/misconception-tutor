"""FastAPI app: one mobile page (static/) and a small JSON API.

    python -m app.server            # http://127.0.0.1:8000

POST /api/transcribe   photo -> {question, lines}               (Gemini, cached by SHA-256)
POST /api/check-lines  {question, lines} -> what can't be read  (SymPy)
POST /api/start        confirmed {question, lines} -> first tutor turn
POST /api/reply        {session_id, text} -> next tutor turn
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, standard_transformations)

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import checker
from app.checker import Line, pretty
from app.llm import GeminiLLM, OfflineLLM
from app.tutor import (COPY_CHECK, DONE, FIX_OWN, GIVE_UP, LADDER, MAX_TURNS, PROBE, SESSIONS, SLIP_RECHECK,
                       TERMINAL, TRANSFER, Session, Tutor, normalise, superscripts)
from app.vision import MAX_IMAGE_BYTES, TranscriptionError, transcribe

STATIC = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Misconception Tutor")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _llm():
    if os.environ.get("TUTOR_OFFLINE") or not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        return OfflineLLM()
    return GeminiLLM()


TUTOR = Tutor(_llm())
HISTORY: dict[str, list[dict]] = {}   # per session: each turn's reply and state change, for the "thinking" panel


# ---------------------------------------------------------------- shapes

class QuestionIn(BaseModel):
    text: str = ""
    sympy_expr: str | None = None
    kind: str | None = None


class LineIn(BaseModel):
    text: str                  # what the student sees and edits (x², ×, −)
    kind: str = "auto"         # from the transcription, or "auto" for a line the student added


class WorkingIn(BaseModel):
    question: QuestionIn | None = None
    lines: list[LineIn]


class ReplyIn(BaseModel):
    session_id: str
    text: str


def display(sympy_text: str | None) -> str:
    """SymPy text -> what the student sees: x**2 + 6*x -> x² + 6x."""
    return superscripts(pretty(sympy_text or ""))


_DISPLAY_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_DISPLAY_LOCALS = {n: sp.Symbol(n) for n in ("E", "I", "S", "N", "Q", "O", "C")}


def _latex_part(text: str) -> str:
    e = parse_expr(text, local_dict=dict(_DISPLAY_LOCALS), transformations=_DISPLAY_TRANSFORMS, evaluate=False)
    # Unevaluated 1/2 is Mul(1, 1/2), printed "1 \cdot \frac{1}{2}": drop the "1 \cdot".
    return re.sub(r"(?<![\d.])1 \\cdot (?=\\frac)", "", sp.latex(e, order="none"))


def to_latex(sympy_text: str | None) -> str | None:
    """LaTeX for KaTeX, kept as written: parsed without evaluating, terms in the student's
    order, decimals not turned into fractions. None if any part can't be parsed."""
    text = (sympy_text or "").strip()
    if not text:
        return None
    try:
        out = []
        for i, part in enumerate(re.split(r"(\s+or\s+|\s*,\s*)", text)):
            if i % 2:
                out.append(r"\ \text{or}\ " if "or" in part else r",\ ")
                continue
            sides = []
            for side in part.split("="):
                side = side.strip()
                if not side:
                    sides.append("")
                    continue
                pm = side.split("±")
                if len(pm) > 2:
                    return None
                rendered = [_latex_part(x) if x.strip() else "" for x in pm]
                sides.append(r" \pm ".join(rendered).strip() if len(rendered) == 2 else rendered[0])
            out.append(" = ".join(sides).strip())
        return "".join(out)
    except Exception:  # noqa: BLE001 — the page shows the plain text instead
        return None


def _question(q: QuestionIn | None) -> Line | None:
    if q is None or not (q.sympy_expr or "").strip():
        return None                                          # a word problem: no line 0
    text = normalise(q.sympy_expr)
    kind = q.kind if q.kind in ("expr", "equation") else ("equation" if "=" in text else "expr")
    return Line(text, kind)


def _line(item: LineIn, question: Line | None) -> Line:
    text = normalise(item.text)
    if item.kind != "auto":
        return Line(text, item.kind)
    if question is not None and question.kind == "expr":
        return Line(text, "expr")                             # "A = B = C" chains of one expression
    return Line(text, "equation" if "=" in text else "expr")


def _working(w: WorkingIn) -> tuple[Line | None, list[Line]]:
    question = _question(w.question)
    lines = [_line(item, question) for item in w.lines if item.text.strip() or item.kind == "text"]
    return question, lines


def _outcome(s: Session) -> str:
    """One of: in_progress, all_valid, fixed, unverified, empty, gave_up."""
    if s.state == GIVE_UP:
        return "gave_up"
    if s.state != DONE:
        return "in_progress"
    status = s.result.status if s.result else "empty"
    if status in ("unverified", "empty"):
        return status
    return "fixed" if s.resolutions else "all_valid"


# ---------------------------------------------------------------- progress strip and "how I'm thinking"
# Both are read from the session as it stands; nothing here changes what the tutor does.

_STEP = {SLIP_RECHECK: "check", COPY_CHECK: "check", PROBE: "test", FIX_OWN: "fix", LADDER: "fix",
         TRANSFER: "practice", DONE: "done", GIVE_UP: "done"}
_RUNG_LABEL = {"numeric": "Numbers", "visual": "Picture", "parallel": "Worked example", "retry_own": "Your line again"}


def _progress(s: Session) -> dict:
    return {
        "step": _STEP.get(s.state, "check"),
        "ladder": [_RUNG_LABEL.get(r, r) for r in s.ladder] if s.ladder else None,
        "rung": s.rung if s.ladder and s.state == LADDER else None,
        "gave_up": s.state == GIVE_UP,
    }


def _reason(before: str | None, after: str, s: Session) -> str:
    """Why the tutor moved from one state to the next: each arrow is a SymPy check (DECISIONS.md §5)."""
    if after == GIVE_UP:
        return ("Reached the turn limit." if s.turns >= MAX_TURNS
                else "The last rung's check failed too, so the tutor shows the fix and suggests the teacher.")
    table = {
        (None, SLIP_RECHECK): "SymPy found a broken step. Every error starts as a possible slip.",
        (None, COPY_CHECK): "Line 1 has the question's shape with different numbers: a copy error.",
        (None, DONE): "SymPy found no broken step.",
        (COPY_CHECK, COPY_CHECK): "The rewrite still doesn't match the question.",
        (SLIP_RECHECK, PROBE): "The rewrite didn't check out (or there was no maths, or the line was defended), so test it with numbers.",
        (SLIP_RECHECK, SLIP_RECHECK): "SymPy accepted the rewrite (a slip). The recheck found another broken step.",
        (SLIP_RECHECK, DONE): "SymPy accepted the rewrite without help: it was a slip.",
        (COPY_CHECK, SLIP_RECHECK): "The copy now matches the question. The recheck found another broken step.",
        (COPY_CHECK, DONE): "The copy now matches the question, and nothing else is broken.",
        (PROBE, FIX_OWN): "The probe values matched SymPy's, so ask for the rewrite.",
        (PROBE, TRANSFER): "SymPy accepted a rewrite straight after the probe: resolved.",
        (PROBE, LADDER): "Wrong or no probe values (or the wrong line defended): misconception path. The hypotheses chose the first rung.",
        (FIX_OWN, TRANSFER): "SymPy accepted the rewrite: one practice problem to check it stuck.",
        (FIX_OWN, LADDER): "SymPy rejected the rewrite: on to the ladder (or its next rung).",
        (TRANSFER, DONE): "SymPy marked the practice answer correct, and nothing else is broken.",
        (TRANSFER, SLIP_RECHECK): "SymPy marked the practice answer correct. The recheck found another broken step.",
        (TRANSFER, LADDER): "SymPy marked the practice answer wrong: the idea didn't stick.",
        (LADDER, LADDER): "SymPy marked the rung's check wrong: next rung.",
        (LADDER, FIX_OWN): "SymPy marked the rung's check right: back to the student's own line.",
        (LADDER, TRANSFER): "SymPy accepted a rewrite of the line itself.",
    }
    return table.get((before, after), f"{before} → {after}")


def _where_line(n: int) -> str:
    return "question" if n == 0 else f"line {n}"


def _thinking(s: Session) -> dict:
    r, t = s.result, s.broken
    steps = [{"from": _where_line(x.src_line), "to": _where_line(x.dst_line), "src": display(x.src),
              "dst": display(x.dst), "status": x.status, "detail": superscripts(x.detail)}
             for x in (r.transitions if r else [])]
    counterexample = None
    if t is not None and r is not None and r.status == "broken":
        p = t.probe
        counterexample = {
            "step": f"{display(t.src)} → {display(t.dst)}",
            "detail": superscripts(t.detail),
            "probe": None if p is None else {
                "kind": p.kind, "substitute": ", ".join(f"{k} = {v}" for k, v in p.subs.items()),
                "sides": [display(x) for x in p.sides], "values": p.values},
        }
    if s.state == DONE and not s.resolutions:
        error_type = None
    elif r is not None and r.error_type == "copy" and s.state == COPY_CHECK:
        error_type = "copy"
    elif s.ladder:
        error_type = "misconception"
    elif s.state in (PROBE, FIX_OWN, TRANSFER):
        error_type = "not a slip (being tested with the counterexample)"
    elif s.state == SLIP_RECHECK:
        error_type = "slip (the default until the student shows otherwise)"
    else:
        error_type = s.resolutions[-1] if s.resolutions else None
    return {
        "status": r.status if r else None,
        "steps": steps,
        "counterexample": counterexample,
        "error_type": error_type,
        "resolutions": s.resolutions,
        "hypotheses": [{"misconception": h.misconception, "first_rung": _RUNG_LABEL.get(h.first_rung, h.first_rung)}
                       for h in s.hypotheses],
        "hypotheses_note": (None if s.hypotheses or not s.ladder else
                            "The LLM gave none (it failed or ran out of time), so the tutor started with "
                            "Numbers, the rung SymPy builds on its own."),
        "transitions": HISTORY.get(s.id, []),
    }


def _record(s: Session, before: str | None, reply: str | None) -> None:
    HISTORY.setdefault(s.id, []).append({"turn": s.turns, "reply": reply, "from": before, "to": s.state,
                                         "reason": _reason(before, s.state, s)})


def _view(s: Session, messages: list[str]) -> dict:
    return {
        "session_id": s.id,
        "messages": messages,
        "state": s.state,
        "finished": s.state in TERMINAL,
        "outcome": _outcome(s),
        "word_problem": s.question is None,
        "widget": s.widget,
        "question": s.question_text,
        "lines": [display(ln.sympy_expr) or ln.latex for ln in s.lines],
        "question_latex": to_latex(s.question.sympy_expr) if s.question else None,
        "lines_latex": [to_latex(ln.sympy_expr) if ln.kind != "text" else None for ln in s.lines],
        "current_line": None if s.state in TERMINAL else s.k,
        "progress": _progress(s),
        "thinking": _thinking(s),
    }


# ---------------------------------------------------------------- routes

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/transcribe")
def api_transcribe(photo: UploadFile = File(...)):
    image = photo.file.read(MAX_IMAGE_BYTES + 1)
    try:
        result = transcribe(image, photo.content_type or "")
    except TranscriptionError as e:
        raise HTTPException(422, f"I couldn't read that photo ({e}). Try again, or type your working instead.")
    q = result["question"]
    return {
        "question": {"text": q["text"], "sympy_expr": display(q["sympy_expr"]), "kind": q["kind"],
                     "review_reasons": q["review_reasons"]},
        "lines": [{"text": display(ln["sympy_expr"]) if ln["kind"] != "text" else ln["latex"],
                   "kind": ln["kind"], "review_reasons": ln["review_reasons"]} for ln in result["lines"]],
    }


@app.post("/api/check-lines")
def api_check_lines(w: WorkingIn):
    """Which lines SymPy can't read, so the confirm screen can highlight them again."""
    question = _question(w.question)
    q_ok = question is None or checker.readable(question)
    reasons = []
    for item in w.lines:
        if item.kind == "text" or not item.text.strip():
            reasons.append([])
            continue
        reasons.append([] if checker.readable(_line(item, question)) else ["can't be read as maths"])
    return {"question_reasons": [] if q_ok else ["can't be read as maths"], "line_reasons": reasons}


@app.post("/api/start")
def api_start(w: WorkingIn):
    question, lines = _working(w)
    if not lines:
        raise HTTPException(422, "Add at least one line of working.")
    text = (w.question.text if w.question else "") or (display(question.sympy_expr) if question else "")
    s, messages = TUTOR.start(question, lines, text)
    _record(s, None, None)
    return _view(s, messages)


@app.post("/api/reply")
def api_reply(r: ReplyIn):
    s = SESSIONS.get(r.session_id)
    if s is None:
        raise HTTPException(404, "This session has expired. Start again.")
    if not r.text.strip():
        raise HTTPException(422, "Type a reply first.")
    before = s.state
    messages = TUTOR.reply(s, r.text)
    if before not in TERMINAL:
        _record(s, before, r.text)
    return _view(s, messages)


if __name__ == "__main__":   # the checker's spawn worker re-imports the main module
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
