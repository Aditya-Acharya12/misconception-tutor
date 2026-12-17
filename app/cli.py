"""Terminal tutor, typed input only (no photo).

    python -m app.cli --case 1            # preset from TEST_CASES.md
    python -m app.cli --case 1 --offline  # no Gemini: SymPy-only rungs, no free-text extraction
    python -m app.cli                     # type your own question and lines
"""
from __future__ import annotations

import argparse
import os
import sys

from app.checker import Line, pretty
from app.llm import GeminiLLM, OfflineLLM
from app.tutor import TERMINAL, Tutor, superscripts

E, EQ, SOL, AUX = (lambda s, k=k: Line(s, k) for k in ("expr", "equation", "solutions", "aux"))

CASES: dict[str, tuple[str, Line | None, list[Line]]] = {
    "1": ("Expand (x+3)²", E("(x+3)^2"), [E("(x+3)^2 = x^2 + 9")]),
    "2": ("Solve 2x + 5 = 11", EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")]),
    "3": ("Solve x² − 5x + 6 = 0", EQ("x^2 - 5x + 6 = 0"),
          [AUX("a = 1, b = -5, c = 6"), AUX("D = 25 - 24 = 1"), SOL("x = (-5 ± 1)/2"), SOL("x = -2, x = -3")]),
    "4": ("Add 1/2 + 1/3", E("1/2 + 1/3"), [E("1/2 + 1/3 = 2/5")]),
    "5": ("Solve x/8 − 3 = 4", EQ("x/8 - 3 = 4"), [EQ("x/8 = 7"), EQ("x = 7*8"), SOL("x = 54")]),
    "6": ("Solve x² − 5x + 6 = 0", EQ("x^2 - 5x + 6 = 0"), [EQ("(x-2)(x-3) = 0"), SOL("x = 2 or x = 3")]),
    "8": ("A father is 3 times as old as his son. Their ages add to 48. Find the son's age.", None,
          [EQ("x + 3 = 48"), SOL("x = 45")]),
    "9": ("Solve 2x + 5 = 11", EQ("2x + 5 = 11"), [EQ("2x + 5 = 17"), EQ("2x = 12"), SOL("x = 6")]),
    "10": ("Solve x² = 9", EQ("x^2 = 9"), [SOL("x = 3")]),
}


def _ask_lines() -> tuple[str, Line | None, list[Line]]:
    q = input("Question in SymPy form (blank for a word problem): ").strip()
    question = None
    if q:
        kind = input("  kind [expr/equation]: ").strip() or ("equation" if "=" in q else "expr")
        question = Line(q, kind)
    print("Your lines, one per row, as 'kind: text' (kinds: expr, equation, solutions, aux, text).")
    print("A blank row ends the list.")
    lines = []
    while row := input(f"  line {len(lines) + 1}: ").strip():
        kind, _, text = row.partition(":")
        lines.append(Line(text.strip(), kind.strip()) if text else Line(row, "equation" if "=" in row else "expr"))
    return (q or "(word problem)"), question, lines


def draw_area_model(w: dict) -> str:
    """Text version of the area model (the UI will draw it as SVG)."""
    (tl, tr), (bl, br) = w["cells"]
    width = max(len(c) for c in (tl, tr, bl, br, w["side_a"], w["side_b"])) + 2
    col = lambda t: t.center(width)   # noqa: E731
    pad = " " * (len(max(w["side_a"], w["side_b"], key=len)) + 1)
    rule = pad + "+" + "-" * width + "+" + "-" * width + "+"
    label = lambda t: t.rjust(len(pad) - 1) + " "   # noqa: E731
    return "\n".join([
        pad + " " + col(w["side_a"]) + " " + col(w["side_b"]),
        rule, label(w["side_a"]) + "|" + col(tl) + "|" + col(tr) + "|",
        rule, label(w["side_b"]) + "|" + col(bl) + "|" + col(br) + "|",
        rule,
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES, key=int))
    ap.add_argument("--offline", action="store_true", help="don't call Gemini")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252

    if args.offline or not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        if not args.offline:
            print("(GEMINI_API_KEY not set: running offline)")
        llm = OfflineLLM()
    else:
        llm = GeminiLLM()

    question_text, question, lines = CASES[args.case] if args.case else _ask_lines()
    print(f"\nQuestion: {question_text}")
    for i, ln in enumerate(lines, start=1):
        print(f"  {i}. {superscripts(pretty(ln.sympy_expr))}")
    print()

    tutor = Tutor(llm)
    session, msgs = tutor.start(question, lines, question_text)
    while True:
        for m in msgs:
            print(f"tutor> {m}")
        if session.widget and session.widget.get("type") == "area_model":
            print(draw_area_model(session.widget))
        if session.state in TERMINAL:
            break
        try:
            text = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        msgs = tutor.reply(session, text)
    print(f"\n[session {session.id}: {' → '.join(session.path)}]")


if __name__ == "__main__":
    sys.exit(main())
