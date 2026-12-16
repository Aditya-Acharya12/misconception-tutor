"""Checker tests: hand-typed transcriptions, no images, no LLM.

Numbering follows TEST_CASES.md; extra cases are from DECISIONS.md §8.
Tests marked KNOWN LIMITATION assert the failure we document, so it can't silently change.
"""
import json
import time

import pytest

from app.checker import Line, check


@pytest.fixture(autouse=True)
def _log_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("TUTOR_LOG", str(tmp_path / "run.jsonl"))


def E(s):   return Line(s, "expr")
def EQ(s):  return Line(s, "equation")
def SOL(s): return Line(s, "solutions")
def AUX(s): return Line(s, "aux")


def lines_of(t):
    return (t.src_line, t.dst_line)


# ---------------------------------------------------------------- case 1
def test_case1_square_distributes_within_one_line():
    r = check([E("(x+3)^2 = x^2 + 9")], question=E("(x+3)^2"))
    assert r.status == "broken"
    assert lines_of(r.transitions[0]) == (0, 1) and r.transitions[0].status == "valid"
    assert lines_of(r.first_broken) == (1, 1)
    assert r.error_type is None
    assert r.first_broken.detail.startswith("at x = ")       # counterexample for the student


def test_case1_answer_written_without_restating_question():
    r = check([E("x^2 + 9")], question=E("(x+3)^2"))
    assert lines_of(r.first_broken) == (0, 1)
    assert r.error_type is None                               # different shape: not a copy error


# ---------------------------------------------------------------- case 2
def test_case2_sign_not_flipped():
    r = check([EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")], question=EQ("2x + 5 = 11"))
    assert lines_of(r.first_broken) == (1, 2)
    assert r.transitions[2].status == "valid"                 # 2x=16 -> x=8 is fine: only the first break counts
    assert r.error_type is None


# ---------------------------------------------------------------- case 3
def test_case3_quadratic_formula_wrong_sign_on_b():
    r = check(
        [AUX("a = 1, b = -5, c = 6"), AUX("D = 25 - 24 = 1"),
         SOL("x = (-5 ± 1)/2"), SOL("x = -2, x = -3")],
        question=EQ("x^2 - 5x + 6 = 0"),
    )
    assert r.skipped_lines == [1, 2]
    assert lines_of(r.first_broken) == (0, 3)
    assert r.transitions[-1].status == "valid"
    assert r.error_type is None


def test_case3_KNOWN_LIMITATION_error_inside_helper_line_blamed_on_later_line():
    r = check(
        [AUX("a = 1, b = 5, c = 6"), SOL("x = (-5 ± 1)/2"), SOL("x = -2, x = -3")],
        question=EQ("x^2 - 5x + 6 = 0"),
    )
    assert lines_of(r.first_broken) == (0, 2)                 # the real error is on line 1 (b = 5)


# ---------------------------------------------------------------- case 4
def test_case4_adds_denominators():
    r = check([E("1/2 + 1/3 = 2/5")], question=E("1/2 + 1/3"))
    assert lines_of(r.first_broken) == (1, 1)
    assert r.first_broken.detail == "5/6 vs 2/5"


def test_case4_truth_claim_without_question():
    r = check([EQ("1/2 + 1/3 = 2/5")])
    assert r.status == "broken"


# ---------------------------------------------------------------- case 5
def test_case5_arithmetic_slip():
    r = check([EQ("x/8 = 7"), EQ("x = 7*8"), SOL("x = 54")], question=EQ("x/8 - 3 = 4"))
    assert lines_of(r.first_broken) == (2, 3)
    assert "56" in r.first_broken.detail and "54" in r.first_broken.detail


def test_case5_slip_inside_one_written_chain():
    r = check([EQ("x/8 = 7"), EQ("x = 7*8 = 54")], question=EQ("x/8 - 3 = 4"))
    assert lines_of(r.first_broken) == (2, 2)


# ---------------------------------------------------------------- case 6
def test_case6_correct_by_factorising():
    r = check([EQ("(x-2)(x-3) = 0"), SOL("x = 2 or x = 3")], question=EQ("x^2 - 5x + 6 = 0"))
    assert r.status == "all_valid" and r.first_broken is None


def test_case6_correct_by_formula_with_plus_minus():
    r = check(
        [AUX("a = 1, b = -5, c = 6"), AUX("D = 1"), SOL("x = (5 ± 1)/2"), SOL("x = 3, x = 2")],
        question=EQ("x^2 - 5x + 6 = 0"),
    )
    assert r.status == "all_valid"


# ---------------------------------------------------------------- case 7
def test_case7_KNOWN_RISK_autocorrected_transcription_looks_correct():
    # If Gemini "tidies" the messy (x+3)^2 = x^2+9 into the right expansion, nothing is flagged.
    r = check([E("(x+3)^2 = x^2 + 6x + 9")], question=E("(x+3)^2"))
    assert r.status == "all_valid"


# ---------------------------------------------------------------- case 8
def test_case8_KNOWN_LIMITATION_wrong_setup_in_word_problem_passes():
    # "Father is 3 times as old as son; ages sum to 48." Correct setup: x + 3x = 48.
    r = check([EQ("x + 3 = 48"), SOL("x = 45")], question=None)
    assert r.status == "all_valid"


# ---------------------------------------------------------------- extra cases
def test_extra_miscopied_question_is_copy_error():
    r = check([EQ("2x + 5 = 17"), EQ("2x = 12"), SOL("x = 6")], question=EQ("2x + 5 = 11"))
    assert lines_of(r.first_broken) == (0, 1)
    assert r.error_type == "copy"
    assert all(t.status == "valid" for t in r.transitions[1:])


def test_extra_lost_negative_root():
    r = check([SOL("x = 3")], question=EQ("x^2 = 9"))
    assert r.status == "broken"
    assert "-3" in r.first_broken.detail


def test_extra_alternative_method_completing_the_square():
    r = check(
        [EQ("x^2 - 5x = -6"), EQ("(x - 5/2)^2 = 1/4"), EQ("x - 5/2 = ± 1/2"), SOL("x = 3, x = 2")],
        question=EQ("x^2 - 5x + 6 = 0"),
    )
    assert r.status == "all_valid"


# ---------------------------------------------------------------- equation probes (one value)
def test_equation_probe_substitutes_students_wrong_solution_into_earlier_line():
    r = check([EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")], question=EQ("2x + 5 = 11"))
    p = r.first_broken.probe
    assert p.kind == "substitute" and p.subs == {"x": "8"} and p.line == 1
    assert p.values == ["21", "11"] and p.required == [True, False]


def test_equation_probe_uses_lost_root_when_no_wrong_solution():
    p = check([SOL("x = 3")], question=EQ("x^2 = 9")).first_broken.probe
    assert p.subs == {"x": "-3"} and p.values == ["9", "9"] and p.line == 0


def test_equation_probe_falls_back_to_question_when_new_line_has_plus_minus():
    r = check([SOL("x = (-5 ± 1)/2")], question=EQ("x^2 - 5x + 6 = 0"))
    p = r.first_broken.probe
    assert p.line == 0 and p.subs["x"] in {"-2", "-3"} and p.values[1] == "0"


def test_equation_probe_side_that_is_just_the_unknown_needs_no_work():
    p = check([EQ("x = 7*8 = 54")], question=EQ("x/8 = 7")).first_broken.probe
    assert p.sides == ["x", "7*8"] and p.required == [False, True] and p.values == ["54", "56"]


# ---------------------------------------------------------------- summary status
def test_status_all_valid():
    r = check([EQ("2x = 6"), SOL("x = 3")], question=EQ("2x + 5 = 11"))
    assert r.status == "all_valid"


def test_status_unverified_no_error_but_a_step_could_not_be_checked():
    # Step 0->1 is valid; step 1->2 has two unknowns, which the checker deliberately doesn't judge.
    r = check([EQ("2x = 6"), EQ("x + y = 3")], question=EQ("2x + 5 = 11"))
    assert [t.status for t in r.transitions] == ["valid", "unchecked"]
    assert r.status == "unverified"
    assert r.first_broken is None


def test_status_broken_wins_over_unchecked():
    r = check([EQ("2x = 7"), EQ("x + y = 3")], question=EQ("2x + 5 = 11"))
    assert r.status == "broken"


def test_unreadable_line_is_unchecked_never_broken():
    r = check([EQ("2x = 6"), EQ("x = )(3")], question=EQ("2x + 5 = 11"))
    assert r.status == "unverified"
    assert r.first_broken is None


def test_status_empty_when_nothing_to_check():
    r = check([], question=None)
    assert r.status == "empty" and r.transitions == []


# ---------------------------------------------------------------- timeout
def test_slow_expression_times_out_and_worker_recovers(monkeypatch):
    import app.checker as checker

    check([E("1 + 1 = 2")])                    # warm the worker so process start-up isn't timed
    monkeypatch.setattr(checker, "TIMEOUT_S", 1.0)

    # simplify() runs well over 10 s on this (measured), so it must hit the 1 s timeout.
    start = time.monotonic()
    r = check([E("sin(x+y)^12*cos(x-y)^12 = sin(x)^12")])
    elapsed = time.monotonic() - start

    assert r.transitions[0].status == "unchecked"
    assert "timed out" in r.transitions[0].detail
    assert r.status == "unverified"            # a timeout is never reported as an error
    assert elapsed < 4

    # The stuck process was killed; the next check gets a fresh worker and works.
    r2 = check([E("(x+3)^2 = x^2 + 9")])
    assert r2.status == "broken"


def test_every_check_is_logged(tmp_path):
    check([E("x^2 + 9")], question=E("(x+3)^2"), session_id="s1")
    records = [json.loads(l) for l in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert records[-1]["event"] == "sympy_verdict"
    assert records[-1]["session_id"] == "s1"
    assert records[-1]["result"]["status"] == "broken"
