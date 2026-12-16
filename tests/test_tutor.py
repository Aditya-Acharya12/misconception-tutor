"""Tutor state machine with scripted student replies and a fake LLM (no network).

The fake LLM only supplies what the real one would (hypotheses, wording, problems,
maths extracted from free text). Every routing decision is made by SymPy checks.
"""
import json

import pytest

from app.checker import Line
from app.llm import Hypothesis, LLMError, Problem, RungContent
from app.tutor import (DONE, FIX_OWN, GIVE_UP, LADDER, MAX_TURNS, MISCONCEPTION, PROBE,
                       SLIP_PROMPT, SLIP_RECHECK, TRANSFER, COPY_CHECK, Tutor)


@pytest.fixture(autouse=True)
def _log_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("TUTOR_LOG", str(tmp_path / "run.jsonl"))


def E(s):   return Line(s, "expr")
def EQ(s):  return Line(s, "equation")
def SOL(s): return Line(s, "solutions")


class FakeLLM:
    def __init__(self, first_rung="visual", extract=None, transfer=None, rung_problems=None):
        self.first_rung = first_rung
        self.extract_map = extract or {}
        self.transfer_problem = transfer or Problem("Expand (x−4)²", "(x-4)^2", "expr")
        self.rung_problems = {"visual": Problem("Expand (x+1)²", "(x+1)^2", "expr"),
                              "parallel": Problem("Expand (x+5)²", "(x+5)^2", "expr"),
                              **(rung_problems or {})}
        self.calls = []

    def hypotheses(self, ctx):
        self.calls.append(("hypotheses", ctx))
        return [Hypothesis("thinks squaring distributes over +", self.first_rung),
                Hypothesis("knows 2ab exists but dropped it", "parallel")]

    def explain(self, rung, ctx):
        self.calls.append(("explain", rung))
        return RungContent(f"[{rung} explanation]", self.rung_problems.get(rung))

    def transfer(self, ctx):
        self.calls.append(("transfer", None))
        return self.transfer_problem

    def extract(self, reply, ctx):
        self.calls.append(("extract", reply))
        return self.extract_map.get(reply, [])

    def called(self, name):
        return [c for c in self.calls if c[0] == name]


class FailingLLM:
    """Every LLM call fails: the tutor must still work on SymPy alone."""
    def hypotheses(self, ctx): raise LLMError("down")
    def explain(self, rung, ctx): raise LLMError("down")
    def transfer(self, ctx): raise LLMError("down")
    def extract(self, reply, ctx): raise LLMError("down")


def case1(llm):
    tutor = Tutor(llm)
    s, msgs = tutor.start(E("(x+3)^2"), [E("(x+3)^2 = x^2 + 9")], "Expand (x+3)²")
    return tutor, s, msgs


def say(tutor, s, *replies):
    out = []
    for r in replies:
        out = tutor.reply(s, r)
    return out


# ---------------------------------------------------------------- case 1, quick student
def test_case1_quick_student():
    llm = FakeLLM()
    tutor, s, msgs = case1(llm)
    assert msgs == ["Take another look at line 1. Is it right? If not, rewrite it."]

    msgs = tutor.reply(s, "it's correct")                 # defends at the slip check -> probe
    assert s.state == PROBE
    assert "x = 2" in msgs[0] and "(x+3)^2" in msgs[0] and "x^2 + 9" in msgs[0]

    msgs = tutor.reply(s, "25 and 13")                    # does the probe -> sees the contradiction
    assert s.state == FIX_OWN
    assert "25" in msgs[0] and "13" in msgs[0]

    msgs = tutor.reply(s, "x^2 + 6x + 9")                 # fixes own line -> transfer
    assert s.state == TRANSFER and "(x−4)²" in msgs[-1]

    msgs = tutor.reply(s, "x^2 - 8x + 16")
    assert s.state == DONE
    assert s.resolutions == ["resolved"]
    assert s.path == [SLIP_RECHECK, PROBE, FIX_OWN, TRANSFER, DONE]
    assert s.lines[0].sympy_expr == "x^2 + 6x + 9"
    assert not llm.called("hypotheses")                   # never reached the misconception path


# ---------------------------------------------------------------- case 1, confused student
def test_case1_confused_student_goes_through_every_rung_to_teacher():
    llm = FakeLLM(first_rung="visual")
    tutor, s, _ = case1(llm)
    tutor.reply(s, "it's correct")                        # slip check -> probe
    msgs = tutor.reply(s, "13 and 13")                    # wrong probe values -> misconception
    assert s.path[-2:] == [MISCONCEPTION, "LADDER:visual"]   # hypotheses picked the first rung
    assert msgs[0] == "[visual explanation]" and "(x+1)²" in msgs[-1]

    msgs = tutor.reply(s, "x^2 + 1")                      # wrong -> numeric rung (SymPy-built table)
    assert s.path[-1] == "LADDER:numeric"
    assert any("x = 1: (x+3)^2 = 16, but x^2 + 9 = 10" in m for m in msgs)

    tutor.reply(s, "10 and 10")                           # wrong -> parallel worked example
    assert s.path[-1] == "LADDER:parallel"
    msgs = tutor.reply(s, "x^2 + 25")                     # wrong -> retry own problem
    assert s.path[-1] == "LADDER:retry_own" and "x^2 + 9" in msgs[-1]

    msgs = tutor.reply(s, "x^2 + 9")                      # still the same -> teacher hand-off
    assert s.state == GIVE_UP
    assert any("(x+3)^2 = x^2 + 6x + 9" in m for m in msgs)    # the correct step, computed by SymPy
    assert "teacher" in msgs[-1]
    assert s.path == [SLIP_RECHECK, PROBE, MISCONCEPTION, "LADDER:visual", "LADDER:numeric",
                      "LADDER:parallel", "LADDER:retry_own", GIVE_UP]
    assert len(llm.called("hypotheses")) == 1
    assert s.turns == 6 < MAX_TURNS


# ---------------------------------------------------------------- "idk"
def test_idk_at_slip_check_and_probe():
    llm = FakeLLM()
    tutor, s, _ = case1(llm)
    tutor.reply(s, "idk")
    assert s.state == PROBE
    tutor.reply(s, "idk")
    assert s.path[-2] == MISCONCEPTION and s.state == LADDER
    assert ("extract", "idk") in llm.calls                # "idk" isn't maths: the LLM was asked, found none


# ---------------------------------------------------------------- Hinglish
def test_hinglish_with_no_maths_counts_as_not_fixed():
    llm = FakeLLM()
    tutor, s, _ = case1(llm)
    tutor.reply(s, "pata nahi yaar")
    assert s.state == PROBE
    tutor.reply(s, "mujhe samajh nahi aaya")
    assert s.path[-2] == MISCONCEPTION


def test_hinglish_with_maths_is_extracted_and_checked_by_sympy():
    llm = FakeLLM(extract={"x square plus 6x plus 9 hoga": ["x^2 + 6x + 9"]})
    tutor, s, _ = case1(llm)
    tutor.reply(s, "it's correct")
    tutor.reply(s, "x square plus 6x plus 9 hoga")
    assert s.state == TRANSFER                            # the LLM only extracted; SymPy accepted the fix


def test_hinglish_with_wrong_maths_is_not_accepted():
    llm = FakeLLM(extract={"x square plus 9 hi hai": ["x^2 + 9"]})
    tutor, s, _ = case1(llm)
    tutor.reply(s, "x square plus 9 hi hai")
    assert s.state == PROBE


# ---------------------------------------------------------------- defends the wrong answer
def test_defends_wrong_answer_by_retyping_it():
    llm = FakeLLM()
    tutor, s, _ = case1(llm)
    tutor.reply(s, "(x+3)^2 = x^2 + 9")                   # rewrites the same broken line
    assert s.state == PROBE
    tutor.reply(s, "x^2 + 9")                             # still defends after the counterexample
    assert s.path[-2] == MISCONCEPTION
    assert not llm.called("extract")                      # typed maths never goes to the LLM


# ---------------------------------------------------------------- resolved, then fails transfer
def test_resolved_then_fails_transfer_goes_to_misconception_then_recovers():
    llm = FakeLLM(first_rung="visual")
    tutor, s, _ = case1(llm)
    tutor.reply(s, "it's correct")
    tutor.reply(s, "x^2 + 6x + 9")                        # fixes after the probe
    assert s.state == TRANSFER
    tutor.reply(s, "x^2 + 16")                            # transfer wrong: the idea didn't stick
    assert s.path[-2:] == [MISCONCEPTION, "LADDER:visual"]
    assert s.resolutions == []

    tutor.reply(s, "x^2 + 2x + 1")                        # visual check problem right -> fix own
    assert s.state == FIX_OWN
    tutor.reply(s, "x^2 + 6x + 9")
    assert s.state == TRANSFER
    tutor.reply(s, "x^2 - 8x + 16")
    assert s.state == DONE and s.resolutions == ["misconception_resolved"]


# ---------------------------------------------------------------- slips and other paths
def test_case5_slip_fixed_unaided_needs_no_probe_or_transfer():
    llm = FakeLLM()
    tutor = Tutor(llm)
    s, msgs = tutor.start(EQ("x/8 - 3 = 4"), [EQ("x/8 = 7"), EQ("x = 7*8"), SOL("x = 54")])
    assert msgs == [SLIP_PROMPT.format(k=3)]
    msgs = tutor.reply(s, "x = 56")
    assert s.state == DONE and s.resolutions == ["slip"]
    assert llm.calls == []                                # no LLM at all for a slip


def test_slip_prompt_is_the_same_fixed_sentence_for_every_case():
    for question, lines, k in [
        (E("(x+3)^2"), [E("(x+3)^2 = x^2 + 9")], 1),
        (EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")], 2),
        (E("1/2 + 1/3"), [E("1/2 + 1/3 = 2/5")], 1),
    ]:
        _, msgs = Tutor(FakeLLM()).start(question, lines)
        assert msgs == [f"Take another look at line {k}. Is it right? If not, rewrite it."]


def test_case2_fixing_one_line_surfaces_the_carried_error_on_the_next():
    tutor = Tutor(FakeLLM())
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")])
    msgs = tutor.reply(s, "2x = 11 - 5")
    assert s.state == SLIP_RECHECK and s.k == 3 and msgs[-1] == SLIP_PROMPT.format(k=3)
    tutor.reply(s, "x = 3")
    assert s.state == DONE and s.resolutions == ["slip", "slip"]


def test_case2_equation_probe_uses_one_substitution_value():
    tutor = Tutor(FakeLLM())
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")])
    msgs = tutor.reply(s, "idk")
    assert "Put x = 8 into line 1, 2x + 5 = 11" in msgs[0]
    msgs = tutor.reply(s, "21")                           # only the side with x needs working out
    assert s.state == FIX_OWN and "doesn't work in line 1" in msgs[0]


def test_copy_error_points_at_the_question_without_a_probe():
    tutor = Tutor(FakeLLM())
    s, msgs = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 17"), EQ("2x = 12"), SOL("x = 6")], "Solve 2x + 5 = 11")
    assert s.state == COPY_CHECK and "Solve 2x + 5 = 11" in msgs[0]
    msgs = tutor.reply(s, "2x + 5 = 11")                  # fixed copy -> recheck finds the carried step
    assert s.resolutions == ["copy"] and s.state == SLIP_RECHECK and s.k == 2


def test_turn_cap_hands_off_to_teacher():
    tutor = Tutor(FakeLLM())
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 17"), EQ("2x = 12"), SOL("x = 6")], "Solve 2x + 5 = 11")
    for _ in range(MAX_TURNS):
        msgs = tutor.reply(s, "2x + 5 = 17")
    assert s.state == GIVE_UP and s.turns == MAX_TURNS
    assert "teacher" in msgs[-1]


def test_correct_solution_and_word_problem_end_immediately():
    _, msgs = Tutor(FakeLLM()).start(EQ("x^2 - 5x + 6 = 0"), [EQ("(x-2)(x-3) = 0"), SOL("x = 2 or x = 3")])
    assert msgs == ["Every step checks out."]
    _, msgs = Tutor(FakeLLM()).start(None, [EQ("x + 3 = 48"), SOL("x = 45")])
    assert "not whether your equation matches the question" in msgs[0]


def test_works_on_sympy_alone_when_every_llm_call_fails():
    tutor, s, _ = case1(FailingLLM())
    tutor.reply(s, "it's correct")
    msgs = tutor.reply(s, "x^2 + 6x + 9")
    assert s.state == TRANSFER and "(x+4)^2" in msgs[-1]  # fallback transfer: numbers bumped by SymPy
    tutor2, s2, _ = case1(FailingLLM())
    tutor2.reply(s2, "it's correct")
    tutor2.reply(s2, "13 and 13")
    assert s2.path[-1] == "LADDER:numeric"                # no hypotheses -> numeric first


def test_every_turn_is_logged(tmp_path):
    tutor, s, _ = case1(FakeLLM())
    tutor.reply(s, "it's correct")
    turns = [json.loads(l) for l in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    turns = [t for t in turns if t["event"] == "tutor_turn"]
    assert [(t["state_before"], t["state_after"]) for t in turns] == [(None, SLIP_RECHECK), (SLIP_RECHECK, PROBE)]
