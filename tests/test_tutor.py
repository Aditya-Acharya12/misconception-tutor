"""Tutor state machine with scripted student replies and a fake LLM (no network).

The fake LLM only supplies what the real one would (hypotheses, wording, problems,
maths extracted from free text). Every routing decision is made by SymPy checks.
"""
import json
import time
from types import SimpleNamespace

import pytest

from app import llm as llm_module
from app import tutor as tutor_module
from app.checker import Line
from app.llm import GeminiLLM, Hypothesis, LLMError, Problem, RungContent
from app.tutor import (DONE, FIX_OWN, GIVE_UP, LADDER, MAX_TURNS, MISCONCEPTION, PROBE,
                       SLIP_PROMPT, SLIP_RECHECK, TRANSFER, COPY_CHECK, Tutor, local_maths)


@pytest.fixture(autouse=True)
def _log_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("TUTOR_LOG", str(tmp_path / "run.jsonl"))


def E(s):   return Line(s, "expr")
def EQ(s):  return Line(s, "equation")
def SOL(s): return Line(s, "solutions")


PARALLEL_OK = "Use (a + b)² = a² + 2ab + b². For (x + 7)²: a = x, b = 7, so it is x² + 14x + 49."


class FakeLLM:
    def __init__(self, first_rung="visual", extract=None, transfer=None, rung_problems=None,
                 parallel_text=PARALLEL_OK, parallel_example="(x+7)^2"):
        self.first_rung = first_rung
        self.extract_map = extract or {}
        self.transfer_problem = transfer or Problem("Expand (x−4)²", "(x-4)^2", "expr")
        self.rung_problems = {"parallel": Problem("Expand (x+5)²", "(x+5)^2", "expr"), **(rung_problems or {})}
        self.parallel_text, self.parallel_example = parallel_text, parallel_example
        self.calls = []

    def hypotheses(self, ctx):
        self.calls.append(("hypotheses", ctx))
        return [Hypothesis("thinks squaring distributes over +", self.first_rung),
                Hypothesis("knows 2ab exists but dropped it", "parallel")]

    def explain(self, rung, ctx):
        self.calls.append(("explain", rung))
        text = self.parallel_text if rung == "parallel" else f"[{rung} explanation]"
        return RungContent(text, self.rung_problems.get(rung), self.parallel_example if rung == "parallel" else None)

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


def case1(llm, prefetch=False):
    tutor = Tutor(llm, prefetch=prefetch)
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
    assert "x = 2" in msgs[0] and "(x+3)²" in msgs[0] and "x² + 9" in msgs[0]

    msgs = tutor.reply(s, "25 and 13")                    # does the probe -> sees the contradiction
    assert s.state == FIX_OWN
    assert msgs[0].startswith("Right:") and "25" in msgs[0] and "13" in msgs[0]

    msgs = tutor.reply(s, "x^2 + 6x + 9")                 # fixes own line -> transfer
    assert s.state == TRANSFER and "(x−4)²" in msgs[-1]

    msgs = tutor.reply(s, "x^2 - 8x + 16")
    assert s.state == DONE and msgs[-1] == "That's the right final answer to the question. Well done!"
    assert s.resolutions == ["resolved"]
    assert s.path == [SLIP_RECHECK, PROBE, FIX_OWN, TRANSFER, DONE]
    assert s.lines[0].sympy_expr == "x^2 + 6x + 9"
    assert not llm.called("hypotheses")                   # never reached the misconception path
    assert not llm.called("extract")                      # "25 and 13" was read by SymPy, not the LLM


# ---------------------------------------------------------------- case 1, confused student
def test_case1_confused_student_goes_through_every_rung_to_teacher():
    llm = FakeLLM(first_rung="visual")
    tutor, s, _ = case1(llm)
    tutor.reply(s, "it's correct")                        # slip check -> probe
    msgs = tutor.reply(s, "13 and 13")                    # wrong probe values -> misconception
    assert s.path[-2:] == [MISCONCEPTION, "LADDER:visual"]   # hypotheses picked the first rung
    assert "x², ?, ?, and 9" in msgs[-1]                  # area model, no LLM
    assert s.widget["type"] == "area_model"
    assert not llm.called("explain")

    msgs = tutor.reply(s, "x^2 + 1")                      # wrong -> numeric rung (SymPy-built table)
    assert s.path[-1] == "LADDER:numeric"
    assert any("x = 1: (x+3)² = 16, but x² + 9 = 10" in m for m in msgs)

    msgs = tutor.reply(s, "10 and 10")                    # wrong -> parallel worked example
    assert s.path[-1] == "LADDER:parallel"
    assert msgs[1] == PARALLEL_OK and msgs[-1] == "Try this one: Expand (x+5)²"
    msgs = tutor.reply(s, "x^2 + 25")                     # wrong -> retry own problem
    assert s.path[-1] == "LADDER:retry_own" and "x² + 9" in msgs[-1]

    msgs = tutor.reply(s, "x^2 + 9")                      # still the same -> teacher hand-off
    assert s.state == GIVE_UP
    assert any("(x+3)² = x² + 6x + 9" in m for m in msgs)    # the correct step, computed by SymPy
    assert "teacher" in msgs[-1]
    assert s.path == [SLIP_RECHECK, PROBE, MISCONCEPTION, "LADDER:visual", "LADDER:numeric",
                      "LADDER:parallel", "LADDER:retry_own", GIVE_UP]
    assert len(llm.called("hypotheses")) == 1
    assert s.turns == 6 < MAX_TURNS


def test_every_message_shows_powers_as_superscripts():
    tutor, s, first = case1(FakeLLM())
    out = list(first)
    for r in ["it's correct", "13 and 13", "x^2 + 1", "10 and 10", "x^2 + 25", "x^2 + 9"]:
        out += tutor.reply(s, r)
    assert not any("^" in m or "**" in m for m in out), [m for m in out if "^" in m]


# ---------------------------------------------------------------- reading replies
def test_local_maths_splits_on_and_but_commas():
    assert local_maths("25 and 13") == ["25", "13"]
    assert local_maths("25, 13") == ["25", "13"]
    assert local_maths("25 and 13 but x^2 + 9 should still be right") == ["25", "13", "x^2 + 9"]
    assert local_maths("x^2 + 9 is correct") == ["x^2 + 9"]
    assert local_maths("I think 3x and 3x") == ["3x", "3x"]
    assert local_maths("idk") == [] and local_maths("a mistake") == []


def test_idk_at_slip_check_and_probe():
    llm = FakeLLM()
    tutor, s, _ = case1(llm)
    tutor.reply(s, "idk")
    assert s.state == PROBE
    tutor.reply(s, "idk")
    assert s.path[-2] == MISCONCEPTION and s.state == LADDER
    assert not llm.called("extract")                      # no maths in words: SymPy alone decides


# ---------------------------------------------------------------- Hinglish
def test_hinglish_with_no_maths_counts_as_not_fixed():
    llm = FakeLLM()
    tutor, s, _ = case1(llm)
    tutor.reply(s, "pata nahi yaar")
    assert s.state == PROBE
    tutor.reply(s, "mujhe samajh nahi aaya")
    assert s.path[-2] == MISCONCEPTION
    assert not llm.called("extract")


def test_hinglish_with_maths_is_extracted_and_checked_by_sympy():
    llm = FakeLLM(extract={"x square plus 6x plus 9 hoga": ["x^2 + 6x + 9"]})
    tutor, s, _ = case1(llm)
    tutor.reply(s, "it's correct")
    tutor.reply(s, "x square plus 6x plus 9 hoga")
    assert s.state == TRANSFER                            # the LLM only extracted; SymPy accepted the fix
    assert llm.called("extract") == [("extract", "x square plus 6x plus 9 hoga")]


def test_hinglish_with_wrong_maths_is_not_accepted():
    llm = FakeLLM(extract={"x square plus 9 hi hai": ["x^2 + 9"]})
    tutor, s, _ = case1(llm)
    tutor.reply(s, "x square plus 9 hi hai")
    assert s.state == PROBE


def test_spoken_maths_falls_back_to_sympy_when_the_llm_fails():
    tutor, s, _ = case1(FailingLLM())
    tutor.reply(s, "it's correct")
    tutor.reply(s, "x square plus 9")                     # LLM down: nothing read, not accepted
    assert s.path[-2] == MISCONCEPTION


# ---------------------------------------------------------------- defends the wrong answer
def test_defends_wrong_answer_by_retyping_it():
    llm = FakeLLM()
    tutor, s, _ = case1(llm)
    tutor.reply(s, "(x+3)^2 = x^2 + 9")                   # rewrites the same broken line
    assert s.state == PROBE
    tutor.reply(s, "x^2 + 9")                             # still defends after the counterexample
    assert s.path[-2] == MISCONCEPTION
    assert not llm.called("extract")                      # typed maths never goes to the LLM


def test_right_numbers_but_defends_gets_the_contradiction_not_right():
    llm = FakeLLM()
    tutor, s, _ = case1(llm)
    tutor.reply(s, "idk")
    msgs = tutor.reply(s, "25 and 13 but x² + 9 should still be right")
    assert s.state == FIX_OWN
    assert not msgs[0].startswith("Right")
    assert msgs[0] == ("You worked out (x+3)² = 25 and x² + 9 = 13. If line 1 were right, those two "
                       "numbers would be the same. They aren't, so (x+3)² can't be equal to x² + 9.")
    assert not llm.called("extract")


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

    tutor.reply(s, "3x and 3x")                           # fills in the area model -> fix own
    assert s.state == FIX_OWN
    msgs = tutor.reply(s, "x^2 + 6x + 9")
    assert s.state == TRANSFER and "(x+4)²" in msgs[-1]   # (x−4)² was already used: a new problem
    tutor.reply(s, "x^2 + 8x + 16")
    assert s.state == DONE and s.resolutions == ["misconception_resolved"]


# ---------------------------------------------------------------- visual rung: area model
def visual_rung(question, line, first_rung="visual"):
    tutor = Tutor(FakeLLM(first_rung=first_rung), prefetch=False)
    s, _ = tutor.start(E(question), [E(line)])
    tutor.reply(s, "idk")
    msgs = tutor.reply(s, "idk")
    return tutor, s, msgs


def test_area_model_uses_the_students_own_a_and_b():
    tutor, s, msgs = visual_rung("(x+3)^2", "(x+3)^2 = x^2 + 9")
    assert s.widget == {"type": "area_model", "expression": "(x+3)²", "side_a": "x", "side_b": "3",
                        "cells": [["x²", "?"], ["?", "9"]]}
    assert msgs[-1] == "Picture (x+3)² as a square with sides x + 3. It splits into four pieces: x², ?, ?, and 9. What goes in each ? piece?"


@pytest.mark.parametrize("answer,ok", [("3x and 3x", True), ("3x", True), ("6x", True),
                                       ("3 and 3", False), ("x^2 + 9", False)])
def test_area_model_pieces_are_checked_by_sympy(answer, ok):
    tutor, s, _ = visual_rung("(x+3)^2", "(x+3)^2 = x^2 + 9")
    tutor.reply(s, answer)
    assert (s.state == FIX_OWN) is ok


def test_area_model_accepts_the_whole_answer_too():
    tutor, s, _ = visual_rung("(x+3)^2", "(x+3)^2 = x^2 + 9")
    tutor.reply(s, "x^2 + 6x + 9")
    assert s.state == TRANSFER


def test_area_model_for_a_difference():
    tutor, s, _ = visual_rung("(x-3)^2", "(x-3)^2 = x^2 - 9")
    assert s.widget["cells"] == [["x²", "?"], ["?", "9"]] and s.widget["side_b"] == "-3"
    tutor.reply(s, "-3x and -3x")
    assert s.state == FIX_OWN


def test_visual_rung_without_a_square_is_a_short_sentence_and_a_sympy_check():
    llm = FakeLLM(first_rung="visual")
    tutor = Tutor(llm, prefetch=False)
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")])
    tutor.reply(s, "idk")
    msgs = tutor.reply(s, "idk")
    assert s.path[-1] == "LADDER:visual" and s.widget is None
    assert msgs[0].startswith("Think of line 1 as a balance")
    assert not llm.called("explain")


# ---------------------------------------------------------------- parallel rung


@pytest.mark.parametrize("text", [
    "Squaring a sum means multiplying it by itself. " * 11 + "So 2ab appears.",  # too long (91 words)
    "Use FOIL: (x+5)(x+5) = x² + 5x + 5x + 25, the 2ab term.",                  # FOIL
    "Multiply (x+5)(x+5) to get x² + 10x + 25.",                                 # no identity
])
def test_parallel_explanation_breaking_the_rules_is_replaced_by_sympy(text):
    tutor, s, _ = case1(FakeLLM(first_rung="parallel", parallel_text=text))
    tutor.reply(s, "idk")
    out = tutor.reply(s, "idk")
    assert s.path[-1] == "LADDER:parallel"
    assert out[0] == ("Use the identity (a + b)² = a² + 2ab + b². For (x+4)²: a = x, b = 4, so "
                      "(x+4)² = x² + 2·x·4 + 4² = x² + 8x + 16.")
    assert "foil" not in " ".join(out).lower()


def test_parallel_explanation_within_the_rules_is_used():
    llm = FakeLLM(first_rung="parallel")
    tutor, s, _ = case1(llm)
    tutor.reply(s, "idk")
    out = tutor.reply(s, "idk")
    assert out[0] == PARALLEL_OK and len(out[0].split()) <= 80


# ---------------------------------------------------------------- no repeated problems
def test_practice_problems_never_repeat():
    # The LLM's transfer is the question with another letter; its parallel check problem
    # repeats its worked example. Both are replaced by fresh SymPy-built problems.
    llm = FakeLLM(first_rung="parallel", transfer=Problem("Expand (y+3)²", "(y+3)^2", "expr"),
                  rung_problems={"parallel": Problem("Expand (x+7)²", "(x+7)^2", "expr")})
    tutor, s, _ = case1(llm)
    tutor.reply(s, "it's correct")
    msgs = tutor.reply(s, "x^2 + 6x + 9")
    assert s.state == TRANSFER and msgs[-1] == "Now try a new one on your own: Expand (x+4)²"
    msgs = tutor.reply(s, "x^2 + 16")                     # wrong -> parallel rung
    assert msgs[-1] == "Try this one: Expand (x+5)²"     # not (x+7)² (the worked example) or (x+4)²
    assert len(s.used_problems) == 4                      # question, transfer, example, practice


# ---------------------------------------------------------------- ending on a correct final answer
def test_rewrite_that_is_the_final_answer_ends_without_checking_the_carried_line():
    # As Gemini transcribed the real photo: the chain continues on line 2.
    tutor = Tutor(FakeLLM(), prefetch=False)
    s, _ = tutor.start(E("(x + 3)**2"), [E("(x + 3)**2 = x**2 + 3**2"), E("= x**2 + 9")])
    say(tutor, s, "x² + 9 is correct", "25 and 13", "x² + 6x + 9")
    assert s.state == TRANSFER
    msgs = tutor.reply(s, "x^2 - 8x + 16")
    assert s.state == DONE and msgs == ["Correct!", "That's the right final answer to the question. Well done!"]
    assert s.path == [SLIP_RECHECK, PROBE, FIX_OWN, TRANSFER, DONE]


# ---------------------------------------------------------------- slips and other paths
def test_case5_slip_fixed_unaided_needs_no_probe_or_transfer():
    llm = FakeLLM()
    tutor = Tutor(llm, prefetch=False)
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
        _, msgs = Tutor(FakeLLM(), prefetch=False).start(question, lines)
        assert msgs == [f"Take another look at line {k}. Is it right? If not, rewrite it."]


def test_case2_fixing_one_line_surfaces_the_carried_error_on_the_next():
    tutor = Tutor(FakeLLM(), prefetch=False)
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")])
    msgs = tutor.reply(s, "2x = 11 - 5")                  # not yet the final answer -> recheck
    assert s.state == SLIP_RECHECK and s.k == 3 and msgs[-1] == SLIP_PROMPT.format(k=3)
    tutor.reply(s, "x = 3")
    assert s.state == DONE and s.resolutions == ["slip", "slip"]


def test_case2_equation_probe_uses_one_substitution_value():
    tutor = Tutor(FakeLLM(), prefetch=False)
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")])
    msgs = tutor.reply(s, "idk")
    assert "Put x = 8 into line 1, 2x + 5 = 11" in msgs[0]
    msgs = tutor.reply(s, "21")                           # only the side with x needs working out
    assert s.state == FIX_OWN and "doesn't work in line 1" in msgs[0]


def test_case2_defending_x_equals_8_gets_the_contradiction():
    tutor = Tutor(FakeLLM(), prefetch=False)
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 11"), EQ("2x = 11 + 5"), SOL("x = 8")])
    tutor.reply(s, "idk")
    msgs = tutor.reply(s, "21 but x = 8 is still right")
    assert s.state == FIX_OWN
    assert msgs[0] == ("You worked out 2x + 5 = 21, and the other side is 11. If x = 8 were right, "
                       "both sides would match with x = 8. They don't, so x = 8 can't be right.")


def test_copy_error_points_at_the_question_without_a_probe():
    tutor = Tutor(FakeLLM(), prefetch=False)
    s, msgs = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 17"), EQ("2x = 12"), SOL("x = 6")], "Solve 2x + 5 = 11")
    assert s.state == COPY_CHECK and "Solve 2x + 5 = 11" in msgs[0]
    msgs = tutor.reply(s, "2x + 5 = 11")                  # fixed copy -> recheck finds the carried step
    assert s.resolutions == ["copy"] and s.state == SLIP_RECHECK and s.k == 2


def test_turn_cap_hands_off_to_teacher():
    tutor = Tutor(FakeLLM(), prefetch=False)
    s, _ = tutor.start(EQ("2x + 5 = 11"), [EQ("2x + 5 = 17"), EQ("2x = 12"), SOL("x = 6")], "Solve 2x + 5 = 11")
    for _ in range(MAX_TURNS):
        msgs = tutor.reply(s, "2x + 5 = 17")
    assert s.state == GIVE_UP and s.turns == MAX_TURNS
    assert "teacher" in msgs[-1]


def test_correct_solution_and_word_problem_end_immediately():
    _, msgs = Tutor(FakeLLM(), prefetch=False).start(EQ("x^2 - 5x + 6 = 0"), [EQ("(x-2)(x-3) = 0"), SOL("x = 2 or x = 3")])
    assert msgs == ["Every step checks out."]
    _, msgs = Tutor(FakeLLM(), prefetch=False).start(None, [EQ("x + 3 = 48"), SOL("x = 45")])
    assert "not whether your equation matches the question" in msgs[0]


def test_works_on_sympy_alone_when_every_llm_call_fails():
    for prefetch in (False, True):
        tutor, s, _ = case1(FailingLLM(), prefetch)
        tutor.reply(s, "it's correct")
        msgs = tutor.reply(s, "x^2 + 6x + 9")
        assert s.state == TRANSFER and "(x+4)²" in msgs[-1]  # fallback transfer: numbers bumped by SymPy
        tutor2, s2, _ = case1(FailingLLM(), prefetch)
        tutor2.reply(s2, "it's correct")
        tutor2.reply(s2, "13 and 13")
        assert s2.path[-1] == "LADDER:numeric"                # no hypotheses -> numeric first


# ---------------------------------------------------------------- background LLM calls and deadlines
def test_llm_results_are_prefetched_once_and_reused():
    llm = FakeLLM(first_rung="parallel")
    tutor, s, _ = case1(llm, prefetch=True)
    say(tutor, s, "idk", "idk")                            # misconception -> parallel rung
    assert s.path[-1] == "LADDER:parallel"
    assert len(llm.called("hypotheses")) == 1 and llm.called("explain") == [("explain", "parallel")]
    assert len(llm.called("transfer")) == 1


class SlowLLM(FakeLLM):
    def hypotheses(self, ctx):
        time.sleep(1.5)
        return super().hypotheses(ctx)


def test_a_slow_background_call_is_abandoned_for_the_fallback(monkeypatch):
    monkeypatch.setattr(tutor_module, "LLM_WAIT_S", 0.2)
    tutor, s, _ = case1(SlowLLM(first_rung="visual"), prefetch=True)
    start = time.monotonic()
    say(tutor, s, "idk", "idk")
    assert time.monotonic() - start < 1.2
    assert s.path[-1] == "LADDER:numeric"                  # no hypotheses in time -> numeric first


def test_gemini_calls_use_minimal_thinking_one_attempt_and_a_deadline(monkeypatch):
    from google.genai import types

    seen = {}

    def slow_generate(**kwargs):
        seen.update(kwargs)
        time.sleep(2)
        return SimpleNamespace(text='{"maths": []}')

    monkeypatch.setattr(llm_module, "TIMEOUT_S", 0.3)
    g = GeminiLLM(client=SimpleNamespace(models=SimpleNamespace(generate_content=slow_generate)), model="m")
    start = time.monotonic()
    with pytest.raises(LLMError):
        g.extract("x square", {})
    assert time.monotonic() - start < 1.5
    cfg = seen["config"]
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert cfg.http_options.retry_options.attempts == 1 and cfg.http_options.timeout == 300


def test_every_turn_is_logged(tmp_path):
    tutor, s, _ = case1(FakeLLM())
    tutor.reply(s, "it's correct")
    turns = [json.loads(l) for l in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    turns = [t for t in turns if t["event"] == "tutor_turn"]
    assert [(t["state_before"], t["state_after"]) for t in turns] == [(None, SLIP_RECHECK), (SLIP_RECHECK, PROBE)]
