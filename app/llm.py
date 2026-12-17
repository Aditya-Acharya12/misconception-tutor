"""The tutor's LLM calls. None of them decides correctness (CLAUDE.md core principle).

The LLM is used for:
  - hypotheses: why the student might have made the error; they pick the first ladder rung
  - explain:    wording for the parallel-example rung, plus a check problem
                (the visual rung has no LLM: it is a SymPy-built area model, DECISIONS.md §9)
                (SymPy checks the student's answer to it; the LLM never supplies an answer)
  - transfer:   a new problem of the same type (again, SymPy checks the answer)
  - extract:    the maths inside a free-text reply ("x square plus 6x plus 9 hoga")
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Literal, Optional, Protocol

from pydantic import BaseModel

from app.gemini import TIMEOUT_S, config, run_with_deadline, tutor_model
from app.log import log_event

RUNGS = ("numeric", "visual", "parallel")


@dataclass
class Hypothesis:
    misconception: str
    first_rung: str          # one of RUNGS


@dataclass
class Problem:
    text: str                # what the student sees
    sympy_expr: str
    kind: str                # "expr" | "equation"


@dataclass
class RungContent:
    explanation: str
    check: Problem | None
    example: str | None = None    # SymPy text of the problem worked in the explanation, if any


class LLMError(Exception):
    pass


class TutorLLM(Protocol):
    def hypotheses(self, ctx: dict) -> list[Hypothesis]: ...
    def explain(self, rung: str, ctx: dict) -> RungContent: ...
    def transfer(self, ctx: dict) -> Problem | None: ...
    def extract(self, reply: str, ctx: dict) -> list[str]: ...


# ---------------------------------------------------------------- Gemini

class _HypothesisOut(BaseModel):
    misconception: str
    first_rung: Literal["numeric", "visual", "parallel"]


class _HypothesesOut(BaseModel):
    hypotheses: list[_HypothesisOut]


class _ProblemOut(BaseModel):
    problem_text: str
    problem_sympy: str
    problem_kind: Literal["expr", "equation"]


class _RungOut(BaseModel):
    explanation: str
    example_sympy: Optional[str] = None
    check_problem: Optional[_ProblemOut] = None


class _ExtractOut(BaseModel):
    maths: list[str]


_CONTEXT = """\
Question: {question}
Student's working (numbered lines):
{lines}
SymPy has PROVEN that this step is wrong (do not question it):
  from: {src}
  to:   {dst}   (line {k})
  evidence: {detail}
"""

_HYPOTHESES = _CONTEXT + """
Propose 2 or 3 competing explanations of WHY a Class 10 student would write this step:
the misconception or habit behind it. Rank the most likely first.
For each, choose which representation would help that student most first:
  "numeric"  - plugging in numbers to see the two sides differ
  "visual"   - a picture or diagram (area model, number line, balance)
  "parallel" - a worked example of a similar problem, step by step
"""

_EXPLAIN = _CONTEXT + """
Likely misconceptions (most likely first):
{hypotheses}

Write a short explanation, AT MOST 80 WORDS, in plain friendly English at Class 10 level,
using the "{rung}" representation, aimed at the most likely misconception.
  parallel: work through a DIFFERENT but similar problem step by step, using different
            numbers from the student's. If the step squares a sum or a difference, use the
            identity (a + b)^2 = a^2 + 2ab + b^2 (or (a - b)^2 = a^2 - 2ab + b^2): name a and b,
            then substitute. Never use the word "FOIL".
  numeric:  show with numbers why the two sides differ.
Do NOT give the corrected version of the student's own line: they must fix it themselves.
Do NOT describe a picture or an area model.
Give the problem you worked in the explanation as SymPy-readable text (example_sympy).

Then give one check problem, similar to the student's but with different numbers, that
tests the same idea. Give it as text for the student, as SymPy-readable text, and its kind
("expr" for something to simplify/expand/evaluate, "equation" for something to solve).
Do NOT state the answer to the check problem.
"""

_TRANSFER = _CONTEXT + """
The student has now fixed this step. Write ONE new problem of the same type with different
numbers, to check the idea has stuck. Give it as text for the student, as SymPy-readable
text, and its kind ("expr" or "equation"). Do NOT state the answer.
"""

_EXTRACT = """\
A Class 10 student replied to their maths tutor. The reply may be in English, Hindi or
Hinglish, and may describe maths in words ("x square plus 6x plus 9").
The tutor had asked: {asked}

Extract the maths the student wrote or said, as SymPy-readable strings, in order
(^ for powers, * optional, numbers as digits). Copy their maths exactly, even if it is
wrong: never correct, complete or solve anything.
If the reply contains no maths (e.g. "I don't know", "it's correct", "pata nahi"), return [].

Reply: {reply}
"""


def _fmt_ctx(ctx: dict) -> dict:
    lines = "\n".join(f"  {i}. {t}" for i, t in enumerate(ctx.get("lines", []), start=1))
    hyps = "\n".join(f"  - {h}" for h in ctx.get("hypotheses", [])) or "  (none)"
    return {**ctx, "lines": lines, "hypotheses": hyps}


class GeminiLLM:
    def __init__(self, client=None, model: str | None = None, session_id: str | None = None):
        if client is None:
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise LLMError("GEMINI_API_KEY is not set")
            from google import genai
            client = genai.Client(api_key=key)
        self.client = client
        self.model = model or tutor_model()
        self.session_id = session_id

    def _call(self, purpose: str, prompt: str, schema: type[BaseModel], temperature: float):
        raw, error, start = None, None, time.monotonic()
        try:
            # Minimal thinking, one attempt, and a hard deadline (DECISIONS.md §9): the HTTP
            # timeout alone doesn't bound a slow stream, so the call also runs in a daemon
            # thread that is abandoned at the deadline. Every caller has a SymPy fallback.
            response = run_with_deadline(
                self.client.models.generate_content, TIMEOUT_S,
                model=self.model,
                contents=prompt,
                config=config(TIMEOUT_S,
                              temperature=temperature,
                              response_mime_type="application/json",
                              response_schema=schema),
            )
            raw = response.text
            return schema.model_validate_json(raw or "")
        except Exception as e:  # noqa: BLE001 — the tutor falls back to SymPy-only behaviour
            error = f"{type(e).__name__}: {e}"
            raise LLMError(error) from e
        finally:
            log_event("llm_call", purpose=purpose, session_id=self.session_id, model=self.model,
                      prompt=prompt, raw_response=raw, error=error,
                      latency_s=round(time.monotonic() - start, 3))

    def hypotheses(self, ctx: dict) -> list[Hypothesis]:
        out = self._call("hypotheses", _HYPOTHESES.format(**_fmt_ctx(ctx)), _HypothesesOut, 0.4)
        return [Hypothesis(h.misconception, h.first_rung) for h in out.hypotheses]

    def explain(self, rung: str, ctx: dict) -> RungContent:
        out = self._call(f"explain_{rung}", _EXPLAIN.format(rung=rung, **_fmt_ctx(ctx)), _RungOut, 0.4)
        p = out.check_problem
        return RungContent(out.explanation, Problem(p.problem_text, p.problem_sympy, p.problem_kind) if p else None,
                           out.example_sympy)

    def transfer(self, ctx: dict) -> Problem | None:
        out = self._call("transfer", _TRANSFER.format(**_fmt_ctx(ctx)), _ProblemOut, 0.4)
        return Problem(out.problem_text, out.problem_sympy, out.problem_kind)

    def extract(self, reply: str, ctx: dict) -> list[str]:
        prompt = _EXTRACT.format(asked=ctx.get("asked", ""), reply=reply)
        return self._call("extract", prompt, _ExtractOut, 0).maths


# ---------------------------------------------------------------- offline stub

class OfflineLLM:
    """No API key: lets the CLI run. Every rung falls back to SymPy-built content,
    and free-text replies with no typed maths count as 'no maths found'."""

    def hypotheses(self, ctx: dict) -> list[Hypothesis]:
        log_event("llm_call", purpose="hypotheses", model="offline", prompt=json.dumps(ctx, default=str))
        return [Hypothesis("(offline: no hypotheses)", "numeric")]

    def explain(self, rung: str, ctx: dict) -> RungContent:
        log_event("llm_call", purpose=f"explain_{rung}", model="offline")
        return RungContent("", None)

    def transfer(self, ctx: dict) -> Problem | None:
        log_event("llm_call", purpose="transfer", model="offline")
        return None

    def extract(self, reply: str, ctx: dict) -> list[str]:
        log_event("llm_call", purpose="extract", model="offline", reply=reply)
        return []
