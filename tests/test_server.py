"""The page's API, end to end, with a fake transcription and a fake LLM (no network)."""
import pytest
from fastapi.testclient import TestClient

from app import server
from app.llm import Hypothesis, Problem, RungContent
from app.tutor import Tutor

# What Gemini returned for photos/01_square.jpeg
CASE1 = {
    "question": {"text": "Expand (x+3)^2", "sympy_expr": "(x+3)^2", "kind": "expr", "review_reasons": []},
    "lines": [
        {"latex": "(x+3)^2 = x^2 + 3^2", "sympy_expr": "(x+3)^2 = x^2 + 3^2", "kind": "expr",
         "confidence": 0.99, "needs_review": False, "review_reasons": []},
        {"latex": "= x^2 + 9", "sympy_expr": "= x^2 + 9", "kind": "expr",
         "confidence": 0.99, "needs_review": False, "review_reasons": []},
    ],
}


class StubLLM:
    def hypotheses(self, ctx):
        return [Hypothesis("thinks squaring distributes over +", "visual")]

    def explain(self, rung, ctx):
        return RungContent("Use (a + b)² = a² + 2ab + b². For (x + 7)²: a = x, b = 7.", None, "(x+7)^2")

    def transfer(self, ctx):
        return Problem("Expand (x+5)²", "(x+5)^2", "expr")

    def extract(self, reply, ctx):
        return []


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TUTOR_LOG", str(tmp_path / "run.jsonl"))
    monkeypatch.setattr(server, "TUTOR", Tutor(StubLLM(), prefetch=False))
    monkeypatch.setattr(server, "transcribe", lambda image, mime: CASE1)
    return TestClient(server.app)


def confirmed(client):
    """Upload -> the confirm screen's data -> start, exactly as app.js sends it."""
    data = client.post("/api/transcribe", files={"photo": ("p.jpg", b"jpeg-bytes", "image/jpeg")}).json()
    assert data["question"]["sympy_expr"] == "(x+3)²"
    assert [l["text"] for l in data["lines"]] == ["(x+3)² = x² + 3²", "= x² + 9"]
    body = {"question": {"text": data["question"]["text"], "sympy_expr": data["question"]["sympy_expr"], "kind": None},
            "lines": [{"text": l["text"], "kind": l["kind"]} for l in data["lines"]]}
    assert client.post("/api/check-lines", json=body).json()["line_reasons"] == [[], []]
    return client.post("/api/start", json=body).json()


def reply(client, view, text):
    r = client.post("/api/reply", json={"session_id": view["session_id"], "text": text})
    assert r.status_code == 200, r.text
    return r.json()


def test_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Send a photo of your working" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_case1_quick_student_end_to_end(client):
    v = confirmed(client)
    assert v["messages"] == ["Take another look at line 1. Is it right? If not, rewrite it."]
    assert v["current_line"] == 1 and v["outcome"] == "in_progress"
    v = reply(client, v, "x² + 9 is correct")
    v = reply(client, v, "25 and 13")
    assert v["messages"][0].startswith("Right:")
    v = reply(client, v, "x² + 6x + 9")
    assert v["messages"][-1] == "Now try a new one on your own: Expand (x+5)²"
    v = reply(client, v, "x² + 10x + 25")
    assert v["finished"] and v["outcome"] == "fixed"
    assert v["messages"][-1] == "That's the right final answer to the question. Well done!"


def test_case1_confused_student_end_to_end(client):
    v = confirmed(client)
    v = reply(client, v, "idk")
    v = reply(client, v, "25 and 13 but x² + 9 should still be right")
    assert v["messages"][0].startswith("You worked out")
    v = reply(client, v, "x² + 9")                       # failed rewrite -> visual rung (area model)
    assert v["widget"] == {"type": "area_model", "expression": "(x+3)²", "side_a": "x", "side_b": "3",
                           "cells": [["x²", "?"], ["?", "9"]]}
    v = reply(client, v, "3 and 3")                      # the area model's "Check the pieces" button
    assert v["widget"] is None
    for text in ["x² + 9", "x² + 9", "x² + 9", "x² + 6 + 9"]:
        if v["finished"]:
            break
        v = reply(client, v, text)
    assert v["finished"] and v["outcome"] == "gave_up"
    assert "teacher" in v["messages"][-1]


def test_area_model_pieces_from_the_page_are_accepted(client):
    v = confirmed(client)
    reply(client, v, "idk")
    reply(client, v, "idk")                              # -> misconception, first rung visual
    v = reply(client, v, "3x and 3x")
    assert v["state"] == "FIX_OWN"


def test_typed_working_and_outcomes(client):
    def start(question, lines):
        return client.post("/api/start", json={"question": {"text": "", "sympy_expr": question, "kind": None},
                                               "lines": [{"text": t, "kind": "auto"} for t in lines]}).json()

    v = start("x² − 5x + 6 = 0", ["(x − 2)(x − 3) = 0", "x = 2 or x = 3"])
    assert v["outcome"] == "all_valid" and not v["word_problem"]
    v = start("", ["x + x + 2 = 41", "2x = 39", "x = 19.5"])            # word problem
    assert v["outcome"] == "all_valid" and v["word_problem"]
    assert "not whether your equation matches the question" in v["messages"][0]
    v = start("x² − 5x + 6 = 0", ["x = (b ± √D)/2a", "x = 2 or x = 3"])   # can't be checked
    assert v["outcome"] == "unverified"
    assert "correct" not in " ".join(v["messages"]).replace("can't say for sure that it's all correct", "")


def test_unreadable_lines_are_flagged_again(client):
    body = {"question": {"text": "", "sympy_expr": "(x+3)²", "kind": None},
            "lines": [{"text": "(x+3)² = x² +", "kind": "auto"}, {"text": "Let the numbers be x", "kind": "text"}]}
    r = client.post("/api/check-lines", json=body).json()
    assert r["line_reasons"] == [["can't be read as maths"], []]


def test_errors_are_plain_messages(client, monkeypatch):
    from app.vision import TranscriptionError

    def fail(image, mime):
        raise TranscriptionError("Gemini call failed (ClientError)")
    monkeypatch.setattr(server, "transcribe", fail)
    r = client.post("/api/transcribe", files={"photo": ("p.jpg", b"x", "image/jpeg")})
    assert r.status_code == 422 and "type your working instead" in r.json()["detail"]
    assert client.post("/api/reply", json={"session_id": "nope", "text": "hi"}).status_code == 404


def test_working_lines_come_with_latex_as_written(client):
    from app.server import to_latex
    v = confirmed(client)
    assert v["lines_latex"] == [r"\left(x + 3\right)^{2} = x^{2} + 3^{2}", r"= x^{2} + 9"]
    assert to_latex("1/2 + 1/3 = (1+1)/(2+3)") == r"\frac{1}{2} + \frac{1}{3} = \frac{1 + 1}{2 + 3}"
    assert to_latex("x = 19.5") == "x = 19.5"                       # not turned into 39/2
    assert to_latex("x - 3 = ± 2") == r"x - 3 = \pm 2"
    assert to_latex("x = (-5 ± 1)/2") is None                       # the page shows the plain text


# ---------------------------------------------------------------- progress strip and "how I'm thinking"
def test_progress_follows_the_quick_student(client):
    v = confirmed(client)
    steps = [v["progress"]["step"]]
    for text in ["x² + 9 is correct", "25 and 13", "x² + 6x + 9", "x² + 10x + 25"]:
        v = reply(client, v, text)
        steps.append(v["progress"]["step"])
    assert steps == ["check", "test", "fix", "practice", "done"]
    assert v["progress"]["ladder"] is None and not v["progress"]["gave_up"]


def test_progress_shows_the_rung_on_the_confused_path(client):
    v = confirmed(client)
    v = reply(client, v, "idk")
    v = reply(client, v, "idk")                           # misconception; the stub picks "visual" first
    assert v["progress"] == {"step": "fix", "ladder": ["Picture", "Numbers", "Worked example", "Your line again"],
                             "rung": 0, "gave_up": False}
    v = reply(client, v, "3 and 3")
    assert v["progress"]["rung"] == 1
    for text in ["1", "x² + 9", "x² + 9"]:
        v = reply(client, v, text)
    assert v["finished"] and v["progress"]["gave_up"] and v["progress"]["step"] == "done"


def test_thinking_panel_uses_only_session_data(client, monkeypatch):
    calls = []
    stub = server.TUTOR.llm
    for name in ("hypotheses", "explain", "transfer", "extract"):
        original = getattr(stub, name)
        monkeypatch.setattr(stub, name, lambda *a, _o=original, _n=name: calls.append(_n) or _o(*a))
    v = confirmed(client)
    th = v["thinking"]
    assert th["status"] == "broken" and th["error_type"].startswith("slip")
    assert [(st["from"], st["to"], st["status"]) for st in th["steps"]] == [
        ("question", "line 1", "valid"), ("line 1", "line 1", "broken"), ("line 1", "line 2", "valid")]
    assert th["counterexample"]["detail"] == "at x = 2: 25 vs 13"
    assert th["counterexample"]["probe"]["values"] == ["25", "13"]
    assert th["hypotheses"] == []                         # not asked for yet
    assert th["transitions"][0]["reason"].startswith("SymPy found a broken step")
    assert calls == []                                    # building the panel made no LLM call

    v = reply(client, v, "idk")
    v = reply(client, v, "idk")
    th = v["thinking"]
    assert th["error_type"] == "misconception"
    assert th["hypotheses"] == [{"misconception": "thinks squaring distributes over +", "first_rung": "Picture"}]
    assert [(t["from"], t["to"]) for t in th["transitions"]] == [(None, "SLIP_RECHECK"), ("SLIP_RECHECK", "PROBE"),
                                                                  ("PROBE", "LADDER")]
    assert "misconception path" in th["transitions"][-1]["reason"]
    assert calls == ["hypotheses"]                        # only the tutor's own call


def test_thinking_panel_says_when_the_hypotheses_failed(client, monkeypatch):
    from app.llm import LLMError

    def fail(ctx):
        raise LLMError("503")
    monkeypatch.setattr(server.TUTOR.llm, "hypotheses", fail)
    v = confirmed(client)
    assert v["thinking"]["hypotheses_note"] is None
    reply(client, v, "idk")
    v = reply(client, v, "idk")
    assert v["thinking"]["hypotheses"] == [] and "failed" in v["thinking"]["hypotheses_note"]
    assert v["progress"]["ladder"][0] == "Numbers"
