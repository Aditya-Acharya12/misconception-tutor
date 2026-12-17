"""Vision tests with a fake Gemini client: no network, no API key.

These check our side of the contract (prompt rules, parsing, review flags, logging),
not Gemini's accuracy. Accuracy on real photos is checked with `python -m app.vision`.
"""
import json
from types import SimpleNamespace

import pytest

from app import vision
from app.checker import Line, check
from app.vision import TranscriptionError, transcribe

PNG = b"\x89PNG\r\n\x1a\nfake-image-bytes"


@pytest.fixture(autouse=True)
def _log_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("TUTOR_LOG", str(tmp_path / "run.jsonl"))
    monkeypatch.setenv("TRANSCRIBE_CACHE", str(tmp_path / "cache"))
    for var in ("GEMINI_MODEL", "GEMINI_TRANSCRIBE_MODEL", "GEMINI_TUTOR_MODEL"):
        monkeypatch.delenv(var, raising=False)


class FakeClient:
    def __init__(self, text=None, exc=None):
        self.text, self.exc, self.calls = text, exc, []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return SimpleNamespace(text=self.text)


def gemini_json(lines, question_sympy="(x+3)^2", question_kind="expr", question_text="Expand (x+3)²"):
    return json.dumps({"question_text": question_text, "question_sympy": question_sympy,
                       "question_kind": question_kind, "lines": lines})


def line(sympy_expr, kind="expr", confidence=0.95, latex=""):
    return {"latex": latex or sympy_expr, "sympy_expr": sympy_expr, "kind": kind, "confidence": confidence}


def log_records(tmp_path):
    return [json.loads(l) for l in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------- prompt contract
def test_prompt_forbids_correcting_the_student():
    p = vision.SYSTEM_PROMPT
    assert "Transcribe exactly as written, including every error. Never correct anything." in p
    assert "7×8 = 54, output 54" in p
    assert "copied the question wrongly, transcribe their wrong copy" in p


def test_request_sends_image_prompt_schema_and_zero_temperature():
    client = FakeClient(gemini_json([line("(x+3)^2 = x^2 + 9")]))
    transcribe(PNG, "image/png", client=client, model="test-model")
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["contents"][0].inline_data.data == PNG
    assert call["config"].system_instruction == vision.SYSTEM_PROMPT
    assert call["config"].temperature == 0
    assert call["config"].response_mime_type == "application/json"


# ---------------------------------------------------------------- parsing + review flags
def test_case1_transcription_flows_into_checker():
    out = transcribe(PNG, "image/png", client=FakeClient(gemini_json([line("(x+3)^2 = x^2 + 9")])))
    assert out["question"] == {"text": "Expand (x+3)²", "sympy_expr": "(x+3)^2", "kind": "expr",
                               "review_reasons": []}
    q = out["question"]
    r = check(out["lines"], question=Line(q["sympy_expr"], q["kind"]))
    assert r.status == "broken" and (r.first_broken.src_line, r.first_broken.dst_line) == (1, 1)


def test_case7_low_confidence_line_is_flagged_for_review():
    out = transcribe(PNG, "image/png", client=FakeClient(gemini_json([line("(x+3)2 = x^2 + 9", confidence=0.4)])))
    assert out["lines"][0]["needs_review"] is True
    assert out["lines"][0]["review_reasons"] == ["handwriting unclear"]


def test_unparseable_line_is_flagged_even_when_confident():
    out = transcribe(PNG, "image/png", client=FakeClient(gemini_json([line("x = )(3", kind="equation")])))
    assert out["lines"][0]["review_reasons"] == ["can't be read as maths"]


def test_aux_and_text_lines_are_not_flagged_and_word_problem_has_no_question_maths():
    out = transcribe(PNG, "image/png", client=FakeClient(gemini_json(
        [line("", kind="text"), line("a = 1, b = -5, c = 6", kind="aux")],
        question_sympy=None, question_kind=None, question_text="A father is 3 times...")))
    assert [l["needs_review"] for l in out["lines"]] == [False, False]
    assert out["question"]["sympy_expr"] is None and out["question"]["kind"] is None


def test_confidence_is_clamped():
    out = transcribe(PNG, "image/png", client=FakeClient(gemini_json([line("x^2", confidence=1.7)])))
    assert out["lines"][0]["confidence"] == 1.0


# ---------------------------------------------------------------- failures
def test_malformed_response_raises_and_is_logged(tmp_path):
    with pytest.raises(TranscriptionError, match="malformed"):
        transcribe(PNG, "image/png", client=FakeClient('{"lines": "not a list"}'))
    rec = log_records(tmp_path)[-1]
    assert rec["event"] == "llm_call" and rec["error"].startswith("malformed transcription")


def test_api_error_raises_and_is_logged(tmp_path):
    with pytest.raises(TranscriptionError, match="Gemini call failed"):
        transcribe(PNG, "image/png", client=FakeClient(exc=ConnectionError("down")))
    assert "ConnectionError" in log_records(tmp_path)[-1]["error"]


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(TranscriptionError, match="GEMINI_API_KEY"):
        transcribe(PNG, "image/png")


def test_rejects_unsupported_type_and_oversized_image():
    with pytest.raises(TranscriptionError, match="unsupported"):
        transcribe(PNG, "application/pdf", client=FakeClient("{}"))
    with pytest.raises(TranscriptionError, match="10 MB"):
        transcribe(b"x" * (vision.MAX_IMAGE_BYTES + 1), "image/png", client=FakeClient("{}"))


# ---------------------------------------------------------------- logging
def test_every_call_is_logged_with_hash_not_image(tmp_path):
    raw = gemini_json([line("x^2 + 9")])
    transcribe(PNG, "image/png", session_id="s1", client=FakeClient(raw), model="test-model")
    rec = log_records(tmp_path)[-1]
    assert rec["purpose"] == "transcribe" and rec["session_id"] == "s1"
    assert rec["model"] == "test-model" and rec["prompt_version"] == vision.PROMPT_VERSION
    assert rec["raw_response"] == raw and rec["error"] is None
    assert len(rec["image_sha256"]) == 64 and rec["image_bytes"] == len(PNG)
    assert "fake-image-bytes" not in json.dumps(rec)


# ---------------------------------------------------------------- cache and per-task models
def test_same_photo_twice_makes_one_api_call(tmp_path):
    client = FakeClient(gemini_json([line("(x+3)^2 = x^2 + 9")]))
    first = transcribe(PNG, "image/png", client=client, model="m")
    second = transcribe(PNG, "image/png", client=client, model="m")
    assert first == second and len(client.calls) == 1
    events = [r["event"] for r in log_records(tmp_path)]
    assert events == ["llm_call", "transcription_cache_hit"]


def test_cache_is_per_photo_and_per_model():
    client = FakeClient(gemini_json([line("(x+3)^2 = x^2 + 9")]))
    transcribe(PNG, "image/png", client=client, model="m")
    transcribe(PNG + b"other", "image/png", client=client, model="m")
    transcribe(PNG, "image/png", client=client, model="other-model")
    assert len(client.calls) == 3


def test_failed_transcription_is_not_cached():
    bad = FakeClient("not json")
    with pytest.raises(TranscriptionError):
        transcribe(PNG, "image/png", client=bad, model="m")
    good = FakeClient(gemini_json([line("x = 1", "solutions")], "x = 1", "equation"))
    transcribe(PNG, "image/png", client=good, model="m")
    assert len(good.calls) == 1


def test_each_task_has_its_own_model(monkeypatch):
    from app import gemini
    assert gemini.transcribe_model() == gemini.TRANSCRIBE_MODEL and gemini.tutor_model() == gemini.TUTOR_MODEL
    monkeypatch.setenv("GEMINI_MODEL", "both")
    assert gemini.transcribe_model() == gemini.tutor_model() == "both"
    monkeypatch.setenv("GEMINI_TRANSCRIBE_MODEL", "t")
    monkeypatch.setenv("GEMINI_TUTOR_MODEL", "u")
    assert (gemini.transcribe_model(), gemini.tutor_model()) == ("t", "u")
    client = FakeClient(gemini_json([line("x = 1", "solutions")], "x = 1", "equation"))
    transcribe(PNG, "image/png", client=client)
    assert client.calls[0]["model"] == "t"
