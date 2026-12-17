"""Vision step: photo -> structured transcription. Gemini transcribes; it never judges.

Run on a real photo (needs GEMINI_API_KEY):
    python -m app.vision path/to/photo.jpg
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ValidationError

from app.checker import Line, readable
from app.gemini import TRANSCRIBE_TIMEOUT_S, config, run_with_deadline, transcribe_model
from app.log import log_event

PROMPT_VERSION = "transcribe-v1"
REVIEW_BELOW = 0.8                   # lines under this confidence are highlighted for the student
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
              ".webp": "image/webp", ".heic": "image/heic"}

SYSTEM_PROMPT = """\
You are a transcriber for a maths tutoring app. You are NOT a tutor and NOT a solver.
A Class 10 student photographed a maths question and their handwritten attempt.

THE MOST IMPORTANT RULE
Transcribe exactly as written, including every error. Never correct anything.
- Never fix, complete, simplify, reorder or solve anything the student wrote.
- If the student wrote 7×8 = 54, output 54. If they wrote (x+3)² = x² + 9, output exactly that.
- If the student copied the question wrongly, transcribe their wrong copy.
- If a symbol is unclear, report what the ink shows, not the reading that makes the maths
  correct, and lower the confidence. A "corrected" transcription hides the student's
  mistake and makes the tutor useless.

LINES
- One entry per written line of the student's working, top to bottom.
  Do not merge or split lines.
- Skip work that is clearly crossed out.
- Do not include the printed or written question in "lines"; it goes in the question fields.

For each line give:
- latex: the line in LaTeX, as written.
- sympy_expr: the same line in plain SymPy-readable syntax:
  * ^ or ** for powers, * for multiplication (× → *), / for division (÷ → /),
    sqrt(...) for roots, brackets exactly as written.
  * Use the character ± for plus-or-minus, e.g. x = (5 ± 1)/2.
  * Several solutions: "x = 2, x = 3" or "x = 2 or x = 3".
  * Keep the student's "=" signs; a chain like (x+3)^2 = x^2 + 9 stays on one line.
  * For a "text" line, use an empty string.
- kind, one of:
  * "expr": working on an expression (simplify, expand, evaluate), possibly a chain A = B = C.
  * "equation": an equation in an unknown, e.g. 2x + 5 = 11.
  * "solutions": a final answer, e.g. x = 3, or x = 2 or x = 3.
  * "aux": helper values such as a = 1, b = -5, c = 6 or D = b^2 - 4ac = 1.
  * "text": words, not maths.
- confidence: 0 to 1, how sure you are that you read the ink correctly
  (not whether the maths is right). 0.9+ clear; 0.5–0.9 some symbol is ambiguous; below 0.5 a guess.

QUESTION
- question_text: the question exactly as printed or written.
- question_sympy and question_kind: only if the question is a single expression to
  simplify/expand/evaluate (kind "expr", e.g. "(x+3)^2") or a single equation to solve
  (kind "equation", e.g. "2x + 5 = 11"). For a word problem or anything else, use null for both.

Return only the JSON object.
"""


class TranscribedLine(BaseModel):
    latex: str
    sympy_expr: str
    kind: Literal["expr", "equation", "solutions", "aux", "text"]
    confidence: float


class Transcription(BaseModel):
    question_text: str
    question_sympy: Optional[str] = None
    question_kind: Optional[Literal["expr", "equation"]] = None
    lines: list[TranscribedLine]


class TranscriptionError(Exception):
    """Shown to the student as 'couldn't read the photo, type your working instead'."""


def _default_client():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise TranscriptionError("GEMINI_API_KEY is not set")
    from google import genai
    return genai.Client(api_key=key)


def _review_reasons(line: Line) -> list[str]:
    reasons = []
    if line.confidence < REVIEW_BELOW:
        reasons.append("handwriting unclear")
    if not readable(line):
        reasons.append("can't be read as maths")
    return reasons


def _to_payload(t: Transcription) -> dict:
    question = {"text": t.question_text, "sympy_expr": t.question_sympy, "kind": t.question_kind}
    if t.question_sympy and t.question_kind:
        q_line = Line(t.question_sympy, t.question_kind)
        question["review_reasons"] = [] if readable(q_line) else ["can't be read as maths"]
    else:
        question["review_reasons"] = []
    lines = []
    for tl in t.lines:
        confidence = min(1.0, max(0.0, tl.confidence))
        line = Line(tl.sympy_expr.strip(), tl.kind, tl.latex, confidence)
        reasons = _review_reasons(line)
        lines.append({"latex": tl.latex, "sympy_expr": line.sympy_expr, "kind": tl.kind,
                      "confidence": confidence, "needs_review": bool(reasons), "review_reasons": reasons})
    return {"question": question, "lines": lines}


def _cache_file(sha: str, model: str) -> Path:
    """One file per photo, model and prompt version: the same photo is never sent twice,
    but a new model or prompt gets a fresh transcription. Only the response is stored."""
    root = Path(os.environ.get("TRANSCRIBE_CACHE") or Path(__file__).resolve().parent.parent / "cache" / "transcriptions")
    return root / f"{sha}_{model}_{PROMPT_VERSION}.json"


def transcribe(image: bytes, mime_type: str, session_id: str | None = None,
               client=None, model: str | None = None) -> dict:
    """Photo -> {question: {...}, lines: [...]}. Raises TranscriptionError on any failure."""
    if mime_type not in MIME_TYPES.values():
        raise TranscriptionError(f"unsupported image type {mime_type}")
    if len(image) > MAX_IMAGE_BYTES:
        raise TranscriptionError("image is larger than 10 MB")

    from google.genai import types

    model = model or transcribe_model()
    sha = hashlib.sha256(image).hexdigest()
    cached = _cache_file(sha, model)
    if cached.exists():
        try:
            result = _to_payload(Transcription.model_validate_json(cached.read_text(encoding="utf-8")))
            log_event("transcription_cache_hit", session_id=session_id, model=model,
                      prompt_version=PROMPT_VERSION, image_sha256=sha)
            return result
        except (OSError, ValidationError):
            pass                                   # unreadable cache entry: transcribe again

    raw, error, start = None, None, time.monotonic()
    try:
        client = client or _default_client()
        response = run_with_deadline(
            client.models.generate_content, TRANSCRIBE_TIMEOUT_S + 5,
            model=model,
            contents=[types.Part.from_bytes(data=image, mime_type=mime_type), "Transcribe this page."],
            config=config(TRANSCRIBE_TIMEOUT_S,
                   system_instruction=SYSTEM_PROMPT,
                   temperature=0,
                   response_mime_type="application/json",
                   response_schema=Transcription),
        )
        raw = response.text
        result = _to_payload(Transcription.model_validate_json(raw or ""))
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(raw, encoding="utf-8")
        except OSError:
            pass                                   # caching is an optimisation only
        return result
    except TranscriptionError as e:
        error = str(e)
        raise
    except ValidationError as e:
        error = f"malformed transcription: {e.error_count()} schema errors"
        raise TranscriptionError("Gemini returned a malformed transcription") from e
    except Exception as e:  # noqa: BLE001 — network/API errors all become one student-facing message
        error = f"{type(e).__name__}: {e}"
        raise TranscriptionError(f"Gemini call failed ({type(e).__name__})") from e
    finally:
        log_event(
            "llm_call",
            purpose="transcribe",
            session_id=session_id,
            model=model,
            prompt_version=PROMPT_VERSION,
            image_sha256=sha,                     # the photo itself is never logged
            image_bytes=len(image),
            mime_type=mime_type,
            latency_s=round(time.monotonic() - start, 3),
            raw_response=raw,
            error=error,
        )


def _main(path: str) -> None:
    from app.checker import check

    p = Path(path)
    mime = MIME_TYPES.get(p.suffix.lower())
    if not mime:
        sys.exit(f"unsupported file type: {p.suffix}")
    result = transcribe(p.read_bytes(), mime)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    q = result["question"]
    question = Line(q["sympy_expr"], q["kind"]) if q["sympy_expr"] and q["kind"] else None
    verdict = check(result["lines"], question=question)
    print(f"\nchecker: {verdict.status}")
    for t in verdict.transitions:
        print(f"  line {t.src_line} -> {t.dst_line}: {t.status} {t.detail}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m app.vision path/to/photo.jpg")
    _main(sys.argv[1])
