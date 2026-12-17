"""Settings shared by every Gemini call (transcription and tutor), and a hard deadline.

DECISIONS.md §9: thinking is set to its minimum, retries are off, and each call has a
deadline. A tutor call that misses it falls back to SymPy-built content.
"""
from __future__ import annotations

import os
import threading

# One model per task (DECISIONS.md §10). Each can be overridden on its own; GEMINI_MODEL
# overrides both.
TRANSCRIBE_MODEL = "gemini-3.5-flash"        # flash-lite silently corrected cases 3 and 9
TUTOR_MODEL = "gemini-3.5-flash-lite"       # about 1 s a call vs 30–98 s on flash


def transcribe_model() -> str:
    return os.environ.get("GEMINI_TRANSCRIBE_MODEL") or os.environ.get("GEMINI_MODEL") or TRANSCRIBE_MODEL


def tutor_model() -> str:
    return os.environ.get("GEMINI_TUTOR_MODEL") or os.environ.get("GEMINI_MODEL") or TUTOR_MODEL

TIMEOUT_S = 15.0                     # every tutor call
TRANSCRIBE_TIMEOUT_S = 60.0          # transcription has no fallback, so it gets longer (DECISIONS.md §9)


def config(timeout_s: float, **kwargs):
    """GenerateContentConfig with minimal thinking, one attempt and an HTTP timeout."""
    from google.genai import types

    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000),
                                       retry_options=types.HttpRetryOptions(attempts=1)),
        **kwargs,
    )


class DeadlineExceeded(Exception):
    pass


class Background:
    """Run fn in a daemon thread. A daemon thread never holds up the program's exit,
    and a call that has missed its deadline is simply abandoned."""

    def __init__(self, fn, *args, **kwargs):
        self._done = threading.Event()
        self._value, self._error = None, None
        threading.Thread(target=self._run, args=(fn, args, kwargs), daemon=True).start()

    def _run(self, fn, args, kwargs):
        try:
            self._value = fn(*args, **kwargs)
        except BaseException as e:  # noqa: BLE001 — handed to whoever asks for the result
            self._error = e
        finally:
            self._done.set()

    def result(self, timeout: float | None):
        if not self._done.wait(timeout):
            raise DeadlineExceeded(f"no answer within {timeout:g}s")
        if self._error is not None:
            raise self._error
        return self._value


def run_with_deadline(fn, timeout_s: float, *args, **kwargs):
    return Background(fn, *args, **kwargs).result(timeout_s)
