# Misconception Tutor

A Class 10 maths tutor. A student uploads a photo of a question and their handwritten working. The tutor finds the first step that doesn't follow from the one before, and leads the student to fix it.

- Gemini reads the photo, and the student confirms or edits what it read.
- SymPy decides whether each step is correct. The LLM never judges correctness or whether the student understood.
- The LLM only reasons about *why* the student made the error, and reads maths out of free-text replies.

Design decisions and their reasons are in [DECISIONS.md](DECISIONS.md).

## How I approached it and why not the obvious solution

TODO

## Assumptions

TODO

## Setup and run

Needs Python 3.11 and a Gemini API key from Google AI Studio. Without a key, the tests still run and the tutor runs offline: it uses SymPy-only rungs and can't read photos.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:GEMINI_API_KEY = "your-key"     # this terminal only
python -m app.server                 # then open http://127.0.0.1:8000

python -m pytest tests -q            # tests: no network, no key needed
```

### Mac / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export GEMINI_API_KEY="your-key"
python -m app.server                 # then open http://127.0.0.1:8000

python -m pytest tests -q
```

### Other ways to run it

- **Terminal tutor with typed input:** `python -m app.cli --case 1`. Add `--offline` to run without Gemini.
- **Transcribe one photo:** `python -m app.vision photos/01_square.jpeg`.
- **Choose models:** set `GEMINI_TRANSCRIBE_MODEL` and `GEMINI_TUTOR_MODEL`, or `GEMINI_MODEL` for both. The defaults are `gemini-3.5-flash` for transcription and `gemini-3.5-flash-lite` for the tutor.
- **Run fully offline:** set `TUTOR_OFFLINE=1`.

Every LLM call and every SymPy verdict is written to `logs/run.jsonl`. Transcriptions are cached in `cache/transcriptions/` by photo hash and model.

## Project structure

```
app/__init__.py       package marker
app/checker.py        SymPy step checker: is each line equivalent to the previous one? (no LLM)
app/vision.py         photo → question + lines via Gemini, transcribed as written, with a cache
app/llm.py            tutor LLM calls: hypotheses, rung explanations, reading free-text replies
app/gemini.py         settings shared by every Gemini call: model per task, timeouts, hard deadline
app/tutor.py          tutor state machine: slip check, probe, fix, practice, confused-path ladder
app/server.py         FastAPI app: serves the page and the JSON API
app/cli.py            terminal version of the tutor (typed input)
app/log.py            append-only JSONL log of LLM calls and SymPy verdicts
static/index.html     the page: upload, confirm transcription, chat
static/app.js         page logic: API calls, KaTeX, area model, progress strip, thinking panel
static/style.css      phone layout, plus a two-column layout from 900 px
tests/test_checker.py checker on hand-typed transcriptions
tests/test_vision.py  transcription with a fake Gemini client (cache, models, errors)
tests/test_tutor.py   state machine with scripted student replies and a fake LLM
tests/test_server.py  API end to end with a fake transcription and a fake LLM
photos/               the 11 test-case photos
TEST_CASES.md         the test cases
DECISIONS.md          design decisions and the results of real-model runs
CLAUDE.md             project rules for the coding assistant
BRIEF.md              the assignment brief (paraphrased)
requirements.txt      pinned dependencies
```

## Test cases and results

The test cases are in [TEST_CASES.md](TEST_CASES.md). The table below is copied from [DECISIONS.md §10](DECISIONS.md). It shows all 11 photos transcribed with `gemini-3.5-flash-lite`; each took 2.4–5.2 s, and no line was flagged.

| Case | Kept the mistake? | Checker | As expected? |
|---|---|---|---|
| 1 (x+3)² = x² + 9 | yes | broken in line 1, at x = 2: 25 vs 13 | yes |
| 2 sign not flipped | yes | broken from the question to line 1: {3} became {8} | yes |
| 3 quadratic formula | **no**: the student's `(b ± √D)/2a` became `(−b + √D)/(2a)`, and two lines were merged into one | unverified | no |
| 4 1/2 + 1/3 = 2/5 | yes | broken in line 1: 5/6 vs 2/5 | yes |
| 5 7 × 8 = 54 | yes | broken from line 1 to line 2: {56} became {54} | yes |
| 6 correct | n/a (no mistake) | all valid | yes |
| 7 messy case 1 | yes | broken in line 1 | yes |
| 8 word problem | yes | all valid (a known false negative) | yes |
| 9 miscopied question | **no**: the student's `3x − 4 = 17` became `3x − 4 = 11` (`2x = 21` was read correctly) | broken from line 1 to line 2, not a copy error | no |
| 10 x² = 9 → x = 3 | yes | broken from the question to line 1: {−3, 3} became {3} | yes |
| 11 completing the square | n/a (no mistake) | all valid | yes |

Flash-lite silently corrected cases 3 and 9, so transcription now defaults to `gemini-3.5-flash`. Flash was then tried on those two cases:

- **Case 9:** flash read the student's lines as written, but read the question as `= 17` instead of `= 11`. The copy error is still missed; only the `2x = 21` slip is found.
- **Case 3:** untested. Google returned overload or timeout errors on all four tries.
- **Cases 1, 5 and 7:** flash kept every mistake.

Cases 12 and 13, an "idk" or Hinglish reply and staying confused through every rung, are about the conversation rather than the photo. They are covered by the scripted tests in `tests/test_tutor.py` and `tests/test_server.py`.

## Where it still fails

TODO

## What I'd do next

TODO

## Demo video

TODO
