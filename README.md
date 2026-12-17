# Misconception Tutor

A Class 10 maths tutor. A student uploads a photo of a question and their handwritten working. The tutor finds the first step that doesn't follow from the one before, and leads the student to fix it.

- Gemini reads the photo, and the student confirms or edits what it read.
- SymPy decides whether each step is correct. The LLM never judges correctness or whether the student understood.
- The LLM only reasons about *why* the student made the error, and reads maths out of free-text replies.

Design decisions and their reasons are in [DECISIONS.md](DECISIONS.md).

## How I approached it and why not the obvious solution

The obvious approach would be to take a photo of a student's handwritten work, pass it through a vision model, and ask it to identify the incorrect line or provide hints through a chatbot. However, I deliberately moved away from this design for two reasons. First, language models are not consistently reliable at verifying algebraic operations and can confidently flag correct work as incorrect. For a learning tool, providing misleading feedback is worse than providing no feedback at all. Second, identifying the wrong line only helps students correct an answer; it does not necessarily help them understand the misconception that led to the mistake.

Instead, the core idea behind this system is simple: **the model reads the student's work, SymPy verifies the mathematics, and the student's own actions determine the learning path.**

A session begins by transcribing the handwritten solution, which the student can review and confirm. The system then identifies the first potentially broken step and checks whether the transformation is mathematically valid. If a mistake is established, it performs a slip check before introducing a diagnostic probe. This probe uses a counterexample derived from the student's own expression to help expose the underlying misconception. Once the student understands the issue, they correct their original work and attempt a related practice problem. The explanation adapts to their responses, progressing through numerical examples, visual representations, worked examples, and finally their own line of working. If confusion persists, the session concludes with a hand-off to a teacher.

A few design decisions were particularly intentional:

- **Proof before judgement:** A step is labelled incorrect only when a counterexample demonstrates that both sides differ. Otherwise, it remains unverified. This prioritises mathematical reliability over making assumptions.
- **Slip check before diagnostic probing:** This helps distinguish an accidental calculation error from a deeper conceptual misunderstanding before choosing an explanation.
- **Verified probes over generated cleverness:** Diagnostic counterexamples are guaranteed to be mathematically valid through SymPy rather than relying on the language model to construct them. This sacrifices some flexibility but improves reliability.

AI tools were used as development assistants. Claude Code was directed through explicit design rules documented in `CLAUDE.md`, while architectural choices and their reasoning were recorded in `DECISIONS.md`.

## Assumptions

- **Curriculum scope:** The system targets Class 10 CBSE/NCERT algebra, covering equations, quadratic equations, fractions, and algebraic identities. Geometry is intentionally excluded to keep the problem scope manageable.
- **Input format:** Each photo contains one question, with the student's working written sequentially, line by line. This makes individual mathematical transformations easier to evaluate.
- **Device assumptions:** Students primarily access the system through mobile phones, so the interface follows a phone-first design. A desktop layout is also provided for demonstrations and teacher use.
- **Language support:** Student-facing explanations and interactions are supported in English and Hinglish to accommodate different learning preferences.
- **Measuring understanding:** A student is considered to have understood a concept only after correcting their own working and successfully solving a new practice problem, rather than simply confirming that they understand.
- **Escalation boundary:** If a student remains confused, the system initiates a teacher hand-off after a maximum of eight interaction turns, preventing unproductive conversational loops.
- **Transcription assumption:** The student is expected to review the transcribed working honestly during the confirmation stage, correcting recognition errors without altering their original mathematical mistakes. This ensures that subsequent feedback is based on the work they actually submitted.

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

Testing revealed several limitations that are important to acknowledge:

- **Question and working reconciliation (Case 9):** The vision models occasionally altered the transcribed question or the student's first line. In Case 9, Flash modified the question while Flash-Lite modified the student's working. Since the system cannot independently establish which transcription is correct, copying errors can go unnoticed. The confirmation screen remains the primary safeguard.
- **Silent mathematical corrections (Case 3):** Flash-Lite silently corrected a student's expression, changing `b` to `−b`. This can hide the original mistake before the verification stage, making accurate transcription particularly important.
- **Unreliable confidence scores:** Confidence scores did not flag any of the tested photos, including those containing transcription errors or messy handwriting. They therefore could not be relied upon as an effective mechanism for identifying uncertain inputs.
- **Word problem interpretation (Case 8):** The system verifies the mathematical transformations after an equation has been formed, but does not independently verify whether the initial equation accurately represents the word problem. This limitation is explicitly communicated in the UI.
- **Helper lines are not independently verified (Case 3):** Intermediate statements such as `b = 5` are not always checked independently. Consequently, an incorrect helper statement can cause a later line to be identified as the first broken step instead.
- **Unsupported formula verification:** Lines involving derived variables such as `a`, `b`, and `D` are sometimes classified as unverified because the current symbolic verification logic cannot establish their validity.
- **Limited visual explanations:** The picture-based explanation currently supports errors involving `(a ± b)²` identities. Other types of mistakes receive text-based explanations instead.
- **API availability and latency:** Development relied on free-tier API access, which was limited to approximately 20 calls per day. Gemini services were occasionally overloaded, and response times ranged from 30 to 98 seconds before subsequent fixes. SymPy-based fallbacks helped keep sessions operational when model calls were unavailable.
- **Limited evaluation dataset:** Testing was conducted on only 11 handwritten photos, most of which used my own handwriting. This is insufficient to establish reliability across different handwriting styles, student behaviours, or real classroom conditions. Broader testing with actual students is necessary before drawing conclusions about effectiveness.

## What I'd do next

The following improvements are prioritised based on their potential impact on system reliability, learning outcomes, and scalability.

1. **Independent question and working transcription:** Process the question statement and the student's handwritten solution separately, rather than allowing the model to reconcile the two during transcription. This would address the blind spot observed in Case 9, where changes to either transcription could make copying errors difficult to detect.

2. **Evaluation with real students:** Expand testing to include actual Class 10 students, diverse handwriting styles, and a wider range of mathematical problems. The current 11-photo dataset, consisting mostly of my own handwriting, is too limited to establish real-world reliability or evaluate learning effectiveness.

3. **Cross-session misconception tracking:** Maintain a record of recurring student errors across multiple sessions. For example, if a student repeatedly expands `(a + b)²` incorrectly by squaring individual terms, the system could identify this recurring pattern and recommend targeted revision rather than treating every mistake as an isolated incident.

4. **Expand visual explanations and mathematical coverage:** Introduce additional visual teaching methods, such as number lines for fractions and balance-scale representations for equations. Extending support to geometry would also broaden the system beyond its current algebra-focused scope.

5. **Production-ready deployment:** Move API credentials to a secure server-side environment and implement authentication, request validation, and rate limiting. This would protect API keys, control usage, and prevent a publicly accessible demo from exhausting the available API quota.

## Demo video

The video runs the same handwritten question, (x+3)² = x² + 9, through two students: one who fixes it in four turns, and one who stays confused through every explanation until the tutor hands off to a teacher. Using the same question for both means the only thing that changes is the student.

link : 
