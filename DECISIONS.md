# Design decisions

This file records decisions made while planning. The README links to it. Each decision says what we chose and, where it isn't obvious, why.

## 1. Who decides what
- **SymPy decides every correctness question:** whether a step follows, whether a probe answer is right, whether a corrected line is right, whether a transfer answer is right.
- **The LLM only does three things:**
  - transcribes the photo;
  - proposes *why* an error happened (hypotheses and explanations; the probe is **not** written by the LLM, see §5);
  - extracts the maths from a student's free-text reply ("i think its 25" → `25`).
- **The LLM never judges whether a student "understood".** That is decided only by what the student does, checked by SymPy.

## 2. Transcription
- The vision prompt says: **transcribe exactly as written, including errors; never correct anything.** If Gemini "fixes" a student's work, the error disappears and the tutor wrongly says it is correct (case 7). That is the worst silent failure, so the prompt is strict about it.
- Each line has: `latex`, `sympy_expr`, `kind`, `confidence`.
  - `kind` is one of `expr | equation | solutions | aux | text`.
  - `±` is written as the character `±` and is expanded into two cases.
  - `aux` lines are things like `a=1, b=-5, c=6` or `D = 1`. `text` lines are words.
- The question is also transcribed as `question_sympy` and `question_kind`. Both are `null` if the question is prose (a word problem).
- The student confirms or edits the transcription before anything is checked. A line is highlighted for review for either of two reasons:
  - **"handwriting unclear":** Gemini's confidence is below 0.8. That number is how sure Gemini is that it read the ink correctly, not whether the maths is right.
  - **"can't be read as maths":** SymPy can't parse the line. This is checked with the checker's own parser, so a line that passes here won't fail later as unreadable.
- **Don't trust Gemini's confidence score.** An LLM's self-reported confidence is poorly calibrated: it can be very sure of a misreading, especially one that makes the maths come out right. That is exactly the case-7 failure. We use the score only as a hint about which lines to highlight. The real safeguards are:
  - **the SymPy parse check**, which is deterministic and catches output that isn't maths;
  - **the student's confirmation**: only the student knows what they wrote, and nothing is checked until they confirm.
- **The prompt never asks Gemini about correctness.**
  - It says "you are NOT a tutor and NOT a solver".
  - It gives concrete examples of keeping errors: `7×8 = 54` stays 54, and a miscopied question stays miscopied.
  - It tells Gemini to report what the ink shows, not the reading that makes the maths right, and to lower its confidence instead.
- **Gemini returns structured output.** It must answer in JSON that matches a pydantic schema, at temperature 0. If the response doesn't match the schema, or the API call fails, the student sees one message: "couldn't read the photo, type your working instead". The app never guesses.
- **What gets logged:** the model, the prompt version, the raw response, the time taken, any error, and a SHA-256 of the image. The photo itself is never logged, because it is a minor's handwriting.
- **The model can be changed** with the `GEMINI_MODEL` environment variable. The default is `gemini-3.5-flash`, and the tutor (`app/llm.py`) reads the same setting, so transcription and tutoring always use one model. It was `gemini-2.5-flash` until 17 Dec 2026, when the first real-photo run returned 404 ("no longer available to new users"). Cases 1, 5 and 7 were then transcribed with `gemini-3.5-flash`, and none of them silently corrected the mistake.
- **Gemini's accuracy can't be unit-tested.** The tests use a fake client, so they check only our side: the prompt rules, the parsing, the review flags and the logging. Accuracy on real photos is checked by hand with `python -m app.vision photo.jpg`, which prints the transcription and the checker's verdict. Those runs feed the README's test-case table.

## 3. Checker rules
- **Two expressions are the same** if `simplify(a-b) == 0`.
  - A step is only called *broken* when SymPy finds a value where the two sides differ. That value is shown to the student.
  - If SymPy can neither prove the step nor find such a value, the step is *unchecked*. This protects correct students, for example on trig identities that `simplify` can't finish.
- **Two equations or solution lines are the same** if they have the same set of real solutions (`solveset` over the reals). A line can have several parts joined by `or` or a comma. Its solution set is the union of the parts, with each `±` counted both ways.
- **Numbers are exact fractions.** Decimals are converted to fractions, never compared as floats.
- **Chains are split:**
  - An expression line `A = B = C`, or an equation with no unknown such as `1/2+1/3 = 2/5`, becomes the separate expressions A, B and C.
  - An equation line `x = 7×8 = 54` becomes the two equations `x = 7×8` and `x = 54`.
- **`aux` and `text` lines are skipped.** The chain jumps over them. The LLM still sees them as context.
- **The question is line 0** when it is written in maths. A word problem has no line 0.
- **When SymPy can't read a line,** or a check times out (5 s), or a line has more than one unknown, the step is *unchecked*. An unchecked step is never reported as an error.
- **How the timeout works:**
  - Each step check runs in a separate worker process (`multiprocessing`, spawn).
  - When a check takes longer than 5 s, that process is killed, and the next check starts a fresh one.
  - The first start (with the SymPy import) isn't counted against the 5 s.
  - **Why not the obvious options:** `signal.alarm` doesn't exist on Windows. A thread with a timeout only stops *waiting*: Python can't kill a thread, so a runaway `simplify` keeps using CPU and blocks later checks.
  - Checks run one at a time, which is fine for a demo.
- **Only the first broken step is passed on to the tutor.** Every verdict is logged.
- **The checker's overall verdict is one of four:**

  | Verdict | Meaning | What the UI says |
  |---|---|---|
  | `all_valid` | Every step was checked and every step is right. | "Every step checks out." |
  | `broken` | At least one step is proven wrong. This verdict wins over any unchecked steps. | The tutor starts. |
  | `unverified` | No step was proven wrong, but at least one step couldn't be checked. | "No errors found, but I couldn't check step k." It never says "correct". |
  | `empty` | Nothing could be checked, e.g. a blank photo. | It says so. It doesn't make up an error. |

## 4. Kinds of error, and how each is decided
Nobody *labels* an error up front. Only a copy error is recognised from the page. Everything else is decided by **what the student does next**, and SymPy checks it.

| Kind | Decided by | Path |
|---|---|---|
| **Copy error** | **SymPy, from the page.** The first broken step is from the question (line 0) to line 1, and the two have the same structure apart from the numbers (e.g. `2x+5=11` copied as `2x+5=17`). | "Compare your first line with the question." No probe. Once fixed, check the whole solution again. |
| **Slip** | **The default for every other break.** It is confirmed when the student fixes the line after only being told where to look. | "Check this line again." If the corrected line passes SymPy, the error is fixed: no probe and no transfer problem. |
| **Resolved after the probe** | The slip check failed. The student saw the counterexample, then **fixed their own line**. | One transfer problem → finish. |
| **Misconception** | After the probe, the student **can't fix the line or defends the wrong answer**. Also when the transfer answer is wrong. | The LLM's 2–3 hypotheses pick the first ladder rung → the rest of the ladder (§5). |

### Why the diagnosis comes from what the student does, not from the LLM
- **One wrong line doesn't tell you the cause.** `7×8 = 54` could be a slip or a gap in the times tables. `(x+3)² = x²+9` could be a real belief or a rushed step. An LLM labelling it from the page would just be guessing, and a wrong guess sends the student down the wrong path from the start.
- **What the student does is evidence, and SymPy can check it.** A student who fixes the line after only being told where to look already knew the maths (a slip). A student who fixes it only after the counterexample had a misconception and learned quickly. A student who still can't, or who argues that 25 = 13 "because 2² + 3²", has shown the misconception themselves. So the core rule holds: the LLM never judges whether the student understood.
- **The counterexample does the work a probe should do.** It sets the student's own expression against a fact they can check themselves (25 ≠ 13). That makes them either repair the line or defend it, and their choice is the diagnosis.
- **The LLM's hypotheses are used only where a wrong guess is cheap.** They choose which way of explaining to try first. If they're wrong, the student uses up one rung of the ladder; their path isn't changed.
- **What we give up:**
  - the hypotheses are never directly tested;
  - a student who fixes a line by lucky guessing is treated as a slip and gets no transfer problem;
  - the slip check comes first, so every misconception student spends one turn on it.

### Why the slip check comes before the probe
- **The slip check is a test in its own right.** The student is told only *which line* to look at, and what they do next sorts them:
  - **Fixes the line with no help** (SymPy accepts it) → a slip. Done: no probe, no transfer problem.
  - **Can't fix it** (still broken, "idk", no maths) → a misconception, so the probe comes next.
  - **Says "it's correct"**, or rewrites the same broken line → they're defending the wrong answer, so straight to the probe.
- **Why the counterexample doesn't come first:** a slip student and a quick-learning misconception student would then both fix the line straight after it. The only difference between them, whether they could fix it *without* the counterexample, would never be seen. The quick learner should get a transfer problem to check the new idea has stuck; the slip student shouldn't.
- **The slip-check message points at the line and gives nothing away.**
  - It is a fixed sentence, not written by the LLM, so a hint can't leak in: "Take another look at line *k*. Is it right? If not, rewrite it."
  - It never names an operation ("the square", "the sign"), never shows a value, and never says what kind of mistake it is. Pointing at the line is the only help.

## 5. The tutor state machine
Every arrow below is taken because of a SymPy check on what the student entered, or because the student ran out of turns.

```
first break is a copy error ──► COPY_CHECK
any other first break      ──► SLIP_RECHECK

COPY_CHECK   ── corrected line valid ──► recheck whole solution
SLIP_RECHECK ── corrected line valid ──► recheck whole solution   (slip: no probe, no transfer)
             └─ still wrong / "idk" / "it's correct" ──► PROBE
PROBE (counterexample on the student's own line)
      ── corrected line valid ──► TRANSFER                        (resolved path)
      ── correct probe values, no fix yet ──► FIX_OWN
      └─ defends the wrong line / wrong values / "idk" ──► MISCONCEPTION
FIX_OWN  ── line valid ──► TRANSFER
         └─ invalid ──► MISCONCEPTION
TRANSFER ── answer correct ──► DONE
         └─ wrong ──► MISCONCEPTION
MISCONCEPTION: LLM gives 2–3 hypotheses → they pick the first rung of the ladder
LADDER: numeric · visual · parallel worked example (start at the chosen one, then the
        others in that order) → retry own problem
        Each rung ends with a check question. Correct → FIX_OWN; wrong → next rung.
After "retry own" fails, or after 8 student turns ──► GIVE_UP: show the correct fix and suggest asking a teacher.
```
- **The probe is built from the checker's counterexample, on the student's own work, not written by the LLM.**
  - **Expressions:** SymPy has already found a value where the two sides differ. The probe asks the student to put that value into both sides. For case 1: "Put x = 2 into (x+3)² and into x²+9. Do you get the same number?" SymPy has worked out the answers (25 and 13).
  - **Equations:** the probe takes a value that solves one line but not the other, and asks the student to put it into both. For case 2: "Does x = 8 make 2x + 5 = 11 true?"
  - **Why:** the probe and its correct answer can't be wrong, because SymPy made them. And the student sees the contradiction in their *own* expression, not in a made-up one.
  - **Cost:** the probe no longer tells the LLM's hypotheses apart. The hypotheses only choose the first ladder rung and how the explanations are worded (see §4 for why).
  - CLAUDE.md step 5 has been updated to match. It used to say "LLM: one discriminating probe question".
- **"Defends the wrong answer" is decided by SymPy too.** The LLM pulls the maths out of the reply. The reply counts as defending when it repeats a line SymPy still finds broken, or when it gives probe values that don't match SymPy's.
- The right answer to a transfer problem is worked out by **SymPy**. The LLM only writes the wording.
- If the LLM can't find any maths in a reply ("idk", off-topic, Hinglish), that counts as **not fixed**: the student takes the failure branch from whatever state they are in. The reply is never interpreted as understanding.

### Implementation details the diagram leaves open
- **When a corrected line counts as fixed:** the new line *k* must follow from the last statement before it (the question, or an earlier line). If line *k* is the very first statement, it's compared with the student's own start of that line.
- **After each resolved error the whole solution is checked again.** Later lines often carry the old error forward (case 2: fixing `2x = 6` leaves `x = 8` wrong). That shows up as a new break, which goes to a new slip check. That's accurate: a student who has just fixed the cause can usually fix the consequence unaided.
- **When the fix is saved:** a fix made after the probe is held back until the transfer problem is answered correctly. Only then does it go into the solution.
- **When a fix or transfer answer fails:** the first time, it starts the misconception path. Once the student is already on the ladder, it moves to the next rung, so the hypotheses aren't asked for twice.
- **The probe for an equation uses one value:**
  - the student's wrong solution, put into the earlier line, to show it doesn't satisfy it;
  - if there's no wrong solution, a root the student lost, to show it does satisfy it.

  It is put into the earlier line if that is a single equation, otherwise into the new line. If neither line is a single equation, the tutor states the two solution sets and asks for the line again.
- **What a probe answer must contain:** the value of every side that needs working out. A side that is already a plain number ("11"), or just the unknown ("x"), needs no work.
- **How a probe reply is read,** in this order:
  1. a valid corrected line → resolved path;
  2. the right values → FIX_OWN;
  3. anything else → misconception.
- **How each rung ends.** Every rung ends with a question SymPy can mark:
  - **numeric:** built entirely by SymPy. For expressions it shows values at new points and asks for one more. For equations it asks "which value makes this line true?".
  - **visual and parallel:** a check problem proposed by the LLM, used only if SymPy can mark answers to it. Otherwise SymPy asks for a substitution at a value the student hasn't seen, a different one on each rung.
  - **retry own:** the fix itself.
- **What counts as a finished answer** (transfer and rung problems):
  - numeric problems need a number;
  - "expand" problems need the expanded form;
  - equations need `x = …` (a bare number is accepted);
  - anything else must not just repeat the problem.
- **Typed maths vs free text.** SymPy's parser would read "idk" as i·d·k, so a reply counts as typed maths only if every word in it is a single letter or a maths function name. Anything else is sent to the LLM once to pull out the maths, and whatever it pulls out is still checked by SymPy.
- **The turn cap:** after the 8th reply, the hand-off replaces whatever the tutor would have said next.
- **A copy error that isn't fixed** keeps showing the question until the student fixes it or hits the turn cap.
- **Every LLM call has a SymPy fallback,** so the tutor still works with no API key or when Gemini fails:

  | If the LLM gives… | the tutor uses… |
  |---|---|
  | no hypotheses | the numeric rung first |
  | no check problem | a substitution question |
  | no transfer problem | the question with every number (except powers) raised by 1, or no transfer if that's impossible |
  | a failed extraction | "no maths found" |

  `python -m app.cli --offline` runs it this way.

## 6. Scope
- **Sessions are kept in memory.** There is no database. A restart loses sessions, which is fine for a demo.
- **Both demo students use case 1** (`(x+3)² = x²+9`). Both students say their line is still right at the slip check, so the demo reaches the probe.
  - **Quick student:** sees 25 ≠ 13, fixes the line, then gets the transfer problem right.
  - **Confused student:** defends x²+9. The hypotheses pick the first rung, and the student goes through the whole ladder to GIVE_UP.
- Every LLM call and every SymPy verdict is written to `logs/run.jsonl`.

## 7. Known limitations we accept
- **An error inside a helper line is never caught there (case 3).** If the student writes `b = 5`, the checker blames the later formula line instead, because helper lines are never verified. The LLM gets the helper lines as context and may still name the right cause, but SymPy won't point to the right line.
- **A wrong equation in a word problem isn't caught (case 8).** The question is prose, so there is no line 0 to compare against. If the algebra after it is right, the checker reports "all valid". The UI says so honestly: "I checked your algebra, not whether your equation matches the question."
- **Copy detection relies on structure.** A miscopy that also reorders terms (`5+2x` for `2x+5`) is treated as an ordinary error, not a copy error.
- **An unreadable line can't be bridged.** The steps on either side of it are unchecked; the checker doesn't skip over it.
- **Only one unknown per line.** Simultaneous equations are out of scope.

## 8. Test cases
- The original 8 test cases are in `TEST_CASES.md`. The extra cases below are there too, under "Added after plan review", numbered 9–13.
- We are adding exactly these extra cases:
  - a miscopied question;
  - `x² = 9 → x = 3` (a lost root);
  - a different correct method (completing the square);
  - a probe reply of "idk" or in Hinglish;
  - a student who stays confused through every rung of the ladder.
- Tests needing only the checker are in `tests/test_checker.py`. The probe-reply and ladder cases belong to the tutor milestone.
