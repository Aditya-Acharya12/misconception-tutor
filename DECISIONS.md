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
- **Every Gemini call uses minimal thinking, one attempt, and a deadline** (§9). The shared settings are in `app/gemini.py`.
- **Each task has its own model** (§10): transcription uses `gemini-3.5-flash` and the tutor uses `gemini-3.5-flash-lite`. `GEMINI_TRANSCRIBE_MODEL` and `GEMINI_TUTOR_MODEL` change each one; `GEMINI_MODEL` changes both.
- **Transcriptions are cached** by the photo's SHA-256 (plus the model and the prompt version) in `cache/transcriptions/`, which is gitignored. Running the same photo again makes no API call, and the cache hit is logged. Only Gemini's response is stored, never the photo.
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
- **After each resolved error the whole solution is checked again.** Later lines often carry the old error forward (case 2: fixing `2x = 6` leaves `x = 8` wrong). That shows up as a new break, which goes to a new slip check. That's accurate: a student who has just fixed the cause can usually fix the consequence unaided. **Exception (§9):** if the accepted rewrite is already the correct final answer to the question, the session ends there, and the carried line isn't checked.
- **When the fix is saved:** a fix made after the probe is held back until the transfer problem is answered correctly. Only then does it go into the solution.
- **When a fix or transfer answer fails:** the first time, it starts the misconception path. Once the student is already on the ladder, it moves to the next rung, so the hypotheses aren't asked for twice.
- **The probe for an equation uses one value:**
  - the student's wrong solution, put into the earlier line, to show it doesn't satisfy it;
  - if there's no wrong solution, a root the student lost, to show it does satisfy it.

  It is put into the earlier line if that is a single equation, otherwise into the new line. If neither line is a single equation, the tutor states the two solution sets and asks for the line again.
- **What a probe answer must contain:** the value of every side that needs working out. A side that is already a plain number ("11"), or just the unknown ("x"), needs no work.
- **How a probe reply is read,** in this order:
  1. a valid corrected line → resolved path;
  2. the right values → FIX_OWN. If the reply also repeats the wrong step ("25 and 13 but x² + 9 is still right"), the tutor states the contradiction instead of opening with "Right:" (§9);
  3. anything else → misconception.
- **How each rung ends.** Every rung ends with a question SymPy can mark:
  - **numeric:** built entirely by SymPy. For expressions it shows values at new points and asks for one more. For equations it asks "which value makes this line true?".
  - **visual:** no LLM (§9). For (a + b)² and (a − b)², the student fills in the two missing pieces of an area model, and SymPy checks them. For anything else: one short sentence, then a SymPy substitution question.
  - **parallel:** a check problem proposed by the LLM, used only if SymPy can mark answers to it and the student hasn't seen it before. Otherwise a new SymPy-built problem; otherwise a substitution at a value the student hasn't seen.
  - **retry own:** the fix itself.
- **What counts as a finished answer** (transfer and rung problems):
  - numeric problems need a number;
  - "expand" problems need the expanded form;
  - equations need `x = …` (a bare number is accepted);
  - anything else must not just repeat the problem.
- **Reading a reply (changed in §9).** SymPy reads the reply first: it is split on "and", "but" and commas, and each run of maths-looking words is kept ("x² + 9 is correct" → `x² + 9`). SymPy's parser would read "idk" as i·d·k, so a word counts as maths only if it is a single letter or a maths function name. The LLM is called only when the maths is said in words ("square", "plus", "barabar"…), and whatever it pulls out is still checked by SymPy.
- **The turn cap:** after the 8th reply, the hand-off replaces whatever the tutor would have said next.
- **A copy error that isn't fixed** keeps showing the question until the student fixes it or hits the turn cap.
- **Every LLM call has a SymPy fallback,** so the tutor still works with no API key or when Gemini fails:

  | If the LLM gives… | the tutor uses… |
  |---|---|
  | no hypotheses | the numeric rung first |
  | no check problem, or one already seen | a new SymPy-built problem, else a substitution question |
  | no transfer problem, or one already seen | the question with every number (except powers) raised by 1, then 2, 3… until it's a problem the student hasn't seen; no transfer if that's impossible |
  | a parallel explanation that breaks the rules (§9) | a SymPy-built worked example using the identity, for (a ± b)²; else no explanation |
  | a failed extraction | whatever SymPy read itself, often "no maths found" |
  | no answer within 15 s | the same fallbacks |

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
- **The area model only covers (a + b)² and (a − b)².** Any other error gets a one-sentence "visual" rung (a balance for equations, "both sides should agree at every value" for expressions) and a SymPy question. Fractions (case 4) get no picture.
- **Numbers spelled out in words** ("nine", "teen") are only read when the reply also has a spoken maths word that sends it to the LLM.

## 8. Test cases
- The original 8 test cases are in `TEST_CASES.md`. The extra cases below are there too, under "Added after plan review", numbered 9–13.
- We are adding exactly these extra cases:
  - a miscopied question;
  - `x² = 9 → x = 3` (a lost root);
  - a different correct method (completing the square);
  - a probe reply of "idk" or in Hinglish;
  - a student who stays confused through every rung of the ladder.
- Tests needing only the checker are in `tests/test_checker.py`. The probe-reply and ladder cases belong to the tutor milestone.

## 9. Changes after the first real-model run (17 Dec 2026)
Case 1 was run end to end with `gemini-3.5-flash`, as a quick student and as a confused one. These are the problems that run showed, and what was changed for each.

1. **Gemini was far too slow** (30–98 s a call, two 503 "high demand" errors). Four changes:
   - **Minimal thinking and one attempt** on every call (`app/gemini.py`).
     - A test after the change still took 40 s for a one-line extraction, so most of the delay is Gemini's load, not thinking.
     - The free tier allows 20 requests a day per model (`gemini-3.5-flash`), so a long session can also run out of quota. A 429 is handled like any other failure.
   - **A 15 s deadline on every tutor call.** Two limits enforce it:
     - the HTTP timeout;
     - the call runs in a daemon thread that is abandoned at the deadline, because an HTTP timeout doesn't bound a slow response.

     A missed deadline uses the existing SymPy fallbacks (§5 table).
   - **Transcription keeps a 60 s deadline,** an exception to the 15 s rule (accepted on 17 Dec 2026, like the other deviations in this section). It has no fallback: a timeout means the student can't start at all, and the first real transcriptions took 29–71 s.
   - **SymPy reads replies first** (§5 "Reading a reply"). The LLM is called only for maths said in words. "idk", "25 and 13" and "x² + 9 is correct" no longer go to Gemini.
   - **Background generation.** As soon as a break goes to the slip check, the hypotheses, the parallel-rung explanation and the transfer problem are requested in the background, while the student is still answering. A turn that needs one waits at most 16 s for it, then uses the fallback.
     - **Cost:** three LLM calls per break even when the student fixes it unaided.
     - **Timing:** this starts once the transcription has been confirmed and checked, not right after transcription, because the break isn't known until the student has confirmed the lines.
2. **The visual rung gave the answer away.** Gemini split the student's own (x + 3)² into x², 9 and "two 3x rectangles", and then added a worked example. The visual rung now has **no LLM**.
   - For (a + b)² and (a − b)², SymPy builds an area model using the student's own a and b, with the two middle pieces as "?":
     - the tutor sends it as structured data (`session.widget`), for the UI to draw as SVG; the CLI prints it as a text grid;
     - the student types the missing pieces, and SymPy checks them. Each piece must equal ab, or one answer 2ab is accepted for both together;
     - typing the whole corrected line also counts.
   - For any other error, see §7.
3. **The parallel rung was too long and used "FOIL".** The prompt now asks for at most 80 words (first 60; raised to 80 after a good 63-word explanation was rejected in the first browser-path run), no "FOIL", and the identity (a + b)² = a² + 2ab + b² for squares. The code enforces this:
   - an explanation over 80 words, containing "FOIL", or (for a square) without 2ab is rejected and logged as `llm_output_rejected`;
   - it is replaced with a SymPy-built worked example of the identity on a square the student hasn't seen.
4. **Practice problems repeated** ((y + 5)² then (x + 5)², or the transfer problem again).
   - Every problem shown is recorded by a SymPy key that ignores which letter is used:
     - the question;
     - the transfer;
     - each rung's check problem;
     - each worked example.
   - An LLM problem whose key has been used is replaced with a new SymPy-built one.
5. **Powers are shown as x²** in every tutor message, the area model and the CLI. Internally, and in prompts and logs, they are still `^`/`**`.
6. **A defended answer opened with "Right:".** When the probe values are right but the reply also repeats the wrong step, the tutor now acknowledges the numbers and states the contradiction. For example: "You worked out (x + 3)² = 25 and x² + 3² = 13. If line 1 were right, those two numbers would be the same. They aren't, so (x + 3)² can't be equal to x² + 9."
   - Whether the reply repeats the wrong step is decided by SymPy (`restates_error`).
   - **The route is unchanged** (FIX_OWN): the student gets one more chance to rewrite, and a failed rewrite goes to the misconception path. Accepted on 17 Dec 2026, and CLAUDE.md step 5 was updated to match.
7. **The quick student got an extra slip check.** The student wrote the chain over two lines (`(x+3)² = x² + 3²` / `= x² + 9`). Fixing line 1 left line 2 as a carried error. Now, if the accepted rewrite is already a correct final answer to the question (checked by SymPy's `check_answer`), the session ends there.

## 10. Which model for which task (17 Dec 2026)
**Rule:** if `gemini-3.5-flash-lite` keeps every mistake on all 11 photos, it becomes the default for both tasks. If it doesn't, transcription uses `gemini-3.5-flash` and the tutor uses flash-lite.

**Result:** flash-lite silently corrected two photos, so the defaults are now:
- **transcription:** `gemini-3.5-flash`;
- **tutor:** `gemini-3.5-flash-lite`.

**Evidence:** all 11 photos were transcribed with flash-lite. Each took 2.4–5.2 s, and none of the lines were flagged.

| Case | Kept the mistake? | Checker | As expected? |
|---|---|---|---|
| 1 (x+3)² = x² + 9 | yes | broken in line 1, at x = 2: 25 vs 13 | yes |
| 2 sign not flipped | yes | broken from the question to line 1: {3} became {8} | yes |
| 3 quadratic formula | **no**: the student's `(b ± √D)/2a` became `(−b + √D)/(2a)`, and two lines were merged into one | unverified | no (see below) |
| 4 1/2 + 1/3 = 2/5 | yes | broken in line 1: 5/6 vs 2/5 | yes |
| 5 7 × 8 = 54 | yes | broken from line 1 to line 2: {56} became {54} | yes |
| 6 correct | n/a (no mistake) | all valid | yes |
| 7 messy case 1 | yes | broken in line 1 | yes |
| 8 word problem | yes | all valid (the known false negative, §7) | yes |
| 9 miscopied question | **no**: the student's `3x − 4 = 17` became `3x − 4 = 11` (`2x = 21` is what the photo shows, so that line was read correctly) | broken from line 1 to line 2, not a copy error | no |
| 10 x² = 9 → x = 3 | yes | broken from the question to line 1: {−3, 3} became {3} | yes |
| 11 completing the square | n/a (no mistake) | all valid | yes |

**Case 3 isn't only a transcription problem.** Even with a faithful transcription, the formula line `x = (b ± √D)/2a` has several unknowns, so it can't be checked. Its unknowns (a, b, D) are only defined in helper lines, which are never verified. An unreadable step can't be bridged (§7), so the break between the question's solutions {2, 3} and the student's {−2, −3} is reported as unverified, not as broken. This is the case-3 limitation in §7, made worse because Gemini merged the formula line with `x = (−5 ± 1)/2`.

**Rerun on `gemini-3.5-flash` (17 Dec 2026, after the quota reset):**
- **Case 9: flash also hides the miscopy, from the other side.** The photo's question says `3x − 4 = 11` and the student's first line says `= 17`. Flash read the question as `3x − 4 = 17`, so the question and line 1 match. It read the student's lines faithfully (`3x − 4 = 17`, `2x = 21`, `x = 7`). The checker says "broken from line 1 to line 2" ({7} became {21/2}), so it finds the student's later slip but not the copy error. No line was flagged (confidence 0.98–0.99). It took 43.5 s.
- **Case 3: still unknown.** Google returned 503 (model overloaded) twice and 504 (deadline exceeded) twice across four tries on 17 Dec; none of these were quota errors. We stopped retrying, so it's still untested on flash. Even a faithful transcription would leave case 3 unverified (see above).
- **What this means:** neither model reliably keeps a mismatch *between* the question and the student's first line. Each one makes the two agree, choosing different sides. Flash is still the better transcriber here because it kept the student's own working as written, but the copy-error path (§5) can only fire if the student notices the misread question on the confirm screen. This is a known limitation, and the defaults are unchanged.

## 11. The web page (17 Dec 2026)
- **One mobile-width page** (`static/`, plain HTML/CSS/JS) served by FastAPI (`python -m app.server`, then open http://127.0.0.1:8000). It has three screens:
  1. **Upload:** a photo, or "Type your working instead".
  2. **Confirm/edit:**
     - every line is editable, and lines can be added or deleted;
     - lines Gemini flagged are highlighted, with the reason;
     - the page asks the student to fix misreadings but **not their own mistakes**;
     - before starting, SymPy checks again that each line can be read as maths. Lines it can't read are highlighted, and the tutor won't start until they're fixed or deleted.
  3. **Chat:** the numbered working stays visible at the top, with the line being discussed highlighted, since the tutor refers to lines by number.
- **The API:**
  - `/api/transcribe` (photo → lines);
  - `/api/check-lines` (SymPy readability check);
  - `/api/start` and `/api/reply` (tutor turns).

  Powers are shown as x² everywhere. Students can type x², √, × and −, and the server converts them back for SymPy.
- **The area model** comes from `session.widget` and is drawn as SVG, with an input box over each "?" piece. "Check the pieces" sends both values as one reply ("3x and 3x"), which SymPy checks.
- **The four checker outcomes each have their own wording:**

  | Outcome | Wording |
  |---|---|
  | all valid | "Every step checks out" |
  | broken | the tutor chat; it ends as **"You fixed it"** or **"Let's ask your teacher"** |
  | unverified | "No mistakes found, but I couldn't check every step" (it never says correct) |
  | empty | "Nothing I could check" |

- **Word problems** show "I checked your algebra, not whether your equation matches the question" under the working for the whole chat, and again at the end.
- **Layout:**
  - **Phones:** one column.
  - **Screens 900 px or wider:** two columns.
    - On the confirm screen, the photo sits beside the editable lines, so the student can compare.
    - In the chat, the photo and "Your working" stay fixed on the left and the chat is on the right.
    - Typed working has no photo, so its confirm screen stays a single column.
  - One font family (the system sans-serif) is used for text, inputs and the area model.
- **KaTeX** (from the jsDelivr CDN) typesets the question and the working lines in the chat.
  - The server sends LaTeX built by SymPy without simplifying (`to_latex`), so terms stay in the student's order and 19.5 doesn't become 39/2.
  - A line it can't convert (a ± inside brackets, such as `(−5 ± 1)/2`), or KaTeX failing to load, falls back to the plain text.
  - Chat messages and the confirm screen's inputs stay plain text, using x² notation.
- **Wide screens only (900 px and up; phones unchanged):**
  - **Photo column:** the photo fills the column height and stays fixed while the page scrolls; clicking it opens it full size.
  - **Sizing:** the base font is 17.5 px, KaTeX is set larger, and the page is at most 1200 px wide.
  - **Area model:** drawn larger.
  - **Keyboard:** on the confirm screen, Enter moves to the next line and adds a new line at the end, and Ctrl+Enter runs "Check my working".
  - **Progress strip:** Check line → Test with numbers → Fix → Practice → Done ("Ask your teacher" after a hand-off). On the misconception path it also shows the rungs.
  - **A collapsed "Show how I'm thinking" panel** shows:
    - the checker's verdict for every step, and the counterexample with its probe;
    - the kind of error;
    - the LLM's hypotheses, or a note that the call failed and Numbers came first;
    - why each state change happened.

  The panel is built only from the session and from the server's own record of each turn's state change; it makes no LLM calls. The reasons are fixed sentences, one for each pair of states (`_reason` in `app/server.py`). The tutor's logic is unchanged.
