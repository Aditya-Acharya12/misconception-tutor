"use strict";

const $ = (id) => document.getElementById(id);
const screens = ["upload", "confirm", "chat"];
const state = { question: null, lines: [], session: null, mode: "photo", photoUrl: null };
let lastInput = null;

function show(name) {
  for (const s of screens) $(`screen-${s}`).hidden = s !== name;
  window.scrollTo(0, 0);
}

function setError(el, msg) {
  el.textContent = msg || "";
  el.hidden = !msg;
}

async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) throw new Error((body && body.detail) || `Something went wrong (${res.status}).`);
  return body;
}

function busy(button, label) {
  button.disabled = true;
  button.dataset.label = button.textContent;
  button.innerHTML = `<span class="spinner"></span>${label}`;
}

function idle(button) {
  button.disabled = false;
  button.textContent = button.dataset.label || button.textContent;
}

// ---------------------------------------------------------------- symbol keys
document.addEventListener("focusin", (e) => {
  if (e.target.classList && e.target.classList.contains("maths-input")) lastInput = e.target;
});

function insertAtCursor(input, text) {
  const start = input.selectionStart ?? input.value.length;
  const end = input.selectionEnd ?? input.value.length;
  input.value = input.value.slice(0, start) + text + input.value.slice(end);
  input.focus();
  input.setSelectionRange(start + text.length, start + text.length);
  input.dispatchEvent(new Event("input"));
}

document.addEventListener("click", (e) => {
  const key = e.target.closest("[data-insert]");
  if (key) {
    e.preventDefault();
    const target = key.closest(".composer") ? $("reply") : lastInput;
    if (target && !target.disabled) insertAtCursor(target, key.dataset.insert);
  }
  const quick = e.target.closest("[data-reply]");
  if (quick) {
    e.preventDefault();
    sendReply(quick.dataset.reply);
  }
});

// ---------------------------------------------------------------- 1. upload
$("photo").addEventListener("change", () => {
  const file = $("photo").files[0];
  setError($("upload-error"), "");
  if (!file) return;
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.photoUrl = URL.createObjectURL(file);
  $("preview").src = state.photoUrl;
  $("preview").hidden = false;
  $("drop-empty").hidden = true;
  $("read-btn").disabled = false;
});

$("read-btn").addEventListener("click", async () => {
  const file = $("photo").files[0];
  if (!file) return;
  const form = new FormData();
  form.append("photo", file);
  busy($("read-btn"), "Reading your photo…");
  try {
    const data = await api("/api/transcribe", { method: "POST", body: form });
    openConfirm("photo", data.question, data.lines);
  } catch (err) {
    setError($("upload-error"), err.message);
  } finally {
    idle($("read-btn"));
  }
});

$("type-btn").addEventListener("click", () => {
  openConfirm("typed", { text: "", sympy_expr: "", review_reasons: [] },
    [{ text: "", kind: "auto", review_reasons: [] }, { text: "", kind: "auto", review_reasons: [] }]);
});

// ---------------------------------------------------------------- lightbox
function openLightbox(src) {
  if (!src) return;
  $("lightbox-img").src = src;
  $("lightbox").hidden = false;
  $("lightbox-close").focus();
}
function closeLightbox() { $("lightbox").hidden = true; }
for (const id of ["confirm-photo", "chat-photo"]) {
  $(id).addEventListener("click", () => openLightbox($(id).getAttribute("src")));
}
$("lightbox").addEventListener("click", closeLightbox);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("lightbox").hidden) closeLightbox();
});

// ---------------------------------------------------------------- keyboard on the confirm screen
const wide = () => window.matchMedia("(min-width: 900px)").matches;

$("screen-confirm").addEventListener("keydown", (e) => {
  if (e.key !== "Enter") return;
  if (e.ctrlKey || e.metaKey) {                      // Ctrl+Enter: "Check my working"
    e.preventDefault();
    $("start-btn").click();
    return;
  }
  const inputs = [...$("lines").querySelectorAll("input")];
  const i = inputs.indexOf(e.target);
  if (i === -1 || !wide()) return;
  e.preventDefault();
  if (i === inputs.length - 1) $("add-line").click();   // Enter in the last line adds a line
  else inputs[i + 1].focus();
});

// ---------------------------------------------------------------- photo beside the work (wide screens)
function setPhoto(screen, url) {
  const img = $(`${screen}-photo`);
  if (url) img.src = url; else img.removeAttribute("src");
  img.hidden = !url;
  $(`${screen}-split`).classList.toggle("no-photo", !url);
}

// ---------------------------------------------------------------- 2. confirm / edit
function openConfirm(mode, question, lines) {
  state.mode = mode;
  state.question = question;
  state.lines = lines.map((l) => ({ ...l }));
  const typed = mode === "typed";
  setPhoto("confirm", typed ? null : state.photoUrl);
  $("confirm-title").textContent = typed ? "Type your working" : "Is this what you wrote?";
  $("confirm-lead").textContent = typed
    ? "Write each line the way you wrote it on paper, mistakes and all."
    : "Fix anything I misread. Don't fix your own mistakes: I need your working exactly as you wrote it.";
  $("q-text").textContent = question.text || "";
  $("q-text").hidden = typed || !question.text;
  $("q-maths").value = question.sympy_expr || "";
  showFlag($("q-flag"), question.review_reasons);
  $("q-maths").classList.toggle("flagged-input", !!(question.review_reasons || []).length);
  setError($("confirm-error"), "");
  renderLines();
  show("confirm");
}

const FLAG_TEXT = {
  "handwriting unclear": "I wasn't sure about the handwriting here. Please check this line.",
  "can't be read as maths": "I can't read this as maths. Please fix it, or delete the line.",
};

function showFlag(el, reasons) {
  const msg = (reasons || []).map((r) => FLAG_TEXT[r] || r).join(" ");
  el.textContent = msg;
  el.hidden = !msg;
}

function renderLines() {
  const ol = $("lines");
  ol.innerHTML = "";
  state.lines.forEach((line, i) => {
    const li = document.createElement("li");
    const flagged = (line.review_reasons || []).length > 0;
    li.className = (flagged ? "flagged " : "") + (line.kind === "text" ? "note" : "");

    const input = document.createElement("input");
    input.className = "maths-input";
    input.value = line.text;
    input.spellcheck = false;
    input.autocomplete = "off";
    input.placeholder = line.kind === "text" ? "A note (not checked)" : "e.g. x² + 6x + 9";
    input.setAttribute("aria-label", `Line ${i + 1}`);
    input.addEventListener("input", () => { line.text = input.value; });

    const remove = document.createElement("button");
    remove.className = "remove";
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Delete line ${i + 1}`);
    remove.addEventListener("click", () => { state.lines.splice(i, 1); renderLines(); });

    li.append(input, remove);
    if (flagged) {
      const note = document.createElement("p");
      note.className = "flag-note";
      showFlag(note, line.review_reasons);
      li.append(note);
    }
    ol.append(li);
  });
}

$("add-line").addEventListener("click", () => {
  state.lines.push({ text: "", kind: "auto", review_reasons: [] });
  renderLines();
  const inputs = $("lines").querySelectorAll("input");
  inputs[inputs.length - 1].focus();
});

$("back-btn").addEventListener("click", () => show("upload"));

function working() {
  return {
    question: { text: state.mode === "photo" ? state.question.text : "", sympy_expr: $("q-maths").value, kind: null },
    lines: state.lines.filter((l) => l.text.trim()).map((l) => ({ text: l.text, kind: l.kind || "auto" })),
  };
}

$("start-btn").addEventListener("click", async () => {
  setError($("confirm-error"), "");
  state.lines = state.lines.filter((l) => l.text.trim());
  if (!state.lines.length) {
    state.lines.push({ text: "", kind: "auto", review_reasons: [] });
    renderLines();
    setError($("confirm-error"), "Add at least one line of working.");
    return;
  }
  busy($("start-btn"), "Checking…");
  try {
    const body = JSON.stringify(working());
    const headers = { "Content-Type": "application/json" };
    const check = await api("/api/check-lines", { method: "POST", headers, body });
    state.lines.forEach((l, i) => { l.review_reasons = check.line_reasons[i] || []; });
    state.question.review_reasons = check.question_reasons;
    showFlag($("q-flag"), check.question_reasons);
    renderLines();
    const bad = check.line_reasons.map((r, i) => (r.length ? i + 1 : 0)).filter(Boolean);
    if (bad.length || check.question_reasons.length) {
      const where = bad.length ? `line${bad.length > 1 ? "s" : ""} ${bad.join(", ")}` : "the question";
      setError($("confirm-error"), `I still can't read ${where} as maths. Fix it or delete it, then try again.`);
      return;
    }
    const view = await api("/api/start", { method: "POST", headers, body });
    openChat(view);
  } catch (err) {
    setError($("confirm-error"), err.message);
  } finally {
    idle($("start-btn"));
  }
});

// ---------------------------------------------------------------- 3. chat
function openChat(view) {
  state.session = view.session_id;
  $("chat").innerHTML = "";
  $("outcome").hidden = true;
  $("composer").hidden = false;
  setPhoto("chat", state.mode === "photo" ? state.photoUrl : null);
  show("chat");
  render(view);
}

const SUPER = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };

function maths(el, latex, text) {
  // KaTeX from the CDN when it loaded; otherwise the plain text (x², ×) the server sent.
  if (latex && window.katex) {
    try { window.katex.render(latex, el, { throwOnError: true }); return; } catch { /* fall back */ }
  }
  el.textContent = text;
}

function renderWorking(view) {
  const q = (view.question || "").replace(/\^(\d+)/g, (_, d) => [...d].map((c) => SUPER[c]).join(""));
  $("w-question").textContent = view.question ? `Question: ${q}` : "Word problem";
  const ol = $("w-lines");
  ol.innerHTML = "";
  view.lines.forEach((text, i) => {
    const li = document.createElement("li");
    maths(li, (view.lines_latex || [])[i], text || "—");
    if (view.current_line === i + 1) li.className = "current";
    ol.append(li);
  });
  $("word-note").hidden = !view.word_problem;
}

function bubble(text, who) {
  const div = document.createElement("div");
  div.className = `bubble ${who}`;
  if (who === "tutor" && /^\s{2}\S/.test(text)) div.classList.add("row");   // a table row from the numeric rung
  div.textContent = text.trim();
  return div;
}

function render(view) {
  renderWorking(view);
  renderProgress(view);
  renderThinking(view.thinking);
  const turn = document.createElement("div");
  turn.className = "turn";
  for (const m of view.messages) turn.append(bubble(m, "tutor"));
  if (view.widget && view.widget.type === "area_model") turn.append(areaModel(view.widget));
  $("chat").append(turn);

  if (view.finished) {
    $("composer").hidden = true;
    showOutcome(view);
  } else {
    $("reply").focus({ preventScroll: true });
  }
  turn.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- progress strip (wide screens)
const STEPS = ["check", "test", "fix", "practice", "done"];

function renderProgress(view) {
  const p = view.progress;
  if (!p) return;
  const at = STEPS.indexOf(p.step);
  for (const li of $("progress").children) {
    const i = STEPS.indexOf(li.dataset.step);
    li.className = i < at ? "passed" : i === at ? "current" : "";
    if (li.dataset.step === "done") {
      li.textContent = p.gave_up ? "Ask your teacher" : "Done";
      if (i === at && p.gave_up) li.classList.add("stopped");
    }
  }
  const rungs = $("rungs");
  rungs.hidden = !p.ladder;
  rungs.innerHTML = "";
  (p.ladder || []).forEach((label, i) => {
    const li = document.createElement("li");
    li.textContent = label;
    const reached = p.rung == null ? p.ladder.length : p.rung;   // finished: every rung was used
    li.className = i < reached ? "passed" : i === p.rung ? "current" : "";
    rungs.append(li);
  });
}

// ---------------------------------------------------------------- "Show how I'm thinking" (wide screens)
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

function section(body, title, items, empty) {
  body.append(el("h3", title));
  if (!items.length) { body.append(el("p", empty, "muted")); return; }
  const ul = el("ul");
  items.forEach((item) => ul.append(item));
  body.append(ul);
}

function renderThinking(th) {
  const body = $("thinking-body");
  body.innerHTML = "";
  if (!th) return;

  section(body, `Checker: ${th.status || "—"}`, th.steps.map((st) => {
    const li = el("li");
    li.append(el("span", st.status, `tag ${st.status}`),
      el("span", `${st.from} → ${st.to}: ${st.src} → ${st.dst}${st.detail ? ` (${st.detail})` : ""}`));
    return li;
  }), "No steps to compare.");

  const cx = th.counterexample;
  const cxItems = [];
  if (cx) {
    cxItems.push(el("li", `Broken step: ${cx.step}`));
    cxItems.push(el("li", `Evidence: ${cx.detail}`));
    if (cx.probe) {
      cxItems.push(el("li", `Probe: put ${cx.probe.substitute || "the numbers"} into ${cx.probe.sides.join(" and ")}` +
        ` → ${cx.probe.values.join(" and ")}`));
    }
  }
  section(body, "Counterexample", cxItems, "None: no broken step right now.");

  body.append(el("h3", "Kind of error"));
  body.append(el("p", th.error_type || "none", th.error_type ? "" : "muted"));
  if (th.resolutions.length) body.append(el("p", `Resolved so far: ${th.resolutions.join(", ")}`, "muted"));

  section(body, "Hypotheses (from the LLM)", th.hypotheses.map((h) =>
    el("li", `${h.misconception} → start with: ${h.first_rung}`)),
    th.hypotheses_note || "Not asked for: they're only used on the misconception path.");

  section(body, "Why each step happened", th.transitions.map((t) => {
    const li = el("li");
    const said = t.reply == null ? "start" : `you said “${t.reply}”`;
    li.append(el("span", `${said}: ${t.from || "—"} → ${t.to}. `, "muted"), el("span", t.reason));
    return li;
  }), "Nothing yet.");
}

const OUTCOMES = {
  all_valid: ["Every step checks out", "I checked each line against the one before it, and I didn't find a mistake.", ""],
  fixed: ["You fixed it", "You found the mistake and corrected it yourself.", ""],
  unverified: ["No mistakes found, but I couldn't check every step",
    "Some lines were too hard for me to check, so I can't tell you it's all right. Ask your teacher to look at those lines.", "amber"],
  empty: ["Nothing I could check", "I couldn't find any maths in your working. Try another photo, or type your working in.", "grey"],
  gave_up: ["Let's ask your teacher", "This one is worth going over together. Show them your working and this chat.", "amber"],
};

function showOutcome(view) {
  const [title, body, tone] = OUTCOMES[view.outcome] || ["Finished", "", "grey"];
  $("outcome-title").textContent = title;
  let text = body;
  if (view.word_problem && (view.outcome === "all_valid" || view.outcome === "fixed")) {
    text += " I checked your algebra, not whether your equation matches the question.";
  }
  $("outcome-body").textContent = text;
  $("outcome").className = `outcome ${tone}`;
  $("outcome").hidden = false;
}

$("again-btn").addEventListener("click", () => {
  $("photo").value = "";
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.photoUrl = null;
  $("preview").hidden = true;
  $("drop-empty").hidden = false;
  $("read-btn").disabled = true;
  show("upload");
});

// ---------------------------------------------------------------- area model (SVG)
const SVG = "http://www.w3.org/2000/svg";

function svgEl(name, attrs, text) {
  const el = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}

function areaModel(w) {
  const size = 300, m = 30, A = 160, B = 96;   // the a side is drawn larger than the b side
  const card = document.createElement("div");
  card.className = "area";
  const fig = document.createElement("div");
  fig.className = "area-figure";
  const svg = svgEl("svg", { viewBox: `0 0 ${size} ${size}`, role: "img",
    "aria-label": `A square with sides ${w.side_a} and ${w.side_b}, split into four pieces` });

  const cells = [
    { x: m, y: m, w: A, h: A, label: w.cells[0][0], fill: "#e3efeb" },
    { x: m + A, y: m, w: B, h: A, label: w.cells[0][1], fill: "#fff3d1" },
    { x: m, y: m + A, w: A, h: B, label: w.cells[1][0], fill: "#fff3d1" },
    { x: m + A, y: m + A, w: B, h: B, label: w.cells[1][1], fill: "#e3efeb" },
  ];
  const font = getComputedStyle(document.body).fontFamily;
  const style = { "font-family": font, "text-anchor": "middle", "dominant-baseline": "central" };
  // side labels
  svg.append(svgEl("text", { ...style, x: m + A / 2, y: m / 2, "font-size": 17, fill: "#646a73" }, w.side_a));
  svg.append(svgEl("text", { ...style, x: m + A + B / 2, y: m / 2, "font-size": 17, fill: "#646a73" }, w.side_b));
  svg.append(svgEl("text", { ...style, x: m / 2, y: m + A / 2, "font-size": 17, fill: "#646a73" }, w.side_a));
  svg.append(svgEl("text", { ...style, x: m / 2, y: m + A + B / 2, "font-size": 17, fill: "#646a73" }, w.side_b));

  const inputs = [];
  for (const c of cells) {
    svg.append(svgEl("rect", { x: c.x, y: c.y, width: c.w, height: c.h, fill: c.fill, stroke: "#1f5f53", "stroke-width": 2 }));
    const cx = c.x + c.w / 2, cy = c.y + c.h / 2;
    if (c.label === "?") {
      const input = document.createElement("input");
      input.className = "maths-input";
      input.placeholder = "?";
      input.spellcheck = false;
      input.autocomplete = "off";
      input.setAttribute("aria-label", "Missing piece");
      input.style.left = `${(cx / size) * 100}%`;
      input.style.top = `${(cy / size) * 100}%`;
      inputs.push(input);
    } else {
      svg.append(svgEl("text", { ...style, x: cx, y: cy, "font-size": 22, fill: "#1f2328" }, c.label));
    }
  }
  fig.append(svg, ...inputs);

  const check = document.createElement("button");
  check.className = "primary";
  check.type = "button";
  check.textContent = "Check the pieces";
  check.addEventListener("click", () => {
    const values = inputs.map((i) => i.value.trim());
    const empty = inputs.find((i) => !i.value.trim());
    if (empty) { empty.focus(); return; }
    inputs.forEach((i) => { i.disabled = true; });
    check.disabled = true;
    sendReply(values.join(" and "));
  });
  inputs.forEach((input, i) => input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); (inputs[i + 1] || check).focus(); }
  }));
  card.append(fig, check);
  return card;
}

// ---------------------------------------------------------------- replies
async function sendReply(text) {
  text = (text || "").trim();
  if (!text || !state.session) return;
  const turn = document.createElement("div");
  turn.className = "turn";
  turn.append(bubble(text, "student"));
  const typing = document.createElement("div");
  typing.className = "typing";
  typing.textContent = "Checking…";
  turn.append(typing);
  $("chat").append(turn);
  $("send-btn").disabled = true;
  try {
    const view = await api("/api/reply", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.session, text }),
    });
    typing.remove();
    render(view);
  } catch (err) {
    typing.textContent = err.message;
    typing.style.color = "#b3261e";
  } finally {
    $("send-btn").disabled = false;
  }
}

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("reply").value;
  $("reply").value = "";
  sendReply(text);
});
