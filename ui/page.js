// Wires the page to the server-side submit() and draws its result.
// Model text is only ever set with textContent, so an answer can never inject markup.
const $ = (selector) => element.querySelector(selector);
const CITATION = /\[([\w\-.]+\.pdf)\s+p\.\s*(\d+)\]/gi; // the format generate.py asks the model for
const DISCLAIMER = "This is not medical advice";
const placeholder = $("#answer").innerHTML;
const retrievalLabel = $("#retrieval-label").textContent;
let gate = props.default_gate;
let retrieval = props.default_retrieval;
let shown = null; // the score label of the run on screen; null while no result is shown

/** Create an element with a class and text. */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** One key per document: the model may cite doc4.pdf as DOC004.pdf, so case and zero-padding are dropped. */
const docKey = (file) => String(file).toLowerCase().replace(/^doc0*(\d+)\.pdf$/, "doc$1");

/** Build a segmented switch from [value, label] pairs; pick(value) runs on every choice. */
function renderSwitch(box, options, current, pick) {
  for (const [value, label] of options) {
    const option = el("button", "mode-option", label);
    option.type = "button";
    option.dataset.value = value;
    option.setAttribute("role", "radio");
    option.setAttribute("aria-checked", String(value === current));
    option.tabIndex = value === current ? 0 : -1;
    option.addEventListener("click", () => {
      pick(value);
      for (const other of box.children) {
        other.setAttribute("aria-checked", String(other === option));
        other.tabIndex = other === option ? 0 : -1;
      }
    });
    box.append(option);
  }
  // A radio group is one Tab stop; the arrow keys move the choice.
  box.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const options = [...box.children];
    const next = options[(options.indexOf(document.activeElement) + step + options.length) % options.length];
    next.focus();
    next.click();
  });
}

/** Without the gate the pipeline always retrieves densely: show Dense and lock the selector until the gate is back. */
function syncRetrieval() {
  const off = gate === "off";
  for (const option of $("#retrievals").children) {
    const shown = option.dataset.value === (off ? "dense" : retrieval);
    option.disabled = off;
    option.setAttribute("aria-checked", String(shown));
    option.tabIndex = shown && !off ? 0 : -1;
  }
  $("#retrieval-label").textContent = off ? `${retrievalLabel} (always Dense without the gate)` : retrievalLabel;
  syncScoreHead();
}

/** The score column names the score of the run on screen, or of the selected method before any run. */
function syncScoreHead() {
  $("#score-head").textContent = shown ?? props.score_labels[gate === "off" ? "dense" : retrieval];
}

/** Show the answer as paragraphs, with each [DOC p.N] citation drawn as a mark. */
function renderAnswer(text) {
  const box = $("#answer");
  box.replaceChildren();
  for (const part of text.split(/\n\s*\n/)) {
    if (!part.trim()) continue;
    const paragraph = el("p", part.startsWith(DISCLAIMER) ? "note" : "");
    let last = 0;
    for (const match of part.matchAll(CITATION)) {
      paragraph.append(part.slice(last, match.index));
      const mark = el("span", "cite", `${match[1]} p.${match[2]}`);
      mark.dataset.key = `${docKey(match[1])}|${match[2]}`;
      paragraph.append(mark);
      last = match.index + match[0].length;
    }
    paragraph.append(part.slice(last));
    box.append(paragraph);
  }
}

/** Fill the Document / Page / Score table: the file name, its page and its score, nothing else. */
function renderSources(sources) {
  const rows = sources.map((s) => {
    const row = el("tr");
    row.dataset.key = `${docKey(s.source)}|${s.page}`;
    const score = el("td", "score num", s.score);
    if (s.exact) score.title = s.exact; // the unrounded value
    row.append(el("td", "doc", s.source), el("td", "page num", s.page), score);
    return row;
  });
  $("#sources").replaceChildren(...rows);
  $("#no-sources").hidden = rows.length > 0;
  $("#source-count").textContent = rows.length ? `${rows.length} passages` : "";
}

/** The dense top-1 similarity (the pipeline's top_score) against the refusal threshold, whatever ranked the sources. */
function renderGate(result) {
  const box = $("#gate");
  const g = result.gate;
  box.hidden = !g || g.score === null || g.tau === null;
  $("#run-note").textContent = g && g.k != null && g.tau !== null ? `Top ${g.k} passages · threshold ${g.tau.toFixed(2)}` : "";
  if (box.hidden) return;
  const verdict = !g.on ? "off" : g.score >= g.tau ? "pass" : "below";
  box.dataset.verdict = verdict;
  box.style.setProperty("--score", `${Math.max(0, Math.min(1, g.score)) * 100}%`);
  box.style.setProperty("--tau", `${g.tau * 100}%`);
  $("#gate-score").textContent = g.score.toFixed(2);
  const tau = g.tau.toFixed(2);
  $("#gate-caption").textContent = {
    pass: `Above the ${tau} threshold`,
    below: `Below the ${tau} threshold, so it refuses`,
    off: `Gate off: the ${tau} threshold is not applied`,
  }[verdict];
}

/** Draw one result from ask(): status always, the rest only when the pipeline returned a result. */
function render(result) {
  for (const node of element.querySelectorAll(".linked")) node.classList.remove("linked"); // its citation is gone
  $("#status").dataset.kind = result.kind;
  $("#status").textContent = result.status;
  const answered = typeof result.answer === "string";
  if (answered) {
    renderAnswer(result.answer);
  } else if (result.kind === "error") {
    const problem = el("div", "problem");
    const retry = el("button", "retry", "Try again");
    retry.type = "button";
    problem.append(el("p", "", "Nothing was retrieved or generated for this question. The reason is in the line above."), retry);
    $("#answer").replaceChildren(problem);
  } else {
    $("#answer").innerHTML = placeholder;
  }
  renderSources(answered ? result.sources : []);
  renderGate(answered ? result : {});
  shown = answered ? result.score_label : null;
  syncScoreHead();
  if (result.model) $("#model").textContent = result.model;
  $("#time").textContent = !answered ? "" : result.seconds === null ? "Time: unavailable" : `Time: ${result.seconds.toFixed(1)} s`;
  const sheet = $("#sheet");
  sheet.dataset.state = answered ? "done" : "idle";
  sheet.classList.remove("enter");
  void sheet.offsetWidth; // restart the fade for every new result
  sheet.classList.add("enter");
}

/** Light the source row that matches the citation under the pointer. */
function linkCitations(event) {
  const target = event.type === "pointerout" ? event.relatedTarget : event.target;
  const key = target?.closest?.(".cite")?.dataset.key;
  for (const row of $("#sources").children) row.classList.toggle("linked", row.dataset.key === key);
}

$("#ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("#question").value;
  const button = $("#ask");
  button.disabled = true;
  $("#sheet").setAttribute("aria-busy", "true");
  $("#status").dataset.kind = "busy";
  $("#status").textContent = "Searching the documents";
  const started = performance.now();
  const tick = () => ($("#elapsed").textContent = `${Math.floor((performance.now() - started) / 1000)} s`);
  tick();
  const ticker = setInterval(tick, 1000);
  let result;
  try {
    result = await server.submit(question, gate, gate === "off" ? "dense" : retrieval);
  } catch (error) {
    result = { kind: "error", status: `Error: ${error?.message || error}` };
  }
  clearInterval(ticker);
  $("#elapsed").textContent = "";
  button.disabled = false;
  $("#sheet").removeAttribute("aria-busy");
  render(result);
});

$("#answer").addEventListener("click", (event) => {
  const example = event.target.closest?.(".example");
  if (example) $("#question").value = example.textContent;
  if (example || event.target.closest?.(".retry")) $("#ask-form").requestSubmit();
});
$("#answer").addEventListener("pointerover", linkCitations);
$("#answer").addEventListener("pointerout", linkCitations);
renderSwitch($("#gates"), props.gates, gate, (value) => {
  gate = value;
  syncRetrieval();
});
renderSwitch($("#retrievals"), props.retrievals, retrieval, (value) => {
  retrieval = value;
  syncScoreHead();
});
$("#model").textContent = props.model;
syncScoreHead();
