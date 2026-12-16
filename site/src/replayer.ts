// Turn replayer: recorded episodes from results/replay_*.json and traces/replay-*.jsonl.
type Span = [string, number | null, number | null];
interface Turn {
  turn: number; status: string; marks: Record<string, number>; spans: Span[];
  heard: string | null; reply: number | null; over: string[]; score: number | null; wait: number | null;
}
interface Episode { file: string; audio_s: number | null; policies: Record<string, { premature: number; turns: Turn[] }> }
interface Data {
  src: { results: string; traces: string }; budget: Record<string, number>; replies: string[]; episodes: Episode[];
  policies: Record<string, string>; tts: string; llm: string; asr: string;
}

const KEYS = ["fixed", "smart-turn", "learned"];
const NAMES: Record<string, string> = { fixed: "Fixed timer", "smart-turn": "Smart Turn v3.2", learned: "turnline GBM, prosody + transcript" };
const SHAPE: Record<string, string> = { fixed: "fixed", "smart-turn": "st", learned: "all" };
const STAGES: [string, string][] = [["endpoint", "turn over"], ["asr", "transcript"], ["llm_first_token", "first token"], ["tts_first_audio", "first audio"]];
const PRE = 600; // ms of the utterance drawn before its last speech frame
const SCALE = 4000; // budget meters run 0..4000 ms

const esc = (s: unknown) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const int = (n: number) => Math.round(n).toLocaleString("en-US");
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function shapeIcon(k: string) {
  const s = SHAPE[k];
  const inner = s === "fixed" ? `<rect x="-6" y="-6" width="12" height="12" class="mk mk-fixed"/>`
    : s === "st" ? `<path d="M0 -7 L7 6 L-7 6 Z" class="mk mk-st"/>`
    : `<path d="M0 -8 L8 0 L0 8 L-8 0 Z" class="mk mk-all"/>`;
  return `<svg viewBox="-10 -10 20 20" width="16" height="16" aria-hidden="true">${inner}</svg>`;
}

export async function mount(root: HTMLElement) {
  const res = await fetch(root.dataset.src!);
  if (!res.ok) throw new Error("replays");
  const data = (await res.json()) as Data;
  const fm = data.policies.fixed.match(/(\d+)/);
  if (fm) NAMES.fixed = `Fixed ${fm[1]} ms timer`;
  let i = 0;
  let playing: number | null = null;
  let stepAt = -1;

  root.innerHTML = `<div class="deck" id="deck">
<div class="transport">
  <button id="prev" aria-label="Previous episode">◀ Prev</button>
  <label>Episode<select id="ep">${data.episodes.map((e, j) => `<option value="${j}">${String(j + 1).padStart(2, "0")}: ${esc(e.file)}${cutCount(e) ? `, cut off under ${cutCount(e)} of 3` : ""}</option>`).join("")}</select></label>
  <button id="next" aria-label="Next episode">Next ▶</button>
  <button id="play" class="primary">Play</button>
  <button id="step">Step to next event</button>
</div>
<p class="readout" id="readout" aria-live="polite"></p>
<div id="lanes"></div>
<div class="tablewrap"><button class="linkbtn" id="tbl" aria-pressed="false" aria-controls="tblbox">Show the timings as a table</button><div id="tblbox" class="table-scroll" hidden></div></div>
<p class="epinfo">${esc(data.asr)} ASR, ${esc(data.tts)} TTS, ${esc(data.llm)}. Times are ms after the last speech frame of each turn, measured server-side. <a href="${esc(data.src.results)}">results/</a>, <a href="${esc(data.src.traces)}">traces/</a>.</p>
</div>`;
  const $ = <T extends HTMLElement>(id: string) => root.querySelector<T>(`#${id}`)!;
  const sel = $<HTMLSelectElement>("ep");
  const lanes = $("lanes");
  const readout = $("readout");
  const play = $<HTMLButtonElement>("play");
  if (reduced()) play.hidden = true;

  const domain = (e: Episode) => {
    let m = 2600;
    for (const k of KEYS) for (const t of e.policies[k].turns) for (const v of Object.values(t.marks)) m = Math.max(m, v + 600);
    return Math.ceil(m / 500) * 500;
  };

  const render = (announce: boolean) => {
    stop();
    stepAt = -1;
    const e = data.episodes[i];
    sel.value = String(i);
    const D = domain(e);
    lanes.innerHTML = KEYS.map((k) => lane(k, e, data, D, 600)).join("");
    const box = lanes.querySelector<HTMLElement>(".lane > div");
    const width = Math.max(240, box ? box.clientWidth : 600);
    lanes.innerHTML = KEYS.map((k) => lane(k, e, data, D, width)).join("");
    requestAnimationFrame(() => lanes.querySelectorAll<HTMLElement>(".fill").forEach((f) => (f.style.transform = `scaleX(${f.dataset.v})`)));
    $("tblbox").innerHTML = table(e);
    if (announce) readout.textContent = summary(e);
  };

  const summary = (e: Episode) => `Episode ${i + 1} of ${data.episodes.length}, ${e.file}. ` + KEYS.map((k) => {
    const p = e.policies[k];
    const last = p.turns[p.turns.length - 1];
    const fa = last?.marks.tts_first_audio;
    return `${NAMES[k]}: ${p.premature ? `cut off ${p.premature} time${p.premature > 1 ? "s" : ""}, ` : ""}${fa != null ? `first audio at ${int(fa)} ms` : "no reply"}`;
  }).join("; ") + ".";

  const events = () => {
    const e = data.episodes[i];
    const ev: [number, string][] = [];
    for (const k of KEYS) {
      const p = e.policies[k];
      const t = p.turns[p.turns.length - 1];
      for (const [s, label] of STAGES) if (t.marks[s] != null) ev.push([t.marks[s], `${NAMES[k]}: ${label} at ${int(t.marks[s])} ms`]);
    }
    return ev.sort((a, b) => a[0] - b[0]);
  };

  const movePlayhead = (ms: number, dur: number) => {
    const D = domain(data.episodes[i]);
    lanes.querySelectorAll<SVGLineElement>(".playhead").forEach((ph) => {
      const w = Number(ph.dataset.w);
      const x = ((ms + PRE) / (D + PRE)) * w;
      ph.style.transitionDuration = `${dur}ms`;
      ph.style.transform = `translateX(${x}px)`;
    });
  };
  function stop() {
    if (playing != null) { clearTimeout(playing); playing = null; }
    play.textContent = "Play";
  }

  play.addEventListener("click", () => {
    if (playing != null) { stop(); return; }
    const D = domain(data.episodes[i]);
    movePlayhead(-PRE, 0);
    play.textContent = "Stop";
    readout.textContent = `Playing episode ${i + 1} in real time, ${int(D + PRE)} ms.`;
    requestAnimationFrame(() => requestAnimationFrame(() => movePlayhead(D, D + PRE)));
    playing = window.setTimeout(() => { playing = null; play.textContent = "Play"; readout.textContent = summary(data.episodes[i]); }, D + PRE);
  });
  $("step").addEventListener("click", () => {
    stop();
    const ev = events();
    stepAt = (stepAt + 1) % ev.length;
    movePlayhead(ev[stepAt][0], 0);
    readout.textContent = `${stepAt + 1} of ${ev.length}. ${ev[stepAt][1]}.`;
  });
  const go = (d: number) => { i = (i + d + data.episodes.length) % data.episodes.length; render(true); };
  $("prev").addEventListener("click", () => go(-1));
  $("next").addEventListener("click", () => go(1));
  sel.addEventListener("change", () => { i = Number(sel.value); render(true); });
  root.addEventListener("keydown", (ev) => {
    const tag = (ev.target as HTMLElement).tagName;
    if (tag === "SELECT" || tag === "INPUT") return;
    if (ev.key === "ArrowRight") { ev.preventDefault(); go(1); }
    if (ev.key === "ArrowLeft") { ev.preventDefault(); go(-1); }
  });
  const tbl = $<HTMLButtonElement>("tbl");
  tbl.addEventListener("click", () => {
    const show = tbl.getAttribute("aria-pressed") !== "true";
    tbl.setAttribute("aria-pressed", String(show));
    tbl.textContent = show ? "Hide the table" : "Show the timings as a table";
    $("tblbox").hidden = !show;
  });
  let rw = lanes.clientWidth;
  window.addEventListener("resize", () => { if (Math.abs(lanes.clientWidth - rw) > 30) { rw = lanes.clientWidth; render(false); } });
  render(false);
  readout.textContent = `${data.episodes.length} episodes. ${summary(data.episodes[0])}`;
}

function cutCount(e: Episode) {
  return KEYS.filter((k) => e.policies[k].premature).length;
}

function lane(k: string, e: Episode, data: Data, D: number, W: number): string {
  const p = e.policies[k];
  const t = p.turns[p.turns.length - 1];
  const cut = p.turns.slice(0, -1);
  const sx = (ms: number) => ((ms + PRE) / (D + PRE)) * W;
  const H = 132;
  const parts: string[] = [];
  for (let ms = 0; ms <= D; ms += 500) {
    parts.push(`<line x1="${sx(ms)}" x2="${sx(ms)}" y1="20" y2="${H - 18}" class="gl"/>`);
    if (ms % 1000 === 0) parts.push(`<text x="${sx(ms)}" y="${H - 4}" class="tlbl" text-anchor="middle">${ms === 0 ? "0" : `${ms / 1000} s`}</text>`);
  }
  parts.push(`<rect x="0" y="22" width="${sx(0)}" height="12" class="speech"/><text x="2" y="14" class="tlbl">speech</text>`);
  parts.push(`<line x1="${sx(0)}" x2="${W}" y1="28" y2="28" class="silence"/>`);
  const rows: [string, string, number][] = [["asr", "ASR", 50], ["llm", "LLM", 72], ["tts", "TTS", 94]];
  for (const [name, label, y] of rows) {
    const s = t.spans.find((x) => x[0] === name);
    if (!s || s[1] == null) continue;
    let end = s[2] ?? D;
    if (name === "llm" && t.marks.llm_first_token != null) end = t.marks.llm_first_token;
    if (name === "tts" && t.marks.tts_first_audio != null) end = t.marks.tts_first_audio;
    parts.push(`<rect x="${sx(s[1])}" y="${y - 8}" width="${Math.max(2, sx(Math.min(end, D)) - sx(s[1]))}" height="14" class="st-${name}"/>`);
    parts.push(`<text x="${sx(s[1]) - 5}" y="${y + 3}" class="tlbl-t" text-anchor="end">${label}</text>`);
  }
  if (t.marks.tts_first_audio != null) {
    const x = sx(t.marks.tts_first_audio);
    parts.push(`<circle cx="${x}" cy="94" r="5" class="audio"/><text x="${Math.min(x + 8, W - 2)}" y="${x + 90 > W ? 116 : 98}" class="tlbl-t" text-anchor="${x + 90 > W ? "end" : "start"}">first audio ${int(t.marks.tts_first_audio)}</text>`);
  }
  const xe = sx(t.marks.endpoint);
  parts.push(`<line x1="${xe}" x2="${xe}" y1="4" y2="${H - 18}" class="over"/><text x="${xe + 5}" y="14" class="over-l">turn over ${int(t.marks.endpoint)}</text>`);
  parts.push(`<line x1="0" x2="0" y1="16" y2="${H - 16}" class="playhead" data-w="${W}" style="transform: translateX(0px)"/>`);
  const svg = `<svg class="tl" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(NAMES[k])}: turn over at ${int(t.marks.endpoint)} ms${t.marks.tts_first_audio != null ? `, first audio at ${int(t.marks.tts_first_audio)} ms` : ""}">${parts.join("")}</svg>`;

  const meters = STAGES.map(([s, label]) => {
    const v = t.marks[s];
    const b = data.budget[s];
    if (v == null) return `<div class="mt"><span>${label}</span><span class="v">not reached</span></div>`;
    const over = v > b;
    return `<div class="mt${over ? " over" : ""}"><span>${label}</span><span class="v">${int(v)} / ${int(b)} ms${over ? ", over" : ""}</span><span class="track"><span class="fill" data-v="${Math.min(1, v / SCALE).toFixed(4)}"></span><span class="bud" style="left:${((100 * b) / SCALE).toFixed(2)}%"></span></span></div>`;
  }).join("");

  const reply = t.reply != null ? data.replies[t.reply] : null;
  const scoreTxt = t.score != null ? `Score ${t.score.toFixed(3)}, waited ${int(t.wait ?? 0)} ms.` : `Waited ${int(t.wait ?? 0)} ms of silence.`;
  return `<div class="lane">
<div>
  <h3>${shapeIcon(k)}${esc(NAMES[k])}</h3>
  <p class="outcome${cut.length ? " cut" : ""}">${cut.length ? `Cut the speaker off ${cut.length === 1 ? "once" : `${cut.length} times`}, then answered` : "Answered on the first turn"}. ${scoreTxt}</p>
  ${cut.map((c) => `<p class="cutnote">Turn ${c.turn}: declared over ${int(c.marks.endpoint)} ms into a pause inside the utterance. The speaker went on, so that reply was interrupted.</p>`).join("")}
  ${svg}
</div>
<div class="side">
  <h4>Stage budget, final turn</h4>
  <div class="meters">${meters}</div>
  <h4>Heard (Whisper base)</h4>
  <p class="heard">${t.heard ? `“${esc(t.heard)}”` : "No transcript recorded."}</p>
  ${reply ? `<details class="reply"><summary>Reply (recorded, closest prompt)</summary><p>${esc(reply)}</p></details>` : ""}
</div>
</div>`;
}

function table(e: Episode): string {
  const rows = KEYS.flatMap((k) => e.policies[k].turns.map((t) => `<tr><th scope="row">${esc(NAMES[k])}</th><td class="num">${t.turn}</td><td>${t.status === "done" ? "answered" : "interrupted by the speaker"}</td>${STAGES.map(([s]) => `<td class="num">${t.marks[s] != null ? int(t.marks[s]) : ""}</td>`).join("")}</tr>`)).join("");
  return `<table><caption>${esc(e.file)}: milestones in ms after each turn's last speech frame</caption><thead><tr><th scope="col">Endpointer</th><th scope="col" class="num">Turn</th><th scope="col">Status</th>${STAGES.map(([, l]) => `<th scope="col" class="num">${l}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`;
}
