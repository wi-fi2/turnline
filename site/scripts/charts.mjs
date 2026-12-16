// Static SVG and tables drawn at build time from facts.json, so the hero and the results need no
// JavaScript. Styling comes from the page's CSS classes.
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const int = (n) => Math.round(n).toLocaleString("en-US");

// One mark shape per policy, so colour is never the only signal.
export function shape(key, x, y, r = 7) {
  if (key === "fixed") return `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" class="mk mk-${key}"/>`;
  if (key === "st") return `<path d="M${x} ${y - r - 1} L${x + r + 1} ${y + r} L${x - r - 1} ${y + r} Z" class="mk mk-${key}"/>`;
  if (key === "pro") return `<circle cx="${x}" cy="${y}" r="${r}" class="mk mk-${key}"/>`;
  return `<path d="M${x} ${y - r - 2} L${x + r + 2} ${y} L${x} ${y + r + 2} L${x - r - 2} ${y} Z" class="mk mk-${key}"/>`;
}

function hero({ hero: rows, facts: f }, narrow = false) {
  const W = narrow ? 360 : 760, L = 0, top = 46, rowH = narrow ? 56 : 62, max = 2200, id = narrow ? "hn" : "hm";
  const H = top + rows.length * rowH + 40;
  const sx = (v) => L + ((W - L - 8) * v) / max;
  const ready = rows[0].ready;
  const ticks = [];
  for (let t = 0; t <= max; t += 100) {
    const major = t % 500 === 0;
    ticks.push(`<line x1="${sx(t)}" x2="${sx(t)}" y1="${H - 34}" y2="${H - (major ? 24 : 29)}" class="${major ? "tk-major" : "tk"}"/>`);
    if (major) ticks.push(`<text x="${Math.min(sx(t), W - (narrow ? 14 : 30))}" y="${H - 8}" class="ax" text-anchor="${t === 0 ? "start" : "middle"}">${t === 0 ? (narrow ? "0" : "end of speech") : narrow ? `${t / 1000} s` : `${t} ms`}</text>`);
  }
  const lanes = rows.map((r, i) => {
    const y = top + i * rowH;
    const x = sx(Math.min(r.dec, max));
    return `<g>
<text x="${L}" y="${y + 14}" class="ln">${esc(r.name)}</text>
<line x1="${sx(0)}" x2="${x}" y1="${y + 34}" y2="${y + 34}" class="wait wait-${r.short}"/>
${shape(r.short, x, y + 34)}
<text x="${x + (x > W - (narrow ? 90 : 150) ? -16 : 16)}" y="${y + 39}" class="val" text-anchor="${x > W - (narrow ? 90 : 150) ? "end" : "start"}">${int(r.dec)} ms</text>
</g>`;
  }).join("");
  return `<svg class="meter meter-${narrow ? "narrow" : "wide"}" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="${id}-t ${id}-d">
<title id="${id}-t">When each endpointer declares the turn over, and when the transcript is ready</title>
<desc id="${id}-d">Median milliseconds from the end of speech to the turn-over decision on held-out clips, at a cut-off rate matched to the ${f.headline_ms.text} ms timer: ${rows.map((r) => `${esc(r.name)} ${int(r.dec)} ms`).join(", ")}. The transcript is ready at ${int(ready)} ms for every policy.</desc>
<rect x="${sx(ready)}" y="${top - 18}" width="${W - sx(ready)}" height="${rows.length * rowH + 10}" class="ready-zone"/>
<line x1="${sx(ready)}" x2="${sx(ready)}" y1="${top - 18}" y2="${top + rows.length * rowH - 8}" class="ready"/>
<text x="${sx(ready) - 8}" y="${top - 26}" class="ready-l" text-anchor="end">${narrow ? `transcript ready, ${int(ready)} ms` : `transcript in hand, ${int(ready)} ms, every policy`}</text>
${lanes}
<line x1="${sx(0)}" x2="${W}" y1="${H - 34}" y2="${H - 34}" class="axis"/>
${ticks.join("")}
</svg>`;
}

function frontier({ chart, facts: f }) {
  const W = 760, H = 430, ml = 58, mr = 20, mt = 20, mb = 52;
  const all = chart.series.flatMap((s) => s.points);
  const xmax = Math.ceil(Math.max(...all.map((p) => p.dec)) / 500) * 500;
  const ymax = Math.ceil(Math.max(...all.map((p) => p.fir)) * 10) / 10;
  const sx = (v) => ml + ((W - ml - mr) * v) / xmax;
  const sy = (v) => H - mb - ((H - mt - mb) * v) / ymax;
  const g = [];
  for (let x = 0; x <= xmax; x += 500) g.push(`<line x1="${sx(x)}" x2="${sx(x)}" y1="${mt}" y2="${H - mb}" class="gl"/><text x="${sx(x)}" y="${H - mb + 20}" class="ax" text-anchor="middle">${x}</text>`);
  for (let y = 0; y <= ymax + 1e-9; y += 0.1) g.push(`<line x1="${ml}" x2="${W - mr}" y1="${sy(y)}" y2="${sy(y)}" class="gl"/><text x="${ml - 10}" y="${sy(y) + 4}" class="ax" text-anchor="end">${Math.round(y * 100)}%</text>`);
  const H0 = Number(f.headline_ms.text.replace(/,/g, ""));
  const series = chart.series.map((s) => {
    const pts = s.points.map((p) => `${sx(p.dec).toFixed(1)},${sy(p.fir).toFixed(1)}`).join(" ");
    const marks = s.points.map((p) => shape(s.key, sx(p.dec), sy(p.fir), p.target === H0 ? 7 : 4.5) + (p.target === H0 ? `<circle cx="${sx(p.dec)}" cy="${sy(p.fir)}" r="13" class="ring"/>` : "")).join("");
    return `<g class="sr sr-${s.key}"><polyline points="${pts}" class="line line-${s.key}"/>${marks}</g>`;
  }).join("");
  return `<svg class="frontier" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="fr-t fr-d">
<title id="fr-t">Cut-off rate against median turn-over decision time, for every fixed-timer target</title>
<desc id="fr-d">Each policy is tuned on validation to cut people off no more often than a fixed timer, for ${chart.targets.length} timers from ${chart.targets[0]} to ${chart.targets[chart.targets.length - 1]} ms; points are their held-out results. Ringed points are the ${H0} ms target. The full values are in the table below the chart.</desc>
${g.join("")}
${series}
<text x="${(ml + W - mr) / 2}" y="${H - 8}" class="ax-t" text-anchor="middle">turn-over decision, median ms after end of speech</text>
<text x="14" y="${(mt + H - mb) / 2}" class="ax-t" text-anchor="middle" transform="rotate(-90 14 ${(mt + H - mb) / 2})">cut-off rate</text>
</svg>`;
}

function legend({ chart }) {
  return `<ul class="legend">${chart.series.map((s) => `<li><svg viewBox="-10 -10 20 20" width="18" height="18" aria-hidden="true">${shape(s.key, 0, 0, 6)}</svg>${esc(s.name)}</li>`).join("")}</ul>`;
}

function frontierTable({ chart }) {
  const head = `<tr><th scope="col">Timer target</th>${chart.series.map((s) => `<th scope="col" class="num">${esc(s.name)}</th>`).join("")}</tr>`;
  const rows = chart.targets.map((t, i) => `<tr><th scope="row" class="num">${t} ms</th>${chart.series.map((s) => {
    const p = s.points[i];
    return `<td class="num">${(100 * p.fir).toFixed(1)}% at ${int(p.dec)} ms</td>`;
  }).join("")}</tr>`).join("");
  return `<table><caption>Held-out cut-off rate at median decision time, per target. <a href="${chart.src}">Source</a></caption><thead>${head}</thead><tbody>${rows}</tbody></table>`;
}

function classification({ classification: C, chart }) {
  const names = { "learned-all": "turnline GBM, prosody + transcript", "learned-text": "turnline GBM, transcript only", "learned-acoustic": "turnline GBM, prosody only", "smart-turn": "Smart Turn v3.2" };
  const order = ["learned-all", "learned-text", "learned-acoustic", "smart-turn"].filter((k) => C[k]);
  const cell = (k, s) => `${C[k][s].auc.toFixed(3)} / ${(100 * C[k][s]["acc@0.5"]).toFixed(1)}%`;
  const n = (s) => C[order[0]][s].n;
  return `<table><caption>Turn-end classification on held-out English clips: AUC / accuracy at 0.5. <a href="${chart.src}">Source</a></caption>
<thead><tr><th scope="col">Model</th><th scope="col" class="num">All (${n("eng-all")})</th><th scope="col" class="num">Human (${n("eng-human")})</th><th scope="col" class="num">Synthetic (${n("eng-synthetic")})</th></tr></thead>
<tbody>${order.map((k) => `<tr><th scope="row">${names[k]}</th><td class="num">${cell(k, "eng-all")}</td><td class="num">${cell(k, "eng-human")}</td><td class="num">${cell(k, "eng-synthetic")}</td></tr>`).join("")}</tbody></table>`;
}

function liveTable({ live, paired, meta }) {
  const names = { fixed: "Fixed 700 ms", learned: "turnline GBM, prosody + transcript", "smart-turn": "Smart Turn v3.2" };
  const pp = (a) => `${int(a[0])} / ${int(a[1])}`;
  const src = `https://github.com/${meta.repo}/tree/${meta.sha}/results`;
  return `<table><caption>${live.fixed.episodes} Indian-English utterances streamed through the whole session. Stage columns: ms after the last speech frame, p50 / p95, over each endpointer's own answered first turns, so the sets differ. Paired Δ: median per-episode difference in first audio against the timer, over all ${paired.fixed.n} episodes. <a href="${src}">Source</a></caption>
<thead><tr><th scope="col">Endpointer</th><th scope="col" class="num">Cut off early</th><th scope="col" class="num">Turn over</th><th scope="col" class="num">+ transcript</th><th scope="col" class="num">LLM first token</th><th scope="col" class="num">First audio</th><th scope="col" class="num">Paired Δ first audio</th></tr></thead>
<tbody>${Object.entries(live).map(([k, r]) => `<tr><th scope="row">${names[k]}</th><td class="num">${r.premature} of ${r.episodes}</td><td class="num">${pp(r.endpoint)}</td><td class="num">${pp(r.asr)}</td><td class="num">${pp(r.llm)}</td><td class="num">${pp(r.audio)}</td><td class="num">${paired[k].d == null ? "baseline" : `${paired[k].d > 0 ? "+" : "−"}${int(Math.abs(paired[k].d))}`}</td></tr>`).join("")}</tbody></table>`;
}

export function charts(data) {
  return {
    hero: hero(data) + hero(data, true), frontier: frontier(data), legend: legend(data), frontiertable: frontierTable(data),
    classification: classification(data), live: liveTable(data),
  };
}
