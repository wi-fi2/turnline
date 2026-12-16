// Per-turn latency waterfall: each stage is a bar from the previous milestone to its own,
// in ms after the end of the user's speech.

export const STAGES = [
  { key: "endpoint", label: "endpoint" },
  { key: "asr", label: "ASR final" },
  { key: "llm_first_token", label: "LLM 1st token" },
  { key: "tts_first_audio", label: "TTS 1st audio" },
  { key: "playback", label: "playback" },
] as const;

export interface Bar {
  label: string;
  start: number;
  end: number;
  overBudget: boolean;
}

export function bars(marks: Record<string, number>, budget: Record<string, number> = {}): Bar[] {
  const out: Bar[] = [];
  let prev = 0;
  for (const s of STAGES) {
    const t = marks[s.key];
    if (t === undefined) continue;
    out.push({ label: s.label, start: prev, end: Math.max(prev, t), overBudget: budget[s.key] !== undefined && t > budget[s.key] });
    prev = Math.max(prev, t);
  }
  return out;
}

export function renderSvg(turn: number, policy: string, b: Bar[], width = 560): string {
  const total = Math.max(1000, ...b.map((x) => x.end));
  const scale = (width - 130) / total;
  const rowH = 18;
  const rows = b
    .map((x, i) => {
      const y = 20 + i * rowH;
      const w = Math.max(2, (x.end - x.start) * scale);
      const cls = x.overBudget ? "bar over" : "bar";
      return (
        `<text x="0" y="${y + 12}" class="lbl">${x.label}</text>` +
        `<rect x="${110 + x.start * scale}" y="${y}" width="${w}" height="${rowH - 4}" class="${cls}"/>` +
        `<text x="${114 + x.end * scale}" y="${y + 12}" class="val">${Math.round(x.end)} ms</text>`
      );
    })
    .join("");
  const h = 28 + b.length * rowH;
  return `<svg viewBox="0 0 ${width + 40} ${h}" width="100%" role="img" aria-label="turn ${turn} latency">` +
    `<text x="0" y="12" class="title">turn ${turn} · ${policy} · ms after end of speech</text>${rows}</svg>`;
}
