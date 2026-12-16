import { floatToPcm16, parseAudioFrame, resample } from "./pcm";
import { bars, renderSvg } from "./waterfall";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const button = $<HTMLButtonElement>("talk");
const status = $<HTMLSpanElement>("status");
const log = $<HTMLDivElement>("log");
const falls = $<HTMLDivElement>("waterfalls");

let ws: WebSocket | null = null;
let ctx: AudioContext | null = null;
let mic: MediaStream | null = null;
let player: AudioWorkletNode | null = null;
let ttsRate = 22050;
let policy = "";
const interrupted = new Set<number>();
const firstAudioAt = new Map<number, number>(); // turn -> performance.now() when its first audio arrived
const playbackMs = new Map<number, number>(); // turn -> ms from first audio arriving to it being heard
const firstChunkSent = new Set<number>();
const pendingMetrics = new Map<number, any>();

function say(who: "you" | "agent" | "sys", text: string) {
  const p = document.createElement("p");
  p.className = who;
  p.textContent = text;
  log.prepend(p);
}

function drawTurn(turn: number) {
  const m = pendingMetrics.get(turn);
  if (!m) return;
  const marks: Record<string, number> = { ...m.marks_ms };
  const pb = playbackMs.get(turn);
  if (pb !== undefined && marks.tts_first_audio !== undefined) marks.playback = marks.tts_first_audio + pb;
  const div = document.createElement("div");
  div.className = "fall";
  div.innerHTML = renderSvg(turn, policy, bars(marks, m.budget ?? {}));
  falls.prepend(div);
  while (falls.children.length > 6) falls.lastChild?.remove();
}

function onEvent(m: any) {
  switch (m.type) {
    case "ready":
      policy = m.policy;
      status.textContent = `listening · endpointer: ${m.policy}` + (m.llm_mode === "demo" ? " · demo mode: replies are recorded, not generated" : "");
      break;
    case "transcript":
      if (m.text) say("you", m.text);
      break;
    case "audio_start":
      ttsRate = m.sample_rate;
      break;
    case "agent_text":
      say("agent", m.text);
      break;
    case "interrupt":
      // Barge-in: drop everything queued for playback right now.
      interrupted.add(m.turn);
      player?.port.postMessage({ type: "flush" });
      say("sys", "(interrupted)");
      break;
    case "metrics":
      pendingMetrics.set(m.turn, m);
      setTimeout(() => drawTurn(m.turn), 400); // give playback a moment to report when it started
      break;
    case "limit":
    case "error":
      say("sys", m.reason ?? m.message);
      if (m.type === "limit") stop();
      break;
  }
}

function onAudio(data: ArrayBuffer) {
  if (!ctx || !player) return;
  const { turn, samples } = parseAudioFrame(data);
  if (interrupted.has(turn)) return;
  if (!firstAudioAt.has(turn)) firstAudioAt.set(turn, performance.now());
  const first = !firstChunkSent.has(turn);
  firstChunkSent.add(turn);
  const out = resample(samples, ttsRate, ctx.sampleRate);
  player.port.postMessage({ type: "chunk", turn, first, samples: out }, [out.buffer]);
}

async function start() {
  ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/assets/worklets/capture.js");
  await ctx.audioWorklet.addModule("/assets/worklets/playback.js");
  mic = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const source = ctx.createMediaStreamSource(mic);
  const capture = new AudioWorkletNode(ctx, "capture");
  player = new AudioWorkletNode(ctx, "playback");
  player.connect(ctx.destination);
  player.port.onmessage = (e) => {
    if (e.data.type !== "started") return;
    const t0 = firstAudioAt.get(e.data.turn);
    if (t0 === undefined || !ctx) return;
    const ms = performance.now() - t0 + (ctx.outputLatency || 0) * 1000;
    playbackMs.set(e.data.turn, ms);
    ws?.send(JSON.stringify({ type: "playback", turn: e.data.turn, delay_ms: Math.round(ms) }));
  };
  source.connect(capture);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => (typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : onAudio(e.data));
  ws.onclose = () => stop();
  capture.port.onmessage = (e) => {
    if (ws?.readyState === WebSocket.OPEN) ws.send(floatToPcm16(e.data));
  };
  button.textContent = "Stop";
  status.textContent = "connecting…";
}

function stop() {
  ws?.close();
  ws = null;
  mic?.getTracks().forEach((t) => t.stop());
  mic = null;
  ctx?.close();
  ctx = null;
  player = null;
  button.textContent = "Talk";
  status.textContent = "stopped";
}

button.onclick = () => (ws ? stop() : start().catch((err) => say("sys", `could not start: ${err}`)));
