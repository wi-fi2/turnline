import { floatToPcm16, parseAudioFrame, resample } from "./pcm";
import { TurnState } from "./turns";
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
const turns = new TurnState(); // reset on every connection: the server numbers turns from 1 each time

function say(who: "you" | "agent" | "sys", text: string) {
  const p = document.createElement("p");
  p.className = who;
  p.textContent = text;
  log.prepend(p);
}

function drawTurn(turn: number, m: any) {
  if (turns.metrics.get(turn) !== m) return; // a reconnect since: this turn number now means another turn
  const marks: Record<string, number> = { ...m.marks_ms };
  const pb = turns.playbackMs.get(turn);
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
      turns.interrupt(m.turn);
      player?.port.postMessage({ type: "flush" });
      say("sys", "(interrupted)");
      break;
    case "metrics":
      turns.metrics.set(m.turn, m);
      setTimeout(() => drawTurn(m.turn, m), 400); // give playback a moment to report when it started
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
  const ok = turns.accept(turn, performance.now());
  if (!ok) return;
  const out = resample(samples, ttsRate, ctx.sampleRate);
  player.port.postMessage({ type: "chunk", turn, first: ok.first, samples: out }, [out.buffer]);
}

async function start() {
  turns.reset();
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
    if (e.data.type !== "started" || !ctx) return;
    const ms = turns.started(e.data.turn, performance.now(), (ctx.outputLatency || 0) * 1000);
    if (ms === null) return;
    ws?.send(JSON.stringify({ type: "playback", turn: e.data.turn, delay_ms: Math.round(ms) }));
  };
  source.connect(capture);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const sock = new WebSocket(`${proto}://${location.host}/ws`);
  ws = sock;
  sock.binaryType = "arraybuffer";
  // A closed session's late messages and close event must not reach the next session.
  sock.onmessage = (e) => {
    if (ws === sock) typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : onAudio(e.data);
  };
  sock.onclose = () => {
    if (ws === sock) stop();
  };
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
