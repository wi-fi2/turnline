// Reads the repository's committed results and traces and writes trimmed JSON into site/public/data/.
// Every number on the page comes from here. A missing source file fails the build.
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from "node:fs";
import { execSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const SITE = join(dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = join(SITE, "..");
const OUT = join(SITE, "public", "data");
const REPO = "wi-fi2/turnline";

function text(rel) {
  const p = join(ROOT, rel);
  if (!existsSync(p)) throw new Error(`build-data: missing source file ${rel}`);
  return readFileSync(p, "utf8");
}
const read = (rel) => JSON.parse(text(rel));
const jsonl = (rel) => text(rel).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));

const sha = process.env.GITHUB_SHA || execSync("git rev-parse HEAD", { cwd: ROOT }).toString().trim();
const blob = (rel, at = sha) => `https://github.com/${REPO}/blob/${at}/${rel}`;

// The endpointing result as first committed, before the tie-break fix (reported in the README).
const PRE_FIX = "c300cbc";
let prefix;
try {
  prefix = JSON.parse(execSync(`git show ${PRE_FIX}:results/endpointing.json`, { cwd: ROOT, maxBuffer: 1 << 24 }).toString());
} catch {
  throw new Error(`build-data: cannot read results/endpointing.json at ${PRE_FIX} (clone with full history)`);
}

const S = {
  ep: "results/endpointing.json",
  barge: "results/barge_in.json",
  wer: "results/wer_edacc_base.json",
  prov: "results/data_provenance.json",
  rf: "results/replay_fixed-700.json",
  rl: "results/replay_learned.json",
  rs: "results/replay_smart-turn.json",
  tf: "traces/replay-fixed-700.jsonl",
  tl: "traces/replay-learned.jsonl",
  ts: "traces/replay-smart-turn.jsonl",
  vad: "src/turnline/vad.py",
};
const ep = read(S.ep);
const barge = read(S.barge);
const wer = read(S.wer);
const prov = read(S.prov);

const facts = {};
function fact(key, t, src, at) {
  if (facts[key]) throw new Error(`duplicate fact ${key}`);
  if (t === undefined || t === null || /NaN|undefined/.test(String(t))) throw new Error(`fact ${key} has no value`);
  facts[key] = { text: String(t), src: blob(src, at), file: src + (at ? ` at ${at}` : "") };
}
const int = (n) => Math.round(n).toLocaleString("en-US");
const ms = (n) => `${int(n)} ms`;
const pct = (x, d = 1) => (100 * x).toFixed(d);
const sgn = (x, d = 0) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(d)}`;
const sgnInt = (x) => {
  const r = Math.round(x);
  return `${r > 0 ? "+" : r < 0 ? "−" : ""}${Math.abs(r).toLocaleString("en-US")}`;
};
const neg = (s) => s.replace(/^-/, "−");

// VAD frame, from the code
const vadSrc = text(S.vad);
const frame = Number(vadSrc.match(/^FRAME = (\d+)/m)[1]);
const sr = Number(vadSrc.match(/^SR = ([\d_]+)/m)[1].replace(/_/g, ""));
fact("frame_ms", int((1000 * frame) / sr), S.vad);
fact("sr_khz", int(sr / 1000), S.vad);

// Endpointing at the headline target
const H = ep.headline_fixed_ms;
const row = ep.matched.find((r) => r.fixed_ms === H);
const T = row.test;
const fixedKey = Object.keys(T).find((k) => k.startsWith("fixed-"));
const POL = [
  { key: fixedKey, name: `Fixed ${H} ms timer`, short: "fixed" },
  { key: "smart-turn", name: "Smart Turn v3.2", short: "st" },
  { key: "learned-acoustic", name: "turnline GBM, prosody only", short: "pro" },
  { key: "learned-all", name: "turnline GBM, prosody + transcript", short: "all" },
];
fact("headline_ms", int(H), S.ep);
fact("n_test", int(ep.data.n_test), S.ep);
fact("n_complete", int(ep.data.test_complete), S.ep);
fact("n_incomplete", int(ep.data.test_incomplete), S.ep);
fact("synthetic_share", pct(ep.data.test_synthetic_share), S.ep);
fact("pause_n", int(ep.data.pause_pool_test.n), S.ep);
fact("pause_p50", int(ep.data.pause_pool_test.p50), S.ep);
fact("pause_p95", int(ep.data.pause_pool_test.p95), S.ep);
fact("asr_p50_s", (ep.data.asr_ms_test.p50 / 1000).toFixed(2), S.ep);
fact("st_ms_p50", int(ep.data.smart_turn_ms_test.p50), S.ep);
fact("load_asr_p50", String(ep.data.load_avg_asr_pass_test.p50), S.ep);
fact("first_check", Object.keys(T["learned-acoustic"].nominal_shares).map(Number).sort((a, b) => a - b)[0], S.ep);
fact("bench_s", String(ep.runtime_s), S.ep);
fact("bench_mb", String(ep.peak_rss_mb), S.ep);
fact("val_target", pct(row.val_fir_target, 2), S.ep);
fact("val_all", pct(row.picked["learned-all"].val.fir, 2), S.ep);

for (const p of POL) {
  const t = T[p.key];
  fact(`${p.short}_fir`, `${pct(t.fir)}%`, S.ep);
  fact(`${p.short}_fir_ci`, `[${pct(t.fir_ci[0])}, ${pct(t.fir_ci[1])}]`, S.ep);
  fact(`${p.short}_dec_p50`, int(t.decision_p50_ms), S.ep);
  fact(`${p.short}_dec_p95`, int(t.decision_p95_ms), S.ep);
  fact(`${p.short}_dec_mean`, int(t.decision_mean_ms), S.ep);
  fact(`${p.short}_ready_p50`, int(t.p50_ms), S.ep);
  fact(`${p.short}_ready_p95`, int(t.p95_ms), S.ep);
  if (t.diff_vs_fixed) {
    const d = t.diff_vs_fixed;
    fact(`${p.short}_dfir`, sgn(100 * d.fir, 1), S.ep);
    fact(`${p.short}_dfir_ci`, `[${sgn(100 * d.fir_ci[0], 1)}, ${sgn(100 * d.fir_ci[1], 1)}]`, S.ep);
    fact(`${p.short}_ddec`, sgnInt(d.decision_p50_ms), S.ep);
    fact(`${p.short}_ddec_abs`, int(Math.abs(d.decision_p50_ms)), S.ep);
    fact(`${p.short}_ddec_ci`, `[${sgnInt(d.decision_p50_ci[0])}, ${sgnInt(d.decision_p50_ci[1])}]`, S.ep);
    fact(`${p.short}_ddec95`, sgnInt(d.decision_p95_ms), S.ep);
    fact(`${p.short}_ddec95_ci`, `[${sgnInt(d.decision_p95_ci[0])}, ${sgnInt(d.decision_p95_ci[1])}]`, S.ep);
    fact(`${p.short}_dready`, `${sgnInt(d.p50_ms)} ms [${sgnInt(d.p50_ci[0])}, ${sgnInt(d.p50_ci[1])}]`, S.ep);
  }
}
// Largest paired ready-latency difference across every target and policy
let maxReady = 0;
for (const r of ep.matched) for (const [k, t] of Object.entries(r.test)) if (t.diff_vs_fixed) for (const v of [t.diff_vs_fixed.p50_ms, t.diff_vs_fixed.p95_ms]) if (Math.abs(v) > Math.abs(maxReady)) maxReady = v;
fact("st_dfir_hi", Math.abs(100 * T["smart-turn"].diff_vs_fixed.fir_ci[1]).toFixed(1), S.ep);
fact("boot_n", int(ep.bootstrap.resamples), S.ep);
fact("max_ready_diff", sgnInt(maxReady), S.ep);
fact("n_targets", int(ep.matched.length), S.ep);
const pro = T["learned-acoustic"].nominal_shares;
const proKeys = Object.keys(pro).map(Number).sort((a, b) => a - b);
fact("pro_fallback", int(proKeys[proKeys.length - 1]), S.ep);
fact("pro_fallback_share", `${pct(pro[String(proKeys[proKeys.length - 1])], 0)}%`, S.ep);

// Classification
const C = ep.classification_test;
const auc = (k, s = "eng-all") => C[k][s].auc.toFixed(3);
fact("auc_all", auc("learned-all"), S.ep);
fact("auc_pro", auc("learned-acoustic"), S.ep);
fact("auc_st", auc("smart-turn"), S.ep);
fact("auc_hin_pro", ep.hindi_test["learned-acoustic(eng+hin)"].auc.toFixed(3), S.ep);
fact("auc_hin_st", ep.hindi_test["smart-turn"].auc.toFixed(3), S.ep);
fact("n_hin", int(ep.hindi_test["smart-turn"].n), S.ep);
const zp = ep.zero_padding_sensitivity;
fact("pad_incomplete", `${pct(zp.padded_share_human_test.incomplete)}%`, S.ep);
fact("pad_complete", `${pct(zp.padded_share_human_test.complete)}%`, S.ep);
fact("pad_auc", zp.visible_trailing_ms_auc_human_test.toFixed(3), S.ep);
const imp = Object.entries(ep.permutation_importance_val_auc).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k]) => k);
fact("top_features", imp.map((k) => `<code>${k}</code>`).join(", "), S.ep);

// Before the tie-break fix
const P = prefix.matched.find((r) => r.fixed_ms === H);
fact("pre_all_fir", `${pct(P.test["learned-all"].fir)}%`, S.ep, PRE_FIX);
fact("pre_st_fir", `${pct(P.test["smart-turn"].fir)}%`, S.ep, PRE_FIX);
fact("pre_pro_fir", `${pct(P.test["learned-acoustic"].fir)}%`, S.ep, PRE_FIX);
fact("pre_all_policy", P.picked["learned-all"].policy, S.ep, PRE_FIX);

// Barge-in
const B = barge.summary;
fact("barge_p50", B.onset_to_cancel_ms.p50.toFixed(1), S.barge);
fact("barge_p95", B.onset_to_cancel_ms.p95.toFixed(1), S.barge);
fact("barge_max", B.onset_to_cancel_ms.max.toFixed(1), S.barge);
fact("barge_detect_p50", B.onset_to_detect_ms.p50.toFixed(1), S.barge);
fact("barge_cancel_p50", B.detect_to_cancel_ms.p50.toFixed(1), S.barge);
fact("barge_n", int(B.onset_to_cancel_ms.n), S.barge);
for (const k of ["speech", "speech_snr5", "noise_white", "noise_pink", "noise_clicks"])
  fact(`barge_${k}`, `${B[k].interrupted} of ${B[k].episodes}`, S.barge);
fact("barge_after", int(["speech", "speech_snr5", "noise_white", "noise_pink", "noise_clicks"].reduce((s, k) => s + B[k].audio_after_interrupt, 0)), S.barge);

// WER
const W = wer.summary;
fact("wer", `${pct(W.wer)}%`, S.wer);
fact("wer_ci", `${pct(W.wer_ci[0])}–${pct(W.wer_ci[1])}%`, S.wer);
fact("wer_n", int(W.utterances), S.wer);
fact("wer_words", int(W.words), S.wer);
const spk = Object.values(prov.edacc.utterances_per_speaker);
fact("wer_speakers", int(spk.length), S.prov);
fact("wer_speaker_counts", spk.join(", "), S.prov);
fact("downloads_mb", int(prov.serve_model_downloads_bytes.total / 1e6), S.prov);

// Live replays
const replays = { fixed: read(S.rf), learned: read(S.rl), "smart-turn": read(S.rs) };
const traces = { fixed: jsonl(S.tf), learned: jsonl(S.tl), "smart-turn": jsonl(S.ts) };
const live = {};
for (const [k, r] of Object.entries(replays)) {
  const s = r.summary;
  const f = s.first_turn_marks_ms;
  live[k] = {
    episodes: s.episodes, premature: s.premature_episodes, answered: f.tts_first_audio.n,
    endpoint: [f.endpoint.p50, f.endpoint.p95], asr: [f.asr.p50, f.asr.p95],
    llm: [f.llm_first_token.p50, f.llm_first_token.p95], audio: [f.tts_first_audio.p50, f.tts_first_audio.p95],
    load: s.load_avg_1m.median,
  };
}
fact("live_n", int(live.fixed.episodes), S.rf);
fact("live_fixed_cut", `${live.fixed.premature} of ${live.fixed.episodes}`, S.rf);
fact("live_all_cut", `${live.learned.premature} of ${live.learned.episodes}`, S.rl);
fact("live_st_cut", `${live["smart-turn"].premature} of ${live["smart-turn"].episodes}`, S.rs);
fact("live_tts", replays.fixed.tts, S.rf);
if (!existsSync(join(ROOT, "recordings/llm"))) throw new Error("build-data: missing recordings/llm");
fact("n_recordings", int(readdirSync(join(ROOT, "recordings/llm")).filter((f) => f.endsWith(".json")).length), "recordings/llm");

// numpy-style linear percentile
const q = (arr, p) => {
  const a = [...arr].sort((x, y) => x - y);
  const i = (a.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i);
  return a[lo] + (a[hi] - a[lo]) * (i - lo);
};
const med = (a) => q(a, 0.5);
const lastAudio = (e) => { const t = e.turns[e.turns.length - 1]; return t && t.status === "done" ? t.marks_ms.tts_first_audio ?? null : null; };
const files = replays.fixed.episodes.map((e) => e.file);
for (const r of Object.values(replays)) if (JSON.stringify(r.episodes.map((e) => e.file)) !== JSON.stringify(files)) throw new Error("replays ran different episodes");
const lastA = Object.fromEntries(Object.entries(replays).map(([k, r]) => [k, r.episodes.map(lastAudio)]));
const idx = files.map((_, i) => i).filter((i) => Object.values(lastA).every((v) => v[i] != null));
const paired = {};
for (const k of Object.keys(replays)) {
  const a = idx.map((i) => lastA[k][i]);
  paired[k] = { n: a.length, p50: q(a, 0.5), p95: q(a, 0.95), d: k === "fixed" ? null : med(idx.map((i) => lastA[k][i] - lastA.fixed[i])) };
}
fact("paired_all_d", sgnInt(paired.learned.d), S.rl);
fact("paired_st_d", sgnInt(paired["smart-turn"].d), S.rs);
fact("paired_n", int(idx.length), S.rf);

// Replayer episodes: results files give status and marks; traces add spans, transcript and the reply.
const wav = Object.fromEntries(wer.utterances.map((u) => [u.file, u.audio_s]));
const replies = [];
const replyIdx = (s) => { if (!s) return null; let i = replies.indexOf(s); if (i < 0) { replies.push(s); i = replies.length - 1; } return i; };
let budget = null;
const episodes = files.map((file, i) => ({ file, audio_s: wav[file] ?? null, policies: {} }));
for (const [k, r] of Object.entries(replays)) {
  const turnsT = traces[k].filter((t) => t.type === "turn");
  let j = 0;
  r.episodes.forEach((e, i) => {
    episodes[i].policies[k] = {
      premature: e.premature,
      turns: e.turns.map((t) => {
        const tr = turnsT[j++];
        if (!tr || tr.turn !== t.turn || tr.status !== t.status || Math.abs((tr.marks_ms.endpoint ?? 0) - (t.marks_ms.endpoint ?? 0)) > 0.05)
          throw new Error(`trace and result disagree: ${k} ${e.file} turn ${t.turn}`);
        budget ??= tr.budget;
        const dec = e.decisions.find((d) => d[0] === t.turn);
        return {
          turn: t.turn, status: t.status, marks: t.marks_ms,
          spans: (tr.spans || []).filter((s) => s.name !== "endpoint").map((s) => [s.name, s.start_ms == null ? null : +s.start_ms.toFixed(1), s.end_ms == null ? null : +s.end_ms.toFixed(1)]),
          heard: tr.transcript ?? null, reply: replyIdx(tr.spoken), over: tr.over_budget,
          score: dec && dec[1] != null ? +dec[1].toFixed(3) : null, wait: dec ? dec[2] : null,
        };
      }),
    };
  });
  if (j !== turnsT.length) throw new Error(`unused trace records for ${k}`);
}

const chart = {
  targets: ep.matched.map((r) => r.fixed_ms),
  series: POL.map((p) => ({
    key: p.short, name: p.name,
    points: ep.matched.map((r) => {
      const k = p.short === "fixed" ? Object.keys(r.test).find((x) => x.startsWith("fixed-")) : p.key;
      return { target: r.fixed_ms, fir: r.test[k].fir, dec: r.test[k].decision_p50_ms };
    }),
  })),
  src: blob(S.ep),
};

mkdirSync(OUT, { recursive: true });
const meta = { sha, sha7: sha.slice(0, 7), repo: REPO };
writeFileSync(join(OUT, "facts.json"), JSON.stringify({ meta, facts, chart, live, paired, classification: C, hero: POL.map((p) => ({ short: p.short, name: p.name, dec: T[p.key].decision_p50_ms, ready: T[p.key].p50_ms, fir: T[p.key].fir })) }));
writeFileSync(join(OUT, "replays.json"), JSON.stringify({
  src: { results: `https://github.com/${REPO}/tree/${sha}/results`, traces: `https://github.com/${REPO}/tree/${sha}/traces` }, budget, replies, episodes,
  policies: { fixed: replays.fixed.summary.policy, learned: replays.learned.summary.policy, "smart-turn": replays["smart-turn"].summary.policy },
  tts: replays.fixed.tts, llm: replays.fixed.llm, asr: replays.fixed.asr,
}));
console.log(`build-data: ${Object.keys(facts).length} facts, ${episodes.length} episodes, ${replies.length} replies @ ${meta.sha7}`);
console.log("paired check:", Object.fromEntries(Object.entries(paired).map(([k, v]) => [k, [v.p50.toFixed(0), v.p95.toFixed(0), v.d]])));
