import { describe, expect, it } from "vitest";
import { floatToPcm16, parseAudioFrame, resample } from "./pcm";
import { bars } from "./waterfall";

describe("pcm", () => {
  it("round-trips a server audio frame", () => {
    const pcm = new Uint8Array(floatToPcm16(new Float32Array([0, 0.5, -1])));
    const frame = new Uint8Array(4 + pcm.length);
    new DataView(frame.buffer).setUint32(0, 7, true);
    frame.set(pcm, 4);
    const { turn, samples } = parseAudioFrame(frame.buffer);
    expect(turn).toBe(7);
    expect(Array.from(samples).map((x) => Math.round(x * 100) / 100)).toEqual([0, 0.5, -1]);
  });

  it("resamples length by the rate ratio and keeps a constant signal constant", () => {
    const out = resample(new Float32Array(22050).fill(0.25), 22050, 48000);
    expect(out.length).toBe(48000);
    expect(out.every((x) => Math.abs(x - 0.25) < 1e-6)).toBe(true);
  });
});

describe("waterfall", () => {
  it("chains stages from the previous milestone and flags budget overruns", () => {
    const b = bars({ endpoint: 230, asr: 700, llm_first_token: 1300, tts_first_audio: 1600 }, { asr: 600 });
    expect(b.map((x) => [x.start, x.end])).toEqual([[0, 230], [230, 700], [700, 1300], [1300, 1600]]);
    expect(b.filter((x) => x.overBudget).map((x) => x.label)).toEqual(["ASR final"]);
  });
});
