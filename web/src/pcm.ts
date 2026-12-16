// Pure audio helpers, kept free of browser APIs so they can be unit-tested.

/** Linear-interpolation resampler for mono float audio. */
export function resample(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || input.length === 0) return input.slice();
  const outLen = Math.round((input.length * toRate) / fromRate);
  const out = new Float32Array(outLen);
  const step = fromRate / toRate;
  for (let i = 0; i < outLen; i++) {
    const pos = i * step;
    const j = Math.floor(pos);
    const frac = pos - j;
    const a = input[Math.min(j, input.length - 1)];
    const b = input[Math.min(j + 1, input.length - 1)];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/** Float [-1, 1] to little-endian 16-bit PCM bytes. */
export function floatToPcm16(input: Float32Array): ArrayBuffer {
  const buf = new ArrayBuffer(input.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]));
    view.setInt16(i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return buf;
}

/** A server audio frame: 4-byte little-endian turn id, then 16-bit PCM. */
export function parseAudioFrame(data: ArrayBuffer): { turn: number; samples: Float32Array } {
  const view = new DataView(data);
  const turn = view.getUint32(0, true);
  const n = (data.byteLength - 4) >> 1;
  const samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = view.getInt16(4 + i * 2, true) / 32768;
  return { turn, samples };
}
