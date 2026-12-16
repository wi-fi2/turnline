// Runs on the audio thread: plays queued chunks; "flush" drops everything queued at once (barge-in).
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "flush") {
        this.queue = [];
        this.offset = 0;
      } else if (m.type === "chunk") {
        this.queue.push(m);
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const head = this.queue[0];
      if (this.offset === 0 && head.first) {
        // The first sample of a turn's answer is being rendered now.
        this.port.postMessage({ type: "started", turn: head.turn, time: currentTime });
      }
      const n = Math.min(out.length - i, head.samples.length - this.offset);
      out.set(head.samples.subarray(this.offset, this.offset + n), i);
      i += n;
      this.offset += n;
      if (this.offset >= head.samples.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    out.fill(0, i);
    return true;
  }
}
registerProcessor("playback", PlaybackProcessor);
