// Per-turn client state. The server numbers turns from 1 in every WebSocket session, so this state
// belongs to one connection and must be reset on (re)connect: otherwise a turn interrupted in the
// previous session would silence the same-numbered turn of the next one.

export class TurnState {
  private interrupted = new Set<number>();
  private firstAudioAt = new Map<number, number>(); // turn -> clock time its first audio arrived
  private firstChunkSent = new Set<number>();
  readonly playbackMs = new Map<number, number>(); // turn -> ms from first audio arriving to it being heard
  readonly metrics = new Map<number, unknown>();

  reset(): void {
    this.interrupted.clear();
    this.firstAudioAt.clear();
    this.firstChunkSent.clear();
    this.playbackMs.clear();
    this.metrics.clear();
  }

  interrupt(turn: number): void {
    this.interrupted.add(turn);
  }

  /** Whether to play a chunk of `turn`'s audio arriving at `now`, and if so whether it is the turn's first. */
  accept(turn: number, now: number): { first: boolean } | null {
    if (this.interrupted.has(turn)) return null;
    if (!this.firstAudioAt.has(turn)) this.firstAudioAt.set(turn, now);
    const first = !this.firstChunkSent.has(turn);
    this.firstChunkSent.add(turn);
    return { first };
  }

  /** Record that `turn`'s first audio started playing at `now`; returns the delay, or null if unknown. */
  started(turn: number, now: number, outputLatencyMs = 0): number | null {
    const t0 = this.firstAudioAt.get(turn);
    if (t0 === undefined) return null;
    const ms = now - t0 + outputLatencyMs;
    this.playbackMs.set(turn, ms);
    return ms;
  }
}
