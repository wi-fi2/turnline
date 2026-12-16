import { describe, expect, it } from "vitest";
import { TurnState } from "./turns";

describe("turn state", () => {
  it("drops audio of an interrupted turn and plays the next turn", () => {
    const t = new TurnState();
    expect(t.accept(1, 0)).toEqual({ first: true });
    t.interrupt(1);
    expect(t.accept(1, 10)).toBeNull();
    expect(t.accept(2, 20)).toEqual({ first: true });
    expect(t.accept(2, 30)).toEqual({ first: false });
  });

  it("plays turn 1 of a new session after turn 1 of the previous session was interrupted", () => {
    // Stop -> Talk: the server numbers turns from 1 again, so the old interruption must not carry over.
    const t = new TurnState();
    t.accept(1, 0);
    t.interrupt(1);
    t.metrics.set(1, { marks_ms: {} });
    t.reset();
    expect(t.accept(1, 100)).toEqual({ first: true });
    expect(t.metrics.has(1)).toBe(false);
    expect(t.started(1, 150, 5)).toBe(55); // playback delay measured from this session's first chunk
  });
});
