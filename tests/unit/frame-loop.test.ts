import { describe, expect, it } from "vitest";
import { FrameLoop, type FrameScheduler } from "../../packages/partitiongraph/src/frame-loop.js";

/** Deterministic scheduler: frames fire only when the test says so. */
class FakeScheduler implements FrameScheduler {
  private next = 1;
  private pending = new Map<number, () => void>();
  readonly cancelled: number[] = [];

  request(callback: () => void): number {
    const handle = this.next++;
    this.pending.set(handle, callback);
    return handle;
  }

  cancel(handle: number): void {
    this.cancelled.push(handle);
    this.pending.delete(handle);
  }

  get size(): number {
    return this.pending.size;
  }

  /** The oldest pending callback, without consuming it. */
  peekNext(): () => void {
    const first = this.pending.values().next();
    if (first.done) throw new Error("no pending frame");
    return first.value;
  }

  /** Run the oldest pending callback once. */
  runNext(): void {
    const first = this.pending.entries().next();
    if (first.done) throw new Error("no pending frame");
    const [handle, callback] = first.value;
    this.pending.delete(handle);
    callback();
  }
}

describe("FrameLoop", () => {
  it("schedules frames continuously while active", () => {
    const scheduler = new FakeScheduler();
    let frames = 0;
    const loop = new FrameLoop(scheduler, () => frames++);

    loop.start();
    expect(loop.isActive).toBe(true);
    expect(scheduler.size).toBe(1);

    scheduler.runNext();
    expect(frames).toBe(1);
    expect(scheduler.size).toBe(1); // next frame already scheduled

    scheduler.runNext();
    expect(frames).toBe(2);
  });

  it("pause cancels the pending frame; resume restarts it", () => {
    const scheduler = new FakeScheduler();
    let frames = 0;
    const loop = new FrameLoop(scheduler, () => frames++);

    loop.start();
    const stale = scheduler.peekNext();
    loop.pause();
    expect(loop.isActive).toBe(false);
    expect(loop.isPaused).toBe(true);
    expect(scheduler.size).toBe(0);
    expect(scheduler.cancelled).toHaveLength(1);

    // A stale callback that still fires must not run the frame.
    stale();
    expect(frames).toBe(0);

    loop.resume();
    expect(loop.isPaused).toBe(false);
    expect(loop.isActive).toBe(true);
    expect(scheduler.size).toBe(1);
    scheduler.runNext();
    expect(frames).toBe(1);
  });

  it("resume is a no-op unless paused, start is idempotent", () => {
    const scheduler = new FakeScheduler();
    let frames = 0;
    const loop = new FrameLoop(scheduler, () => frames++);

    loop.resume();
    expect(scheduler.size).toBe(0);
    expect(loop.isActive).toBe(false);

    loop.start();
    loop.start();
    expect(scheduler.size).toBe(1);

    scheduler.runNext();
    expect(frames).toBe(1);
  });

  it("stop clears both active and paused state", () => {
    const scheduler = new FakeScheduler();
    let frames = 0;
    const loop = new FrameLoop(scheduler, () => frames++);

    loop.start();
    loop.pause();
    loop.stop();
    expect(loop.isActive).toBe(false);
    expect(loop.isPaused).toBe(false);
    expect(scheduler.size).toBe(0);

    loop.start();
    expect(loop.isActive).toBe(true);
    scheduler.runNext();
    expect(frames).toBe(1);
  });
});
