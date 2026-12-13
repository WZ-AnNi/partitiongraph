/**
 * Frame-loop primitive used by {@link PartitionGraphApp}.
 *
 * The loop owns exactly one requestAnimationFrame schedule. It is deliberately
 * separate from the app so pause/resume semantics can be unit-tested with an
 * injected scheduler (the browser's rAF is not available in Node).
 *
 * Semantics:
 *  - `start()` is idempotent and clears a paused state.
 *  - `pause()` cancels the pending frame but remembers that the loop was paused,
 *    so `resume()` is a no-op unless the loop is actually paused.
 *  - `stop()` cancels and forgets the paused state (a later `start()` works).
 *  - Each scheduled callback fires `frame` and then schedules the next one, so a
 *    throwing frame callback still cannot wedge the schedule (the app catches its
 *    own errors); callers that throw should stop the loop themselves.
 */

export interface FrameScheduler {
  request(callback: () => void): number;
  cancel(handle: number): void;
}

export class FrameLoop {
  private handle: number | null = null;
  private active = false;
  private paused = false;

  constructor(
    private readonly scheduler: FrameScheduler,
    private readonly frame: () => void
  ) {}

  /** True while frames are being scheduled. */
  get isActive(): boolean {
    return this.active;
  }

  /** True between `pause()` and `resume()`/`stop()`. */
  get isPaused(): boolean {
    return this.paused;
  }

  start(): void {
    if (this.active) return;
    this.active = true;
    this.paused = false;
    this.schedule();
  }

  pause(): void {
    if (!this.active) return;
    this.active = false;
    this.paused = true;
    this.cancelHandle();
  }

  resume(): void {
    if (!this.paused) return;
    this.paused = false;
    this.active = true;
    this.schedule();
  }

  stop(): void {
    this.active = false;
    this.paused = false;
    this.cancelHandle();
  }

  private schedule(): void {
    this.handle = this.scheduler.request(this.tick);
  }

  private readonly tick = (): void => {
    this.handle = null;
    if (!this.active) return;
    // Schedule before running the frame: the next vsync is requested even if the
    // frame itself takes most of the budget, matching the previous inline loop.
    this.schedule();
    this.frame();
  };

  private cancelHandle(): void {
    if (this.handle !== null) {
      this.scheduler.cancel(this.handle);
      this.handle = null;
    }
  }
}
