/**
 * Main-thread client for the simulation worker.
 *
 * The worker runs the engine tick loop; this client keeps only the LATEST frame and
 * exposes it to the render loop. Rendering never waits for a simulation step.
 */

import type { SimCommand, SimFrame, SimMessage } from "./sim-worker-protocol.js";

export class SimulationWorkerClient {
  private worker: Worker;
  private latest: SimFrame | null = null;
  private frameNo = 0;
  private onFrameCb: ((frame: SimFrame) => void) | null = null;
  private onWarmupCb: ((remaining: number) => void) | null = null;
  private warmupRemaining = 0;

  constructor() {
    this.worker = new Worker(new URL("./sim-worker-entry.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<SimMessage>) => {
      const msg = event.data;
      if (msg.type === "warmup") {
        this.warmupRemaining = msg.remaining;
        this.onWarmupCb?.(msg.remaining);
      }
      if (msg.type === "frame") {
        this.latest = msg.frame;
        this.frameNo++;
        this.onFrameCb?.(msg.frame);
      }
    };
  }

  get frameCount(): number { return this.frameNo; }
  get latestFrame(): SimFrame | null { return this.latest; }

  onFrame(cb: (frame: SimFrame) => void): void { this.onFrameCb = cb; }
  onWarmup(cb: (remaining: number) => void): void { this.onWarmupCb = cb; }
  get warmingUp(): boolean { return this.warmupRemaining > 0; }

  init(
    spec: Record<string, unknown>,
    options: Record<string, unknown>,
    viewport: { x: number; y: number; zoom: number; width: number; height: number; dpr: number },
    width: number,
    height: number,
    warmupTicks?: number
  ): void {
    const cmd: SimCommand = { type: "init", spec, options, viewport, width, height, warmupTicks };
    this.worker.postMessage(cmd);
  }

  setViewport(x: number, y: number, zoom: number): void {
    this.worker.postMessage({ type: "viewport", x, y, zoom } satisfies SimCommand);
  }

  run(ticks: number): void {
    this.worker.postMessage({ type: "run", ticks } satisfies SimCommand);
  }

  /** Push live layout settings to the worker (minimum spacing, isolation mode). */
  updateOptions(options: { minimumSpacing?: number; isolationMode?: string }): void {
    this.worker.postMessage({ type: "options", ...options } satisfies SimCommand);
  }

  /** Forward a pointer drag to the worker's graph (decoupled mode). */
  beginDrag(nodeId: number): void {
    this.worker.postMessage({ type: "drag", phase: "begin", nodeId } satisfies SimCommand);
  }
  dragNode(nodeId: number, x: number, y: number): void {
    this.worker.postMessage({ type: "drag", phase: "move", nodeId, x, y } satisfies SimCommand);
  }
  endDrag(nodeId: number, x: number, y: number): void {
    this.worker.postMessage({ type: "drag", phase: "end", nodeId, x, y } satisfies SimCommand);
  }

  pause(): void {
    this.worker.postMessage({ type: "pause" } satisfies SimCommand);
  }

  dispose(): void { this.worker.terminate(); }
}