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

  constructor() {
    this.worker = new Worker(new URL("./sim-worker-entry.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<SimMessage>) => {
      const msg = event.data;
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

  init(nodeData: Float32Array, edgeEnds: Int32Array, edgeWeights: Float32Array, width: number, height: number): void {
    const cmd: SimCommand = { type: "init", nodeData, edgeEnds, edgeWeights, clusterCentres: new Float32Array(0), width, height };
    this.worker.postMessage(cmd, [nodeData.buffer, edgeEnds.buffer, edgeWeights.buffer]);
  }

  setViewport(x: number, y: number, zoom: number): void {
    this.worker.postMessage({ type: "viewport", x, y, zoom } satisfies SimCommand);
  }

  run(ticks: number): void {
    this.worker.postMessage({ type: "run", ticks } satisfies SimCommand);
  }

  pause(): void {
    this.worker.postMessage({ type: "pause" } satisfies SimCommand);
  }

  dispose(): void { this.worker.terminate(); }
}