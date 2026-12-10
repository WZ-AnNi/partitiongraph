/**
 * Main-thread client for the region-pipeline worker.
 *
 * Keeps a single in-flight request and drops replies whose snapshot is already stale,
 * so the main thread never applies geometry older than the previous frame. If the worker
 * is busy, `request()` resolves with `null` and the caller keeps its current geometry --
 * degrading to "no new geometry this frame" rather than blocking the frame loop.
 *
 * The transport is abstracted so this works with a browser `Worker` and with node
 * `worker_threads` (the tests use the latter).
 */

import type { PipelineOptions } from "./pipeline.js";
import type { PackedPipelineInput, PipelineRequest, PipelineResponse } from "./pipeline-worker-protocol.js";

/** Minimal transport surface shared by browser Worker and node worker_threads. */
export interface WorkerTransport {
  postMessage(message: unknown): void;
  onMessage(handler: (message: PipelineResponse) => void): void;
  terminate(): void | Promise<void>;
}

export interface PipelineWorkerClientOptions {
  /** Drop a reply when a newer request has already been issued (default true). */
  readonly dropStale?: boolean;
}

export class PipelineWorkerClient {
  private readonly transport: WorkerTransport;
  private readonly dropStale: boolean;
  private nextId = 1;
  private inFlightId = -1;
  private pending: { id: number; resolve: (value: PipelineResponse | null) => void } | null = null;
  private closed = false;

  constructor(transport: WorkerTransport, options: PipelineWorkerClientOptions = {}) {
    this.transport = transport;
    this.dropStale = options.dropStale !== false;
    transport.onMessage((message) => {
      const pending = this.pending;
      if (!pending) return;
      if (message.id !== pending.id) return; // stale reply: ignore
      this.pending = null;
      this.inFlightId = -1;
      pending.resolve(message);
    });
  }

  get busy(): boolean {
    return this.pending !== null;
  }

  /** True when the most recent request was dropped because the worker was busy. */
  get lastRequestDropped(): boolean {
    return this.dropped;
  }
  private dropped = false;

  /**
   * Ask the worker for geometry for `snapshot`.
   *
   * Resolves with `null` when the worker is still busy (the caller should keep its
   * current geometry) or when the client has been closed.
   */
  request(input: PackedPipelineInput, options: PipelineOptions): Promise<PipelineResponse | null> {
    if (this.closed) return Promise.resolve(null);
    if (this.pending) {
      // One in flight is enough: piling up requests adds latency without improving
      // freshness, and the newest snapshot is always the most useful one.
      this.dropped = true;
      return Promise.resolve(null);
    }
    this.dropped = false;
    const id = this.nextId++;
    this.inFlightId = id;
    const message: PipelineRequest = { id, input, options };
    return new Promise((resolve) => {
      this.pending = { id, resolve };
      this.transport.postMessage(message);
    });
  }

  async close(): Promise<void> {
    this.closed = true;
    const pending = this.pending;
    this.pending = null;
    if (pending) pending.resolve(null);
    await this.transport.terminate();
  }
}
