import type { ScenarioRenderer } from "./scenarios.js";
import type { PartitionGraphEngine } from "@partitiongraph/engine";
import type { BenchmarkBackend } from "./runner.js";
import { mockBackend } from "./mock-renderer.js";

/**
 * Backend registry.
 *
 * Real browser backends (Sigma / G6 / PixiJS) are registered by the browser
 * harness, which imports the adapter packages and supplies DOM containers. The
 * Node harness only registers the headless reference backend, because Sigma/G6/Pixi
 * all require a real DOM + canvas/WebGL context.
 *
 * This split is deliberate and reported honestly: Node runs measure core cost;
 * browser runs measure renderer cost.
 */

export interface BackendFactoryContext {
  readonly document: Document;
  readonly container: HTMLElement;
  readonly width: number;
  readonly height: number;
}

/** Create a browser-backed adapter. Provided by the browser harness. */
export type BrowserBackendFactory = {
  name: string;
  availability(): { available: boolean; reason?: string };
  create(engine: PartitionGraphEngine, ctx: BackendFactoryContext): Promise<ScenarioRenderer>;
};

export interface HarnessBackends {
  readonly real: readonly BrowserBackendFactory[];
  readonly mockOnly: boolean;
}

export function nodeBackends(): readonly BenchmarkBackend[] {
  return [mockBackend()];
}

export function backendNames(backends: readonly BenchmarkBackend[]): string[] {
  return backends.map((b) => b.name);
}
