/**
 * Simulation worker: owns the engine, ticks it, streams packed render frames.
 * Browser Worker entry (uses `self.onmessage`).
 */

import { generateDataset } from "@partitiongraph/core";
import { PartitionGraphEngine } from "./engine.js";
import type { SimCommand, SimFrame, SimMessage } from "./sim-worker-protocol.js";

let engine: PartitionGraphEngine | null = null;
let running = false;
let view = { x: 0, y: 0, zoom: 1 };
let pendingTicks = 0;
let loopStarted = false;
/** Physics-only ticks to run before streaming frames (layout convergence). */
let warmupTicks = 0;
const WARMUP_BATCH = 2;

const scope = self as unknown as { postMessage(m: SimMessage, t?: Transferable[]): void; onmessage: ((e: MessageEvent<SimCommand>) => void) | null };

function packFrame(tickMs: number): SimFrame {
  const snap = engine!.getSnapshot();
  const regions = engine!.getRegions();
  const n = snap.nodes.length;
  const nodeData = new Float32Array(n * 5);
  for (let i = 0; i < n; i++) {
    const nd = snap.nodes[i];
    const b = i * 5;
    nodeData[b] = nd.x;
    nodeData[b + 1] = nd.y;
    nodeData[b + 2] = nd.radius;
    nodeData[b + 3] = nd.cluster;
    nodeData[b + 4] = nd.flags ?? 0;
  }
  // Contours: [regionId, count, x0,y0, x1,y1, ...] so the main thread can rebuild
  // RegionGeometry without cloning the object graph.
  let total = 0;
  for (const r of regions) {
    total += 2 + r.visualContour.length * 2;
    total += 2 + r.hardBoundary.length * 2;
  }
  const contours = new Float32Array(total);
  const hardBoundaries = new Float32Array(total);
  let o = 0, h = 0;
  for (const r of regions) {
    contours[o++] = r.regionId;
    contours[o++] = r.visualContour.length;
    for (const p of r.visualContour) { contours[o++] = p.x; contours[o++] = p.y; }
    hardBoundaries[h++] = r.regionId;
    hardBoundaries[h++] = r.hardBoundary.length;
    for (const p of r.hardBoundary) { hardBoundaries[h++] = p.x; hardBoundaries[h++] = p.y; }
  }
  const centroids = new Float32Array(snap.clusters.length * 2);
  for (let i = 0; i < snap.clusters.length; i++) {
    centroids[i * 2] = snap.clusters[i].centroidX;
    centroids[i * 2 + 1] = snap.clusters[i].centroidY;
  }
  return { version: snap.version, tickMs, nodeCount: n, nodeData, edgeCount: snap.edges.length, contours, hardBoundaries, centroids, regionCount: regions.length };
}

function loop(): void {
  if (!engine) return;
  if (running && pendingTicks !== 0) {
    try {
      const t0 = performance.now();
      // Warm-up: run physics-only ticks first so the layout settles before the first
      // frame is streamed. Without this the user sees the raw generator grid for many
      // seconds (physics runs at only a few fps at 20k), which looks broken.
      if (warmupTicks > 0) {
        const batch = Math.min(warmupTicks, WARMUP_BATCH);
        for (let i = 0; i < batch; i++) engine.tick({ viewport: { ...engine.viewport, ...view } });
        warmupTicks -= batch;
        scope.postMessage({ type: "warmup", remaining: warmupTicks });
        if (warmupTicks === 0) {
          const f = packFrame(performance.now() - t0);
          scope.postMessage({ type: "frame", frame: f }, [f.nodeData.buffer, f.contours.buffer, f.hardBoundaries.buffer, f.centroids.buffer]);
        }
        setTimeout(loop, 0);
        return;
      }
      engine.tick({ viewport: { ...engine.viewport, ...view } });
      const physMs = performance.now() - t0;
      if (pendingTicks > 0) pendingTicks--;
      const base = packFrame(physMs);
      const frame = base;
      scope.postMessage({ type: "frame", frame }, [frame.nodeData.buffer, frame.contours.buffer, frame.hardBoundaries.buffer, frame.centroids.buffer]);
    } catch (err) {
      scope.postMessage({ type: "error", message: "tick: " + (err instanceof Error ? err.stack : String(err)) });
      running = false;
    }
  }
  setTimeout(loop, 0);
}

scope.onmessage = (event: MessageEvent<SimCommand>) => {
  const cmd = event.data;
  try {
    if (cmd.type === "init") {
      // Rebuild the EXACT same graph on the worker via the deterministic generator.
      // Hand-packing individual fields previously lost cluster.members and physics
      // params, which made the simulation diverge into a cross shape with no contours.
      const ds = generateDataset(cmd.spec as never);
      engine = new PartitionGraphEngine(ds.graph, cmd.options as never);
      engine.setViewport({ ...cmd.viewport, width: cmd.width, height: cmd.height });
      view = { x: cmd.viewport.x, y: cmd.viewport.y, zoom: cmd.viewport.zoom };
      warmupTicks = cmd.warmupTicks ?? 0;
      scope.postMessage({ type: "ready" });
      loop();
    } else if (cmd.type === "viewport") {
      view = { x: cmd.x, y: cmd.y, zoom: cmd.zoom };
    } else if (cmd.type === "run") {
      running = true;
      pendingTicks += cmd.ticks;
      if (loopStarted) return;
      loopStarted = true;
      loop();
    } else if (cmd.type === "pause") {
      running = false;
    } else if (cmd.type === "options") {
      if (!engine) return;
      if (cmd.minimumSpacing !== undefined) engine.setMinimumSpacing(cmd.minimumSpacing);
      if (cmd.isolationMode !== undefined) engine.setIsolationMode(cmd.isolationMode as never);
    } else if (cmd.type === "drag") {
      if (!engine) return;
      if (cmd.phase === "begin") engine.beginDrag(cmd.nodeId);
      else if (cmd.phase === "move") engine.dragNode(cmd.nodeId, cmd.x ?? 0, cmd.y ?? 0);
      else engine.endDrag(cmd.nodeId);
    }
  } catch (err) {
    scope.postMessage({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};