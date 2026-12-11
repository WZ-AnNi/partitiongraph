/**
 * Simulation worker: owns the engine, ticks it, streams packed render frames.
 * Browser Worker entry (uses `self.onmessage`).
 */

import { Graph } from "@partitiongraph/core";
import { PartitionGraphEngine } from "./engine.js";
import type { SimCommand, SimFrame, SimMessage } from "./sim-worker-protocol.js";

let engine: PartitionGraphEngine | null = null;
let running = false;
let view = { x: 0, y: 0, zoom: 1 };
let pendingTicks = 0;
let loopStarted = false;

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
      engine.tick({ viewport: { ...engine.viewport, ...view } });
      const ms = performance.now() - t0;
      if (pendingTicks > 0) pendingTicks--;
      const frame = packFrame(ms);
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
      const g = new Graph();
      const n = cmd.nodeData.length / 6;
      for (let i = 0; i < n; i++) {
        const b = i * 6;
        g.addNode({
          x: cmd.nodeData[b], y: cmd.nodeData[b + 1], radius: cmd.nodeData[b + 2],
          mass: cmd.nodeData[b + 3], cluster: cmd.nodeData[b + 4] | 0, flags: cmd.nodeData[b + 5] | 0,
        });
      }
      // Add edges: the graph uses node IDs; our nodeData is indexed by slot and node IDs
      // were assigned as 0..n-1, so the edge endpoint slots are already node IDs.
      const em = cmd.edgeWeights.length;
      for (let e = 0; e < em; e++) {
        const src = cmd.edgeEnds[e * 2];
        const dst = cmd.edgeEnds[e * 2 + 1];
        if (src < 0 || dst < 0 || src >= n || dst >= n) continue;
        g.addEdge({ source: src, target: dst, weight: cmd.edgeWeights[e] });
      }
      engine = new PartitionGraphEngine(g, {});
      engine.setViewport({ x: 0, y: 0, zoom: 1, width: cmd.width, height: cmd.height, dpr: 1 });
      const edges = new Int32Array(cmd.edgeEnds); // keep a copy before transfer
      scope.postMessage({ type: "ready", edgeEnds: edges }, [edges.buffer]);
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
    }
  } catch (err) {
    scope.postMessage({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};