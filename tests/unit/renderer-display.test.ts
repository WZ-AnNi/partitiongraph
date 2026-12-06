import { describe, expect, it } from "vitest";
import { visibleEdges } from "../../packages/renderer/src/index.js";

function node(id: number, cluster: number) {
  return { id, x: 0, y: 0, radius: 4, mass: 1, cluster, flags: 0 };
}
function edge(id: number, source: number, target: number) {
  return { id, source, target, weight: 1 };
}

const nodes = [node(0, 0), node(1, 0), node(2, 1), node(3, 1)];
const edges = [edge(10, 0, 1), edge(11, 1, 2), edge(12, 2, 3)];

describe("visibleEdges", () => {
  it("returns the input array untouched when the switch is off", () => {
    expect(visibleEdges(nodes, edges, {})).toBe(edges);
    expect(visibleEdges(nodes, edges, { hideCrossClusterEdges: false })).toBe(edges);
  });

  it("keeps only intra-cluster edges when the switch is on", () => {
    expect(visibleEdges(nodes, edges, { hideCrossClusterEdges: true }).map((e) => e.id)).toEqual([10, 12]);
  });

  it("keeps an edge whose endpoint is unknown instead of dropping geometry", () => {
    const out = visibleEdges(nodes, [edge(20, 0, 99), edge(21, 0, 2)], { hideCrossClusterEdges: true });
    expect(out.map((e) => e.id)).toEqual([20]);
  });

  it("does not mutate the input", () => {
    const before = edges.map((e) => e.id);
    visibleEdges(nodes, edges, { hideCrossClusterEdges: true });
    expect(edges.map((e) => e.id)).toEqual(before);
  });
});
