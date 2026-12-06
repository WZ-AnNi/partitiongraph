import { describe, expect, it } from "vitest";
import { NodeHitGrid } from "../../packages/renderer-spiderweb/src/hitGrid.js";

function grid(nodes: Array<{ x: number; y: number; r: number; id: number }>): NodeHitGrid {
  const xs = new Float64Array(nodes.map((n) => n.x));
  const ys = new Float64Array(nodes.map((n) => n.y));
  const radii = new Float64Array(nodes.map((n) => n.r));
  const ids = new Int32Array(nodes.map((n) => n.id));
  const g = new NodeHitGrid();
  g.rebuild(xs, ys, radii, ids, nodes.length);
  return g;
}

describe("spiderweb hit grid", () => {
  it("finds a node containing the point", () => {
    const g = grid([{ x: 0, y: 0, r: 5, id: 7 }, { x: 100, y: 0, r: 5, id: 9 }]);
    expect(g.hit(1, 0)).toBe(7);
    expect(g.hit(100.1, 0)).toBe(9);
  });

  it("returns null outside every radius", () => {
    const g = grid([{ x: 0, y: 0, r: 5, id: 7 }]);
    expect(g.hit(50, 0)).toBeNull();
  });

  it("prefers the nearest centre", () => {
    const g = grid([{ x: -2, y: 0, r: 5, id: 1 }, { x: 2, y: 0, r: 5, id: 2 }]);
    expect(g.hit(-1, 0)).toBe(1);
    expect(g.hit(1, 0)).toBe(2);
  });

  it("breaks exact ties by lower id", () => {
    const g = grid([{ x: 0, y: 0, r: 5, id: 5 }, { x: 0, y: 0, r: 5, id: 3 }]);
    expect(g.hit(0, 0)).toBe(3);
  });

  it("handles an empty graph", () => {
    const g = grid([]);
    expect(g.hit(0, 0)).toBeNull();
  });
});
