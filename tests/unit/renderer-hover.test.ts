import { describe, expect, it } from "vitest";
import { NodeHoverTracker } from "@partitiongraph/renderer";

/**
 * Hover semantics shared by every renderer adapter.
 *
 * Pointer moves arrive at display rate, so consumers must only hear about
 * transitions. These tests pin the exact contract the adapters rely on.
 */
describe("NodeHoverTracker", () => {
  it("emits only on transitions and reports world coordinates", () => {
    const events: Array<[number | null, number, number]> = [];
    const hover = new NodeHoverTracker((id, x, y) => events.push([id, x, y]));

    expect(hover.update(7, 10, 20)).toBe(true);
    expect(hover.update(7, 11, 21)).toBe(false);
    expect(hover.update(7, 12, 22)).toBe(false);
    expect(hover.update(3, 30, 40)).toBe(true);
    expect(hover.update(null, 50, 60)).toBe(true);
    expect(hover.update(null, 51, 61)).toBe(false);

    expect(events).toEqual([
      [7, 10, 20],
      [3, 30, 40],
      [null, 50, 60],
    ]);
    expect(hover.hovered).toBeNull();
  });

  it("clear is a null transition and is idempotent", () => {
    const events: Array<number | null> = [];
    const hover = new NodeHoverTracker((id) => events.push(id));
    hover.update(1, 0, 0);
    hover.clear(5, 6);
    hover.clear(7, 8);
    expect(events).toEqual([1, null]);
    expect(hover.hovered).toBeNull();
  });

  it("works without a consumer (tracking only)", () => {
    const hover = new NodeHoverTracker();
    expect(hover.update(2, 0, 0)).toBe(true);
    expect(hover.hovered).toBe(2);
    expect(hover.update(2, 0, 0)).toBe(false);
    expect(hover.clear(0, 0)).toBe(true);
  });
});
