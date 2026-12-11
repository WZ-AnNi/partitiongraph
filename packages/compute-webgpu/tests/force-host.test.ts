import { describe, expect, it } from "vitest";
import { packPositions, packVelocities, packMisc, packClusters, buildCsr, unpackForceResult, packForceParams, allocForceOut, unpackForceOut } from "@partitiongraph/compute-webgpu/internal";
import { makeFixtures } from "@partitiongraph/compute";

/**
 * Host-side packing for the WebGPU force kernel.
 *
 * These run in plain Node (no GPU) and pin the buffer layouts the WGSL expects:
 * [x*n | y*n | radius*n], [vx*n | vy*n], [mass*n | fixed*n | cid*n].
 */

describe("force host packing", () => {
  it("lays positions out as [x*n | y*n | radius*n]", () => {
    const f = makeFixtures(1, 4, 1).force;
    const p = packPositions(f);
    expect(p).toHaveLength(12);
    for (let i = 0; i < 4; i++) {
      expect(p[i]).toBeCloseTo(f.x[i], 6);
      expect(p[4 + i]).toBeCloseTo(f.y[i], 6);
      expect(p[8 + i]).toBeCloseTo(f.radius[i], 6);
    }
  });

  it("lays velocities out as [vx*n | vy*n]", () => {
    const f = makeFixtures(2, 3, 1).force;
    const v = packVelocities(f);
    expect(v).toHaveLength(6);
  });

  it("lays misc out as [mass*n | fixed*n | cid*n]", () => {
    const f = makeFixtures(3, 3, 2).force;
    const m = packMisc(f);
    expect(m).toHaveLength(9);
    for (let i = 0; i < 3; i++) {
      expect(m[i]).toBeCloseTo(f.mass[i], 6);
      expect(m[3 + i]).toBe(f.fixed[i]);
      expect(m[6 + i]).toBe(f.cluster[i]);
    }
  });

  it("round-trips positions through unpack", () => {
    const f = makeFixtures(4, 3, 1).force;
    const pos = packPositions(f);
    const vel = packVelocities(f);
    const out = unpackForceResult(pos, vel, 3);
    for (let i = 0; i < 3; i++) {
      expect(out.x[i]).toBeCloseTo(f.x[i], 6);
      expect(out.y[i]).toBeCloseTo(f.y[i], 6);
      expect(out.vx[i]).toBeCloseTo(f.vx[i], 6);
      expect(out.vy[i]).toBeCloseTo(f.vy[i], 6);
    }
  });

  it("packs the cluster block as [cx*m | cy*m | count*m]", () => {
    const f = makeFixtures(5, 6, 3).force;
    const cl = packClusters(f, 3);
    expect(cl).toHaveLength(9);
    // Cluster 0 centroid = mean of its members.
    let sx = 0;
    let sy = 0;
    let c = 0;
    for (let i = 0; i < f.count; i++) {
      if (f.cluster[i] === 0) {
        sx += f.x[i];
        sy += f.y[i];
        c++;
      }
    }
    if (c > 0) {
      expect(cl[0]).toBeCloseTo(sx / c, 4);
      expect(cl[3]).toBeCloseTo(sy / c, 4);
      expect(cl[6]).toBe(c);
    }
  });

  it("CSR neighbour sets match brute force exactly (completeness)", () => {
    const f = makeFixtures(4321, 1200, 8).force;
    const r = f.params.repulseRadius;
    const r2 = r * r;
    const csr = buildCsr(f, r);
    const n = f.count;
    const base = n + 1;
    let mismatches = 0;
    let worstNode = -1;
    for (let i = 0; i < n; i++) {
      const s = csr.neighbourData[i];
      const e = csr.neighbourData[i + 1];
      const got = new Set<number>();
      for (let k = s; k < e; k++) got.add(csr.neighbourData[base + k]);
      const want = new Set<number>();
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const dx = f.x[i] - f.x[j];
        const dy = f.y[i] - f.y[j];
        if (dx * dx + dy * dy <= r2) want.add(j);
      }
      if (got.size !== want.size) { mismatches++; if (worstNode < 0) worstNode = i; continue; }
      for (const j of want) if (!got.has(j)) { mismatches++; if (worstNode < 0) worstNode = i; break; }
    }
    expect(mismatches, "nodes whose CSR neighbour set != brute force (worst node " + worstNode + ")").toBe(0);
  });

  it("round-trips the double-buffered [x'|y'|vx'|vy'] output", () => {
    const n = 4;
    const out = allocForceOut(n);
    expect(out.length).toBe(4 * n);
    for (let i = 0; i < n; i++) {
      out[i] = i + 1;        // x'
      out[n + i] = 10 + i;   // y'
      out[2 * n + i] = 100 + i; // vx'
      out[3 * n + i] = 1000 + i; // vy'
    }
    const r = unpackForceOut(out, n);
    for (let i = 0; i < n; i++) {
      expect(r.x[i]).toBe(i + 1);
      expect(r.y[i]).toBe(10 + i);
      expect(r.vx[i]).toBe(100 + i);
      expect(r.vy[i]).toBe(1000 + i);
    }
  });

  it("packs params with count, strides and clusterStride", () => {
    const f = makeFixtures(6, 5, 2).force;
    const p = packForceParams(5, f.edgeEndpoints.length / 2, f.params, 2);
    const u = new Uint32Array(p.buffer);
    expect(u[0]).toBe(5);        // count
    expect(u[12]).toBe(5);       // posStride
    expect(u[13]).toBe(5);       // velStride
    expect(u[14]).toBe(2);       // clusterStride
    expect(p[2]).toBeCloseTo(f.params.repulsionStrength, 4);
  });

  it("packs CSR lists into single collision-free, sorted buffers", () => {
    const f = makeFixtures(7, 40, 2).force;
    const csr = buildCsr(f, f.params.repulseRadius);
    const n = f.count;
    // neighbourData = [offsets(n+1) | indices]
    expect(csr.neighbourData.length).toBe(n + 1 + csr.neighbourCount);
    // edgeData = [offsets(n+1) | opposite endpoints]
    expect(csr.edgeData.length).toBeGreaterThanOrEqual(n + 1);
    // Offsets non-decreasing.
    for (let i = 1; i <= n; i++) {
      expect(csr.neighbourData[i]).toBeGreaterThanOrEqual(csr.neighbourData[i - 1]);
      expect(csr.edgeData[i]).toBeGreaterThanOrEqual(csr.edgeData[i - 1]);
    }
    // Each node's neighbour sub-list ascending and duplicate-free (a hash-collision
    // duplicate here would double-count repulsion).
    for (let i = 0; i < n; i++) {
      const s = csr.neighbourData[i];
      const e = csr.neighbourData[i + 1];
      for (let k = s + 1; k < e; k++) {
        const prev = csr.neighbourData[n + 1 + k - 1];
        const cur = csr.neighbourData[n + 1 + k];
        expect(cur).toBeGreaterThan(prev);
      }
    }
  });

});
