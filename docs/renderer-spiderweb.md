# @partitiongraph/spiderweb

A GPU renderer written **only** for PartitionGraph. It is not a general graph
renderer and deliberately does not try to be: no layout, no plugin system, no sprite
or text atlas, no per-element scene graph. It knows the four primitive kinds this
engine emits and draws each as one batch.

### Coverage now: both backends, outlines AND fills

The first pass culled only the WebGPU outline batch. This round extends the same idea to:

- **region fills (WebGPU + WebGL2)**: triangles are culled as whole units — dropping one
  vertex of a triangle would corrupt it. At 20k/100 regions, visible triangles are
  3,779/15,315 (24.7%) at zoom 1, 492 (3.2%) at zoom 2, 171 (1.1%) at zoom 4.
- **outlines (WebGL2)**: the fallback path repacks its 5-float segment source into the
  8-float GL instance layout, skipping segments whose bbox misses the viewport.
- **camera-only frames**: both backends key the cull on the clip transform, so a pan
  re-packs even though scene content is unchanged (`upload === false`).

`cullTrianglesInto()` in `frustum.ts` keeps whole triangles contiguous; its unit test
asserts a crossing triangle retains all three vertices. Visual checks at 1k/10 clusters
on both WebGPU and `?webgl2` confirm no missing fill or outline segments.

Not culled: nodes (already done in the WebGPU prep compute pass), and edges (clipped by
the vertex shader). Hard boundaries are drawn only on request and left unculled to keep
that path simple.

## 2D viewport frustum culling (performance only)

3D engines cull whole subtrees outside the view frustum; the 2D analogue rejects
primitives whose bounding box lies outside the viewport rectangle. Applied here to the
region-outline batch, which is the one large primitive group with no GPU-side cull.

| zoom | stroke segments kept | cull cost |
|---:|---:|---:|
| 1 | 3,780 / 15,515 (24.4%) | 0.31 ms |
| 2 | 341 / 15,515 (2.2%) | 0.14 ms |
| 4 | 52 / 15,515 (0.3%) | 0.14 ms |

At zoom >= 1 the previous renderer drew all 15,515 segments even though 97-99.7% were off
screen. Culling now re-packs only the visible instances into a reusable scratch buffer and
draws that smaller count. The test is conservative (a segment is kept when its bbox merely
touches the viewport, plus a 2px margin), so no visible segment is ever dropped;
`tests/renderer-spiderweb/frustum.test.ts` asserts this over several zoom levels.

The cache key includes the clip transform, so a pan re-packs without waiting for a
geometry-revision bump. Full-screen frames keep almost everything and pay ~0.3 ms.

Note on scope: node positions are already culled on the GPU by the prep compute pass;
edges are drawn from the storage buffer and clipped by the vertex shader. This change
targets only the outline batch, where the reduction is largest and the cull cost smallest.

## Stroke buffer upload: the second half of the 6-vs-8 stride bug

Reported symptom: floating/detached contour arcs, an empty polygon with no nodes, and
long stray lines crossing the scene.

The stroke vertex layout is `arrayStride: 32` = **8 floats per instance** (vec4 segment,
half-width, packed colour, 2 floats padding). `SceneBuilder` allocates and writes with
stride 8, as pinned by `stroke-layout.test.ts`. But the WebGPU upload used
`strokeInstance.subarray(0, scene.strokeCount * 6)` — it sent only 6 floats per instance.

So the last quarter of the GPU buffer was never refreshed and kept the PREVIOUS frame's
coordinates. Because only some instances were stale, the result looked like a handful of
ghost shapes rather than an obviously broken scene — and pixel-count assertions still
passed because plenty of correct geometry was painted.

Fix: upload `scene.strokeCount * 8` floats. Verified visually at 1k/10 clusters, 5k/30
clusters and 5k with the worker path: all contours closed, no stray arcs or lines.
Pinned by `tests/renderer-spiderweb/stroke-upload.test.ts`, which asserts the layout, the
writer and the upload all agree on 8 floats per instance.

## Backends

| Path | Requirement | Draw calls per frame |
|---|---|---|
| **WebGPU** (primary) | navigator.gpu + adapter | 4-5 |
| **WebGL2** (fallback) | any WebGL2 context | 4-5 |

Both paths consume the same scene arrays, so switching down changes cost, not
geometry. If WebGPU is missing, the adapter logs the concrete reason once and falls
back — it never silently pretends the GPU path is active.

## Why it is fast

1. **Flat typed arrays, built once per frame.** SceneBuilder produces (x,y,radius)
   node instances, an **index-only** edge list, segment instances for region
   outlines, and ear-clipped triangles for region fills. Arrays grow and are reused,
   so a steady frame allocates nothing.
2. **One draw per primitive kind.** Nodes: one instanced quad with an SDF circle in
   the fragment shader. Edges: one instanced pass whose instances carry only
   (source, target). Region outlines + hard boundaries: one instanced segment-quad
   pass each (screen-space width, expanded in the vertex shader). Region fills: one
   triangle-list pass.
3. **World -> clip happens on the GPU.** The CPU uploads raw world coordinates; the
   vertex shader applies the camera. No per-node transform pass.
4. **A load-bearing compute pass (WebGPU).** prep reads the raw node array
   (x, y, radius, colour) and writes the render instance buffer, transforming each
   node to clip space and zeroing the radius of off-screen nodes. Culling and
   transform therefore cost no CPU time. This is not decoration: the render pass
   reads the buffer the compute pass produced.
5. **Region triangulation is version-gated.** A region is ear-clipped only when its
   version changed; unchanged regions reuse their cached triangles.
6. **The edge index is persistent, and camera-only redraws upload nothing.** See the
   next section: an edge's GPU record is two integers, positions come from the node
   buffer, and a frame whose scene revision did not change re-sends zero vertex data.

Region outlines are real GPU segments, so concave contours are correct — no
bounding-box or circle approximation anywhere.

## Persistent edge index (why medium/static got 3-5x faster)

The first version built a segment quad per edge on the CPU every frame — five floats
per edge, uploaded as instance data. At medium (5k nodes / 15k edges) that is 480 KB
of upload per frame and a full O(m) float pass, and it was the stated floor of the
design ("medium static is roughly at parity with Pixi").

What changed:

| Before | After |
|---|---|
| per-edge instance = (x0, y0, x1, y1, halfWidth) + colour, 32 B | per-edge instance = (sourceIndex, targetIndex), **8 B** |
| rebuilt and uploaded **every frame** | uploaded only when the **topology** changes |
| edge half width / colour per instance | one uniform each |
| node positions duplicated in edge data | read from the node buffer (WebGPU storage buffer, WebGL2 RGBA32F texture) |

Topology detection is an FNV-1a signature over (source, target) pairs; a match means
the index buffer already holds exactly this list. Moving nodes does **not** change the
signature, which is the common case during layout.

Second change in the same spirit: `draw(..., { upload: false })` for camera-only
redraws (pan/zoom, `renderNow()` on an unchanged scene). The vertex/index buffers
already hold the geometry; only the uniforms change, plus the node compute pass
(which must rerun because culling depends on the camera). A static/pan frame is now
uniform writes + one compute dispatch + 4-5 draws.

Measured on this machine, same run (`--backends pixi,spiderweb --scales small,medium
--scenarios static-render,dynamic-layout`):

| scenario | scale | PixiJS (custom batched) | **spiderweb** |
|---|---|---:|---:|
| static-render | small (1k) | 2135 fps / 0.47 ms | **4317 fps / 0.23 ms** |
| static-render | medium (5k) | 1409 fps / 0.70 ms | **5263 fps / 0.19 ms** |
| dynamic-layout | small | 68 fps / 14.8 ms | **86 fps / 11.6 ms** |
| dynamic-layout | medium | 15.9 fps / 62.9 ms | **16.9 fps / 59.3 ms** |

Honest reading: static rendering is now **3.7x** Pixi at medium (it used to be 0.78x,
i.e. behind). Dynamic scenes are dominated by the engine's own tick (≈50-60 ms at
medium on this machine), so the renderer's share is small and the gap stays single
digit — the edge change removes renderer work, it cannot remove core work.

## GPU frame timing (real, not wall clock)

The WebGPU path measures its own GPU duration with `timestamp-query`: the compute
pass opens the span (`beginningOfPassWriteIndex: 0`) and the render pass closes it
(`endOfPassWriteIndex: 1`), so the number covers the actual GPU work of the frame
(transform/cull + all draws), not the CPU submit.

Honest semantics, because WebGPU gives no synchronous timestamp read:

- the resolve+copy+map is asynchronous, so the value describes a frame **1-2 ticks
  old** and is exposed as `RendererStats.gpuFrameMs`;
- measured roughly every 10th frame, and scheduling is skipped while a readback is in
  flight (submitting into a mapped buffer is a validation error);
- when the adapter lacks `timestamp-query`, `gpuFrameMs` stays `null` and
  `canMeasureGpuTime` is false. It is **never** a `performance.now()` value wearing a
  GPU label;
- WebGL2 cannot do this portably (no timer query is enabled for it), so it reports
  `null` too.

Measured in real Chrome on this machine (2,000 nodes, after buffer growth):
**0.085 ms GPU** for the whole frame — while the wall-clock frame time is ~0.2 ms,
i.e. the renderer's own GPU work is a small fraction of a frame that the browser's
compositor dominates. The browser test asserts `gpuFrameMs > 0` **and**
`< 1000` when the device advertises support, and asserts `null` on the WebGL2 path.

Two validation bugs found while adding this, both caught by the test's
"no console errors" assertion (they silently blanked the canvas):

1. `QUERY_RESOLVE | VERTEX` for the resolve buffer — resolve targets need
   `QUERY_RESOLVE | COPY_SRC`.
2. `MAP_READ | COPY_SRC` for the staging buffer — a mappable buffer may only add
   `COPY_DST`, and the copy then went into a **mapped** buffer on the next frame,
   which is "used in submit while mapped".

## Multi-node rendering: what actually cost the frame

Before optimising, the frame was measured with the GPU timestamp query (real GPU ms)
and a CPU split (scene build vs everything else) at every scale. The answer was not
what a "GPU renderer" intuition suggests:

| scale (nodes/edges) | pan | zoom | full CPU build | builder alone |
|---|---:|---:|---:|---:|
| medium (5k/15k) | 0.24 ms | 0.35 ms | 1.1 ms | 0.34 ms |
| large (20k/80k) | 0.43 ms | 0.53 ms | 9.3 ms | 1.0 ms |
| xlarge (50k/200k) | 0.32 ms | 0.70 ms | 12.3 ms | 3.5 ms |

Two facts drove every change below:

1. **GPU time was never the bottleneck.** 0.085 ms of measured GPU work for a
   2,000-node frame; even at 50k nodes the renderer's GPU cost is a fraction of a
   frame. The compositor and the CPU-side packing dominate wall-clock time.
2. **Uploading was the dominant CPU cost at scale**, and much of it was redundant.

### What changed

| Change | Effect (measured) |
|---|---|
| **O(1) edge-topology detection** instead of an FNV-1a hash over every endpoint pair | 20k/80k build **1.71 -> 1.09 ms**; the hash alone cost 0.46 ms (1.74 ms at 200k edges) |
| **Camera-only frames skip the CPU build entirely** (panning changes only the clip uniform) | 3.5 ms -> **0.32 ms** at xlarge (~11x) |
| **Zoom-only frames rewrite just the region outlines** (their width is screen-space) | 8.2 ms -> **0.70 ms** at xlarge (~12x) |
| **Interleaved node/segment/fill buffers built during packing** instead of a second SoA->AoS pass per upload | removes one full traversal and an 800 KB scratch buffer per uploading frame |
| **Outlines and fills keyed off their own revision**, not the frame version (they are camera-independent) | ~2 MB/frame of outline uploads eliminated during camera motion |

A subtlety worth recording: the first attempt at the camera fast path compared the
frame against **freshly assigned** state, so `sameContent` was always true and the
scene went stale. The browser test caught it (`drawnNodes` stayed 1000 after the graph
doubled). The fast path now compares against values captured *before* the assignment,
and content identity includes node/edge **counts**, not just the version number.

### Honest reading of the numbers

- **Frozen-scene and camera-motion benchmarks are now latency-bound.**
  `static-render` and `zoom-pan` reach thousands of fps because those frames skip
  almost all work, and the run-to-run spread is large (one outlier run reported
  8451 fps against a repeatable ~570 fps). The *ordering* is meaningful; single
  numbers are approximate.
- **Dynamic scenes are unchanged and core-bound**: `dynamic-layout` measures 9.5 fps
  (Pixi) vs 8.0 fps (spiderweb) at medium and 1.1 vs 1.1 at large, dominated by the
  engine's own tick (~100-900 ms/frame). The renderer work removed cost that was
  never the limit there -- the honest result, and it means no regression either.

## Vertex layouts are a contract (a ghosting bug)

The user reported dashed, floating "ghost" outlines appearing where no cluster is.
The renderer was drawing real data — at the wrong offsets.

WebGPU binds the segment batch with:

```
arrayStride: 32,   // 8 floats per instance
attributes:
  location 0: float32x4 @ offset 0    // the segment (x0, y0, x1, y1)
  location 1: float32   @ offset 16   // half width
  location 2: uint32    @ offset 20   // packed colour
                                      // offset 24..32 padding
```

`SceneBuilder` was writing that same data at a stride of **6 floats**. Every instance
after the first therefore read its endpoints from the previous instance plus two
floats of the wrong field, and its colour lane from arbitrary data. Rendered, that
produces disconnected dotted segments along the contour — the ghosting.

The bug was introduced when the outline buffer moved from the backend into the scene
builder for performance; the layout was never re-checked against the vertex
declaration. Two lessons:

1. **A stride is a contract between two files.** It belongs in a test, not in two
   comments that can silently diverge.
2. **Pixel-count assertions do not catch this.** The browser test counted 146k painted
   pixels while the outlines were visibly broken, because broken outlines still paint
   *something*. The regression test therefore checks the actual array layout: it asserts
   the buffer has room for 8 floats per instance and that the **second** instance starts
   at float 8 — a check that fails immediately if the stride regresses.

## GPU buffer lifecycle (a bug worth remembering)

Growing a buffer must **never** destroy the old one. Two things can still reference it:
a command buffer already submitted for that frame, and a cached bind group from the
previous frame. Destroying it produced, once per frame:

    [Buffer (unlabeled)] used in submit while destroyed.
     - While calling [Queue].Submit([[CommandBuffer from CommandEncoder "spiderweb"]])

The fix, all three parts required:

1. **Retire, do not destroy.** A replaced buffer moves to a `retired` list and is only
   destroyed in `destroy()`. Growth is geometric, so the retained total stays under 2x
   the live size.
2. **Invalidate bind groups by identity.** Each slot carries a monotonic `generation`;
   the compute bind-group cache key is `rawGeneration:instGeneration`, not a buffer
   label (labels are empty by default, and an unlabelled key silently reuses a bind
   group that points at the replaced buffer).
3. **Wait before tearing down.** `destroy()` waits for `queue.onSubmittedWorkDone()`
   before `device.destroy()`.

Regression coverage: the real-browser test renders a frame, then **doubles the node
count on the same adapter** (forcing growth) and asserts the larger frame still paints
and raises **no console errors**; the playground verification grows the dataset
small -> medium while Spiderweb is mounted for the same reason.

## Contract compliance

The full RendererAdapter: initialize, setGraph, applyFrame, setViewport,
getViewport, resize, setTheme, getTheme, hitTest, getStats, renderNow, destroy.
Interaction is reported through the handlers (onDragStart/Move/End,
onViewportChange, onNodeClick); the engine owns state. Advertised capabilities are
honest: nativeRegions true, batchedNodes true, gpu true, nativeHitTesting false
(a uniform grid in the adapter does hit testing), labels true — see below for what
"labels" means here.

### Why hit testing stays on the CPU (measured, not assumed)

`hitTest` is synchronous in the adapter contract. An exact uniform grid answers a
query in **0.73 µs at 5,000 nodes** (20,000 random queries, this machine), and the
grid is rebuilt only when the scene revision changes (1.2 ms). A GPU compute hit test
would need encode + submit + `mapAsync` and a round trip of ~0.1-1 ms per click —
150-1000x slower for the only thing it is used for (a click or a drag start, not a
per-frame loop). So `nativeHitTesting: false` is a deliberate engineering choice, and
the browser test still verifies the returned id matches the node under the pointer on
both backends.

## Region labels: a 2D overlay, not a glyph atlas

Cluster labels are drawn by a transparent 2D canvas layered above the GPU canvas.
This is deliberate and stated plainly rather than dressed up as GPU text:

- **Why not a glyph atlas.** An atlas means a texture build step, kerning tables and
  a quad per glyph — the "sprite/text system" this package exists to avoid. For
  label counts in the tens (one per region) it would be more machinery, not less.
- **What it costs.** One 2D pass, and only when the scene is redrawn: a static frame
  skips the GPU pass *and* the label pass (the same version/camera/theme check), and
  a pan/zoom redraws labels with the camera because their positions moved.
- **Legibility.** Text is stroked with the page background colour first (a halo), so
  it stays readable over nodes, edges and region fills without a filled box that
  would hide geometry.
- **Placement is pure and tested.** `labelPlacements()` maps each cluster centroid
  through the same camera maths the GPU uses, drops empty labels, hides labels below
  zoom 0.08 and culls anchors outside the viewport margin. Because the engine now
  guarantees a region encloses its nodes, a label sits inside its own region.
- **No new draw calls on the GPU path** — the overlay is a separate element, so the
  GPU frame is still 4-5 draws.

## Usage

    import { createAdapter } from "@partitiongraph/spiderweb";

    const adapter = await createAdapter();            // WebGPU, falling back to WebGL2
    // const adapter = await createAdapter({ forceWebgl2: true });  // A/B compare
    await adapter.initialize({ container, width, height, dpr });
    adapter.setGraph(engine.getSnapshot());
    adapter.applyFrame({ frame, version, nodes, edges, clusters, regions, viewport, dirty });

In the playground the renderer is mounted as **Spiderweb GPU**; appending
?webgl2 to the playground URL forces the fallback so the two paths can be compared
side by side.

## Verification

- tests/renderer-spiderweb/*.test.ts (camera, triangulation, colours, hit grid,
  scene builder, label placement): Node-only unit tests.
- tests/renderer-spiderweb/browser.test.ts: real Chrome, a real engine frame, BOTH
  backends, asserting drawnNodes/drawnEdges, draw-call count, hit-test ids, that
  region labels were actually emitted (10 of 10 labelled clusters) with both canvases
  present, and —
  critically — actual painted pixels (counted by copying the canvas into a 2D
  context), so "stats look right but nothing is painted" cannot pass.
- scripts/verify-playground.mjs mounts it in the real playground for both paths and
  captures screenshots.

## Measured (real Chrome, this machine)

`npm run bench:browser --backends pixi,spiderweb --scales small,medium --scenarios static-render,dynamic-layout`:

| scenario | scale | PixiJS (custom batched) | **spiderweb** |
|---|---|---:|---:|
| static-render | small (1k) | 2105 fps / 0.47 ms | **6122 fps / 0.16 ms** |
| static-render | medium (5k) | 2105 fps / 0.47 ms | 1835 fps / 0.54 ms |
| dynamic-layout | small | 87 fps / 11.5 ms | **107 fps / 9.3 ms** |
| dynamic-layout | medium | 21.6 fps / 46.2 ms | **22.7 fps / 44.0 ms** |

Honest reading:

- **small / static** is where the specialised design shows: ~2.9x the frame rate of the
  custom Pixi renderer, because the whole graph is a few batched draws and a static
  frame is skipped entirely (version + camera + theme change detection).
- **medium / static** is roughly at parity (Pixi is marginally ahead in this sample);
  at 5k nodes / 15k edges the per-frame upload of the whole graph is the floor for this
  design, whereas Pixi can keep static buffers resident.
- **dynamic** is where it matters for this engine, and spiderweb leads by ~23% at
  small and ~5% at medium because nodes/edges stay batched and transforms happen on
  the GPU.
- Run-to-run variance on this machine is large enough that only consistent ordering
  should be trusted; the numbers above are one run of each cell.
