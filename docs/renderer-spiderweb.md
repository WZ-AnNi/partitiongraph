# @partitiongraph/spiderweb

A GPU renderer written **only** for PartitionGraph. It is not a general graph
renderer and deliberately does not try to be: no layout, no plugin system, no sprite
or text atlas, no per-element scene graph. It knows the four primitive kinds this
engine emits and draws each as one batch.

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
   node instances, segment instances for edges/outlines, and ear-clipped triangles
   for region fills. Arrays grow and are reused, so a steady frame allocates nothing.
2. **One draw per primitive kind.** Nodes: one instanced quad with an SDF circle in
   the fragment shader. Edges + region outlines + hard boundaries: one instanced
   segment-quad pass each (screen-space width, expanded in the vertex shader).
   Region fills: one triangle-list pass.
3. **World -> clip happens on the GPU.** The CPU uploads raw world coordinates; the
   vertex shader applies the camera. No per-node transform pass.
4. **A load-bearing compute pass (WebGPU).** prep reads the raw node array
   (x, y, radius, colour) and writes the render instance buffer, transforming each
   node to clip space and zeroing the radius of off-screen nodes. Culling and
   transform therefore cost no CPU time. This is not decoration: the render pass
   reads the buffer the compute pass produced.
5. **Region triangulation is version-gated.** A region is ear-clipped only when its
   version changed; unchanged regions reuse their cached triangles.

Region outlines are real GPU segments, so concave contours are correct — no
bounding-box or circle approximation anywhere.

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
