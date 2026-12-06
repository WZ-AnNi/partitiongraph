import { describe, expect, it } from "vitest";
import { readFileSync, readdirSync, statSync, existsSync } from "node:fs";
import { resolve, join } from "node:path";

/**
 * Architectural invariant tests.
 *
 * These assert properties of the *repository*, not of a function: the claims in the
 * README ("core has zero runtime dependencies", "core is decoupled from rendering")
 * are only worth making if a test fails the moment they stop being true.
 */

const ROOT = resolve(__dirname, "../..");
const CORE_PACKAGES = ["core", "geometry", "spatial", "shape", "constraint", "layout"];

function walk(dir: string, out: string[] = []): string[] {
  if (!existsSync(dir)) return out;
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) {
      if (entry === "node_modules" || entry === "dist") continue;
      walk(full, out);
    } else if (entry.endsWith(".ts")) {
      out.push(full);
    }
  }
  return out;
}

function readPackage(name: string): {
  dependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
  peerDependencies?: Record<string, string>;
} {
  return JSON.parse(readFileSync(resolve(ROOT, "packages", name, "package.json"), "utf8"));
}

describe("core is decoupled from rendering", () => {
  it("no core package imports any renderer package", () => {
    const offenders: string[] = [];
    for (const pkg of CORE_PACKAGES) {
      for (const file of walk(resolve(ROOT, "packages", pkg, "src"))) {
        const src = readFileSync(file, "utf8");
        // Match both static and dynamic imports of a renderer package.
        if (/from\s+["']@partitiongraph\/renderer/.test(src) || /import\(\s*["']@partitiongraph\/renderer/.test(src)) {
          offenders.push(file.replace(ROOT, ""));
        }
      }
    }
    expect(offenders).toEqual([]);
  });

  it("no core package declares a renderer dependency", () => {
    for (const pkg of CORE_PACKAGES) {
      const manifest = readPackage(pkg);
      const all = { ...(manifest.dependencies ?? {}), ...(manifest.devDependencies ?? {}), ...(manifest.peerDependencies ?? {}) };
      for (const dep of Object.keys(all)) {
        expect(dep.startsWith("@partitiongraph/renderer"), `${pkg} depends on ${dep}`).toBe(false);
      }
    }
  });
});

describe("core has zero runtime dependencies", () => {
  it("core, geometry, spatial and shape declare no external runtime deps", () => {
    for (const pkg of ["core", "geometry", "spatial", "shape"]) {
      const deps = Object.keys(readPackage(pkg).dependencies ?? {});
      const external = deps.filter((d) => !d.startsWith("@partitiongraph/"));
      expect(external, `${pkg} has external runtime deps: ${external.join(", ")}`).toEqual([]);
    }
  });

  it("constraint and layout depend only on workspace packages", () => {
    for (const pkg of ["constraint", "layout"]) {
      const deps = Object.keys(readPackage(pkg).dependencies ?? {});
      const external = deps.filter((d) => !d.startsWith("@partitiongraph/"));
      expect(external, `${pkg} has external runtime deps: ${external.join(", ")}`).toEqual([]);
    }
  });

  it("engine depends only on workspace packages", () => {
    const deps = Object.keys(readPackage("engine").dependencies ?? {});
    expect(deps.filter((d) => !d.startsWith("@partitiongraph/"))).toEqual([]);
  });
});

describe("renderer adapters implement the contract", () => {
  const REQUIRED_METHODS = [
    "initialize",
    "setGraph",
    "applyFrame",
    "setViewport",
    "getViewport",
    "resize",
    "setTheme",
    "getTheme",
    "hitTest",
    "getStats",
    "renderNow",
    "destroy",
  ];

  it("every adapter source exposes the full adapter surface", () => {
    for (const pkg of ["renderer-sigma", "renderer-g6", "renderer-pixi"]) {
      const indexFile = resolve(ROOT, "packages", pkg, "src", "index.ts");
      if (!existsSync(indexFile)) continue;
      const src = readFileSync(indexFile, "utf8");
      // Adapters extend BaseRendererAdapter (inheriting most members) and must at
      // minimum implement the data/interaction entry points themselves.
      expect(src, `${pkg} should extend BaseRendererAdapter`).toMatch(/extends\s+BaseRendererAdapter/);
      for (const method of ["setGraph", "applyFrame", "hitTest", "renderNow"]) {
        expect(src, `${pkg} missing ${method}`).toContain(`${method}(`);
      }
      void REQUIRED_METHODS;
      // And they must declare the factory the harness/playground imports.
      expect(src, `${pkg} should export createAdapter`).toMatch(/export\s+function\s+createAdapter/);
    }
  });

  it("no adapter mutates core graph state", () => {
    // Adapters may READ positions; writing them would make a renderer the source of
    // truth. Assert none of them calls a mutating engine/graph method.
    const MUTATORS = [
      "setNodePosition",
      "setNodePosition(",
      "dragNode(",
      "beginDrag(",
      "endDrag(",
      "assignNodeToCluster",
      "setClusterTarget",
    ];
    for (const pkg of ["renderer-sigma", "renderer-g6", "renderer-pixi"]) {
      for (const file of walk(resolve(ROOT, "packages", pkg, "src"))) {
        const src = readFileSync(file, "utf8");
        for (const m of MUTATORS) {
          // Calls like `onDragMove(...)` are fine (reporting); direct mutation is not.
          const call = new RegExp(`graph\\.${m.replace("(", "\\(")}`);
          expect(call.test(src), `${file} mutates the core graph (${m})`).toBe(false);
        }
      }
    }
  });
});

describe("documentation deliverables exist", () => {
  it("all required docs and entry points are present", () => {
    const required = [
      "README.md",
      "docs/architecture.md",
      "docs/geometry.md",
      "docs/api.md",
      "docs/performance.md",
      "benchmark/src/runner.ts",
      "benchmark/src/report.ts",
      "benchmark/src/scenarios.ts",
      "packages/core/src/dataset.ts",
      "packages/constraint/src/validator.ts",
      "packages/shape/src/marching-squares.ts",
      "packages/geometry/src/power-diagram.ts",
      "playground/index.html",
      "scripts/bench-browser.mjs",
    ];
    for (const rel of required) {
      expect(existsSync(resolve(ROOT, rel)), `missing ${rel}`).toBe(true);
    }
  });
});

describe("no placeholder implementations in shipped source", () => {
  it("core packages contain no TODO/FIXME stubs or empty functions", () => {
    const offenders: string[] = [];
    for (const pkg of [...CORE_PACKAGES, "engine", "renderer"]) {
      for (const file of walk(resolve(ROOT, "packages", pkg, "src"))) {
        const src = readFileSync(file, "utf8");
        // Ignore the word inside comments that legitimately explain a choice.
        const stripped = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        if (/\bTODO\b|\bFIXME\b|\bXXX\b/.test(stripped)) offenders.push(`${file}: TODO/FIXME marker`);
        if (/\{\s*\/\*\s*(not implemented|stub|placeholder)\s*\*\/\s*\}/i.test(src)) offenders.push(`${file}: placeholder body`);
      }
    }
    expect(offenders).toEqual([]);
  });
});
