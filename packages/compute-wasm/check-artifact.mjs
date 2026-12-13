import { existsSync, statSync } from "node:fs";

// prepublishOnly guard: a tarball without the SIMD artifact is a broken package,
// even though npm would happily publish it.
const artifact = new URL("pkg-simd/compute_wasm_bg.wasm", import.meta.url);
if (!existsSync(artifact)) {
  console.error(
    "[compute-wasm] pkg-simd/compute_wasm_bg.wasm is missing.\n" +
      "  Run: npm run build:wasm -w @partitiongraph/compute-wasm"
  );
  process.exit(1);
}
console.log("[compute-wasm] SIMD artifact present (" + statSync(artifact).size + " bytes)");
