/**
 * Placeholder module used when an optional renderer package has not been built.
 *
 * Vite must be able to resolve every alias statically, so a backend that is not
 * built points here. `createAdapter` throws a precise message; the harness catches
 * it and records the backend as unavailable with that reason instead of crashing.
 */
export function createAdapter(): never {
  throw new Error(
    "this renderer package has not been built yet (run scripts/build-all.mjs) — backend unavailable"
  );
}
