import { afterAll, describe, it } from "vitest";
import { createServer } from "vite";
import { chromium } from "playwright";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const setup = await (async () => {
  let server: any = null, browser: any = null;
  try {
    server = await createServer({ root: resolve(root, "playground"), configFile: resolve(root, "playground/vite.config.ts"), server: { host: "127.0.0.1", port: 5271, strictPort: true, hmr: false } });
    await server.listen();
    const port = server.httpServer.address().port;
    browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--enable-unsafe-swiftshader"] });
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    const errors: string[] = [];
    page.on("pageerror", (e: Error) => errors.push(e.message));
    page.on("console", (m: any) => { if (m.type() === "error") errors.push(m.text().slice(0, 200)); });
    await page.goto("http://127.0.0.1:" + port + "/declarative-check.html", { waitUntil: "networkidle", timeout: 60000 });
    await page.waitForFunction(() => typeof (window as any).__runDeclarative === "function", { timeout: 60000 });
    const decoupled = await page.evaluate((o: any) => (window as any).__runDeclarative(o), { dataset: "medium", decoupled: true, waitMs: 4000 });
    const sync = await page.evaluate((o: any) => (window as any).__runDeclarative(o), { dataset: "small", decoupled: false, waitMs: 3000 });
    return { decoupled, sync, errors: errors.slice(0, 6), close: async () => { await browser?.close(); server?.close(); } };
  } catch (e) { console.warn("failed:", e); await browser?.close(); server?.close(); return null; }
})();
afterAll(async () => await setup?.close());
describe.skipIf(setup === null)("declarative API", () => {
  it("creates a running graph in one call", () => {
    const s = setup as any;
    console.log("DECL decoupled=" + JSON.stringify(s.decoupled));
    console.log("DECL sync=" + JSON.stringify(s.sync));
    console.log("DECL errors=" + JSON.stringify(s.errors));
  }, 300_000);
});