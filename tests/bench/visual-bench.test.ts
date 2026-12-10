import { afterAll, describe, it } from "vitest";
import { createServer } from "vite";
import { chromium } from "playwright";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

/** Render the same cluster at sub=1 and sub=2, zoomed in, to compare visually. */
const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const setup = await (async () => {
  let server: any = null, browser: any = null;
  try {
    server = await createServer({ root: resolve(root, "playground"), configFile: resolve(root, "playground/vite.config.ts"), server: { host: "127.0.0.1", port: 5197, strictPort: true, hmr: false } });
    await server.listen();
    const port = server.httpServer.address().port;
    browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--enable-unsafe-swiftshader"] });
    const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
    await page.goto("http://127.0.0.1:" + port + "/", { waitUntil: "networkidle", timeout: 60000 });
    await page.waitForFunction(() => (document.querySelector("#metrics")?.textContent ?? "").includes("FPS"), { timeout: 60000 });
    await page.selectOption("#scale", "medium");
    await page.click("#apply-dataset");
    await page.waitForTimeout(5000);
    const shots: string[] = [];
    for (const sub of [2, 1]) {
      await page.evaluate((s: number) => {
        const eng = (window as any).__engine;
        if (eng && eng.pipelineOptions) { eng.pipelineOptions.subdivisions = s; }
      }, sub);
      await page.waitForTimeout(2500);
      const path = resolve(root, ".tmp/playground-shots", "subdiv-" + sub + ".png");
      await page.screenshot({ path, clip: { x: 560, y: 180, width: 460, height: 380 } });
      shots.push(path);
    }
    return { shots, close: async () => { await browser?.close(); server?.close(); } };
  } catch (e) { console.warn("failed:", e); await browser?.close(); server?.close(); return null; }
})();
afterAll(async () => await setup?.close());
describe.skipIf(setup === null)("visual comparison", () => {
  it("captures both", () => { console.log("SHOTS " + setup!.shots.join(" ")); }, 200_000);
});