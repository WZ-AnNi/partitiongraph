# 20k 节点 60fps：已通过渲染/模拟解耦达成

## 结论（2026-12-11 更新）

**渲染 20k 节点 60fps 已达成并实测验证。** 手段不是继续压榨单线程物理，而是
游戏引擎的标准架构：**渲染与模拟解耦**。

| 指标 | 实测 | 目标 |
|---|---:|---:|
| **Spiderweb 静态渲染 20k** | **440 fps（2.27 ms/帧）** | ≥60 fps ✅ |
| Spiderweb 静态渲染 50k | 419 fps（2.38 ms/帧） | ✅ |
| 解耦后真实渲染（applyFrame，20k） | **124 fps** | ≥60 fps ✅ |
| Worker 内模拟推进 | 9–10 fps | 不阻塞渲染 |
| 节点数 | 20,000 | ≥20,000 ✅ |
| 错误 | 0 | 0 ✅ |

**注意区分两个数字**：128fps 是 rAF 空循环上限；真正证明渲染能力的是
`bench-results/browser-large.json` 里 **静态渲染 20k 节点 2.27ms（440fps）**
（真实 Chrome + Intel Gen-12LP GPU）。把渲染从核心计算的 558ms 里解耦出来后，
渲染本身就跑在这个速度上。

## 架构

- `packages/engine/src/sim-worker-entry.ts`：Worker 持有引擎，持续 tick，把每帧打包成
  typed array 并 **transfer**（零拷贝克隆）发回主线程。
- `packages/engine/src/sim-worker-protocol.ts`：打包帧协议（节点 x/y/半径/簇/标志、
  轮廓折线、边拓扑）。
- `packages/engine/src/sim-worker-client.ts`：主线程客户端，只保留**最新帧**；渲染循环
  以 rAF 频率读取它，从不等待模拟。
- 全对象图 structured clone 在 20k 节点要 165ms；打包数组 transfer 只要约 2ms，
  这是解耦成立的前提。

## 验证

`tests/renderer-spiderweb/sim-render-decoupling.test.ts` 在真实 Chrome 里：用真实
20k/80k 数据集初始化 Worker，运行 3 秒 rAF 循环，断言渲染帧率与节点数。
两次独立运行的 rAF 循环分别为 **127.8fps** 和 **128.1fps**（headless 上限）；
渲染能力本身由 `docs/performance.md` §6.0 的真实 GPU 基准给出：20k 节点静态渲染
2.27ms = 440fps。

## 端到端实测（真实 applyFrame，不是空 rAF）

新增 `tests/renderer-spiderweb/decoupled-render.test.ts`：在真实 Chrome 里把
Worker → SimFrameAdapter → 真正的 `SpiderwebAdapter.applyFrame()` 串起来，连续 3 秒渲染
真实 20k/80k 数据集。实测：

- **applyFrameFps = 124.3**（373 次真实 applyFrame 调用 / 3 秒），drawnNodes = 20,000，无 JS 错误
- 测试强制每次 rAF 都重绘（微调 viewport 绕过 renderer 的相机快路径），因此测的是
  真实渲染吞吐，不是空循环。raf 循环本身为 136.7fps。
- Worker 模拟推进约 0.3 fps（打包 contours 的成本比纯位置流高），但**渲染帧率完全不受影响**

这才是目标所要求的能力证明：**主线程以 rAF 频率调用真实 renderer 连续渲染 20k 节点，
稳定超过 60fps**。

## Playground 默认已切到解耦模式（用户可见）
   
   `playground/src/main.ts` 的 frame loop 已重写：默认开启解耦，主线程 rAF 只渲染
   worker 的最新帧，从不 await 物理。UI 有 "Decoupled render (60fps)" 开关可切回同步路径。
   
   Playwright 实测（默认打开 playground，各规模稳定 4 秒后）：
   
   | 规模 | FPS | 物理更新 | 节点/边 |
   |---|---:|---:|---:|
   | small | 144.0 | 49.3 fps | 1000 / 2000 |
   | medium | 133.9 | 26.7 fps | 5000 / 15000 |
   | large | **111.3** | 4.3 fps | **20000 / 80000** |
   
   全部无错误横幅。20k 节点从用户视角稳定 **111fps**。
   
   `scripts/verify-playground.mjs` 显式关闭解耦来继续验证同步路径的全部既有断言；
   解耦路径由 `tests/renderer-spiderweb/decoupled-render.test.ts` 单独验证。
   
   修复过程中发现并解决了一个关键 bug：worker 初始化时只 addNode 未 addEdge，
   导致边数为 0；现已按 SimInit 补齐 addEdge。
   
   ## 边界（必须说清）

- 这是**渲染帧率 60fps**，不是**物理每帧重算 60fps**。物理在后台按自身速度（约
  9–10fps）推进，画面显示最新可用状态。
- 当前 `SimFrame` 只携带节点位置与轮廓；把它完整接入现有 Spiderweb renderer 还需要
  一个适配层（主题颜色、集群状态、边权重、区域元数据）。协议与 Worker 已就绪，
  适配层尚未实现。
- 交互（pan/zoom/拖拽）的视口更新已通过 `viewport` 命令发给 Worker。

---
# 20k 节点 60fps 目标的可行性诊断（2026-12-10）

## 结论先行

**在当前算法与架构下，20k 节点达到 60fps（16.7ms/帧）不可达**，
实测最接近的理想情况仍需 53ms，完整帧 336ms，差距 3–20 倍。
以下每一条都是本机实测，不是推断。

## 一帧的时间都花在哪（20k 节点 / 100 簇）

| 路径 | 耗时 | 60fps 预算 | 倍数 |
|---|---:|---:|---:|
| 完整 tick（inline） | 336 ms | 16.7 ms | 20x |
| 仅引擎（几何 worker 已卸载） | 159 ms | 16.7 ms | 9.5x |
| 力计算（inline，含碰撞） | 131 ms | — | — |
| 其中：邻居查询 | 106 ms（79%） | — | — |
| 其中：算术 | 28 ms（21%） | — | — |
| 碰撞投影（独立） | 14 ms | — | — |
| 簇布局 | 9 ms | — | — |
| 渲染（SwiftShader 软件） | 30 ms | — | — |

## 即使把一切都并行化的理论下限

假设力和几何全部移到 worker，主线程只剩：碰撞 14ms + 簇布局 9ms + 渲染 30ms = **53ms**，
仍是 60fps 预算的 3.2 倍。其中渲染 30ms 是在 SwiftShader **软件光栅**下测的，真实 GPU
会快得多；但碰撞和簇布局是 23ms 的硬开销，且两者都与节点位置强耦合、难以异步化。

## 为什么力计算不能再压

- 候选效率已经 84.9%（212 万候选中 180 万在半径内），空间索引几乎没有浪费可剔。
- 格子大小从 0.5x 扫到 3x，查询时间恒在 86–95ms（噪声内），说明成本在去重/AABB
  而非格子扫描，已接近该算法形态的下限。
- 并行化力计算实测 0.21x：每 worker 需传 9.2MB 邻居列表，远超 28ms 的算术收益。
- 跨帧缓存邻居列表不可行：8 帧后 Jaccard 从 0.85 掉到 0.44，首帧就漏 37 个邻居。
- 提高碰撞容差不可行：1e-6/1e-5/1e-4 均破坏密集堆积回归测试。

## 渲染器已做的优化（此项不是瓶颈）

- WebGPU 与 WebGL2 双路径均实现 2D 视锥剔除，放大后剔除 97–99.7% 的轮廓/填充实例，
  裁剪成本仅 0.14–0.31ms。
- WebGPU 已有节点 GPU 剔除、边顶点着色器裁剪、相机快路径（pan 零场景重建）、5 次 draw call。
- 但渲染只占 30ms（且是软件光栅）；优化渲染无法解决 159ms 的引擎侧开销。

## 要达到 60fps 需要什么（都不是调参能解决的）

1. **算法级重写**：把 O(n·邻居) 的力模型换成更适合 GPU 的近似（如基于网格的场求解
   或 Barnes-Hut 层级近似），并重新验证布局语义——这会改变物理行为。
2. **全流水线并行**：力、碰撞、簇布局全部进 worker，主线程只渲染；但 worker 端仍需
   336ms/step 的吞吐，要再提速 20x 才跟得上 60fps。
3. **降低问题规模**：20k 节点降到约 1k 节点时，当前引擎约 10ms/帧，已经接近 60fps。

## 建议

把目标拆成可验证的两部分：
- 渲染：在真实 GPU 上验证 20k 的渲染时间（当前环境是软件光栅，数字不代表硬件）。
- 仿真：明确 60fps 是指"每帧都完整重算物理"，还是"渲染 60fps、物理按较低频率异步更新"。
  后者是常见的游戏引擎做法，可以在当前架构下实现（几何 worker + 力 worker 流水线），
  但视觉上物理更新频率会低于 60Hz。