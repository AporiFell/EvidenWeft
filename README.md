# EvidenWeft

<img align="right" src="assets/brand/logo.svg" width="104" alt="EvidenWeft logo" />

**面向自主视频观察的可溯源视觉证据算法。**

[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Archive](https://img.shields.io/badge/data-EvidenWeft%20Archive-2b7a4b)](https://github.com/AporiFell/EvidenWeft-Archive)

[English](README_en.md) · [开发规则](AGENTS.md) · [工作流程](WORKFLOW.md) · [B0 基准配置](benchmark/B0.json) · [测试](tests/test_algorithm_surface.py)

EvidenWeft 是一套离线视频证据提名与组织算法。它研究哪些帧或局部区域值得回看、哪些证据需要跨帧组合，以及怎样把计算依据追溯到原图。算法源码在本仓库，完整 DSH 插件见 [VisuReach](https://github.com/AporiFell/VisuReach)，实验数据、协议锁与历史研究快照见 [EvidenWeft Archive](https://github.com/AporiFell/EvidenWeft-Archive)。

[VisuReach 0.7 与 QCSF-6 算法对应和复测](docs/QCSF6.md)涵盖按需提名、关系、AMR、事件候选和采样。运行跨仓测试时请显式配置插件路径。

## 为什么需要 EvidenWeft？

单纯挑选代表帧并不能证明一个事件发生过，更不能证明未观察到的事件一定没有发生。EvidenWeft 保留候选证据、提名理由及回源路径，服务于后续可核查的观察，而不是以计算结果取代真实观察。

- **输入：** 视频源帧及其可追溯标识。
- **输出：** 候选证据、比较依据、可检索关系及待查区间。
- **使用方：** [VisuReach](https://github.com/AporiFell/VisuReach) 等观察系统，按需回源并继续核验。

## 核心能力

- **D1–D6 独立提名**：每个维度分别保存提名理由和比较根，同一个源帧可保留多个彼此独立的提名依据。
- **证据组织与图导航**：图 1／图 2 局部测量与离散波形支持目录检索、关系邻接与局部比较，原图引用关联源 SHA-256、时基与整数 PTS。
- **DACF／AMR 研究**：在首次提名后提出过渡待查区间，记录前后锚点、适用边界、未知间隙与局部细化层级。
- **阶段八对照与公共表面**：保留核心可复用提名、建库、关系提取、原型对比与 B0 基准验证入口，并将独立实验源码与历史数据迁往 Archive。

## 快速开始

建议使用 Python 3.12+、NumPy、OpenCV 和 Pillow（完整依赖见 [requirements.txt](requirements.txt)）。处理源视频的实验另需 FFmpeg 与 FFprobe；可选 CLIP 语义路线另需 ONNX Runtime 及本地模型资产。

```powershell
git clone https://github.com/AporiFell/EvidenWeft.git
cd EvidenWeft
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m p224_research.mcp_server --help
```

在 Bash / macOS / Linux 下可用 `.venv/bin/python` 运行相同命令（Windows 若 `python` 指向应用商店存根，可使用 `py -3`）。

轻量 MCP 服务可读取已准备的证据包（`prepared.json`），在仓库根目录启动：

```sh
python -m p224_research.mcp_server --packet prepared.json --log calls.jsonl --wave
```

客户端可发送以下单行 JSON-RPC 请求前 5 秒内的候选元数据；需要查看原生帧时，再用返回的帧 ID 或整数 PTS 调用 `delivery_request`。从任意本地视频开始的完整插件流程见 [VisuReach 快速开始](https://github.com/AporiFell/VisuReach#在-dsh-中安装)。

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"catalog_search","arguments":{"start":0,"end":5,"page_size":6}}}
```

## 最新公开研究结果（非稳定版本声明）

[BM02 Preview 02](https://github.com/AporiFell/EvidenWeft-Archive/blob/e78cdabf09af45101ff4cc1f4b5b4337db8edf12/bm02/benchmark/BENCHMARK.md) 记录了 CP04 完整产品在 7 项冻结任务、4 个视频来源上的 63 条正式观察（3 个产品）。VisuReach CP04 在其 21 次运行中均达到冻结事实完整覆盖与语义 CZ 条件，其中 19 次无观测到的工具错误。结果属于完整产品而非 EvidenWeft 单算法消融；不代表通用准确率或全面领先。真实视频仅有一段短片。详细协议、版本锁、局限性及 [Pareto diagnostics](https://github.com/AporiFell/EvidenWeft-Archive/blob/e78cdabf09af45101ff4cc1f4b5b4337db8edf12/bm02/benchmark/PARETO_DIAGNOSTICS.json) 均见实验归档。当前 main 与研究候选保持区分。


**复现边界：** BM02 除工具耗时外的耗时受网络波动及服务端、宿主等因素影响，仅供参考；工具耗时单独计量，但仍受负载与硬件影响。性能数据仅代表记录条件下的相对表现，不保证模型侧与硬件侧复现或跨环境排序一致。算法侧在输入、版本、依赖、配置及状态匹配的已记录确定性回归与固定请求重放范围内支持复跑验证，不保证跨环境逐位一致。[完整复现与解读说明](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/REPRODUCIBILITY.md#中文)。

## 架构与设计

```mermaid
flowchart LR
    V["源帧 · SHA · 真实 PTS"] --> N["D1–D6 独立提名"]
    V --> M["局部比较与差异测量"]
    N --> I["证据目录与图导航"]
    M --> I
    I --> D["DACF 待查区间"]
    D -. "按需细化" .-> A["AMR 局部范围细化"]
    V --> E["原生原图证据"]
    A --> E
```

提名表达可核查的观察理由，几何拟合与局部残差各自保留测量域和边界。波形与过渡括号用于导航，计算停止后仍可独立回溯源帧。共同局部结构、场景区分与物理对象身份分别需要独立证据，未知部分显式保留为未知。

## 源码目录（开发者参考）

<details>
<summary>展开完整模块地图</summary>

| 路径 | 内容 |
|---|---|
| [p1/](p1/) · [vendor/](vendor/) | 源帧读取、光流/配准/光度测量与经典基线选择器（`select_v.py`） |
| [p224_research/](p224_research/) | 轻量 stdio MCP 服务、帧选择策略与运行配置 |
| [if09_research/](if09_research/) · [if16_research/](if16_research/) · [if17_research/](if17_research/) | D1–D6 独立提名、候选合并、证据目录建库与早期多视图协议 |
| [p14_scene_prototypes/](p14_scene_prototypes/) · [p223_research/](p223_research/) | 场景原型特征比对、Figure 2 时序/空间关系特征与交付契约 |
| [dacf_research/](dacf_research/) · [dacf_round2/](dacf_round2/) · [dacf_round3/](dacf_round3/) | 双锚点字段度量、待查区间与精确源帧直读 |
| [identity_first/](identity_first/) · [identity_feature_decomposition/](identity_feature_decomposition/) · [identity_catalog_matching/](identity_catalog_matching/) | 对象局部特征分解与目录匹配公用基线/边界辅助 |
| [v05/](v05/) · [v08/](v08/) · [validation_p13_20261116/](validation_p13_20261116/) | 早期离散边界划分、三边闭环协议及历史局部校验对照 |
| [video_observer_offline060/](video_observer_offline060/) | 离线插件运行时锚点与 Vendored `P2_24` 对照；完整插件包由 VisuReach 维护 |
| [benchmark/](benchmark/) · [tests/](tests/) | 通用 B0 验证器（[B0.json](benchmark/B0.json)）、素材清单脚本与公共算法接口单测 |
| [AGENTS.md](AGENTS.md) · [WORKFLOW.md](WORKFLOW.md) · [requirements.txt](requirements.txt) | 仓库开发规范、离线评测与归档流程、Python 依赖锁定 |

</details>

## 分支与归档关系

- **`main`（当前默认分支）**：经阶段八归档清理后保留的可复用公共算法面与 B0 通用评测入口。
- **`research/*` 分支**：Stage 9–23、BWI-01 与 CR-01..CR-07 等各阶段冻结研究提交。
- **`integration/visureach-ic01`**：与 [VisuReach](https://github.com/AporiFell/VisuReach) / [PrediLoom](https://github.com/AporiFell/PrediLoom) 联调的 `evidenweft_runtime` 统一运行时集成候选分支（独立评审中，尚未合入 `main`）。
- **历史实验源码与脱敏产物**：完整阶段快照、实验报告、来源 SHA-256（`RESEARCH_SOURCE_MANIFEST.json`）及回归数据均归档于 [EvidenWeft-Archive](https://github.com/AporiFell/EvidenWeft-Archive)。

## 测试、引用与参考

- **算法公共面测试**：在仓库根目录运行 `python -m unittest discover -s tests -v`（覆盖 D1–D6 提名、建库、图 2 特征与 DACF 过渡接口）。
- **原视频回归**：按 [WORKFLOW.md](WORKFLOW.md) 使用本地固定选择文件运行 `benchmark/verify.py` / `benchmark/run.py`（私有实拍样本不随仓库分发）。
- **引用与许可**：引用时请注明所使用的 [源码 Release / Tag](https://github.com/AporiFell/EvidenWeft/releases) 及对应 [Archive 实验记录](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/INDEX.md)。本仓库代码采用 [Apache 2.0](LICENSE) 许可证开源。

[历史研究源码快照 (`research-source-2026-12-01`)](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/research-source-2026-12-01) · [实验记录与清单 (`records-2026-11-30`)](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/records-2026-11-30) · [Archive 总索引](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/INDEX.md)

[Research branch registry](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/BRANCH_REGISTRY.md) · [Brand assets](assets/brand/)
