# EvidenWeft

[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Stage 8](https://img.shields.io/badge/research-stage%208-5865F2)](https://github.com/AporiFell/EvidenWeft/releases/tag/modules-stage8)
[![Archive](https://img.shields.io/badge/data-EvidenWeft%20Archive-2b7a4b)](https://github.com/AporiFell/EvidenWeft-Archive)

EvidenWeft 是一套离线视频证据提名与组织算法。它研究哪些帧或局部区域值得回看、哪些证据需要跨帧组合，以及怎样把计算依据追溯到原图。算法源码在本仓库，完整 DSH 插件见 [VisuReach](https://github.com/AporiFell/dsh-visureach)，实验数据和失败记录见 [EvidenWeft Archive](https://github.com/AporiFell/EvidenWeft-Archive)。

## 从哪里开始

| 想做什么 | 去哪里 |
|---|---|
| 安装 DSH 插件 | [VisuReach v0.6.0](https://github.com/AporiFell/dsh-visureach/releases/tag/v0.6.0) |
| 运行算法、验证 B0 | [快速开始](#快速开始) · [工作流程](WORKFLOW.md) |
| 查研究报告、下载已公开数据或历史复跑源码 | [阶段与附件索引](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/INDEX.md) |

## 核心能力

- **D1–D6 独立提名。** 每个维度分别保存提名理由和比较根，同一个源帧可有多个独立理由。
- **证据组织。** 图 1／图 2、局部测量和离散波形支持检索和比较。原图引用关联源哈希、时基和整数 PTS。
- **DACF／AMR 研究。** 在首次提名之后提出过渡待查区间，记录前后锚点、适用性、未知间隙和局部细化层级。
- **阶段八对照。** 单独检验 M4 参照邻域、局部原型和 R2 调查依赖，阶段七 P 仍是过渡包络开发候选。

## 快速开始

使用 Python 3.12、NumPy、OpenCV 和 Pillow。处理源视频的实验另需 FFmpeg 和 FFprobe。可选 CLIP 路线另需 ONNX Runtime 和本地模型资产。

~~~powershell
git clone https://github.com/AporiFell/EvidenWeft.git
cd EvidenWeft
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m p224_research.mcp_server --help
~~~

在 Bash 中可用 `.venv/bin/python` 运行同样的 Python 命令。轻量 MCP 服务从已准备的证据包读取候选、特征及导航信息，在仓库根目录启动。

~~~sh
python -m p224_research.mcp_server --packet prepared.json --log calls.jsonl --wave
~~~

客户端可发送以下单行 JSON-RPC，请求该证据包在前五秒内的候选元数据。需要原图时，用返回的帧 ID 或整数 PTS 调用 `delivery_request`。从本地视频开始的完整流程见 [VisuReach 快速开始](https://github.com/AporiFell/dsh-visureach#快速开始)。

~~~json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"catalog_search","arguments":{"start":0,"end":5,"page_size":6}}}
~~~

## 架构与设计

~~~mermaid
flowchart LR
    V["源帧、SHA、PTS"] --> N["D1–D6 独立提名"]
    V --> M["局部比较与差异"]
    N --> I["证据目录和导航"]
    M --> I
    I --> D["DACF 待查区间"]
    D -. 按需 .-> A["AMR 局部细化"]
    V --> E["原图证据"]
    A --> E
~~~

提名表达一条可检查的观察理由，几何和残余有各自的测量范围。波形与过渡括号用于导航，计算停止后仍可独立回源。共同局部结构、场景区分和物理身份各自需要证据。

## 目录

| 路径 | 内容 |
|---|---|
| [p1/](p1/) · [vendor/](vendor/) | 源帧读取、基础比较与运行工具 |
| [p224_research/](p224_research/) | 轻量 MCP、选择和它所需的运行配置 |
| [if16_research/](if16_research/) · [if17_research/](if17_research/) | 六维提名、候选合并与证据目录 |
| [p223_research/](p223_research/) · [video_observer_offline060/](video_observer_offline060/) | 时序和空间证据、局部比较函数。完整安装包由 VisuReach 发布 |
| [dacf_research/](dacf_research/) · [dacf_round2/](dacf_round2/) · [dacf_round3/](dacf_round3/) | 双锚点测量、调查区间和精确源帧读取 |
| [benchmark/](benchmark/) | 通用 B0 验证、固定配置和素材清单工具 |
| [历史研究源码](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/research-source-2026-12-01) | 阶段专项运行器、完整 AMR 研究实验和历史快照 |
| [源码附件校验清单](https://github.com/AporiFell/EvidenWeft-Archive/releases/download/research-source-2026-12-01/archive-index.json) | 两个历史源码 ZIP 的 SHA-256；逐文件记录见各包内的 `ARCHIVE-MANIFEST.json` |
| [旧版运行时源码清单](https://github.com/AporiFell/EvidenWeft-Archive/releases/download/records-2026-11-30/provenance.zip) | `provenance.zip` 内的 `algorithm/RESEARCH_SOURCE_MANIFEST.json`；与历史源码 ZIP 的校验清单是两份不同资料 |

## 测试、引用与参考

运行 `python -m unittest discover -s tests` 验证提名、建库和相关算法模块。原视频回归命令见 [WORKFLOW.md](WORKFLOW.md)。阶段专项复跑需要解压 Archive 的对应源码快照。引用时注明所用的[源码 tag](https://github.com/AporiFell/EvidenWeft/releases)及对应实验报告。源码采用 [Apache 2.0](LICENSE)。

[阶段八架构与依赖](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/records-2026-11-30) · [阶段八实测报告](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/records-2026-11-30) · [归档引用](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/INDEX.md)

实验数据、来源签名、评测和研究报告可从 [EvidenWeft Archive 分类发布](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/records-2026-11-30) 下载。
