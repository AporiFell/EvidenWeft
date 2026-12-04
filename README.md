# EvidenWeft

[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![IC-01 Runtime](https://img.shields.io/badge/runtime-evidenweft__runtime%200.7.0rc1-2b7a4b)](evidenweft_runtime/)
[![Archive](https://img.shields.io/badge/data-EvidenWeft%20Archive-2b7a4b)](https://github.com/AporiFell/EvidenWeft-Archive)

EvidenWeft 是面向离线视频理解的证据提名、局部关系测量与可追溯组织算法库。在 Integrated Candidate 01（IC-01）中，已将 Stage 18 统一离线候选与 CR-01 至 CR-07 核验通过的核心能力整理为统一正式运行时 [evidenweft_runtime/](evidenweft_runtime/)；完整 DSH 插件见 [VisuReach](https://github.com/AporiFell/dsh-visureach)，可选需求检索核心见 [PrediLoom](https://github.com/AporiFell/PrediLoom)，历史研究源码、实验工具与脱敏汇总见 [EvidenWeft Archive](https://github.com/AporiFell/EvidenWeft-Archive)。

## 核心正式能力（`evidenweft_runtime`）

- **全源索引与真实时钟（`clock`, `indexing`）**：以 `ffprobe` / `ffmpeg` 提取单调真实 PTS 与 `time_base`，支持 `all_real_pts` 全源帧扫描与 `sampled` 采样模式，支持 D1–D6 独立开关（`disabled_dimensions`）。
- **局部关系测量与离散演化（`relations`）**：包含 CR-01 点对距离变化 `R0`、CR-02 运动连贯分组 `R3` 与留出验证背景参照 `R4`、CR-03 共有真实 PTS 中间帧见证演化 `E`，以及图 1／图 2 证据链与 `routes.json`（保留 `physical_identity: "unknown"`）。
- **上下文再采样与多视图投影（`resampling`, `views`）**：支持在已有结果或作用域 A 基础上对 B 进行跨维再采样、稀疏序列重算（`max_gap_s`）与原范围重测，保留原始证据、每轮结果与回退能力；提供 `time`、`dimension`、`temporal_ranges`、`spatial`、`common_root`、`endpoints`、`combined`、`evolution_orders` 零图像成本只读视图。
- **DACF／AMR 与动态属性权重（`dacf_amr`, `weights`, `capabilities`）**：提供显式区分为**稳定能力**与**实验能力**（如 `dacf_gap_advisor`、`dynamic_weight_ranking`、`separated_reference_mix`）的能力注册表；动态权重严格保留空分母 `n == 0 -> weight: None` 与强 Kleene 三值组合，不改写理论属性。

## 快速开始

需要 Python 3.12+、NumPy、OpenCV、Pillow 与 FFmpeg / FFprobe。若调用 `index_full_source` / `compute_relations` / `resample_with_context` 的底层插件原语，可传入 `--runtime` 指向 [dsh-visureach/video_observer_offline060](https://github.com/AporiFell/dsh-visureach)（或设置环境变量 `EVIDENWEFT_VISUREACH_RUNTIME`，同级目录自动发现）。

~~~powershell
git clone https://github.com/AporiFell/EvidenWeft.git
cd EvidenWeft
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m evidenweft_runtime capabilities
.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

轻量 MCP 原型入口 `p224_research.mcp_server` 仍保留用于直接读取预打包的 `prepared.json`：

~~~sh
python -m p224_research.mcp_server --packet prepared.json --log calls.jsonl --wave
~~~

## 仓库目录结构

| 路径 | 内容 |
|---|---|
| [evidenweft_runtime/](evidenweft_runtime/) | IC-01 统一正式视觉运行时（`clock`、`indexing`、`relations`、`dacf_amr`、`resampling`、`weights`、`views`、`capabilities`） |
| [p1/](p1/) · [vendor/](vendor/) | 核心相位相关配准、清晰度评估与基础对比原语 |
| [benchmark/](benchmark/) | B0 17 片固定源基准验证工具 |
| [p224_research/](p224_research/) | 保留的轻量 `prepared.json` MCP 服务入口 |
| [tests/](tests/) | 统一运行时端到端验证测试（[test_unified_runtime.py](tests/test_unified_runtime.py)） |
| [ARCHITECTURE_STATUS.md](ARCHITECTURE_STATUS.md) · [RESEARCH_INVENTORY.md](RESEARCH_INVENTORY.md) | 架构演进状态、能力分层边界与跨仓库研究清单 |
| [EvidenWeft Archive](https://github.com/AporiFell/EvidenWeft-Archive) | 已迁移归档的历史研究源码（Stage 1–14）、CR-01–CR-07 测试工具、Stage 18/19 审计脚本与脱敏汇总 |

## 许可与边界

源码采用 [Apache 2.0](LICENSE)。实验能力（`dacf_gap_advisor`、`dynamic_weight_ranking`、`separated_reference_mix`）在能力注册表中明确标为 `experimental`，不作为强约束控制策略或真实 Agent 理解增益声明。

现有稳定入口与历史资料见[合并前的 main 说明](https://github.com/AporiFell/EvidenWeft/blob/bd0d87e690c74146d36305685f39e9794d88158e/README.md)。IC-01 预试验及尚未通过的完整迁移验收见[独立审计](https://github.com/AporiFell/dsh-visureach/blob/7cea14b16fca4d83c297754a4c84c1f16cf0c141/docs/ic01-audit/INDEPENDENT_AUDIT_REPORT.md)。
