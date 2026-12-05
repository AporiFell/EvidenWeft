# VisuReach IC-01 完整研究成果清单（RESEARCH_INVENTORY）

本清单统一登记 **EvidenWeft**、**dsh-visureach（VisuReach）**、**PrediLoom** 与 **EvidenWeft-Archive** 截至 Integrated Candidate 01（IC-01）的全部研究阶段、算法模块、实验工具与归档产物，明确区分：
- **进入正式运行时**：直接集成于 IC-01 正式运行时或标准插件主路径。
- **保留为可选实验能力**：在运行时中保持显式开关隔离（如实验目录、独立研究开关或待真机 Agent 验证项），不作为强制依赖。
- **仅作为历史研究归档**：连同测试工具、协议锁与脱敏统计迁移并固定于 `EvidenWeft-Archive` 及既有 Git 提交历史，不进入 IC-01 正式运行时依赖树。

---

## 一、EvidenWeft 算法与研究模块清单

| 研究项 | 实现位置与版本 | 研究用途 | 已验证能力 | 已知限制 | 实际测试 | 运行依赖 | 进入正式运行时 | 可选实验能力 | 仅历史归档 |
|---|---|---|---|---|---|---|---|---|---|
| **P1 / V / 基础基准 (`p1/`, `vendor/`, `benchmark/`)** | `AporiFell/EvidenWeft` `p1/`、`vendor/`、`benchmark/`（`bb43936`–`c92da96` 字节一致；`B0` tag `evidenweft-b0`） | 源帧读取、光流/相位相关配准、清晰度评估、灰度 MAD 基线（`select_v.py`）与 B0 17 片基准评测 | 17/17 固定源复跑一致；`p1.core.{Parameters, pair_metrics, quality}` 被 Stage 18 及 CR-02/06/07 复用 | `V` 基线和 `B0` 为固定 5 FPS/30s 扫描基准，不含跨帧关系演化 | `benchmark/verify.py`、`benchmark/run.py`（B0 17 片） | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg/FFprobe | **是**（`p1/`、`vendor/` 核心；`benchmark/` 为基准验证） | 否 | 否 |
| **Stage 8 轻量 MCP (`p224_research/`)** | `AporiFell/EvidenWeft` `p224_research/`（`bb43936`–`c92da96` 字节一致） | 围绕 `prepared.json` 的轻量 stdio MCP 服务与 O 策略原图选择 | 兼容离线 JSON-RPC `catalog_search` / `wave_query` / `delivery_request` | 仅操作预打包 `prepared.json`，无完整 DSH 插件生命周期与多会话隔离 | `python -m p224_research.mcp_server --help` | Python 3.12+ 标准库 | 否（由 `dsh-visureach` 完整插件替代主路径） | **是**（独立轻量入口保留） | 否 |
| **历史独立实验源码（IF09/16/17、DACF R1–R3、Identity、P14/P223、V05/08）** | `AporiFell/EvidenWeft` `main@bd0d87e`；已迁出归档至 `EvidenWeft-Archive` Release `research-source-2026-12-01` | Stage 1–14 早期提名（D1–D6）、DACF 区间发现、对象对比原语与场景原型探索 | 其中 `if16_research`、`if17_research`、`if09_research`、`p14_scene_prototypes` 已冻结于 `dsh-visureach` `vendor/P2_24/` 并服务 B0/Stage 14 | 包含已淘汰路径（如早期 `identity_*`、`dacf_research`、未入候选的 `v08`）及 `dacf_round3`（仅由 CR-04/07 按历史 SHA 引用） | 历史提交回归与 Release ZIP SHA-256 校验 | Python 3.12+、NumPy、OpenCV、Pillow | 仅冻结子集随 `vendor/P2_24` / Stage 14 扫描进入 | 否 | **是**（独立实验源码已归档） |
| **BWI-01 / Stage 9–14（含全源帧扫描与空间研究）** | `AporiFell/EvidenWeft` `origin/research/bwi-01@bb43936`（Stage 14 `5574ccd`）；`EvidenWeft-Archive` `records-2026-11-30`、`records-2026-12-01-stage13/14` | 消除 5 FPS 粗池上限、建立全源真实时钟扫描（`stage14_scan.py` arm C）及 Stage 12 局部空间几何 | 17 片全源复跑一致；`stage14_scan` 全源帧索引与 `stage12` 空间支持作为 Stage 18 底层基础 | 历史 Windows/Linux 换行差异（109 文件 CRLF vs LF 已定位）；私有 BWI-01 视频不公开 | 阶段 13/14 回归与真实实拍对照（见归档 Release） | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg/FFprobe | **是**（全源扫描与真时钟索引语义进入统一运行时） | 否 | 历史数据与阶段脚本已归档 |
| **Stage 15 / CR-01（多维候选与局部距离 `R0`）** | `EvidenWeft@fb94fb0`；测试工具与汇总归档于 `EvidenWeft-Archive/research/cloud-cr01/` | 在 240+29 合成 VFR 视频上比较 5 FPS 与全源帧（Arm C）、评估多滞后点对距离（`R0`）与 M5 限制 | 证明全源 Arm C 显著优于 5 FPS（88/107 vs 73/107）；明确 M5 `R` 的负结果 | 粗糙候选池与触发器会漏掉微小短事件；合成视频为主 | `test_fixture.py`（4 项单测）+ 269 合成视频协议锁检验 | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg/libx264、Node 24（`amr.py`） | **是**（全源扫描优效结论与 `R0` 局部分离测量） | 否 | 测试夹具/脚本/汇总归档于 EWA |
| **Stage 16 / CR-02（运动连贯分组 `R3` 与验证参照 `R4`）** | `EvidenWeft@b041c76`；测试工具与汇总归档于 `EvidenWeft-Archive/research/cloud-cr02/` | 比较空间分组与运动连贯分组（`R3`）、背景留出参照验证（`R4`）及中心重表达（`R2`） | 154 样本验证：`R3` 提升有效根并减少误关联（735→389）；`R4` 降低旋转/缩放投影误差；`R2` 最大误差为 0 | `R5` 未通过；物理对象身份不可仅由图像点组证明；合成多层仿射场景 | `test_cr02.py`（5 项单测）+ `holdout-lock` 校验 | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg/libx264rgb、Node 24 | **是**（`R3`、`R4` 进入统一运行时局部关系模块；`R5` 排除） | 否 | 测试夹具/脚本/汇总归档于 EWA |
| **Stage 17 / CR-03（离散演化 `E` 与替代域 `U`/`J`）** | `EvidenWeft@679ed3e`；测试工具与汇总归档于 `EvidenWeft-Archive/research/cloud-cr03/` | 跨共有真实 PTS 链接两/三跨度 `R3`/`R4` 并做中间帧像素/点见证（`E`），对比替代点域 `U`/`J` | 48 源 7,552 记录：116 条有效演化链在 59 个反事实相同端点对中成功区分中间变化；`U`/`J` 误差高于 `R3` 而被否决 | `E` 在双非环境演化缺真值与观测间隔连续性上仍标注 `unknown`；`U`/`J` 淘汰 | `test_cr03.py`（5 项单测）+ `query_check.mjs` + `protocol-lock` | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg、Node 24 | **是**（`E` 进入统一运行时；`U`/`J` 不进入） | 否 | 测试夹具/脚本/汇总归档于 EWA |
| **Stage 18 统一离线候选（`candidate.py`）** | `EvidenWeft@6966b19`；评估/审查工具归档于 `EvidenWeft-Archive/research/stage18/` | 整合全源 D1–D6 提名、波形、图 1/2、`R0`/`R3`/`R4`/`E` 与空间研究形成统一离线包与关系路由 | 17 固定源 + 7,791 实帧验证，产生 25,330 个比较根与 6,381 条演化路线；R0/R3/R4/E 与图 1/2 通过宿主独立开关验收 | 未含真实付费模型验证；`E` 在真实样本中双目标验证有限；依赖 Stage 14 扫描函数 | `evaluate.py`、`review.py` + VisuReach `stage18/check.mjs` | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg/FFprobe | **是**（构成 IC-01 `evidenweft_runtime` 核心主干） | 否 | 评估/拼图工具归档于 EWA |
| **Stage 19 原生观察审计（`audit.py`）** | `EvidenWeft@0d82df2`；工具归档于 `EvidenWeft-Archive/research/stage19/` | 在 VisuReach Stage 18 绑定下审计真实 DeepSeek 模型会话的原图字节、工具顺序与盲评消耗 | 验证真实附件 SHA/尺寸一致性及回查路径；确认 4 观察会话 + 1 能力会话执行流程 | 汇总试点未证明全导航相对基线有稳定理解增益；已完成 D 会话未调用 `E` 与 `AMR` | `audit.py`、`review_images.py`（离线审计） | Python 3.12+、Pillow | 否（属离线审计工具） | 否 | **是**（迁移至 EWA） |
| **Stage 20 / CR-04（DACF 盲区间规划、AMR 与能力发现集成测试）** | `EvidenWeft@a7b9790`；工具与汇总归档于 `EvidenWeft-Archive/research/cloud-cr04/` | 在统一全源目录上对照条件化提名与关系端点库存，检验 DACF 盲区间与 AMR 时间/空间细化 | 25 合成源、11 项 DACF/AMR 调查与 6 通道消融通过；动态目录首轮 schema 降幅 75.45% | DACF 可能被显著干扰物吸引；AMR 中点可能漏检极短瞬变；全遮挡不可分 | `check_export.py`、`regression.py`、`navigation.mjs`、`gap.mjs` | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg、Node 24、`dacf_round3` 历史函数 | **是**（DACF 盲区间规划、AMR 范围细化及上下文传递语义进入运行时） | **是**（DACF 自动建议标为待真实 Agent 验证） | 实验脚本/汇总归档于 EWA |
| **Stage 21 / CR-05（只读检索视图 `views.mjs` 与等预算对照）** | `EvidenWeft@abe60e2`；工具与汇总归档于 `EvidenWeft-Archive/research/cloud-cr05/` | 在不新增图像成本下提供按时间/维度/时间段/空间/同根/端点/组合的多视图只读索引投影 | 31 片段验证：冷/热解码零差异；`common_root` 与 `E` 区间视图提升同图量下角色发现；等成本下无单一静态顺序占优 | 多视图增益依赖具体查询问题；6 个新留出片段后续跟随链接未新增角色 | `check_results.py`、`views.mjs`、`scopes.mjs` | Python 3.12+、Node 24、FFmpeg | **是**（多种只读证据检索视图进入正式运行时与插件目录/路线查询） | 否 | 实验脚本/汇总归档于 EWA |
| **Stage 22 / CR-06（跨维再采样、强 Kleene 动态权重与 PrediLoom 适配）** | `EvidenWeft@234b4a4`；工具与汇总归档于 `EvidenWeft-Archive/research/cloud-cr06/` | 检验在 A 结果作用域上重算 B（原生邻域、稀疏间隔 `max_gap_s`、原范围重测）与当前视频动态权重校准 | 41 个真实时钟矩阵全部复现；稀疏重算显式产出 Pass/Fail/Unknown 根；与 PrediLoom 12 任务 62 个兼容项完全一致 | 稀疏重算显著改变区间合格率（151→37，237 未知）且 5/6 片段顺序有变；`S4` 未超越直接判据 | `test_protocol.py`（4 项单测）+ `check_results.py` + `host_check.mjs` | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg、PrediLoom | **是**（跨维/稀疏/范围再采样与三值动态权重统计进入正式运行时） | **是**（动态权重排序策略标为实验能力） | 实验脚本/汇总归档于 EWA |
| **Stage 23 / CR-07（同源多视图策略对照与渐进需求披露验证）** | `EvidenWeft@c92da96`；工具、回归与汇总归档于 `EvidenWeft-Archive/research/cloud-cr07/` | 比较 15 种等预算取样臂（含分离前后参照 `reference_mix`、同图联合 `same_frame`、原端点 `native_endpoints`）与 PrediLoom 渐进披露 | 16 源 240 计划 + 12 披露任务通过；渐进摘要字节减少 36.4% 且保留全量 62 个兼容能力；支持按根审计 | Fresh scratch 复跑有 11/12 AMR 浮点引用 ID 细微数值波动（结论与 PTS 不变）；合成视频限制 | `test_protocol.py`（4 项单测）+ 64 产物冷复跑回归 `regression.json` | Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg、Node 24、PrediLoom、VisuReach `4b600cc` | **是**（分离参照取样语义与渐进权重审计口径进入正式运行时/集成层） | **是**（15 臂对比基准属研究验证，不强迫运行时顺序） | 实验脚本/回归/汇总归档于 EWA |

---

## 二、VisuReach（`dsh-visureach`）插件与研究目录清单

| 研究项 | 实现位置与版本 | 研究用途 | 已验证能力 | 已知限制 | 实际测试 | 运行依赖 | 进入正式运行时 | 可选实验能力 | 仅历史归档 |
|---|---|---|---|---|---|---|---|---|---|
| **离线插件核心 `video_observer_offline060/`** | `AporiFell/dsh-visureach` `main@7391c4a` → `4b600cc`（Release `v0.6.0`） | 视频打开、目标登记、目录/波形检索、真实 PTS 原图/重采样交付、JSONL 台账与 MCP stdio 服务 | 32 个离线工具 + 4 个实时流工具；SHA-256 源校验、PNG 尺寸/哈希核验、会话隔离、`process_lock` 并发锁 | 依赖本机 FFmpeg/FFprobe 与 Python 视觉环境；未安装插件外 `DSH` 时按独立 MCP/宿主模式验证 | Stage 18/19 及 `capability_directory/check.mjs` 全套验收 | Node.js 24（`node:sqlite`）、Python 3.12+、NumPy、OpenCV、Pillow、FFmpeg/FFprobe | **是**（IC-01 插件主体） | 否 | 否 |
| **统一能力目录与渐进工具发现（`capability_catalog` + `research/capability_directory/`）** | `dsh-visureach` `research/capability-directory@4b600cc` | 6 分支能力树（45 节点、39 工具）、`observer_guide` 动态披露、静态/紧凑描述回退 | 动态披露首轮注册 8 个核心工具，按需注册扩展工具；Host 不支持动态注册时合法回退静态模式；零自动附图 | `mcp_stdio.js` 标准 MCP `listChanged: false` 走静态/回退路径 | `research/capability_directory/check.mjs`（12 项验收）+ `measure_burden.mjs` | Node.js 24、可选 `@deepseek-ai/dsh-tools`（Cordis `ScopedLayers`） | **是**（正式集成进 IC-01 插件，静态回退默认可用） | **是**（动态按作用域注册依赖宿主 `ScopedLayers`） | 否 |
| **AMR 扩展（`research/amr/`）** | `dsh-visureach` `53b0310` → `4b600cc` `research/amr/` | 提供 `amr_query`、`amr_refine`（A2）及 `investigation_regions`（A1）局部时间/空间/嵌套细化 | `amr-computation-v3.sqlite` 按 `(scope, source, plan)` 隔离存储、去重、零自动附图 | 需独立启用开关；尚待真实 Agent 长程理解验证 | `research/amr/check.mjs` | Node.js 24（`node:sqlite`）、Python、FFmpeg | **是**（作为可选/显式调用能力集成） | **是**（需开关或显式调用，未设为强制依赖） | 否 |
| **BWI-01 研究扩展（`research/core/`、`dimensions/`、`roi/`）** | `dsh-visureach` `53b0310` → `4b600cc` `research/{core,dimensions,roi}/` | Stage 11–14 原生研究桥接、D1–D6 维度指南与空间 ROI 消融实验 | 验证 `nominationDetails`、时空作用域记录与回退等价 | 绑定早期 Stage 12–14 私有原型与实验配置 | `research/core/check_*.mjs`、`dimensions/check*.mjs`、`roi/check.mjs` | Node.js 24、Python、FFmpeg | 仅基础能力语义已融入 `capability_catalog` 与 `integration.js` | 否 | 保留为研究参考，不作为 IC-01 主运行时入口 |
| **Stage 18 / 19 宿主研究入口（`research/stage18/`、`stage19/`）** | `dsh-visureach` `b049a43`、`b2b67c0`、`4b600cc` | 绑定离线 `studyBundle`、支持 A–D 四种导航模式对比与真实模型试点预检 | 验证四种模式同源原图等价、bundle SHA 拒绝、局部关系与演化路线开关 | Stage 18 依赖预构建的离线研究包；Stage 19 原生试点未证明全导航优效 | `research/stage18/check.mjs`、`stage19/check_profiles.mjs` | Node.js 24、Python、FFmpeg | **是**（`integration.js` / `navigation_links.js` 能力融入 IC-01） | **是**（预构建研究包绑定作为可选调试能力） | Stage 19 试点脚本保留作审计参考 |

---

## 三、PrediLoom 纯标准库组件清单

| 研究项 | 实现位置与版本 | 研究用途 | 已验证能力 | 已知限制 | 实际测试 | 运行依赖 | 进入正式运行时 | 可选实验能力 | 仅历史归档 |
|---|---|---|---|---|---|---|---|---|---|
| **PL-01 有限二元反向定位（`prediloom/{model,search,uncertainty,domain}.py`）** | `AporiFell/PrediLoom` `research/pl01@afaab32` → `main@09860d6` | 闭集有限候选下基于单/复合 OR 谓词的题数/轮次优化、区分度度量与四类不确定性建模 | 39 留出面板 + 5 开发精确面板 + 规则补全 `worlds`/`compatible` 验证 | 启发式无全局最优保证（已由 PL-02 `guarded_design` 修补退化）；单目标优化不适合直接多解检索 | `tests/test_prediloom.py`、`scripts/reproduce_pl01.sh` | Python 3.12+ 标准库（绘图可选 Matplotlib） | **是**（保留在独立 `PrediLoom` 纯标准库核心中） | 否 | PL-01 实验数据冻结于 `results/pl01/` |
| **PL-02 查询成本、约束传播与直接能力过滤（`pl02/`）** | `PrediLoom` `research/pl02@027e581` → `main@09860d6` | `guarded_design` 保底搜索、`Meter` 共享根成本、`feasible`/`posterior_worlds` 约束传播与 `filter_capabilities` | 75/75 精确证书命中；直接能力过滤保留全部兼容解与未知项 | 错误规则会导致真实世界被静默排除（压力测试 8/36） | `tests/test_pl02.py`、`scripts/reproduce_pl02.sh` | Python 3.12+ 标准库（`--vision` 可选视觉环境） | **是**（`constraints` 与 `guarded_design` 等核心算法保留） | 否 | PL-02 实验结果冻结于 `results/pl02/` |
| **PL-03 实际证据查询组合与边界（`pl03/`）** | `PrediLoom` `research/pl03@cade577` → `v1.1.0` | 在 CR-01 受控视频上检验二元反向定位（三帧等价类）与测量覆盖规划（Part C）的真实适用边界 | 8 视频 30 公开目标锁定验证：三帧精确等价 3 问全识别；证明 PrediLoom 不应作为 VisuReach 强制控制器 | 仅 8 个合成视频；未发现强制将 PrediLoom 接入 VisuReach 观看配额的实证依据 | `tests/test_pl03.py`、`scripts/reproduce_pl03.sh` | Python 3.12+ 标准库（实测适配器需视觉栈） | 仅边界结论指导 IC-01（可选使用、不强制） | 否 | **是**（协议锁与冻结产物保留在 `PrediLoom` `results/pl03/`） |
| **PL-04 结构化需求检索、动态权重与渐进披露（`prediloom/{retrieval,weights,disclosure}.py`）** | `PrediLoom` `feature/requirement-retrieval@a69d0c2` → IC-01 修复版 | 多解结构化需求表单（1–3 项 OR/AND、`yes`/`no`/`unknown`/`not_needed`、`excluded`）、外部三值权重摘要与作用域句柄渐进披露 | 12 项 CR-06 需求保留全部 62 个兼容项；CR-07 渐进摘要降字节 36.4% 且展开与全量一致；纯标准库非视觉独立 | 原始 `a69d0c2` 在未知属性上逐子句独立过滤，存在联合不可满足误留漏洞（已在 IC-01 阶段 B 复用可能世界接口修复） | `tests/test_pl04_retrieval.py`、`tests/test_pl04_cr06_cr07_parity.py`（含阶段 B 新增联合可满足性测试） | **纯 Python 3.12+ 标准库**（零视觉/网络依赖） | **是**（作为 IC-01 可选需求检索与能力筛选核心组件） | **是**（Agent 可选使用，不阻断直接工具调用） | 否 |

---

## 四、跨仓库关系总览

1. **`EvidenWeft`**：提供正式统一视觉观察运行时（全源时钟索引、D1–D6、R0/R3/R4、E、图 1/2、DACF、AMR、跨维再采样与动态权重统计）。
2. **`PrediLoom`**：保持纯 Python 标准库与领域无关性，负责帮助 Agent 表达结构化需求并检索全部兼容能力及实测权重摘要，不决定强制调用顺序。
3. **`dsh-visureach`**：作为 DSH 插件与独立 MCP 服务载体，集成 `EvidenWeft` 与 `PrediLoom` 能力，赋予 Agent 自主查表、自主选路、自主再采样与原片回查能力。
4. **`EvidenWeft-Archive`**：按隐私、版权与 `git_blob` 可追溯原则归档所有历史实验数据（脱敏汇总）、测试工具、协议锁与复现清单。
