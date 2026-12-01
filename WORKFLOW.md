# EvidenWeft 与 VisuReach 工作流程

## 分工与起点

EvidenWeft 维护算法、证据测量及基准。VisuReach 维护受签名约束的 vendored 算法、视频索引、真实原图交付和观察账本。开始前记录工作区、远端、发布 tag、提交、环境、素材与标签版本。两个工作区交叉改动分别验收。

## 素材与评价版本

为每个不同 SHA256 分配 ew-加完整哈希。字节相同的多个原路径归为同一来源对象。裁切、重编码或拼接以新 ID 登记，经证明后用父源和 PTS 映射关联。关系未知时保留未知。批准前原片、绝对路径、缓存和私有标注保存在本地。Archive Release 的素材索引 是清理过的索引，完整本地清单另外含精确帧时钟、原始路径和已留档标签。具有独立来源和可追溯未暴露记录才可进入留出集。每次新输入或新评分定义均产生新版本和分母。已有结果原样保留。

## 离线基准

用 DSH 仓库的 v0.6.0 tag 导出 plugin 目录作为运行时，校验 B0.json 里的树和 SHA。用本地 Python、FFmpeg、ffprobe、Pillow、NumPy 与 OpenCV。版本见环境记录。

```powershell
git -C <VisuReach-checkout> archive --format=zip --output=<runtime.zip> v0.6.0 plugin
python benchmark/inventory.py --root <historical-workspace> --fixed <local-selection.json> --output <new-vault>
python benchmark/run.py --runtime <exported-plugin> --vault <vault>/manifest.local.json --cases <vault>/regression.json --output <run>
```

素材不在同一根时给多个 --root。私有固定选择文件的回归项提供 name、来源相对 path、能力和可选的 sealed assessment。以现有本地素材清单的完整 SHA 映射查找所有 17 项；公开仓库中的回归摘要有这些 ID 和精确范围，不分发私人标签。未取得本地原片或标注时，需要明确记录缺失。公开的合法素材可按 manifest 来源取得并复验源 SHA。

- 固定回归为默认。--select 接受名称或完整 ew-ID。--all-library 尝试库存中所有来源，保留不可读资产。--modules nomination score 仅运行索引及评分，--modules historical 读取历史 P 对照，原图独立读取用 originals。
- 向同一输出重跑相同配置会校验已完成产物哈希并复用。中途停止后由发布索引器验证阶段检查点并恢复。改变配置使用新输出目录。--against 指定另一份汇总，--candidate 使用另一个明确提供的运行时，--disable D1 等执行独立维度消融。
- 模块结果注明新执行、既存回放、关闭或未知。B0 主执行只包含发布版 D1–D6。场景 P、局部核心、身份、几何、XD/XB、动态 AMR 是历史或定向能力对照，不能填成 B0 已执行。
- 真实 Agent 另设评价，锁定模型、原片权限和任务，区分实际收图、可验证理解、未解决问题、证据引用和成本。等收图实验与自然工作流分开。没有固定累计产品配额。

## 提交与同步

每个独立变更单元执行受影响测试、对照 B0 和变更前后，复查差异、归档失败、更新架构和记录。只暂存可公开的相关文件。正常提交后推送到约定的开发分支，并用远端 ref 检查 SHA。失败按实际分支和错误报告。阶段结束跑完整集，重大研究基准用 tag，正式产品才走独立安装与 Release 验收。

阶段专用脚本和各实验的复现说明从 [Archive 源码快照](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/research-source-2026-12-01) 获取。通用 B0 命令在当前仓库运行。
