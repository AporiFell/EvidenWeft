# ROI 职责与实际依赖

审计范围为发布标签 `v0.6.0` 的 Python 和 VisuReach 工具、冻结 B0、阶段十一的独立配对和 AMR、阶段十二的研究实现。原图地址由源 SHA、帧号和真实 PTS 确定。空间标记分为内部计算域、对象假设、导航线索和评价标注。内部读像素与 Agent 图片交付各有自己的接入与收据。

| 模块或维度 | 范围从哪里来及实际消费 | 必要条件与可替代表示 |
|---|---|---|
| M0 原片寻址 | `index.js` 的 `nativeFrame`、`delivery_request`、`source_resample` 读取原片或 PNG。 | 原图和校验依赖合法源地址。没有 ROI 仍可取完整帧或再采样。 |
| M1 特征 | `python/local_observation.py:prepare/correspond` 在像素和取点范围内工作，点及原图尺度进入 M2/M3/M4。 | 有效像素与特征分布有必要。特征可以覆盖全图、点组或其他有效局部支持。 |
| M2 候选、多原型 | `observation_tools.js:object_candidate` 接受定点 PTS 和原生矩形。候选 ID 供比较与状态查询。 | 现有工具选择矩形作为视图接口。区分局部对象需对象支持，支持可由特征或多种有效局部结构提供。物理身份另需独立证据。 |
| M3 对应与几何 | `local_observation.py:box_at/in_box/fit/pair` 划目标和外部点并独立留出。图取证经 `p223_runtime.py`。 | 查询框是选择域。必要的是相应点集、可测投影及留出。外推继续拒绝。完整矩形间隙依赖核验过的边界。 |
| M4 差异与参照 | 发布 `if16_research/nominate.py:foreground/pair_observations` 比较像素。新配对使用实际重叠域。 | 有效参照、适用域及光度条件必要。掩膜和局部边缘可以独立表达差异。 |
| M5 状态与关系 | `state_chain` 关联 PTS、候选、观察和修订。图2 支持二维区域关系。新配对记录点到已测区域。 | 矩形间隙依赖边界。单帧投影、点距或端点可独立存在。跨帧对象延续需要独立支持。 |
| M6 命题与依赖 | `proof.js`、`journal.js`、`evidence_reference`、`observation_review` 保存证据根、原图父链和适用范围。 | 来源链和命题依赖必要。几何、像素、文字与已送达原图各有证据范围。同根表示不能增加独立票数。 |
| M7 目录 | `if17_research/catalog.py:build_catalog` 按原帧合并六维，`region_id` 只在有矩形时建区域索引。 | 源地址和已成立的理由决定目录成员资格。矩形区域索引可选。旧上游资格门会丢失部分已测证据。 |
| M8 检索与回源 | `catalog_search` 输出时间、维度和角色。`evidence_search/change_search` 可返回区域元数据。`evidence_graph/evidence_routes` 使用根和引用。 | 目录时间导航与合法回源独立可用。矩形检索依赖矩形索引。其他空间证据可按 PTS、理由或根查回。 |
| M9 观察 | `observation_record/review` 对主张登记引用与修订。`evidence_crop` 接受已交付父图和原生矩形。 | 裁切需要合法矩形与父图。完整原图、文字记录和待解问题各可独立核验。 |
| D1 | 配准邻域优势状态的连通差异。旧矩形参与近邻重叠与调度。 | 参照和支持必要。紧凑度、面积对特定对象假设有意义。 |
| D2 | 双向真实参考的局部差异，旧 `regions` 偏好紧凑矩形。新研究测掩膜与边缘。 | 需要可比较域与实际差异，完整框和物理身份可选。 |
| D3 | 发布和配对路线测相对于稳定投影边缘的局部关系。旧路径依赖邻近候选框。 | 两个适用的图像平面支持必要，可分别为点、线、掩膜、几何域。 |
| D4 | 相位配准和可见视野偏移。 | 全图证据独立成立。局部点可辅助核查视差。 |
| D5 | 大变化失配可独立提出未知。旧可见空档分支用两个框可比端点。 | 旧框是该分支条件。缺乏匹配记录为未知，物理身份另评。 |
| D6 | 源时间、首尾与间隔。 | 源时间独立提名。 |
| DACF | `dacf_research/field.py` 组织双侧原型、全图或局部支持、累计变化与调查。 | 双侧实际支持和适用域随命题变化。局部证据可以导航。P、XB、XD 维持各自资格。 |
| AMR | `research/amr/index.mjs:amr_refine` 核对父子时空范围、内部取像并恢复持久化计算。 | 当前四分需要合法矩形局部计算域。起始范围也可为原图或几何范围。子域证据保持自身作用域。 |
| 旧评价 | `benchmark/run.py:score` 读封存 ROI 与 PTS，排除 D6，以 IoU≥0.20 计分。 | 该位置条件作用于定位评价。完整原图保留、实际送达和理解独立验收。 |

正式工具面另核对 `visual_compare`、`compare_object_views`、`relation_figure2`、`state_chain`、`appearance_search`、`change_triggers/change_recheck`、`semantic_search`、`frame_ocr`、`video_text_search`、`evidence_detail/reference/list`、`observation_goal/review/record`、`claim_verify`、波形、未观看轴和 viewer。显式的几何计算、矩形搜索和裁切会消费空间范围。图2 的矩形区域与边缘用于限定测量。文字索引、全图比较和原图读取不以对象身份为许可。OCR 原生文字范围与视觉对象范围分开。

## 资格与耦合

- `if09_research/subjects.py:candidates` 的阈值 0.115 和 18 像素限制弱差异与孤立噪声。整图超阈像素占比超过 0.12 时，旧局部残差模型弃权。全图差异仍可在其适用范围内单独检查。
- 单边 2 像素、边界 3 像素、紧凑度 0.30、局部面积 2.5%、每比较前三个成分服务旧对象式区域与调度。B/C 保留配准和实际像素资格，允许已测差异独立入库。B 的矩形只作外接索引，C 保存像素掩膜与边缘点。
- 区域重叠进入旧近邻优先级及选样。M2 身份比较及同源冲突各有自己的适用域。区域计算、图像保留、导航提示、身份和局部质量分开运行。

## 执行依赖

```mermaid
flowchart LR
  O[原片 SHA 与真实 PTS] --> L[自由取原图]
  L --> Crop[显式裁切及父链]
  O --> Pool[冻结粗池]
  Pool --> Fit[配准验证与有效比较域]
  Fit --> Residual[实际残差和匹配点]
  Residual --> Notes[独立空间证据及提名]
  Residual -. 另有候选支持 .-> Object[对象候选与有条件的关系]
  Notes --> Cat[同源合并与目录]
  Cat -. 可选 .-> Nav[时间和空间导航]
  Nav -. 可选 .-> L
  Fit --> AMR[可选的时空细化]
  AMR --> Domain[子域与计算引用]
  Eval[封存 ROI] --> Strict[旧定位专项评价]
  Cat --> Strict
```

历史错误耦合先用对象式形状筛掉了部分可独立成立的较弱测量。新研究拆开该依赖，冻结原有评价。图像证据、结构化定位与 Agent 接收各自验证。
