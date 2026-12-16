# RFC · 多模态证据收据 phase2.v1

**状态**　仅限第二阶段合成实验。与 [第一阶段的算法边界](../phase-1/algorithm.md) 一致，现有索引、D1–D6、原图收据、工具及 Claim 作用域全部保持原状。本契约约束研究入口 `run.py --detail` 的逐行输出，不是新的产品输入。无须在运行时加载本仓库。

## 一次尝试、一次观察和一项推断

`attempts` 记录要解决什么问题、选择了什么工具、范围、状态及可用引用。无返回内容也须记尝试。检索词不命中时，原字幕仍能成为一条独立观察。`observations` 存带来源和时间的单通道记录。`finding` 用 ID 建立有方向的线索关联，保留冲突双方，不改写任一通道原文。由哪个线索发起回看写入尝试原因。只有数据派生才填写 `parent`。

| 通道 | 作者、计算或观测来源 | 允许支持的最窄范围 | 不能据此声称 |
|---|---|---|---|
| visual | 原视频按源帧和 PTS 取出的 PNG，重解、独立 RGB 一致 | `visual_region`，合成画面指定区域的颜色标记 | 任意真实 UI 状态、两帧之间的动作、数据已持久化 |
| subtitle | 第一条可读字幕，保留字幕包 PTS 和区间原文 | `subtitle_text` | 音轨一定这样说、说话者是谁、画面发生过操作 |
| asr | 第一音轨 PCM 的本地解码假设或有明示标签的模拟 | `transcribed_audio` 仅是分类。独立对照没有生产引用，模拟不能作实证 | Whisper 已运行、发言为真、发言包含的动作发生 |
| ocr | 来自同帧的 Tesseract 词、原生矩形及引擎分值 | `ocr_text`，绑定相同原图 SHA、时钟与父 ID | 文本读对、按钮已点击、获得第二份独立视觉支持 |

每个通道分别记录 `quality`。原生字节一致验证完整性，色标判读依赖夹具约定，字幕保留作者来源，语音假设没有校准，OCR 分值按引擎保留。上述量不可相加。语音与字幕可能同源，未证明独立时不做乘法或多数投票。OCR 与原图共享根，只计一个视觉来源。

## 结构和可回溯性

[JSON Schema](evidence.schema.json) 使用 Draft 2020-12。[离线检查器](check_receipts.py) 另查跨字段约束。二者都不访问媒体或生产接口。

| 层次 | 字段与约束 |
|---|---|
| 包络 | `schema`、`case`、`audit` 和 `plugin_tree` 冻结在审计版本。源字节 SHA-256 记为 `source`，`media_id` 是 `ew-` 加完整摘要。用途仅为公开合成开发夹具。请求记录 `request` 和独立语音对照模式 |
| 记录标识 | `asset` 必须等于包络的源。`id` 是除自身外整行的 Python `json.dumps(sort_keys=True, separators=(",", ":"))` UTF-8 SHA-256，使用默认 ASCII 转义。仅在该编码约定下重算。含会话引用，因此不同运行的 ID 可变。摘要不提供签名或来源认证 |
| 来源 | `root` 由源、流号、整数 PTS、时基组成。PCM 另标 `pcm`。仅在本实验单片、唯一帧 PTS 和每轨单句条件下使用。原图另记源帧号、原生 PNG、附件及 RGB 摘要。OCR 的 `parent` 必须指向先前同源同帧原图。其他记录无父节点 |
| 计算 | `method`、`raw`、`payload`、`history`、`quality` 保留方法、原时钟值、内容与转换次序。语音保留 PCM 摘要、采样率、样本数、解码器版本、语言模型目录摘要和逐词时标。仅模拟模式使用给定的固定区间。真实 MCP 结果用 `ref` 回查，退出即结束本会话语义 |
| 推断 | `finding.cues` 是受限语义筛选后的提示。`links` 引用同源、时间相关且不同根的双方。发生显式冲突时保留 `conflict`。无直接视觉支持时 `status_indicator` 为 `unresolved`。即便色标与文本一致，`button_press` 和 `persisted` 仍必须是 `unknown` |

## 钟、区间与不确定性

1. `anchor` 保存独立 ffprobe 得到的流号、整数 PTS、时基和持续 tick 数。所有 `span` 为源时间轴上的半开区间，秒用有理数字符串表示，映射和比较都用分数。画面定位保留实际帧号。帧显示持续时间不构成区间内动作的连续观测。
2. 视频、OCR 和字幕的区间为 `[PTS × time_base, (PTS + duration) × time_base)`。逐条比对产品字幕秒数和独立解复用包。不能再次加字幕首包偏移。字幕 guard 为 1 ms，表示 SRT 网格级别，不覆盖作者对话同步误差。画面和同帧 OCR 的 guard 为 0，仅限帧时标。
3. 连续 mono PCM 的第一音频包决定原点，先核对包间隙、总时长和全量 PCM 字节。ASR 的 `anchor.duration` 只描述首包。词边界按 `audio_origin + decoder_tick × local_index` 映射。闭区间末帧先加一。模拟句使用毫秒 tick。语音 guard 取 250 ms 作为查询容差假设，未校准，不能解释为统计置信区间。若有裁切，另存实际起点、原始局部边界和截断后结果，详见产品仓的 rc.5 对照。
4. 正常交叠才可比较。只在扩张 guard 后接触的证据标 `possible`，关系保留 `unresolved`。完全分离不建边。检索不跨源。时间戳缺失、不连续、未知音频延迟及多流歧义需要另建适配或拒绝映射，不补零或以固定帧率推算。

## 离线复核

在此目录使用 Python 3.12 和 jsonschema 4.26.0。先按产品仓 `research/visureach-system-evolution/phase-2/README.md` 分别生成两份临时合成记录。

```sh
cat "$T/local.jsonl" "$T/sim.jsonl" | python check_receipts.py
python test_mutations.py < "$T/local.jsonl"
python test_mutations.py < "$T/sim.jsonl"
```

两批各三例。两批首例各做七次反例，分别更换 OCR 作用域、源或父引用，改变冲突结论、点击结论或根计数，以及未重算摘要就改写时间。全部被拒绝。检查器验证结构、部分时间重算和引用一致性，无法独立保证内容语义、签发者可信、识别准确或媒体真实。结构校验也不能代替隐私审查。

没有运行私有固定回归或产生新基准，没有改变 B0 绑定、评分分母或算法源码。只保留 RFC 及其校验代码。未产生可独立分发的实验数据包。
