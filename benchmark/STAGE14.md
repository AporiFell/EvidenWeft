# 阶段十四选图与完整源帧对照

## 比较协议

BWI-01 固定 17 片。阶段十三两段留出仍保留原始结果，阶段十四对照已使用其有标签结果，登记为后续开发诊断曝光。未新增素材。细粒度评分按阶段十三 SHA 锁定的可见窗口和顺序组合。原视频范围与源身份来自本地清单。预测仅接收案例名与源 SHA、已签名原图、目录或无标签原视频。

同粗池曲线使用 4、8、12、16、24、32、48、64 实际原图地址。超出任一共同目录库存时，该片退出该档，并保留每档具体分母。自然目录另匹配等量时间均匀和基础 HSV。历史六维分配器保持原样。实验 P 在 C 同一候选库上先保留 D6 端点，允许一次有实际计算根和两侧独立提名依据的 D2/D3 配对，其余用历史顺序补齐。它对比成对约束，未用语义打分。事后上界仅计算等量时已评原图角色的理论最大覆盖，顺序组合另报告候选自然上界。

## 完整算法的时间密度

| 臂 | 输入 | 实际计算 |
|---|---|---|
| A | 发布运行时 5 FPS 原采样 | 完整 D1–D6，原直接相邻规则 |
| B | 同一运行时 10 FPS | 完整 D1–D6，原直接相邻规则 |
| C | 所有真实源帧，逐 PTS 验证 | 完整 D1–D6，原直接相邻规则 |
| T | 与 C 相同的所有源帧，窗口内分相 | 重用完整 D1–D5，目标仍逐帧，参照近似回到 0.2 秒步幅，D6 按全窗口位置 |
| D | 全源逐帧低层扫描，以候选边两端并入 A 粗池 | 先读所有帧做灰度变化，再在联合池运行完整 D1–D6 |

D 的全局线索保留已有 D5 原始 MAD 0.065，局部分块线索采用 4×6 组原计算栅格和 0.05 归一化灰度 MAD。属于独立调查依据。原始差异不证明事件或物理机制。范围由相邻粗采样边界包络，精确地址由真实时钟记录。T 是适用域对照，时间相位分开使参照本身不同，实际跨度分布必须报告。

## 复现

```powershell
python -B -X utf8 benchmark/stage14_selection.py predict --pool <stage11-or-holdout-pool> --arms <stage12-or-holdout-ablation> --output <new-predictions>
python -B -X utf8 benchmark/stage14_selection.py score --predictions <predictions> --rubric <stage13-rubric> --lock <stage13-lock> --output <new-score-json>
python -B -X utf8 benchmark/stage14_scan.py --runtime <exported-v060-plugin> --vault <local-vault> --cases <case-to-sha-json> --out <new-scan-dir>
python -B -X utf8 benchmark/stage14_evaluate.py --prior <stage13-artifacts> --stage <stage14-artifacts> --scans <fixed-and-holdout-scan-dirs> --selections <fixed-and-holdout-selection-dirs>
python -B -X utf8 benchmark/stage14_evaluate.py --stage <stage14-artifacts> --scans <fixed-and-holdout-scan-dirs> --dacf-cumulative <signed-round3-sampling.py>
```

分别执行固定与历史留出两个素材分区。评分工具读取阶段目录中的 `cases-fixed.json`、`cases-historical-holdouts.json` 和与预测目录同名加 `-score.json` 的评分。原始结果按 PTS、源时基、候选、完整提名、注册与计时记录。B0 按真实理由和同根分组逐地址核对。单独用 dsh-VisuReach 的 `research/dimensions` 复现有效指南、实际源回读与零默认附件的 AMR 细化。
