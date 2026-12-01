# 阶段十三证据保留对照

原图来源仍使用 BWI-01 和完整真实 PTS。用 `stage13.py predict` 在已核验的 M0 原图缓存和阶段十二目录上独立形成 U 均匀、V 基础 HSV 差异、B0 及 C 的地址和源签名。U 复用历史 P2-18 均匀方法，V 使用 DACF 历史 HSV 直方图距离。B0/C 在相同八图实验诊断中使用同一个历史六维分配器。自然层保留两组全部目录帧。A/B/C 附加地址保留每帧维度、角色和计算根。

评价启动前封存独立检查的可见状态、时间和组合。选图命令不接受评价。评分保留完整端点、未知间隙和严格 PTS。表外新增帧仅在经独立实际查看后评价，不默认为无价值。

```powershell
python benchmark/stage13.py predict --pool <signed-stage11-source-pngs> --arms <stage12-catalogues> --out <new-predictions>
python benchmark/stage13.py score --predictions <predictions> --rubric <sealed-local-rubric> --lock <evaluation-lock> --out <scores.json>
python benchmark/stage13_temporal.py --predicted <one-prediction.json> --pool <matching-signed-pngs> --vault <local-vault-manifest> --out <new-temporal-run>
```

时间实验先冻结范围及真实 PTS，再用现有 M0 精确解码。HSV 显著和均匀间隙对照分别限八次实验回查，全间隙扫描作为另计的参考。正式回源及 Agent 看图量维持自主选择。DACF 原波形、历史 P/XB/XD 和现行正式版本保持独立。
