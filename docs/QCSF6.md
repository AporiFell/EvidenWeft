# VisuReach 0.7 与 QCSF-6 算法对照

以 [VisuReach 960f806](https://github.com/AporiFell/VisuReach/tree/960f806af62e8410dd8e60a48c29f384caa1001d/research/visureach-system-evolution) 为研究边界，对照 EvidenWeft 主线 `f3330a0` 和已有研究 `5382726`。算法基准仍使用原 B0。新模块只在显式调用时运行。

| 模块 | 来源与变更 | 回归 |
| --- | --- | --- |
| [D1–D6](../if16_research/nominate.py) | 与 VisuReach rc.4 至 rc.6 的提名实现逐字节一致。支持 `requested` 按维度计算、`feature` 复用前景与运动，D6 单独调用无需这两项计算 | [逐维对照、时间范围](../tests/test_qcsf6.py) |
| [P2-17](../video_observer_offline060/python/p217_runtime.py) | 同步按时间交叠选择比较对、无比较时的诊断和端点回查。范围外已有比较时不在范围内补造诊断 | [窗口过滤](../tests/test_qcsf6.py) |
| [统一运行时](../evidenweft_runtime/) | 从本仓 [323df66](https://github.com/AporiFell/EvidenWeft/tree/323df669bb806984e18c25b3a75756504d646491/evidenweft_runtime) 引入真实时钟、全帧与按需索引、R0/R1/R3/R4、空间关系与演化、DACF、AMR、权重、视图和上下文重采样。取消邻接目录隐式回退，保留现有主线算法 | [全帧与消融](../tests/test_unified_runtime.py)、[按需等价](../tests/test_demand_runtime.py)、[空间范围](../tests/test_so02_spatial_demand.py)、[特征缓存](../tests/test_window_features.py)、[重采样](../tests/test_ic01_attribute_inventory.py) |
| [QCSF 研究算法](../evidenweft_runtime/qcsf/) | 移入 Q1 的 AKS-L 多查询竞争定位与可选本地 CLIP、Q2 的会话复用与事件提名、Q3 局部否决、Q5 严格和增量采样。仅调整 Python 包导入方式。源、流、时基、查询、视觉特征和权限边界分别校验 | `tests/test_qcsf_*.py` 使用构造输入测机制。低分、缺测、同址多票均不构成语义结论 |
| [整数算子](../research/visureach-system-evolution/aks-l-rust/) | 从同一提交引入 Python 参考实现、Rust 试验与独立检查 | 32 个有效样例、19 个拒绝样例，独立于视频默认路径 |

Q4 调度器、Q5 三类预算、Q6 宿主授权、MCP 原图回查与字幕会话继续由 VisuReach 管理。PrediLoom、上游 AKS 选择器和模型权重各自独立。原始 Q6 绑定旧版 0.6 宿主，仅支持全帧后时间投影。此处另测 0.7 的真实按需调用，先按完整计算窗测量，再按 AMR 闭区间输出真实 PTS。空间局部排序有独立口径。该测试不改变旧检查点验收状态。

## 复测

安装根目录 requirements.txt 的依赖和 FFmpeg、FFprobe。在本仓根目录使用 Python 3.12 执行下列命令。运行时指向 VisuReach 0.7.0-rc.6 的插件目录或解包后的 package 目录。未设置环境变量时会跳过依赖外部插件的用例。若要切换插件版本，启动新的 Python 进程，使用独立缓存。

```sh
export EVIDENWEFT_VISUREACH_RUNTIME=/absolute/path/to/VisuReach/video_observer_offline060
python -B -m unittest discover -s tests -v
r=research/visureach-system-evolution/aks-l-rust
rustc --edition=2021 -C opt-level=3 -C overflow-checks=yes "$r/pilot.rs" -o /tmp/ew-pilot
python -B "$r/checks.py" /tmp/ew-pilot
```

可核对两个同步文件的 SHA-256。提名为 `41d19867122032414396da53e55817268c88730a07caad2b6cab01b06d759ec6`，P2-17 为 `06da1a4586ff9a92fa813d58fbf04160df8ddf5b1a81798f264b58271f784fae`。在 Linux、Python 3.12.14、NumPy 2.5.5、OpenCV 5.0 和 Pillow 13 环境中，55 项测试通过。受控视频只用于工程验证。未取得完整 B0 私有清单及原件，未重跑 17 项固定回归，未验证真实模型召回率。只新增代码、测试与使用说明，无新增归档数据。
