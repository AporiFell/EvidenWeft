# Stage 21 / Cloud Research 05

[综合报告](STAGE21_REPORT.md) · [冻结策略](method.json) · [评价锁](evaluation-lock.json) · [逐片覆盖](results/coverage.csv) · [源图与签名](results/witnesses/index.json)

本阶段采用已有 VisuReach 0.6.0 提名和 Stage 18 比较，使用固定版本的插件能力目录及实际工具。排序是只读实验视图，投影作用限于检索。评分读取独立角色槽和路径审计，候选查询只读源和运行时记录。

## Linux 复现

需要 Python 3.12、Node 24、Git、FFmpeg/ffprobe（含 libx264rgb）、Pillow、NumPy、OpenCV。运行位置为 EvidenWeft 仓库，VisuReach 使用已授权的 GitHub checkout。

```bash
python3.12 -m venv /tmp/cr05-venv
/tmp/cr05-venv/bin/python -m pip install -r requirements.txt
CR05_PYTHON=/tmp/cr05-venv/bin/python research/cloud-cr05/reproduce.sh /tmp/cr05-data ../dsh-visureach
/tmp/cr05-venv/bin/python -B research/cloud-cr05/check_results.py
```

复现入口由锁定的 Git 对象准备发布算法、分析过程和固定插件。保留历史 CR‑04 原回执，以签名和重新生成像素复核。新数据全部在 scratch。运行器以单片和步骤保存结果。相同源与绑定的运行时回执可续跑。每个原图均由实际工具独立提供 PNG 收据，确保同样的原画质。实验的共享缓存由单次实际源无损解码准备。所有已交付帧在评分时再与独立解码做字节和 RGB 核验。共享缓存用于控制取图质量，运行耗时不用于排序优劣结论。

仓库产物包含压缩逐片 JSON、CSV 曲线、逐片真实工具和范围回执、留出签名与真值，以及经过抽查的原生 PNG。完整中间包可由脚本重建。反事实素材的目标槽、已审计对象标签及严格路径分数均不会送入线上排序。

已执行的开发冷读和共享缓存对照覆盖同一个源的 67 个实际回源地址。四臂逐比较、各视图和源外目录地址均核对一致。PNG 审计按照既有插件附件的结构区块约定验 SHA，再独立核对解码 RGB。[工程回归](results/regression.json)
