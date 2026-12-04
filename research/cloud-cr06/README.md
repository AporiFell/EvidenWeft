# Stage 22 / Cloud Research 06

[综合报告](STAGE22_REPORT.md) · [评价锁](evaluation-lock.json) · [动态矩阵](results/matrix) · [独立预测](results/forecasts) · [实际原图](results/witnesses/index.json)

云端需 Git、Node 24、Python 3.12、带 libx264rgb 的 FFmpeg 和 FFprobe，以及 requirements.txt 中的 NumPy、OpenCV、Pillow。脚本按提交导出正式视觉代码和 PrediLoom 公开接口。解码像素和真实时钟、完整构建矩阵以及六图显式读图均有独立回执。支出分别记录为已有上下文复用、冷运行比较次数及 PNG 读取量。

```bash
python3.12 -m venv /tmp/cr06-venv
/tmp/cr06-venv/bin/python -m pip install -r requirements.txt
CR06_PYTHON=/tmp/cr06-venv/bin/python research/cloud-cr06/reproduce.sh /tmp/cr06-data ../dsh-visureach ../PrediLoom
/tmp/cr06-venv/bin/python -B research/cloud-cr06/check_results.py
```

CR06_JOBS 默认 3。每个视频可从 scratch 下已签名的视觉检查点续跑。曝光素材首先生成，然后验证发布时间点和原有提名。候选算法读取源时钟与原始视觉记录，独立评分才加载合成角色标注。记录中的原始裁决为确定性观测量而非 Agent 判断。

云端从空 scratch 重新生成素材与检查点，完成全部 41 段复现。两次运行的 154 份实验产物通过一致性核验。宿主收据比较实际工具序列、原图地址和交付签名，运行耗时及路径绑定签名单独保存在各自运行收据中。[复现与回归记录](results/regression.json)

使用生成后的 PrediLoom 和 VisuReach 导出目录，可独立运行可填写的需求 JSON。

```bash
/tmp/cr06-venv/bin/python -B research/cloud-cr06/form_cli.py \
  /tmp/cr06-data/cr06/prediloom /tmp/cr06-data/cr04/plugin \
  research/cloud-cr06/results cr06-h-flat-interruption \
  research/cloud-cr06/example-requirements.json /tmp/cr06-form.json
```

查询结果给出二元理论支持、实测权重与范围、可用方法和计算台账定位。原始候选和运行摘要保存在 [源索引](results/sources.json) 中。关闭任何建议时，可使用原有发布接口直接回源。
