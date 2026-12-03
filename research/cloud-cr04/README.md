# Stage 20 / Cloud Research 04

研究结果入口为 [综合报告](STAGE20_REPORT.md)。全部实验使用合成画面、冻结视觉运行时和实际 JavaScript 工具接口。机器可读产物含逐片 [结果](results/cases.json.gz)、[消融 CSV](results/ablation.csv)、[支持矩阵和回执索引](results/locators.json)、[源签名](results/sources.json) 和 [原图见证](results/witnesses/index.json)。

## 复现

需要 Git、Python 3.12、NumPy、Pillow、OpenCV、带 libx264rgb 的 FFmpeg/FFprobe 及 Node 24。生成器验证每帧解码像素及时钟。换编码器版本时，容器 SHA 需要随复现记录重签。

```bash
python3.12 -m venv /tmp/cr04-venv
/tmp/cr04-venv/bin/python -m pip install -r requirements.txt
CR04_PYTHON=/tmp/cr04-venv/bin/python research/cloud-cr04/reproduce.sh /tmp/cr04-data ../dsh-visureach
/tmp/cr04-venv/bin/python -B research/cloud-cr04/check_export.py
```

`CR04_JOBS` 默认 3。脚本为两组生成素材，再执行全帧目录、关系索引、5/10 FPS 与差异触发对照、实际查询、DACF、AMR、独立回归及导出。源视频、完整中间像素、全量关系候选和检查点保留在 scratch。查询收据对路径做可逆定位替换，并保存原始收据 SHA。复跑同一输出目录会校验已完成 CR‑01 arm 与 Stage 18 绑定后复用。查询日志受宿主处理时间、ID 与缓存状态影响，重复运行可用新 scratch 比较。

若有固定的 DSH 运行时依赖，可给能力目录检查传入 `DSH_TOOLS_PATH`、`DSH_CORDIS_PATH`、`DSH_SCOPE_PATH`，分别指向对应模块入口。记录中的实测使用 `@deepseek-ai/dsh-tools@0.2.0-rc.2`、`@deepseek-ai/dsh-scope@0.2.0-rc.2` 和其 Cordis 依赖。Python/Node 工具验收不调用模型。[回归环境及收据](results/regression.json)
