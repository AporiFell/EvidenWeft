# Stage 23 / Cloud Research 07

[综合报告](STAGE23_REPORT.md) · [评价锁](evaluation-lock.json) · [机器汇总](results/summary.json) · [逐片结果与查询收据](results/cases) · [原图见证](results/witnesses/index.json)

研究在完整源时钟上进行。角色只在固定读图计划之后作为独立评价读取。每个案例含初始 K、逐臂纯候选和回填、原始属性与联合含量、独立角色与顺序、实际比较根、读取收据与操作成本。历史已曝光素材的逐帧属性直接复用 CR‑06 的公开台账，重新生成源视频核对签名。新素材实际执行固定发布提名及 CR‑06 测量。

## 复现

需要现有仓库历史、VisuReach 和 PrediLoom 两个检出目录、Python 3.12、Node 24、FFmpeg/FFprobe 和仓库固定的 Python 依赖。已验收 FFmpeg 7.1.5 下的无损 320×180 合成时钟。匹配签名的归档输入可以复用，空 scratch 会独立生成素材并调用真实宿主。原片及完整关系缓存保存在 scratch。复现实验的六张为等图量条件，合法原片地址始终可查询。

```bash
python3.12 -m venv /tmp/cr07-venv
/tmp/cr07-venv/bin/python -m pip install -r requirements.txt
CR07_PYTHON=/tmp/cr07-venv/bin/python research/cloud-cr07/reproduce.sh /tmp/cr07-data ../dsh-visureach ../PrediLoom
/tmp/cr07-venv/bin/python -B research/cloud-cr07/check_results.py
```

脚本将新结果写到 `/tmp/cr07-data/cr07/export`。妥善处理原始日志的绝对路径后再共享。可直接运行如下独立需求表。详情参数来自返回的 `details` 字段。

```bash
/tmp/cr07-venv/bin/python -B research/cloud-cr07/disclosure.py \
  /tmp/cr07-data/cr07/prediloom /tmp/cr07-data/cr04/plugin /tmp/cr07-form.json \
  --case cr04-d-micro --form research/cloud-cr06/example-requirements.json
```

阶段内仅提交许可清楚的合成见证与精简台账。缓存中的完整视频及未处理工具日志留在云端工作目录。

从空 scratch 复跑后核对了 64 个产物。结果保持相同的选图、预测、评分、真实端点、范围和原图签名。12 个 AMR 计算中有 11 个结果引用受轻微浮点差异影响而变化，核对时保留各运行的原始引用，并比对实际计算输入和底层数值。[复现与回归记录](results/regression.json)
