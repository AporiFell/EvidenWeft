# 复杂受控素材

以 CR‑01 的真实 PTS 编码和逐帧无损验证为基础，复用 CR‑02 的分层纹理、仿射和所有者投影，并用 CR‑03 的点路径评价对照关系演化。合成视频尺寸为 320×180。开发组 14 段，含 12 个复杂模板和静止、简单接近两个对照。留出组 11 段，采用不同种子、局部起始偏移和 VFR。开发与留出共享模板族，分母分开。[生成器](fixtures.py) · [源签名与参数](results/sources.json)

| 类型 | 素材 | 需要区分的观察 |
|---|---|---|
| A | repeated | 前后单方变化及中间同步位移 |
| B | matched-joint / matched-split | 同首尾像素和时钟，中段共移及独立移动 |
| C | micro | 绿纹理明显变化之间的小黄纹理变化 |
| D | parallax | 背景平移、分层响应和额外局部移动 |
| E | relay / independent | 接近、共同阶段、分离及第三纹理响应 |
| F | absorbed | 邻域逐步采用新状态后，局部布局仍然保持 |
| G | screen | 纹理重复、遮挡前后、完全遮挡期间未知 |
| H | flash | 低频变化中的短时位置偏移及恢复 |
| I | boundary | 32 秒内两个阶段，后一次变化跨越 30 秒 |
| J | negative | 指定两纹理分别移动，环境仍有可测变化 |
| 对照 | simple-static / simple-approach | 静止与单次接近在简单回源中的表现 |

每段先锁自然任务与观察槽定义。源像素与标签由编码后的真实源 PTS 关联。对于遮挡槽，渲染层中可见橙色像素必须为零。对反事实素材，每一组均验证首尾解码 RGB 哈希、完全一致的真实时钟和不同的中间像素。原图以整个 320×180 的 native PNG 保存，旁置源签名、整数 PTS、像素哈希及 PNG 哈希。[开发反事实](results/development-counterfactual.json) · [留出反事实](results/holdout-counterfactual.json) · [原图索引](results/witnesses/index.json)

策略只获得任务文本、合法源和接口输出。材质生成参数、指定层、观察槽 PTS 和真值只在评分阶段打开。地址落入槽代表检索得到可供核对的画面，空间测量是否指向相关结构用另一份像素支持评价。所有测量均为合成条件下的结果。[独立观察标准](results/rubrics.json.gz) · [任务文本](results/tasks.json) · [测量矩阵](results/locators.json)
