# CR-01 云环境与来源审计

| 来源 | 固定身份 |
|---|---|
| EvidenWeft 主分支 | 7ce6019a623b17decd12e0a571dc92228ad92f40 |
| EvidenWeft 研究分支基点 | bb43936adcf00add4310e8a17ed2989395c67812 |
| 阶段 14 完整历史脚本 | 5574ccdae650d66c6c9a3977960c28120fcae67d |
| VisuReach 主分支 | 7391c4a888210a067b1d7c31629ce52021090fb4 |
| VisuReach AMR 研究检查 | 53b0310372c3533941e9179b130f5ef70584f4f4 |
| 0.6.0 发布提交及插件子树 | 2f17ed1264834245d5c634ecf30baaf47f4996d4，042988e533dbb4a3c4afd947ab16d9fc857bc922 |
| Release TGZ SHA-256 | a78ac889b5bccc2a795a63b420884587ca6e8651c3aaccaccfc215678c48602e |

从 Release 取回的 TGZ 校验与 B0 一致。解包目录与 Git tag 导出逐字节一致。历史 tree_identity() 对两份字节都得到 8aa810d0c8e8063cfa592dc631b7365fe09fcddad7b6d8dd76a6509dab003890。B0 文档登记的是 57a43c1385b87ff06a864ae25d5ecf05afc7dc36017b5bf77480329f6d332996。全 LF 和全 CRLF 规范化也均未得到文档摘要。CR-01 单独记录可核验的发布字节及 Git 树，历史 B0 的签名冲突待调查。

运行环境为 x86-64 Linux、Python 3.12.14、NumPy 2.5.5、OpenCV 5.0.0、Pillow 13.0.0、FFmpeg/FFprobe 7.1.5、Node 24.22.3。CPU 配额 4 核，视频编码用单线程 x264，OpenCV 工作者用一个线程，Python 哈希种子 0。阶段 14 脚本的 Linux 峰值 RSS 由 getrusage 记录。子进程峰值是统计范围内最大子进程值，各模式墙时在共享 CPU 下测得。FFmpeg 先解码压缩流，随后筛选分析栅格。原生时钟、栅格读取和子进程应分别解释。

当前研究分支已归档阶段 14 专用脚本及旧模块。本轮从固定 Git 提交恢复。阶段 14 的旧脚本依赖私人 vault、源片和密封评分。历史 B0 全量 17 片的原片与标注在本环境中不可用。付费模型、真实 Agent 和 DSH 完整宿主未执行。AMR 在 Node 工程工具注册与附件桩上调用真实索引、计算及 FFmpeg 回源。

复现见 [README](README.md)。仓库收录素材参数、评分、源码和可公开的合成见证。原视频和工作缓存保存在仓库外。
