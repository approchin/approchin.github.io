# LingBot-VLA 权重空间编程

在 RoboTwin 2.0 中，用直接张量运算改写官方 LingBot-VLA 权重，并测量机器人在闭环中的实际行为。按铃专项在 150 个独立配对场景上从 **120/150** 提高到 **144/150**，修复 **24** 局，退步 **0** 局。正式研究含六组对照，共 **540** 局。

[项目页面与同场录像](https://approchin.github.io/lingbot-wsp/) · [完整实验报告](docs/report.md) · [复现步骤](docs/reproduce.md) · [在 Colab 打开](https://colab.research.google.com/github/approchin/approchin.github.io/blob/main/experiments/lingbot-wsp/notebooks/LingBot_WSP_Reproduce.ipynb)

| 文件 | 内容 |
| --- | --- |
| [实验源码](experiments/) | 官方策略部署、BF16 推理、CPU 差分应用和回滚、官方专家预检与评分、动作和激活诊断、固定场景配对 |
| [20 份冻结差分](experiments/recipes/manifest.json) | 原版和各编辑版的权重摘要、有效参数数与扰动范数。可从固定官方权重还原相应候选 |
| [正式按铃证据](evidence/bell/) | 540 局正式聚合、六种对照、独立划分及 BF16 噪声审计、物理接触结果。含早期公开验证组的 48 对逐局记录 |
| [50 任务原版图谱](evidence/atlas/) | 1,050 局逐局结果、6,094 次查询指纹、逐任务统计与失败诊断 |
| [开发实验](evidence/development/) | Clean 50 对照、挂杯、按闹钟、微波炉、锤击和双瓶。保留失败、退步和组合干扰证据 |
| [录像证据](media/) | 原始头部相机片段、配对出处、关键动作和 SHA-256。网站提供三段并排播放 |
| [科研图表](figures/) | 从公开 JSON/CSV 读取数据的 Python 脚本，以及矢量 PDF 与网页 PNG |

本地可先核对证据，不需要 GPU 或外部模型 API。

```bash
cd experiments/lingbot-wsp
(cd evidence && python3 -B verify.py)
```

RoboTwin 闭环需要 Linux NVIDIA GPU，实验使用过 Colab A100 和 L4。原版 checkpoint 从固定的上游地址获取。公开仓库含正式研究的聚合审计和已披露的逐局证据，正式独立样本的逐局评分与输入仍按原协议归档。四项回归和独立挂杯分量目前等待闭环分数。

[固定上游来源与运行环境](docs/reproduce.md)
