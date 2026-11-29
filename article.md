## 实验设置 {#setup}

65k 检查点在同一个固定 200 段开发集上做了三次原生 MuJoCo-Warp 复测，Actor 以 **CUDA BF16** 前向运行。执行到参考末尾且未触发原生终止计为完成。关节 MAE 是 23 个身体关节的平均绝对角误差，单位为度。先对每段实际执行的帧取平均，再对片段等权平均。开头的动作视频另用 **CPU MuJoCo 与 FP32 ONNX**。

## 评测结果 {#results}

| 复测条件 | 完成片段 | 关节 MAE |
| --- | ---: | ---: |
| 0 ms · A | 195 / 200 | 8.01° |
| 0 ms · B | 194 / 200 | 8.01° |
| 逐段随机固定 0–20 ms | 194 / 200 | 7.99° |

两次 0 ms 只差一个片段，随机延迟的完成数与复测 B 相同。第三轮给每个片段固定抽一档延迟，五档里的动作不同，因此这里比较整套协议下的总体表现。提前终止以完整根旋转超限为主。完成数和关节误差分别记录片段的完成情况和姿态跟踪精度。

在相同随机延迟协议下，79k 完成 198 段，MAE 为 7.17°；99k 只完成 175 段，MAE 升至 10.02°，帧覆盖也降至 92.08%。训练后段的闭环表现有波动。橙色标出的 65k 是这次准备分发的快照。

<figure class="research-figure">
  <figcaption><span>八个检查点的同协议对照</span><a href="assets/figures/checkpoint-comparison.png" target="_blank" rel="noopener">查看评测图原尺寸</a></figcaption>
  <a href="assets/figures/checkpoint-comparison.png" target="_blank" rel="noopener" aria-label="打开检查点对照图"><img src="assets/figures/checkpoint-comparison.png" width="2728" height="1936" alt="八个采集步快照的完成率、身体关节 MAE、帧覆盖率。65k 为候选，79k 的误差较低，99k 三项均退化。" loading="lazy"></a>
</figure>

[下载 65k 复测汇总](assets/native_bf16_retests_65k.csv) · [下载八个快照的汇总](assets/native_bf16_candidate_snapshots.csv)

## 复跑资料 {#release}

[GitHub 源码与使用说明](https://github.com/approchin/SuperMimic-PM01) · [Hugging Face 模型卡与 65k 权重](https://huggingface.co/approchin/SuperMimic-PM01) · [GitHub 65k 权重文件（v0.1.0）](https://github.com/approchin/SuperMimic-PM01/tree/v0.1.0/models)

v0.1.0 包含训练、仿真评测和离线推理代码。仓库的 `models/` 目录提供两份 65k 权重。

- CPU 推理使用 `actor_65000_fp32.onnx`，包含 Actor 与归一化，配合 `robot_spec.json` 使用。
- 检查与重导出使用脱敏的 `actor_0000065000.pt`，附模型卡、校验清单与独立模型许可。

在源码仓库根目录运行以下命令，可以用 `models/` 中的 ONNX 做最小 CPU 推理检查。

```sh
python -m pip install -r inference/requirements.txt
python tools/smoke_inference.py
```

示例检查 23 维网络输出、24 维关节位置目标和重置行为。
