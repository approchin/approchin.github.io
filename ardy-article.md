<h2 id="demo">实验1：语音口令驱动连续动作</h2>

### 实验目的

跑通语音识别、空间约束构造及 ARDY 自回归动作生成的完整链路，并对比不同 DDIM 采样步数对生成速度和路径精度的影响。

<figure>
  <video controls playsinline preload="metadata" width="1160" height="580" aria-label="三条语音口令驱动 ARDY 连续骨架"><source src="assets/ardy/voice-path.mp4" type="video/mp4"></video>
  <figcaption>Core H40，4 步 DDIM，20 FPS，共 6 秒。左侧为生成的人体骨架，右侧为目标路径与生成轨迹。</figcaption>
</figure>

<figure id="core-h40-ddim10">
  <video controls playsinline preload="metadata" width="1160" height="580" aria-label="Core H40 的 10 步 DDIM 语音动作回放"><source src="assets/ardy/voice-path-10step.mp4" type="video/mp4"></video>
  <figcaption>Core H40，10 步 DDIM，20 FPS，共 6 秒。按原设置复跑，沿用上方视频的三条口令音轨。</figcaption>
</figure>

### 实验方法

本实验采用官方<strong>Core H40预训练权重</strong>，动作采样频率为20Hz，每次生成40帧即2秒的运动参考。

首先使用 Whisper tiny.en 对三条合成语音口令进行转写，再通过人为定义的规则，将前进、转向和停止指令转换为对应的水平目标路径，之后进行程序化注入（注入到current中 也就是使用ardy的overwrite操作进行信息注入）。

例如前进口令对应0.65 m/s的目标移动速度，程序根据采样频率计算每一帧的目标位置，再通过 ARDY 官方空间约束接口构造 Goal 与 Mask，将其作为 Current 窗口的根位置约束。

需要注意的是，<strong>本实验没有使用 LLM2Vec 文本编码器</strong>，ARDY 的文本条件为空（text为空的情况是通过mask实现的）。因此，这一阶段主要用于基础实验复现，而非模型对自然语言的语义理解能力。模型每次生成的动作作为下一窗口的历史条件，最终连续生成 120 帧、共 6 秒的人体骨架动作。

### DDIM 采样步数对照

在相同权重、输入指令和随机种子下，分别采用 4 步与 10 步 DDIM 进行生成。

<table>
<thead>
<tr><th>指标</th><th style="text-align: right">4 步 DDIM</th><th style="text-align: right">10 步 DDIM</th></tr>
</thead>
<tbody>
<tr><td>生成帧数</td><td style="text-align: right">120</td><td style="text-align: right">120</td></tr>
<tr><td>根路径平均误差</td><td style="text-align: right"><strong>3.67 cm</strong></td><td style="text-align: right">4.33 cm</td></tr>
<tr><td>首窗后单窗生成耗时中位数</td><td style="text-align: right"><strong>131 ms</strong></td><td style="text-align: right">259 ms</td></tr>
<tr><td>峰值分配显存</td><td style="text-align: right">约 890 MiB</td><td style="text-align: right">约 890 MiB</td></tr>
</tbody>
</table>

### 实验结论

在本次测试条件下，4 步 DDIM 已经能够生成较准确的参考路径，同时将后续窗口的生成耗时降低约 49.4%。因此，后续 G1 实验主要采用 4 步采样。<br>

本实验完成了 ARDY 空间约束生成与自回归接续的基础验证。由于实验只使用一个随机种子，尚不能据此判断 4 步采样的整体动作质量优于10步采样。

另外，增加 DDIM 采样步数并未使根路径误差单调下降。逐窗口分析发现，10 步采样在前进和转向阶段的路径误差较大，但在停止阶段表现更好。这是因为 DDIM 的目标是恢复符合所学动作分布的样本，而不是直接迭代最小化路径误差（并不是有监督学习那样迭代次数越多效果就越好 本质上来讲是通过denoiser逼近最终的一个合理分布 <span style="color: rgb(180, 35, 24)">因此去噪轮数和生成质量没有严格的对应关系</span>）。此外，自回归生成过程中，前一窗口的预测结果会影响后续历史条件及目标路径起点。因此，采样步数与路径精度之间并不存在简单的单调关系。

总而言之，增加扩散模型的采样步数，通常能够降低反向采样过程中的近似误差，从而改善整体生成质量。但扩散采样并不是针对某一评价指标进行直接的迭代优化，而是利用训练好的 Denoiser 逐步生成符合条件分布的样本。因此，采样步数与单个样本的路径误差、空间约束精度等指标之间，并不存在严格的单调关系。

<h2 id="interruption">实验2：生成窗口、路径前视与指令重规划  </h2>

本实验采用 G1 H8 和 H52 权重，固定 25 FPS、4 步 DDIM，初始 History 为空，历史长度上限为 100 帧。设置前进、转向和停止三种口令，通过不同的指令到达时机进行测试。每组包含三个场景、三个随机种子，共生成 36 段参考动作。

<table>
<thead>
<tr><th>检查点</th><th style="text-align: right">路径前视</th><th>指令切换</th><th style="text-align: right">根节点路径误差</th><th style="text-align: right">平均指令排队</th></tr>
</thead>
<tbody>
<tr><td>H8</td><td style="text-align: right">8 帧</td><td>整块播放</td><td style="text-align: right">146.27 cm</td><td style="text-align: right">157 ms</td></tr>
<tr><td>H52</td><td style="text-align: right">52 帧</td><td>整块播放</td><td style="text-align: right">1.93 cm</td><td style="text-align: right">774 ms</td></tr>
<tr><td>H8</td><td style="text-align: right">52 帧</td><td>整块播放</td><td style="text-align: right">0.89 cm</td><td style="text-align: right">157 ms</td></tr>
<tr><td>H52</td><td style="text-align: right">52 帧</td><td>4 帧边界重规划</td><td style="text-align: right">1.37 cm</td><td style="text-align: right">104 ms</td></tr>
</tbody>
</table>

### 长前视对 H8 生成精度的影响

<strong></strong>虽然 Current 中已经通过 Overwrite 注入了目标位置，但输入覆盖并不等同于输出硬约束，Denoiser 仍然会重新预测根轨迹。<br>将 H8 的路径前视从8帧增加至52帧，即额外引入11枚Future Token，根路径误差由146.27cm降至 0.89 cm。<strong>这说明更长的前视范围提供了更加明确的长期运动趋势，这可能帮助模型生成与长期移动趋势相匹配的当前动作。</strong>





### H52 的提前重规划

H52 每次生成 52 帧（2.08 s），但不必完整使用整个窗口。当新指令到达时，可以在最近的 Patch 边界截断旧参考，将保留的动作作为 History，丢弃剩余后缀并重新生成。实验表明，这种方式能够显著减少等待旧窗口播放完毕的时间，但生成帧数与播放帧数的比例也由 1.08 提高至 1.30，增加了计算开销（因为数据在denoiser中是并行生成的 ardy核心就是内部并行外部串行自回归 丢弃掉一些token就意味着模型推理所作出的工作很大一部分被浪费了）。<br><br>需要注意，本实验采用离线时间轴拼接，推理过程中播放时间暂停。因此表中的排队时间并不代表实际系统响应延迟。真实部署仍需通过异步推理和保护缓冲实现新旧动作的连续接续，下面的实验有这种异步推理+缓存保护的实现。<br>此外，本实验采用无历史冷启动，针对于冷启动相关研究下面会有详细介绍。

<h2 id="simulation">实验3：ARDY与SONIC的动力学闭环验证</h2>

使用 ARDY 官方转换器将 G1 动作转换为 36 维 qpos，其中包括 3 维根位置、4 维根姿态四元数和 29 维关节角。由于sonic是50hz频率，因此<strong>通过线性插值与四元数 SLERP 插值，将参考动作从 25 Hz 转换至 50 Hz。</strong>

<figure>
  <video controls playsinline preload="metadata" width="640" height="360" aria-label="ARDY G1 的运动学回放"><source src="assets/ardy/g1-playback.mp4" type="video/mp4"></video>
  <figcaption>晚到停止样例。MuJoCo 按 ARDY 导出的 qpos 逐帧显示 G1 参考动作。</figcaption>
</figure>

利用 HumanTracker 提供的 SONIC 仿真接口，加载官方预训练 ONNX 权重，完成观测构造、关节映射、策略推理和 PD 控制（这些动作都是humantracker做的 实际上仿真核心后端还是使用的mujoco官方）。SONIC 控制频率为 50 Hz，MuJoCo 物理步长为 1 ms。

| 场景 | 整块播放参考的根位置误差 | 重规划参考的根位置误差 | 整块播放参考的关节 MAE | 重规划参考的关节 MAE |
| --- | ---: | ---: | ---: | ---: |
| 边界前改令 | 1.35 m | 1.30 m | 6.58° | 6.89° |
| 刚错过边界 | 1.35 m | 1.33 m | 6.80° | 8.49° |
| 连续改令 | 1.82 m | 1.44 m | 7.48° | 9.39° |

实验沿用实验 2 中 H52 整窗生成与 Patch 重规划的参考动作，共进行六次闭环跟踪。ARDY 采用无历史冷启动，MuJoCo 直接使用参考首帧作为初始姿态，初始速度为零。<br>实验发现，虽然 ARDY 的根路径生成误差达到厘米级，但接入 SONIC 后，实际根轨迹跟踪误差达到米级。

<figure id="sonic-mujoco-body">
  <video controls playsinline preload="metadata" width="1120" height="472" aria-label="G1 在 MuJoCo 中的参考动作与 SONIC 闭环回放"><source src="assets/ardy/sonic-closed-loop-mujoco.mp4" type="video/mp4"></video>
  <figcaption>整块播放的晚到停止样例。左侧为 ARDY 参考动作，右侧为 SONIC 控制的 MuJoCo G1。两侧使用同一视角和时间轴回放，下面的轨迹图对应同一次试验。</figcaption>
</figure>

<figure>
  <video controls playsinline preload="metadata" width="768" height="360" aria-label="SONIC 闭环仿真的参考路径、实际路径和误差"><source src="assets/ardy/sonic-tracking.mp4" type="video/mp4"></video>
  <figcaption>整块播放的晚到停止样例。蓝线为参考，橙线为 SONIC 在 MuJoCo 的实际轨迹。右图同步显示两者的平面距离。</figcaption>
</figure>

SONIC 的 G1 跟踪模式接收参考关节角、关节速度、相对根姿态以及本体状态历史，但不直接接收全局 Root XY 目标位置。因此，机器人只能通过跟踪身体运动间接实现全局移动。<br><br>当 ARDY 生成的根轨迹与身体动作不协调，例如出现悬空、滑步等现象时，SONIC 难以在物理环境中复现参考轨迹。本试验冷启动ardy就出现了这种情况，前期悬空，详细见视频。<br><br>这一实验说明，<strong>上游动作生成精度并不能直接保证下游运动跟踪精度。</strong>生成端的接地合理性与 Root、Body 的运动协调性同样重要。

<h2 id="sonic-latency">实验4：SONIC 默认与低延迟模式对照</h2>

**H8 配 Low latency 的主要收益是少补参考帧、关节跟得更准。** H8 保留 52 帧路径前视并按块送入时，9 对样例的缺帧率从 **89.0% 降到 36.7%**，关节 MAE 从 **6.68° 降到 5.14°**。目标路径 MAE 从 **0.551 m 降到 0.525 m**，6/9 段有所改善。

两套 SONIC 使用各自公开的 ONNX 编解码器和 G1 观测配置。两套都取 10 个参考样本。Default 每隔五个 50 Hz 控制帧取一次，最远读到当前后 **900 ms**。Low latency 每个控制帧取一次，最远读到 **180 ms**。H8 一块生成 320 ms，这给了两套控制器不同的可用参考范围。 [Default 配置](https://huggingface.co/nvidia/GEAR-SONIC/blob/6733128a3d8a523b1418b06bca3cdf61c8b0987f/observation_config.yaml) · [Low latency 配置](https://huggingface.co/nvidia/GEAR-SONIC/blob/6733128a3d8a523b1418b06bca3cdf61c8b0987f/low_latency/observation_config.yaml) · [取帧实现](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp#L759)

沿用三种口令时序和三个种子，按正确的 G1 左转方向重生成 36 条参考。两套控制器使用同一初始姿态、同一成功送达的参考和同一 1 ms MuJoCo 物理步长。控制频率为 50 Hz，记录控制前状态与同一时刻的参考。 [仿真后端](https://github.com/GalaxyGeneralRobotics/HumanTracker/blob/492f128dc903d1c859d2ff535c549c149f9adda8/src/humantracker/eval/backends/sonic.py)

- **按块送入**在播放边界交付一块 ARDY 动作。缺少未来帧时保持最后收到的姿态，填充帧的参考关节速度置零。
- **完整参考**提前提供整条同一轨迹，用于检查两套策略在参考充足时的跟踪。
- **按 T4 计时送入**用逐块实测耗时和口令可用时刻计算送达时间，在虚拟 50 Hz 控制时钟上回放。CPU 编解码耗时单独测量。

表里的路径误差以口令规划的地面路径为目标，关节误差以 ARDY 输出的参考关节角为基准。缺帧率只统计仍位于原始轨迹范围内的未来采样请求。

36 条参考按块送入，另有 12 条完整参考和 6 条按 T4 计时送入的对照。每条都跑 Default 和 Low latency，共 **108 次闭环仿真**。表内箭头从 Default 指向 Low latency。

| ARDY 参考 | 未来缺帧率 | 目标路径 MAE | 关节 MAE |
| --- | ---: | ---: | ---: |
| H8，8 帧路径前视 | 89.0% → 36.7% | 1.474 m → 1.492 m | 3.69° → 3.22° |
| H8，52 帧路径前视 | 89.0% → 36.7% | 0.551 m → 0.525 m | 6.68° → 5.14° |
| H52，整块 | 22.9% → 5.1% | 1.413 m → 1.532 m | 8.11° → 5.67° |
| H52，4 帧边界重规划 | 25.1% → 6.3% | 1.232 m → 1.351 m | 7.87° → 5.31° |

H8 的**路径前视**决定了给下游的动作质量。在 8 帧路径前视组，两套 SONIC 的目标路径误差都在 1.5 米左右。路径前视增加到 52 帧后，ARDY 自身每次仍只生成 8 帧，实际闭环目标路径误差降到约 0.5 米。

<figure id="sonic-latency-body">
  <video controls playsinline preload="metadata" width="1120" height="514" aria-label="SONIC 默认与低延迟控制器的 MuJoCo 机体对照"><source src="assets/ardy/sonic-latency-mujoco.mp4" type="video/mp4"></video>
  <figcaption>晚到停止的配对复跑。按原口令时序重生成 H8 参考，保留 52 帧路径前视。左为 Default，右为 Low-Latency，两侧从相同初态开始并按块接收同一条参考。绿格为已收到的未来参考，橙格为补帧，灰格为片尾之外的请求。</figcaption>
</figure>

<figure>
  <img src="assets/ardy/sonic-latency-comparison.png" width="1464" height="1000" loading="lazy" alt="H8晚到停止样例的默认与低延迟轨迹和误差，以及四组配对的未来缺帧率和目标路径误差变化">
  <figcaption>上图是 H8 的晚到停止样例，这一段 Default 走得更贴近路径。下图给出四组汇总，右下柱低于零表示 Low latency 降低了目标路径误差。</figcaption>
</figure>

| H8，52 帧路径前视 | 配对数 | 目标路径 MAE | 未来缺帧率 |
| --- | ---: | ---: | ---: |
| 完整参考 | 3 | 0.528 m → 0.412 m | 0.0% → 0.0% |
| 按块送入 | 9 | 0.551 m → 0.525 m | 89.0% → 36.7% |
| 按 T4 计时送入 | 3 | 0.551 m → 0.470 m | 13.8% → 1.9% |

按 T4 实测时序预生成部分未来动作时，H8 的 Default 也能拿到更多参考。该组 Low latency 的缺帧率从 13.8% 降到 1.9%，目标路径误差从 0.551 m 降到 0.470 m。

同一台 Colab CPU 上，H8 按块送入组的 ONNX 单步中位数为 **17.7 ms → 31.5 ms**，P95 为 **30.1 ms → 52.7 ms**。G1 的 50 Hz 控制周期为 20 ms，Low latency 在这台 CPU 上的单步中位数超过了该周期。上述 900 ms、180 ms 是控制器读取参考的时间跨度。

H52 的两组参考在前 2 秒较低一侧的脚底标记高度中位数约为 17.8 厘米，H8 的 52 帧路径前视组约为 0.2 厘米。两套 G1 策略以关节位置、关节速度和相对根朝向为输入，仿真实际走过的根轨迹另行评分。

[全部逐次指标](assets/ardy/sonic-latency-study.json) · [H8 晚到停止轨迹 CSV](assets/ardy/sonic-latency-h8-trace.csv) · [闭环对照代码](assets/ardy/sonic-latency-replay.py)

<h2 id="round2-llm2vec">实验5：LLM2Vec 文本驱动 G1 动作</h2>

六条英文指令分别跑三种输入和三个种子，完成 **54 次主闭环**。另加 **3 次语音闭环**。C 组用上真实文本后，ARDY 的平均目标路径误差仍为 **1.09 cm**。上肢语义的表现随指令而变，其中停走加挥手和双臂抬举给出了不同的结果。

本轮固定官方 ARDY G1 H8、25 Hz、8 帧生成窗、4 帧 Patch 和 52 帧路径前视。沿用上一轮的四步扩散和文本、路径 CFG 权重各 2。SONIC 采用原版 G1 Low-Latency ONNX，控制时钟 50 Hz，MuJoCo 物理步长 1 ms。六条指令各使用三个既有种子，每种输入运行 18 条参考。

A 组只给路径。B 组把原句送入官方 LLM2Vec，空间约束为空。C 组同时接入原句的官方向量和对应路径。P05 的目标先前进，3.52 秒开始减速，4 秒到静止区间。A 与 C 对同一指令使用相同路径。

官方编码器在高内存 CPU 上使用 BF16，并将 FP32 向量及有效掩码传给 T4 的 ARDY。G1 原始参考为 25 Hz。25→50 Hz 使用平移和关节线性插值、WXYZ 四元数 SLERP 和 MuJoCo 的位置差分计算速度。每个控制时刻只能读取当时已到达的参考，未来不足时保持最后可用的姿态。闭环站立与滑动统计使用 MuJoCo 模型中地面与脚部碰撞体的接触。

本次视频展示实际生成关节或 MuJoCo 闭环测得的骨架。手腕高度、脚部接触等数值作为人工评审的定位线索，三项 1–5 分仍留空。

### 同种子文本验证与 CFG

同种子、同样使用 Text Only 的两条烟测指令产生了不同向量，余弦相似度为 **0.769**，对应关节点位置的平均距离为 **0.509 m**。P04 保持相同文本、路径和种子，文本 CFG 从 2 改到 0 时，平均姿态变化 0.126 m。空间 CFG 改到 0 时，变化 0.183 m，目标路径误差从 1.74 cm 增至 12.62 cm。

| 条件 | 条数 | ARDY 目标路径 MAE | SONIC 根轨迹 MAE | 关节 MAE | 航向 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Path Only | 18 | 1.04 cm | 0.487 m | 4.78° | 1.83° |
| B · Text Only | 18 | 无预设路径 | 0.288 m | 4.08° | 1.53° |
| C · Text + Path | 18 | 1.09 cm | 0.391 m | 5.67° | 1.97° |

SONIC 根轨迹 MAE 以上游 ARDY 参考为基准。关节角和根航向在同一 50 Hz 控制时刻比对。

### 停止与上肢动作

P05 是这轮最有区分度的例子。文本组和文本加路径组的右腕波动都在 12 cm 左右，路径组约为 2.7 cm。Text Only 在 5–8 秒仍以约 0.433 m/s 移动。加上允许停车的路径后，末段根速度约为 0.005 m/s，同时保留了右腕运动。

| P05 条件 | 1–3 秒根速度 | 5–8 秒根速度 | 右腕相对肩的运动波动 |
| --- | ---: | ---: | ---: |
| A · Path Only | 0.499 m/s | 0.005 m/s | 2.7 cm |
| B · Text Only | 0.451 m/s | 0.433 m/s | 12.2 cm |
| C · Text + Path | 0.502 m/s | 0.005 m/s | 12.2 cm |

双臂抬举用「双腕均高于肩部 3 cm」作为定位指标。P04 各组在这个指标上的帧占比都是 0%。3 秒的代表帧中，Text Only 的双臂仍在肩线下方。逐段的语义一致性、自然性和物理执行质量评分留待人工审核。

<figure>
  <img src="assets/ardy/r2/r2-comparison.png" loading="lazy" alt="三组根轨迹误差、路径误差、双腕高度代理以及停走速度对照">
  <figcaption>主实验每组 18 条。P04 的双腕高度是人工复查线索，P05 的速度来自 ARDY 参考。</figcaption>
</figure>

<figure>
  <video controls playsinline preload="metadata" aria-label="P05 语音输入。视频先播放合成录音，再播放 ARDY 参考和 SONIC 闭环回放。" width="868" height="474"><source src="assets/ardy/r2/r2-p05-spoken-sonic.mp4" type="video/mp4"></video>
  <figcaption>P05 语音输入。视频先播放合成录音，再播放 ARDY 参考和 SONIC 闭环回放。</figcaption>
</figure>

三段合成录音先由 Whisper 实际转写，再把得到的原句送进同一 LLM2Vec。ASR 实耗为 1.03–1.87 秒，T4 首块生成和转换为 0.067–0.339 秒。当前跨会话批流程从音频就绪到首块参考为 161.9–163.4 秒，包含跨机会话调度。P05 的转写与书面指令逐字相同，同种子的生成 qpos 逐项最大差为 0。

以骨盆低于 0.35 m 且持续 5 个控制帧为跌倒判据，54 条主实验记录跌倒 0 次。路径执行仍有大偏差的样例。C_text_path_P03_20261122 的 ARDY 目标路径 MAE 为 2.11 cm，SONIC 实际目标路径 MAE 为 0.928 m。

<figure>
  <video controls playsinline preload="none" aria-label="P03 的路径偏差案例。左边是参考与实际骨架，右边是两条地面轨迹。" width="868" height="474"><source src="assets/ardy/r2/r2-large-tracking-error.mp4" type="video/mp4"></video>
  <figcaption>P03 的路径偏差案例。左边是参考与实际骨架，右边是两条地面轨迹。</figcaption>
</figure>

### 六条指令的代表回放

<details>
<summary>P01 · 慢走</summary>
<figure>
  <video controls playsinline preload="none" aria-label="Text + Path，种子 20261121。" width="868" height="474"><source src="assets/ardy/r2/r2-p01-text-path-sonic.mp4" type="video/mp4"></video>
  <figcaption>Text + Path，种子 20261121。</figcaption>
</figure>


</details>

<details>
<summary>P02 · 边走边挥右手</summary>
<figure>
  <video controls playsinline preload="none" aria-label="Text + Path，种子 20261121。" width="868" height="474"><source src="assets/ardy/r2/r2-p02-text-path-sonic.mp4" type="video/mp4"></video>
  <figcaption>Text + Path，种子 20261121。</figcaption>
</figure>
<figure>
  <video controls playsinline preload="none" aria-label="Text Only 的运动学对照，同一随机种子。" width="868" height="474"><source src="assets/ardy/r2/r2-p02-text-only.mp4" type="video/mp4"></video>
  <figcaption>Text Only 的运动学对照，同一随机种子。</figcaption>
</figure>

</details>

<details>
<summary>P03 · 小心走小步</summary>
<figure>
  <video controls playsinline preload="none" aria-label="Text + Path，种子 20261121。" width="868" height="474"><source src="assets/ardy/r2/r2-p03-text-path-sonic.mp4" type="video/mp4"></video>
  <figcaption>Text + Path，种子 20261121。</figcaption>
</figure>


</details>

<details>
<summary>P04 · 走路时双臂抬起</summary>
<figure>
  <video controls playsinline preload="none" aria-label="Text + Path，种子 20261121。" width="868" height="474"><source src="assets/ardy/r2/r2-p04-text-path-sonic.mp4" type="video/mp4"></video>
  <figcaption>Text + Path，种子 20261121。</figcaption>
</figure>
<figure>
  <video controls playsinline preload="none" aria-label="Text Only 的运动学对照，同一随机种子。" width="868" height="474"><source src="assets/ardy/r2/r2-p04-text-only.mp4" type="video/mp4"></video>
  <figcaption>Text Only 的运动学对照，同一随机种子。</figcaption>
</figure>
<figure>
  <video controls playsinline preload="none" aria-label="Path Only 的运动学基线，同一随机种子。" width="868" height="474"><source src="assets/ardy/r2/r2-p04-path-only.mp4" type="video/mp4"></video>
  <figcaption>Path Only 的运动学基线，同一随机种子。</figcaption>
</figure>
</details>

<details>
<summary>P05 · 走后停下再挥手</summary>
<figure>
  <video controls playsinline preload="none" aria-label="Text + Path，种子 20261121。" width="868" height="474"><source src="assets/ardy/r2/r2-p05-text-path-sonic.mp4" type="video/mp4"></video>
  <figcaption>Text + Path，种子 20261121。</figcaption>
</figure>
<figure>
  <video controls playsinline preload="none" aria-label="Text Only 的运动学对照，同一随机种子。" width="868" height="474"><source src="assets/ardy/r2/r2-p05-text-only.mp4" type="video/mp4"></video>
  <figcaption>Text Only 的运动学对照，同一随机种子。</figcaption>
</figure>

</details>

<details>
<summary>P06 · 左腿受伤式跛行</summary>
<figure>
  <video controls playsinline preload="none" aria-label="Text + Path，种子 20261121。" width="868" height="474"><source src="assets/ardy/r2/r2-p06-text-path-sonic.mp4" type="video/mp4"></video>
  <figcaption>Text + Path，种子 20261121。</figcaption>
</figure>


</details>

### 脚底、窗口和运行耗时

C 组在第一个 0.32 秒窗口内，参考下侧足点高度的试次中位数为 1.09 cm，随后至第 2 秒为 0.65 cm。Root 的 Y-up 到 Z-up 坐标转换逐帧最大差为 0 m。对 C_text_path_P03_20261122 单独降低初始骨盆 6.35 cm，参考保持相同，首两秒承重接触占比从 99% 变到 96%，根参考跟踪 MAE 从 0.929 m 变到 0.895 m。

C 组的窗边界关节转角步长 P95 为 4.15°，窗内为 3.92°。三组已到播放时刻的当前参考帧耗尽率均为 0，C 组未来槽缺失约为 0.008%。播放时钟为 50 Hz，实测 CPU ONNX 中位耗时已经超过 20 ms 的控制周期。整句在试次开始时输入，在线改口触发重规划和硬实时部署留待验证。

| 条件 | ARDY 生成 P50／P95 | 逆变换与导出 P50／P95 | SONIC ONNX P50／P95 |
| --- | ---: | ---: | ---: |
| A · Path Only | 71.5／85.1 ms | 5.5／7.7 ms | 27.6／47.8 ms |
| B · Text Only | 69.7／79.0 ms | 5.6／7.3 ms | 30.4／53.5 ms |
| C · Text + Path | 77.9／85.7 ms | 5.8／7.1 ms | 30.3／53.5 ms |

[逐次指标 CSV](assets/ardy/r2/r2-trial-metrics.csv) · [实验配置](assets/ardy/r2/r2-config.json) · [汇总 JSON](assets/ardy/r2/r2-summary.json) · [视频索引](assets/ardy/r2/r2-video-index.json)

官方版本为 ARDY G1 H8、Meta Llama 3 8B Instruct 和其两级 McGill LLM2Vec 适配器，以及 GEAR-SONIC G1 Low-Latency ONNX。Built with Meta Llama 3. [ARDY 固定版本](https://github.com/nv-tlabs/ardy/tree/e706e27acc88070918308a10922b8f7174d0825e) · [LLM2Vec](https://github.com/McGill-NLP/llm2vec) · [SONIC 低延迟权重](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f/low_latency)

<h2 id="round3-buffer-grounding">实验6：H52 打断恢复与起步接地</h2>

在相同的 ARDY H52 长窗下，定期重规划和指令版本保护把连发急停的参考切换从 **1.12 秒**缩短到 **0.24 秒**。起步用短窗生成接地步态，再交给长窗，解决了旧视频中根在移动而双脚无支撑的问题。

### 长窗打断与断流

ARDY 仍然预测 52 帧（2.08 秒）。每 0.40 秒准备下一窗，保护已送入播放的前缀，接缝留出至少可覆盖 SONIC 180 ms 预读的时间。实验基础保护参数为 0.24 秒，作业过晚时加大。优先组在收到新指令后尽早重规划，返回时按版本丢弃过期结果。只有到达缓冲的位姿能被控制器读取。缓冲见底时保持最后已收到的位姿，缺失槽的速度清零；收包后从冻结的运动时钟继续。

| 策略 | 普通停止进入播放（ms） | 左转后 80 ms 改停（ms） | 连发场景再次转向（ms） |
| --- | ---: | ---: | ---: |
| 整窗顺序追加 | 1100 | 1120 | 2180 |
| 每 0.40 秒重规划 | 380 | 400 | 500 |
| 定期＋新指令优先 | 260 | 240 | 260 |

以上每格为三组种子的中位数。连发场景优先组丢弃 3 个已过期的转向计算结果。停止参考到达播放和实际减速分别计时。接地后的优先缓冲中，连发急停参考进入播放的中位数为 **280 ms**，G1 达到停止判据为 **840 ms**。停止判据使用 0.2 秒回看速度，阈值 0.12 m/s，持续至少 8 个控制时刻。

| 策略 | 0.64 秒断流最长保持（ms） | 2.56 秒断流最长保持（ms） | 长断流场景未来槽缺失率 | 长断流复机到完整预览（ms） |
| --- | ---: | ---: | ---: | ---: |
| 整窗顺序追加 | 260 | 1040 | 10.56% | 100 |
| 每 0.40 秒重规划 | 0 | 480 | 5.37% | 100 |
| 定期＋新指令优先 | 0 | 480 | 5.37% | 100 |

同一个 10 秒连发场景，整窗、定期和优先策略分别提交 5、25、26 段参考。按 25 Hz 原始间隔测量接缝，平移速度跳变 P95 的逐次中位数分别为 0.46、0.15、0.13 m/s，单关节角最大步长的对应值为 3.9°、8.9°、9.0°。优先策略的参考切换更快，接缝的关节姿态跳变也更大。

短断流由滚动队列完全吸收。长断流时，定期重规划减少了被迫保持的时间，三组策略在生产恢复后都约需 100 ms 重新提供完整的 180 ms 预览。优先策略在复机后的再次转向只需 340 ms 把参考送进播放，周期组需要 620 ms。断流后有完整参考、恢复动作以及最终路线误差是三项独立指标。

真实墙钟下另跑三次，ARDY 生产与 50 Hz 播放分线程执行。表中复机延迟仍按控制时刻采样。

| 墙钟实验 | 播放线程取样滞后 P95（ms） | 停止参考进入播放（ms） | 总保持（ms） | 复机到完整预览（ms） |
| --- | ---: | ---: | ---: | ---: |
| H52 连续改口令 | 0.83 | 319 | 0 | — |
| H52 长窗断流 | 0.21 | 820 | 940 | 160 |
| H8 起步＋H52 长窗断流 | 0.28 | 800 | 920 | 140 |

主矩阵使用实测 T4 生产耗时推进离散缓冲时钟。真实墙钟长断流样本的总保持约 0.92–0.94 秒，完整预览恢复用 140–160 ms。这组墙钟结果给出了部署时需要预留的缓冲余量。

### 起步悬空和生成端修正

第一轮两个公开 H52 晚停样例共享前两秒的参考。支撑候选脚的较低碰撞鞋底离地中位数是 **14.8 cm**，范围 12.1–16.3 cm。首次降到 5 cm 以下发生在 **2.68 秒**，此时参考根已前进 **1.49 m**。首帧两侧膝角为 1.81 和 1.83 rad，骨盆高 0.742 m。保留骨盆位姿、把关节换成中立姿态后，脚底约低于地面 2.2–2.4 cm。保留相同关节、只把根四元数置为单位旋转，较低鞋底仍离地 12.7 cm。 [起因样例轨迹](https://approchin.github.io/assets/ardy/representative-trajectories.zip)

新冷启动样例逐帧核对 ARDY 根的轴变换，并对比原生踝点与导出后的 MuJoCo 踝点。冷启动三组的全段踝高差中位数约 **0.22 mm**。已观测到的初始离地源自生成的深屈膝局部姿态和较高骨盆的组合。G1 Low-Latency 的参考输入使用关节角、关节速度和根朝向，单改参考根高的三组逐帧实际 36 列状态与冷启动 **完全相同**。直接降低仿真起步骨盆也没让机器人走起来。 [ARDY 坐标转换源码](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/exports/mujoco.py) · [SONIC 官方检查点](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f/low_latency)

| 起步配置 | 前 2 秒较低鞋底净空 | 双脚离地且根仍在移动 | 前 2 秒机体实际前进 | 8 秒根跟踪 MAE | 跌倒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H52 冷启动 | 11.5 cm | 99% | 0.015 m | 2.202 m | 0/3 |
| 只投影参考根高 | 0.2 cm | 0% | 0.015 m | 2.202 m | 0/3 |
| 只降低仿真初态 | 11.5 cm | 99% | -0.030 m | 2.298 m | 0/3 |
| 参考与初态均降低 | 0.2 cm | 0% | -0.030 m | 2.298 m | 0/3 |
| H52＋4 帧站姿历史 | 1.1 cm | 29% | 0.764 m | 0.627 m | 1/3 |
| H52＋站姿和两个关键帧 | 0.9 cm | 12% | 0.778 m | 0.489 m | 0/3 |
| 始终使用 H8 | 0.2 cm | 0% | 0.808 m | 0.465 m | 0/3 |
| 前 0.64 秒用 H8，之后用 H52 | 0.1 cm | 0% | 0.821 m | 0.395 m | 0/3 |

每行三组种子，中位数按逐次实验量计算。双脚离地且根仍在移动指两脚碰撞鞋底都离平面超过 2 cm，且参考根平面速度至少 0.12 m/s。足底距离由碰撞胶囊轴、半长和半径计算。跌倒使用连续至少 5 个控制帧的骨盆低于 0.45 m，或姿态倾斜超过 60°。

可复用实现由 H8 生成前两窗共 16 帧，随后将同一表示的历史交给 H52。实测三组启动都消除了该悬空现象，实际前进中位数 **1.5 cm → 82.1 cm**。在整套优先缓冲中复测，急停连发的根跟踪 MAE 为 1.66 → 0.33 m，长断流为 2.12 → 0.37 m。部分新参考仍有毫米到厘米级瞬时穿透，逐次日志保留了最小净空和实际接触力。

### 代表视频

<figure>
  <video controls playsinline preload="none" aria-label="起步悬空与 H8→H52 修正，同种子" width="1200" height="710"><source src="assets/ardy/r3/r3-startup-bootstrap.mp4" type="video/mp4"></video>
  <figcaption>起步悬空与 H8→H52 修正，同种子</figcaption>
</figure>

<figure>
  <video controls playsinline preload="none" aria-label="2.56 秒断流，整窗与滚动重规划" width="1200" height="710"><source src="assets/ardy/r3/r3-outage.mp4" type="video/mp4"></video>
  <figcaption>2.56 秒断流，整窗与滚动重规划</figcaption>
</figure>

<figure>
  <video controls playsinline preload="none" aria-label="80 ms 内连续输入左转和急停" width="1200" height="710"><source src="assets/ardy/r3/r3-interrupt.mp4" type="video/mp4"></video>
  <figcaption>80 ms 内连续输入左转和急停</figcaption>
</figure>

<details>
<summary>两种启动法接入同一优先缓冲</summary>
<figure>
  <video controls playsinline preload="none" aria-label="两种启动法接入同一优先缓冲" width="1200" height="710"><source src="assets/ardy/r3/r3-integrated.mp4" type="video/mp4"></video>
  <figcaption>两种启动法接入同一优先缓冲</figcaption>
</figure>
</details>

<details>
<summary>H52 单模型的接地历史与关键帧</summary>
<figure>
  <video controls playsinline preload="none" aria-label="H52 单模型的接地历史与关键帧" width="1200" height="710"><source src="assets/ardy/r3/r3-startup-seed.mp4" type="video/mp4"></video>
  <figcaption>H52 单模型的接地历史与关键帧</figcaption>
</figure>
</details>

<details>
<summary>只改参考根高，实际物理轨迹重合</summary>
<figure>
  <video controls playsinline preload="none" aria-label="只改参考根高，实际物理轨迹重合" width="1200" height="710"><source src="assets/ardy/r3/r3-height-only.mp4" type="video/mp4"></video>
  <figcaption>只改参考根高，实际物理轨迹重合</figcaption>
</figure>
</details>

<details>
<summary>0.64 秒断流，滚动队列覆盖短暂停顿</summary>
<figure>
  <video controls playsinline preload="none" aria-label="0.64 秒断流，滚动队列覆盖短暂停顿" width="1200" height="710"><source src="assets/ardy/r3/r3-short-outage.mp4" type="video/mp4"></video>
  <figcaption>0.64 秒断流，滚动队列覆盖短暂停顿</figcaption>
</figure>
</details>

### 社区与近期算法

- Motion Arena 通过预取 H52 窗口、替换尚未播放的续窗响应语音打断。原厂 ARDY demo 也以播放位置加保护缓冲决定可替换边界。本轮采用同样的后缀替换原则，并逐控制帧统计欠载。 [Motion Arena 客户端源码](https://github.com/neuralisa/motion-arena/blob/4e2031b66ef5f7370916967f9d192e748c3fa6e5/godot/scripts/main.gd#L329) · [ARDY 原厂重规划源码](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/scripts/interactive_demo/generation.py#L135)
- ReactiveBFM 把规划放到控制线程之外，按指令版本拒绝旧结果，还从实际机体状态构造下一窗历史。取用已到达的参考和指令版本机制在本轮得到验证。实际机体状态反馈和论文的规划器训练是独立的研究方向。 [ReactiveBFM 论文](https://arxiv.org/html/2606.30362v3#S3.SS2) · [部署源码](https://github.com/zjwzcx/ReactiveBFM/blob/5a79d03cab824eb5917271ba720294e8a1b9d374/deploy/run_online_generation.py#L910)
- 10 月的 StepControl 将支撑时序转成 ARDY 踝、趾高度约束，实验使用 Core H40。本轮按 G1 实际足底胶囊重新标定站姿，做原生起步历史与全身关键帧对照。11 月的 LHNav 在 P-SONIC 编码器加入真实骨盆与参考的偏差，并微调编码器，指向全局跟踪误差的后续实验。 [StepControl 附录](https://arxiv.org/html/2610.38153v1#A1.SS2) · [LHNav 论文](https://arxiv.org/html/2611.12136v1#S4)
- FloodDiffusion 2 将已定稿历史与活动窗口的注意力拆开，以便复用 KV 缓存，并新增路径条件。它提供长序列推理提速的对照设计。 [FloodDiffusion 2 论文与代码](https://arxiv.org/abs/2609.33167)

### 计时与复跑

共 **45 次缓冲闭环回放**、**24 次起步闭环回放**和 1 次烟测。三个种子为 20261121、20261122、20261123。全部使用官方预训练权重，训练时长为 0。单张 Colab T4 在线约 25 分钟，包含依赖配置、模型缓存和参考交接。ARDY 生成运行于 T4；SONIC 与 MuJoCo 回放运行于 CPU。生成采用固定 4 次去噪、文本和空间 CFG 均为 2，打断输入是已解析的速度与朝向命令。语音转写和 LLM2Vec 条件的独立证据见第二轮。

| 实际阶段 | P50（ms） | P95（ms） |
| --- | ---: | ---: |
| ARDY 约束构造、去噪与转换共计 | 81.1 | 122.3 |
| 其中去噪 | 73.7 | 113.2 |
| 其中解码和 G1 转换 | 6.2 | 9.2 |
| CPU SONIC ONNX | 30.8 | 52.8 |
| 观测构造＋SONIC＋20 个子步 | 37.2 | 66.0 |

T4 峰值张量分配为 1.75 GiB。CPU 两行使用每次运行分位数的中位数，物理步长 1 ms，50 Hz 为仿真控制频率。CPU 控制循环超过 20 ms 的逐次比例中位数为 100%。这些结果分别验证了缓冲因果性与仿真跟踪，真机控制周期需要在部署设备上重新测量。

环境配置时修正了 ARDY 同名资源模块的解析、MuJoCo 入口参数和烟测片段末尾的指令边界。SSH 通道一度锁住，最后通过同一 Colab 会话的文件通道完成 SHA-256 校验交接。归档保留生产版本、接缝跳变、预读可用性、足底净空、接触力、根与关节轨迹、每步推理耗时和失败样本。

[实验报告](assets/ardy/r3/r3-report.md) · [逐次指标 JSON](assets/ardy/r3/r3-summary.json) · [逐次指标 CSV](assets/ardy/r3/r3-trials.csv) · [指令时序 CSV](assets/ardy/r3/r3-events.csv) · [复跑代码](assets/ardy/r3/r3-code.zip) · [旧 H52 足底几何](assets/ardy/r3/r3-prior-geometry.json)

<h2 id="h8-long-lookahead">实验7：H8 长前视与在线打断</h2>

[本节视频索引](#h8-evidence-videos) · [逐段回放记录](assets/ardy/h8-long-lookahead/evidence-index.json)

2026 年 12 月 1 日。五组在同一接地初态下完成 105 次闭环对照，另对快速改令及长断流做了 10 次墙钟生产复查。ARDY 每次仍只生成 8 帧，52 帧长前视提供的是路径条件。SONIC 预读的约 180 ms 动作和计算末项速度所需的额外端点单独核验。

| 方案 | 机体平均路径误差 | 最终指令首播中位 | 2.56 秒断流平均欠载 |
| --- | ---: | ---: | ---: |
| H8 · 短前视整窗 | 253.8 cm | 480 ms | 2.313 s |
| H8 · 长前视整窗 | 41.1 cm | 480 ms | 2.340 s |
| H8 · 长前视保护重规划 | **30.1 cm** | 400 ms | 2.007 s |
| H52 · 周期重规划 | 44.7 cm | **260 ms** | **0.480 s** |
| H8 起步 → H52 | 50.6 cm | **260 ms** | **0.480 s** |

长前视在 32 秒连续运动中把参考路径误差从 365.4 cm 降到 6.5 cm。加入保护重规划后，快速改令和停车复走的参考更早进入播放。H52 两组缓冲更深，主矩阵的新指令更早首播。运动中停车的机体达标中位是 H8 保护重规划 **1.42 秒**、H52 周期重规划 **0.53 秒**、H8 起步后切换 H52 **0.82 秒**。以上主对照使用实测 T4 生成时长推进虚拟时钟，再以实际送达的预览包做 MuJoCo 闭环。

<figure id="watch-h8-burst-b-c">
  <video controls playsinline preload="none" aria-label="快速改令中的 H8 顺序交付与保护重规划" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/burst-b-c.mp4" type="video/mp4"></video>
  <figcaption>同种子快速改令。左为长前视顺序交付，右为长前视保护重规划。蓝色骨架是生成参考，实心 G1 是物理回放。可查看逐拍时序，比较接收 STOP、新参考生效和机体减速。</figcaption>
</figure>

<figure id="watch-h8-long-a-b">
  <video controls playsinline preload="none" aria-label="H8 短前视和长前视的 32 秒运动对照" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/long-a-b.mp4" type="video/mp4"></video>
  <figcaption>32 秒持续运动，两个 H8 检查点实例使用相同权重和种子。左侧前视 8 帧，右侧 52 帧。目标路径、骨架参考和 G1 轨迹共同显示。</figcaption>
</figure>

<figure id="watch-h8-outage-c-e">
  <video controls playsinline preload="none" aria-label="2.56 秒断流中 H8 长前视和 H8 起步后切换 H52 的比较" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/outage-c-e.mp4" type="video/mp4"></video>
  <figcaption>同一 2.56 秒断流。左侧 H8 参考更早耗尽，右侧 H52 能靠已交付的长参考继续播放更久。画面标出缺帧保持和恢复。</figcaption>
</figure>

<h3 id="h8-evidence-videos">实验7视频索引</h3>

先看长前视怎样改变路径，再按命令响应、断流和起步接地查看同种子回放。

[快速改令](#watch-h8-burst-b-c) · [A/B 的 32 秒长程](#watch-h8-long-a-b) · [C/E 的 2.56 秒断流](#watch-h8-outage-c-e)

<details id="h8-command-replays">
<summary>停车、左右转、停后复走 · 3 段</summary>
<figure id="watch-h8-stop">
  <figcaption><strong>单独发出 STOP，C 与 D 何时停稳</strong><br>种子 20261122。3.06 秒发出 STOP 后，先看新参考首播，再看 G1 达到停车判据。C 和 D 的实际停车达标分别晚于发令 960 ms 和 500 ms。 底部按每次提交累计被覆盖的预读拍数，本试次 C 为 0，D 为 74。</figcaption>
  <video controls playsinline preload="none" aria-label="单独发出 STOP，C 与 D 何时停稳" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/h8-stop.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h8-turn">
  <figcaption><strong>先左转再右转，按序交付与保护重规划</strong><br>种子 20261122。3.00 秒发左转，6.20 秒改右转。画面同时给出指令版本、参考首播和地面轨迹。</figcaption>
  <video controls playsinline preload="none" aria-label="先左转再右转，按序交付与保护重规划" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/h8-turn.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h8-stop-resume">
  <figcaption><strong>停住以后向另一侧复走</strong><br>种子 20261121。3.06 秒发 STOP，6.56 秒发复走。左为 C，右为 H8 起步后切 H52 的 E。观察停住的时段以及复走后的转向。</figcaption>
  <video controls playsinline preload="none" aria-label="停住以后向另一侧复走" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/h8-stop-resume.mp4" type="video/mp4"></video>
</figure>
</details>

<details id="h8-outage-replays">
<summary>短断流与墙钟复查 · 2 段</summary>
<figure id="watch-h8-short-outage">
  <figcaption><strong>0.64 秒断流后，什么时候补齐输入</strong><br>种子 20261121。C 在故障内仍有当前帧，复机后累计保持上一帧 60 ms。E 在这个试次没有出现当前帧欠载。输入端点和累计保持时长都在画面底部。</figcaption>
  <video controls playsinline preload="none" aria-label="0.64 秒断流后，什么时候补齐输入" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/h8-short-outage.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h8-wall-recheck">
  <figcaption><strong>2.56 秒断流，虚拟时钟与墙钟生产</strong><br>两侧都是 D 组、种子 20261121。左侧生产调度用实测作业耗时推进虚拟时钟，右侧是在墙钟下生成和交付的记录。按控制拍折算的当前帧欠载分别为 0.48 和 0.92 秒。两侧机体画面都来自 MuJoCo 回放。</figcaption>
  <video controls playsinline preload="none" aria-label="2.56 秒断流，虚拟时钟与墙钟生产" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/h8-wall-recheck.mp4" type="video/mp4"></video>
</figure>
</details>

<details id="h8-body-replays">
<summary>起步接地与长程跟踪 · 2 段</summary>
<figure id="watch-h8-startup-support">
  <figcaption><strong>D 与 E 的起步接地</strong><br>种子 20261122。前两秒里，D 和 E 同时出现参考根移动且两只参考脚离地的采样分别占 23% 和 1%。底部显示较低的参考脚底净空。</figcaption>
  <video controls playsinline preload="none" aria-label="D 与 E 的起步接地" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/h8-startup-support.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h8-tracking-drift">
  <figcaption><strong>32 秒内参考走得准，机体能跟上吗</strong><br>种子 20261121。D 的参考离共同目标更近，平均误差 3.2 cm，C 为 6.5 cm。实际机体误差在 D 组为 82.6 cm，C 组为 52.0 cm。底部两种误差各自独立计算。</figcaption>
  <video controls playsinline preload="none" aria-label="32 秒内参考走得准，机体能跟上吗" width="1200" height="706"><source src="assets/ardy/h8-long-lookahead/h8-tracking-drift.mp4" type="video/mp4"></video>
</figure>
</details>

[完整实验报告](assets/ardy/h8-long-lookahead/report.md) · [逐次指标](assets/ardy/h8-long-lookahead/trials.csv) · [分场景汇总](assets/ardy/h8-long-lookahead/summary.csv) · [改令时序](assets/ardy/h8-long-lookahead/commands.csv) · [快改令时序图](assets/ardy/h8-long-lookahead/burst-b-c-timeline.png) · [调度日志](assets/ardy/h8-long-lookahead/study-logs.zip) · [复跑代码](assets/ardy/h8-long-lookahead/replay-kit.zip)

<h2 id="h52-cold-warmup">实验8：H52 冷启动与生成预热</h2>

[本节视频索引](#h52-evidence-videos) · [逐段回放记录](assets/ardy/h52-cold-warmup/evidence-index.json)

以六个种子连续生成 48 条各 24.96 秒参考，完成 78 次闭环回放。每次从相同接地站姿开始，分别看参考能否持续迈步、裁剪后能否接入、机体能否跟上。

| 零历史 H52 的路径条件 | 24.96 秒内参考通过持续步态 | 6.24 秒预算内允许起播 |
| --- | ---: | ---: |
| 0.55 m/s 直行 | 0/6 | 0/6 |
| 先直走再左转 | 2/6 | 0/6 |
| 0.30 m/s 慢走 | 6/6 | 6/6 |

直行中，裁掉第一个 2.08 秒窗口，甚至裁掉前 6.24 秒，闭环仍未达到承重交替步态。H8 起步后切换 H52，再用 0.32 秒平滑从站姿接入，三个直行种子都做出了合格承重交替，平均机体轨迹误差由原始 H52 的 **230.1 cm 降为 52.3 cm**。H52 慢走的自适应组通过了参考筛选，物理承重步态达到门槛的只有 **1/3**，直接和平滑均如此。

<figure id="watch-h52-original-vs-hybrid">
  <video controls playsinline preload="none" aria-label="原始 H52 冷启动与 H8 后接 H52" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/original-vs-hybrid.mp4" type="video/mp4"></video>
  <figcaption>原始 H52 冷启动与 H8→H52，播放的前两秒。两组的机体初态完全一致，生成参考的脚底净空和实际物理接入分别显示。</figcaption>
</figure>

<figure id="watch-h52-slow-original-vs-adaptive">
  <video controls playsinline preload="none" aria-label="H52 慢走原始参考与自适应裁剪" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/slow-original-vs-adaptive.mp4" type="video/mp4"></video>
  <figcaption>慢走同种子。左侧从原参考开头接入，右侧从确认后的第 59 帧接入。源时间从 2.36 秒起，两个生成窗约 151 ms 就绪。</figcaption>
</figure>

<figure id="watch-h52-slow-adaptive-direct-vs-smooth">
  <video controls playsinline preload="none" aria-label="自适应裁剪后直接与平滑接入" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/slow-adaptive-direct-vs-smooth.mp4" type="video/mp4"></video>
  <figcaption>同一条慢走参考断点，比较直接接入与 0.32 秒平滑接入。机体均在相同站姿复位，视频标出首包实际 GPU 耗时和仿真中的移动时间。</figcaption>
</figure>

<h3 id="h52-evidence-videos">实验8视频索引</h3>

先看生成参考能否自行恢复，再对照相同站姿下的闭环回放。参考视频用 25 Hz 源时钟，闭环视频用仿真时钟。

[原始与 H8 混合起步](#watch-h52-original-vs-hybrid) · [慢走自适应裁剪](#watch-h52-slow-original-vs-adaptive) · [直接与平滑接入](#watch-h52-slow-adaptive-direct-vs-smooth)

<details id="h52-reference-replays">
<summary>先看 24.96 秒参考轨迹 · 3 段</summary>
<figure id="watch-h52-speed-reference">
  <figcaption><strong>正常速度与慢走，完整参考对照</strong><br>种子 20261121。左侧 0.55 m/s，右侧 0.30 m/s。右侧的持续步态于 2.32 秒确认，2.36 秒可起播。脚底曲线和步态判据随参考时间推进。</figcaption>
  <video controls playsinline preload="none" aria-label="正常速度与慢走，完整参考对照" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/h52-speed-reference.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h52-turn-budget">
  <figcaption><strong>左转的步态到底何时恢复</strong><br>种子 20261124 在 6.68 秒才凑齐确认所需的帧，6.72 秒才可起播。种子 20261123 到 22.36 秒确认，随后还有间断。两条参考都超过 6.24 秒预算。</figcaption>
  <video controls playsinline preload="none" aria-label="左转的步态到底何时恢复" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/h52-turn-budget.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h52-no-path-reference">
  <figcaption><strong>同种子有路径与无路径生成</strong><br>左侧给生成器 0.55 m/s 路径条件，右侧移除路径条件。灰线是统一的评分路径。观察支撑、参考前进速度以及是否出现交替迈步。</figcaption>
  <video controls playsinline preload="none" aria-label="同种子有路径与无路径生成" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/h52-no-path-reference.mp4" type="video/mp4"></video>
</figure>
</details>

<details id="h52-cut-replays">
<summary>七个固定裁剪点与四帧站姿 · 2 段</summary>
<figure id="watch-h52-fixed-cuts">
  <figcaption><strong>七个固定裁剪点，逐组看 8 秒闭环</strong><br>种子 20261121，来自同一条已连续解码的参考。0:00 看 0 和 0.64 秒，0:08 看 1.28 和 2.08 秒，0:16 看 2.72 和 4.16 秒，0:24 看原始与 6.24 秒。各段从相同机体初态接入。</figcaption>
  <video controls playsinline preload="none" aria-label="七个固定裁剪点，逐组看 8 秒闭环" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/h52-fixed-cuts.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h52-stance-history">
  <figcaption><strong>四帧站姿历史能改善什么</strong><br>0:00 比较种子 20261121 的零历史与四帧站姿。0:08 换到种子 20261122，对照四帧站姿和 H8 起步。第二段能看到站姿组实际跌倒的样本。</figcaption>
  <video controls playsinline preload="none" aria-label="四帧站姿历史能改善什么" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/h52-stance-history.mp4" type="video/mp4"></video>
</figure>
</details>

<details id="h52-physics-replays">
<summary>参考通过筛选后的闭环验证 · 2 段</summary>
<figure id="watch-h52-root-path-control">
  <figcaption><strong>给路径与去掉路径，闭环各发生什么</strong><br>种子 20261121，从相同站姿接入。左侧参考向前走、机体没有形成承重交替步态。右侧无路径约束，参考和机体以站立或微动为主。</figcaption>
  <video controls playsinline preload="none" aria-label="给路径与去掉路径，闭环各发生什么" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/h52-root-path-control.mp4" type="video/mp4"></video>
</figure>
<figure id="watch-h52-slow-closed-loop">
  <figcaption><strong>同样通过慢走筛选，一次达标一次未达标</strong><br>两个种子都从第 59 帧裁剪，并用 0.32 秒平滑接入。左侧机体在 3.60 秒开始满足承重交替步态的持续区间。右侧播完 8 秒也未满足。</figcaption>
  <video controls playsinline preload="none" aria-label="同样通过慢走筛选，一次达标一次未达标" width="1200" height="706"><source src="assets/ardy/h52-cold-warmup/h52-slow-closed-loop.mp4" type="video/mp4"></video>
</figure>
</details>

[完整实验报告](assets/ardy/h52-cold-warmup/report.md) · [逐次运动学指标](assets/ardy/h52-cold-warmup/kinematic-trials.csv) · [逐次闭环指标](assets/ardy/h52-cold-warmup/physical-trials.csv) · [直行足底恢复图](assets/ardy/h52-cold-warmup/original-vs-hybrid-source.png) · [慢走因果起播图](assets/ardy/h52-cold-warmup/slow-original-vs-adaptive-source.png) · [固定裁剪与配对指标](assets/ardy/h52-cold-warmup/study-logs.zip) · [复跑代码](assets/ardy/h52-cold-warmup/replay-kit.zip)

<h2 id="record">复跑与实验数据</h2>

[打开 Colab 复跑笔记本](https://colab.research.google.com/github/approchin/approchin.github.io/blob/main/ardy-assets/ardy-reproduce.ipynb) · [逐次实验指标](assets/ardy/study-data.json) · [代表性轨迹与关节数据](assets/ardy/representative-trajectories.zip)

语音阶段使用三条固定路径口令。ARDY 的自由文本入口使用 LLM2Vec，需要获得 Meta Llama 权重访问权限。动作阶段直接载入 NVIDIA 的 Core H40、G1 H8 和 G1 H52 权重。[官方项目](https://research.nvidia.com/labs/sil/projects/ardy/) · [官方代码](https://github.com/nv-tlabs/ardy/tree/e706e27acc88070918308a10922b8f7174d0825e) · [模型权重](https://huggingface.co/collections/nvidia/ardy)

社区实验复用 G1 参考转换器、HumanTracker 仿真后端和 NVIDIA SONIC ONNX 权重。[G1 参考转换器](https://github.com/liylo/ardy/tree/b75d8c56b65e05857146f7e65dd4f87caeb78ed8) · [HumanTracker](https://github.com/GalaxyGeneralRobotics/HumanTracker/tree/492f128dc903d1c859d2ff535c549c149f9adda8) · [GEAR-SONIC 权重](https://huggingface.co/nvidia/GEAR-SONIC)
