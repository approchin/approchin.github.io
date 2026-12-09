<!-- site-editor-meta {"title":"SONIC-PM01 怎样把 G1 预训练策略迁到 PM01","subtitle":"技术笔记 · 坐标映射折叠、A/B 微调与 23+1 关节目标"} -->

NVIDIA 发布的 Default SONIC 原本是在宇树 G1（29 关节）上预训练的全身动作跟踪策略。把它迁到众擎 PM01（24 关节）时，两台机器人的关节数量、排列顺序、零位偏置与坐标符号均不一致；推倒重训会丢掉预训练运动表征，而在图外每拍多挂一层独立适配变换又会增加前向开销。SONIC-PM01 的做法分三步：**在初始化时把 G1 与 PM01 之间的固定坐标与关节映射直接折叠进网络输入、输出边界层，再在 PhysX 仿真中用 PPO 对比冻结参考编码器（方案 A）与穿透 FSQ 联合微调（方案 B），最后在 50 Hz 控制周期内将 23 维身体均值与当前参考头角拼成 24 维关节目标**。7 组同参考回放与固定 500 段评测结果，另见 [SONIC-PM01 实验记录](../)。

## 从 G1 适配到 PM01 {#adaptation}

先看清策略内部的三段分工：

- **参考编码器**：把高维参考动作压缩成紧凑的运动意图特征；
- **FSQ（有限标量量化）**：把连续参考特征量化成离散 token，整个微调与推理过程中量化规则保持固定；
- **控制解码器**：把量化后的参考 token 与 PM01 本体观测拼在一起，输出 23 个身体动作指令。

跨形态迁移的第一道坎是**坐标与关节序对齐**。把参考动作重定向到 PM01 关节系后，网络边界仍需固定的仿射变换才能与原 G1 权重对接：输入侧需把 PM01 的参考向量与历史观测通过 $Mx + c$ 换到 G1 的坐标与列序（`540 → 640`、`780 → 930`），输出侧需把 G1 的 29 维原始动作映射回 PM01 的 23 维身体动作。与其每次前向都多算一层独立变换，不如在初始化时直接把 $Mx + c$ 折叠进原有的边界线性层 $(W, b)$（以输入侧为例，输出边界同理左乘至末层权重与偏置）：

$$
W(Mx + c) + b = (WM)x + (Wc + b).
$$

用 $WM$ 和 $Wc + b$ 初始化新的边界线性层后（解码器输入端同时直通 64 维 FSQ token，并对新增的 9 维跟踪反馈列零初始化），**同一个矩阵乘就能同时完成“坐标对齐”与“原网络前向计算”**，零额外推理开销且保留了预训练权重的初始语义。折叠只发生在初始化阶段：固定的坐标换算关系不再改动，而后续在 PhysX 仿真中用 PPO 微调时，解冻的边界层权重仍会继续更新（先用 93 条 CMU 参考训练至累计 1,018 次 PPO 更新，再切换至 3,950 条 PM01 参考库分别微调至累计 `4k` 与 `28k`）。

<figure class="research-figure">
  <figcaption><span>参考到动作的前向流程</span><a href="assets/sonic/diagrams/overview.svg" target="_blank" rel="noopener">查看总图原尺寸</a></figcaption>
  <a href="assets/sonic/diagrams/overview.svg" target="_blank" rel="noopener" aria-label="打开共用推理结构图"><img src="assets/sonic/diagrams/overview.svg" alt="参考编码通过固定的 FSQ；本体观测与量化后的参考特征一同进入动作解码器，产生 23 个身体动作。" loading="lazy"></a>
</figure>

## PPO 怎样更新策略 {#training}

微调在 PhysX 中以 **200 Hz** 推进物理仿真、策略每 **20 ms（50 Hz）** 下发一次指令。训练时，策略根据解码器输出的均值与学到的标准差采样身体动作以保持探索，物理仿真返回执行后的下一状态与奖励，再由独立 Critic 估计状态价值并协助计算每步优势 $\hat{A}_t$（当前采样动作比该状态平均水平多赚了多少回报）。

用同一批采集轨迹多次更新 Actor 时，如果对某个好动作（$\hat{A}_t > 0$）把概率抬得太猛，很容易把原本学好的平衡姿态拉崩。PPO 记新旧策略对同一采样动作的概率比为 $\rho_t$，将其裁剪到 $[1 - \epsilon,\, 1 + \epsilon]$ 内得到 $\bar{\rho}_t$，通过取小值给单步更新加上限速保护：

$$
L_t^{\mathrm{clip}} = \min\!\left(\rho_t\hat{A}_t,\ \bar{\rho}_t\hat{A}_t\right).
$$

围绕“预训练参考编码器要不要跟着动”，项目对照了两种微调方案（两种方案均同步更新动作解码器、动作标准差与独立 Critic，并保持 FSQ 量化规则和坐标映射定义不变）：

| 方案 | 编码器更新 | 28k 完成片段 | 24 关节 RMSE ↓ | 局部连杆误差 ↓ | 世界系根漂移 ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **方案 A** | 冻结（仅更新解码器） | `485/500` | `8.657°` | `27.36 mm` | **`18.17 cm`** |
| **方案 B** | 经 FSQ STE 联合微调 | `485/500` | **`8.292°`** | **`26.43 mm`** | `20.26 cm` |

在 [500 段混合评测](../#results) 中，两组 `28k` 完成率相同（`4k` 时 A/B 为 `485/500` 与 `483/500`，关节 RMSE 为 `9.725°` 与 `9.589°`），但 B 的关节角与局部连杆误差更低，A 的世界系根漂移更小。因为 FSQ 中的取整操作本身不可微，方案 B 在反向传播时采用**直通估计（Straight-Through Estimator, STE）**：前向照常输出离散量化 token，反向仅把取整这一步视作恒等传递（前后的限幅与缩放仍正常求导），从而把策略梯度传回参考编码器，让参考表征也能随 PM01 动力学一并调整。

<details class="research-figure diagram-detail">
  <summary>参考编码器的两种更新方式</summary>
  <figure>
    <figcaption><span>A · 固定参考编码器</span><a href="assets/sonic/diagrams/train-a.svg" target="_blank" rel="noopener">查看 A 图原尺寸</a></figcaption>
    <a href="assets/sonic/diagrams/train-a.svg" target="_blank" rel="noopener" aria-label="打开 A 方案训练图"><img src="assets/sonic/diagrams/train-a.svg" alt="方案 A 固定参考编码器；梯度更新动作解码器与独立价值网络。" loading="lazy"></a>
  </figure>
  <figure>
    <figcaption><span>B · 微调参考编码器和动作解码器</span><a href="assets/sonic/diagrams/train-b.svg" target="_blank" rel="noopener">查看 B 图原尺寸</a></figcaption>
    <a href="assets/sonic/diagrams/train-b.svg" target="_blank" rel="noopener" aria-label="打开 B 方案训练图"><img src="assets/sonic/diagrams/train-b.svg" alt="方案 B 的梯度穿过 FSQ 的直通估计更新参考编码器，并更新动作解码器与独立价值网络。" loading="lazy"></a>
  </figure>
</details>

## 从参考动作到关节目标 {#inference}

把单个 **20 ms（50 Hz）** 控制周期的前向计算拆成张量清单，接口非常清晰：

| 环节 | 输入构成 | 维度流转 |
| :--- | :--- | ---: |
| **参考编码 + FSQ** | 未来 10 个采样时刻（每 0.1 s）参考动作，装在 `tokenizer[1,541]` 后段 | `540 → 64` |
| **本体与反馈 `actor_obs`** | 10 帧历史状态与上步动作（`780`）+ 当前 9 维跟踪反馈（`9`） | `789` |
| **控制解码器** | `2×32` 量化 token（`64`）拼接本体与反馈（`789`） | `853 → 23` |

其中 `tokenizer` 首位为固定路由占位 `1`（导出图只读后 540 维）；`789` 维末尾的 **9 维当前跟踪反馈**都在实际根坐标系 `LINK_BASE` 下计算，依次为参考与实际锚点位置差（×5）、实际根连杆原点线速度、参考锚点线速度（各 3 维）。

进入推理导出阶段后，随机采样与 Critic 全部移除，确定性 Actor 只输出 23 维身体动作均值 $\mu_{23}$；下游控制链路由当前参考帧单独换算头部动作量 $a_h$，与 $\mu_{23}$ 拼成 24 维并裁剪后，再按控制器的默认姿态 $\mathbf{q}^0$ 与动作尺度 $\mathbf{s}$ 还原为最终的 24 维关节目标角 $\mathbf{q}^\star$：

$$
\begin{aligned}
\bar{\mathbf{a}} &= \operatorname{clip}\!\big([\mu_{23},\, a_h]\big), \\
\mathbf{q}^{\star} &= \mathbf{q}^0 + \mathbf{s} \odot \bar{\mathbf{a}}.
\end{aligned}
$$

公开的 [PM01 推理仓库](https://github.com/approchin/sonic-pm01) 提供独立 CPU 推理实现与输入输出契约，对应 Release（v0.1.0）与 [Hugging Face 模型卡](https://huggingface.co/approchin/sonic-pm01) 提供 `4k`/`28k` ONNX 与 safetensors 权重（不含 PhysX 训练代码与真机闭环验证；实验页报告的 24 关节 RMSE 包含参考驱动的头部关节）。在接入状态估计与底层执行链路前，可先用合成输入核对 Actor 前向张量维度与接口一致性（公开推理脚本输出截至 `mean23`，不包含观测打包、头部拼接、裁剪缩放与底层 PD）。

## 源码与参考 {#sources}

[PM01 推理实现与接口](https://github.com/approchin/sonic-pm01) · [NVIDIA GEAR-SONIC](https://nvlabs.github.io/GEAR-SONIC/) · [Any2Any](https://any2any.top/)
