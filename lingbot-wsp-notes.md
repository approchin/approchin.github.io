<!-- site-editor-meta {"title":"LingBot-VLA 怎样用两个神经元修好悬停按铃","subtitle":"技术笔记 · Action Expert 第 35 层 SwiGLU 分解触发与雅可比校准读出"} -->

机械臂已经走到桌面按铃上方、夹爪也已闭合，却在离铃顶约 106 mm 的空中反复微颤直到 400 步超时——这是我们在 RoboTwin 2.0 随机化场景中复现出的典型 **LingBot-VLA 卡死故障**。如果不想重新采集演示、不想挂 LoRA 也不做任何一步反向传播，能不能直接像给程序打补丁一样，把“识别悬停 → 补足下压”编译进模型权重里？下面沿着 **双流 MoT 架构 → 故障阶段隔离 → SwiGLU 双线性规划分解触发 → 雅可比约束岭回归读出 → 540 局因果对照与串扰边界** 的顺序，把这次仅改写 4,608 个 FP32 词（约占 42 亿参数的 0.00011%）的定向权重空间编程（Weight-Space Programming, WSP）完整拆透。实测录像、50 任务原版图谱与 Colab 复现入口另见 [LingBot-VLA 实验页](../)，模型与方法参考 [LingBot-VLA 论文](https://arxiv.org/abs/2601.18692) 与 [WSP 原论文](https://arxiv.org/abs/2611.31715)。

## 双流 MoT 架构与流匹配推理 {#architecture}

<figure class="note-figure">
  <a href="assets/lingbot-wsp/notes/01-lingbot-mot-architecture.svg"><img src="assets/lingbot-wsp/notes/01-lingbot-mot-architecture.svg" width="1280" height="720" alt="LingBot-VLA-4B 双流 MoT 与 10 步流匹配推理闭环：VLM 前缀缓存与 Action Expert 共享注意力，第 35 层末层 MLP 经 RMSNorm 与 action_out_proj 输出 50 步动作块"></a>
  <figcaption><strong>图 1 · LingBot-VLA-4B 双流 MoT 与流匹配推理闭环。</strong> VLM 前缀每轮观测只算一次 KV 缓存；Action Expert 第 35 层是通往最终 RMSNorm 和动作速度读出前的最后一站。</figcaption>
</figure>

本实验使用的上游基准是蚂蚁灵波第一代无深度版 `robbyant/lingbot-vla-4b-posttrain-robotwin`（1,555 个 FP32 张量，共 4,197,425,739 参数，推理时以 `bfloat16` 运行）。它采用 **Mixture-of-Transformers（MoT）** 双流耦合结构，把“看懂场景的视觉语言主干”和“高频出动作的流匹配专家”并排排成 36 层，两路各自保留独立的归一化、投影与 FFN，但在全部 36 层中通过**共享自注意力**与分块因果掩码逐层交互：

| 模块 | 层数与宽度 | 关键张量维度 | 推理角色 |
| :--- | :--- | :--- | :--- |
| **VLM 视觉塔** (`qwenvl.visual`) | 32 层，宽 1280 → 2048 | 3 路 $224 \times 224 \to 64 \times 3$ token | 将顶视与双腕 RGB 压成 192 个视觉 token |
| **VLM 语言主干** (`qwenvl.model`) | 36 层，宽 2048，FFN 11008 | 前缀 $[B, 264, 2048]$ | 192 视觉 + 72 指令 token，KV 缓存复用 10 步 |
| **Action Expert** (`qwen_expert`) | 36 层（`layers.0..35`），宽 768 | 后缀 $[B, 51, 768]$，SwiGLU 2752 | 1 状态 + 50 动作块 token，AdaRMSNorm 注入时间步 |
| **动作读出头** (`action_out_proj`) | 线性层 + 末层 RMSNorm | $\gamma \in \mathbb{R}^{768}$，$W_{\rm out} \in \mathbb{R}^{75 \times 768}$ | 预测流匹配速度场，映射到 14 维双臂有效动作 |

在 RoboTwin 2.0 的双臂 ALOHA（AgileX）部署中，模型内部统一填充到 75 维动作/状态槽位，但真正驱动双臂的只有 14 个有效索引 `ACTIVE = [0..5, 14, 6..11, 15]`（左臂 6 关节 + 左爪 14 + 右臂 6 关节 + 右爪 15），按 `bounds_99_woclip` 统计分位数做双向归一化与反归一化：

$$
z_j = \frac{2(x_j - q_{01,j})}{q_{99,j} - q_{01,j} + 10^{-6}} - 1, \qquad
s_j = \frac{q_{99,j} - q_{01,j} + 10^{-6}}{2}.
$$

一次策略查询从高斯初噪 $x^{(0)} = \varepsilon \in \mathbb{R}^{B \times 50 \times 75}$（`bfloat16`，单环境 $B = 1$ 时恰好 7,500 字节）出发，在固定的 VLM 前缀 KV 缓存上沿流时间 $t_e = 1 - e/N$ 连续推进 $N = 10$ 步显式 Euler 积分（$e = 0, \dots, 9$）：

$$
H_e = \operatorname{RMSNorm}(r_e) = \frac{r_e \odot \gamma}{\sqrt{\frac{1}{768}\sum_{h=1}^{768} r_{e,h}^2 + \epsilon}}, \qquad
V_e = H_e W_{\rm out}^\top + b_{\rm out}, \qquad
x^{(e+1)} = x^{(e)} + \Delta t \cdot V_e.
$$

其中 $\epsilon = 10^{-6}$，$\Delta t = \operatorname{bf16}(-0.1) = -0.10009765625$。积分完成后，环境按 `--use_length 50` 连续执行这段 50 步动作块（直到 50 步结束或 `eval_success` 提前达标）：因此查询 Q0 对应第 0–49 步，Q1 对应 50–99 步，Q2 对应 100–149 步。

**为什么把手术刀下在 `layers.35`？** 因为 `layers.35` 是 36 层 Action Expert 的最后一层：它的 MLP 输出直接汇入末层残差流 $r_e$，后面不再经过任何非线性注意力层，只隔着一层可精确求雅可比的 `RMSNorm` 和线性层 `action_out_proj` 就直接变成动作速度场 $V_e$。换句话说，在这一层改写神经元，既能读取最完整的视觉-状态语义，又能把权重改动精确换算成毫米级的末端位移。

## 悬停故障与物理阶段隔离 {#hover-failure}

<figure class="note-figure">
  <a href="assets/lingbot-wsp/notes/02-bell-hover-phase-isolation.svg"><img src="assets/lingbot-wsp/notes/02-bell-hover-phase-isolation.svg" width="1280" height="720" alt="按铃正常按压与悬停超时两条时间轴对照：正常局在 Q1 第 55 步触铃完成，失败局在 Q1/Q2 闭合夹爪并悬停在铃顶上方约 106 mm 处直至 400 步超时"></a>
  <figcaption><strong>图 2 · 按铃悬停故障的物理阶段隔离。</strong> 正常按压与悬停失败在 Q0 趋近阶段几乎相同，真正分叉发生在闭合夹爪后的 Q1/Q2 阶段；编辑窗口被严格锁定在 Q2 稳态悬停后段。</figcaption>
</figure>

在动手改权重前，我们先用 50 任务随机化基线图谱把“模型到底错在哪里”摸清：累计 1,050 局有效 `demo_randomized` 回合（早期 302 局快照逐局包含在其中，扩展新增 748 局）里，原版成功 893 局、失败 157 局。其中 `click_bell` 基线记录为 19/22（86.36%），3 局失败**全部**落入同一物理标签 `no_sampled_finger_contact_with_device`（早期 Clean 10 局排查中 6 局失败也全部呈现完全一致的 400 步超时与悬停）。

把失败局的逐步物理遥测（`physics.jsonl.gz`）和同型号铃体上的正常按压局摆在一起，卡死机理非常清楚：

- **正常按压对照组**（例如右臂种子 `3200012` / `3200017`、左臂种子 `73200005` / `73200002`）：Q0（0–49 步）把机械手带到铃体上方并开始合爪，进入 Q1 后很快顺势下压，在第 55 或 58 步触铃得分并结束回合。
- **悬停失败目标组**（例如右臂 `3200007` / `3200016`、左臂 `73200003` / `73200004`）：Q0 同样把机械手送到了铃上方；到第 89–99 步时，有效手夹爪早已闭合（开度 $< 0.2$）且零指尖接触——例如右臂 `3200007` 与 `3200016` 在第 99 步末仍停在铃顶上方 **106.57 mm** 与 **105.52 mm** 处，Q2 前 10 步净位移仅有 **1.53 mm** 与 **1.85 mm**；左臂 `73200003 / 73200004` 同样在 Q2 悬停直至 400 步超时。

这就是 Coelho & Solowjow 在 [WSP 论文](https://arxiv.org/abs/2611.31715) 中强调的典型“可识别卡死状态”：模型并不是没看见铃，而是进入了一个局部不动点。由此也立刻立下三条工程铁律——权重补丁**只能**在“已合爪且停滞的末段悬停（Q2 稳态去噪步）”触发，绝不能干扰 Q0 趋近、Q1 正常按压，更不能把其他任务拽偏。

## 静默单元筛选与 SwiGLU 分解门控 {#factorized-trigger}

<figure class="note-figure">
  <a href="assets/lingbot-wsp/notes/03-swiglu-factorized-trigger.svg"><img src="assets/lingbot-wsp/notes/03-swiglu-factorized-trigger.svg" width="1280" height="720" alt="第 35 层静默单元 1906 与 1648 的 SwiGLU 分解门控结构：gate_proj 区分阶段，up_proj 区分任务上下文，乘积形成软与门"></a>
  <figcaption><strong>图 3 · 第 35 层静默单元的 SwiGLU 分解门控触发。</strong> 利用 SwiGLU 天然的双支路乘法结构，把“阶段分离”写进 <code>gate_proj</code>、把“跨任务静音”写进 <code>up_proj</code>，只在目标悬停阶段同时打开。</figcaption>
</figure>

直接在权重里写入“如果悬停就下压”，首先要找两个原本**几乎不干活**的空位，避免破坏原模型已有的避障和抓取能力。我们对 Action Expert 第 35 层 MLP 的全部 2,752 个隐藏单元按探针网格（10 去噪步 × 50 动作 token）上的最大有效贡献打分：

$$
\operatorname{score}(u) = \left(\max_{\rm case} \sqrt{\operatorname{mean}_{e,t}\!\left(z_{{\rm case}, u}^{\rm orig}[e, t]^2\right)}\right) \cdot \lVert \operatorname{bf16}(W_{\rm down}[:, u]) \rVert_2.
$$

按升序挑出贡献最低的两个静默单元：**1906** 负责右臂末段修正，排除 1906 后再挑 **1648** 负责左臂末段修正。原版隐藏态离线回放中，这两个单元的标量激活 RMS 只有约 $10^{-5}$，几乎处于休眠状态。

接着看第 35 层 SwiGLU 单个单元的前向计算：给定输入隐藏态 $h \in \mathbb{R}^{768}$、门控行 $g_u = W_{\rm gate}[u, :]$ 与上投影行 $u_u = W_{\rm up}[u, :]$，该单元输出为：

$$
a = \operatorname{bf16}(h \cdot g_u), \qquad
b = \operatorname{bf16}(h \cdot u_u), \qquad
z_u(h) = \operatorname{bf16}\!\left(\operatorname{bf16}\!\left(\frac{a}{1 + e^{-a}}\right) \cdot b\right).
$$

**这里藏着整个方法最巧妙的构造——用 SwiGLU 的双支路乘法做一个“软与门（Soft AND）”。** 我们分别构造三组隐藏态样本：目标悬停稳态 $X_{\rm target}$（`Q2` 末 4 步去噪 $e \in \{6,7,8,9\}$ 均值，动作 token $t \in \{3, \dots, 14\}$）、同任务非目标样本 $X_{\rm bell\_early}$（按铃 `Q0` 趋近与 `Q1` 正常按压的全部 10 步）、以及跨任务保护样本 $X_{\rm other}$，在 CPU 上用 HiGHS 求解两个最小化 $L_\infty$ 范数的线性规划：

$$
\begin{aligned}
w_{\rm phase} &= \arg\min_{w,\,\tau} \tau \quad \text{s.t.} \quad w^\top x \ge +1\ (x \in X_{\rm target}), \quad w^\top x \le -1\ (x \in X_{\rm bell\_early}), \quad |w_j| \le \tau, \\
w_{\rm ctx} &= \arg\min_{w,\,\tau} \tau \quad \text{s.t.} \quad w^\top x \ge +1\ (x \in X_{\rm target}), \quad |w^\top x| \le 0.15\ (x \in X_{\rm other}), \quad |w_j| \le \tau.
\end{aligned}
$$

求解后统一放大 4 倍并舍入为 `bfloat16`，直接覆盖写入 $W_{\rm gate}[u, :] \leftarrow \operatorname{bf16}(4 w_{\rm phase})$ 与 $W_{\rm up}[u, :] \leftarrow \operatorname{bf16}(4 w_{\rm ctx})$。算一笔直白账就能看出两路如何各司其职：

- **遇到目标悬停态**：$a \ge +4$ 且 $b \ge +4$，代入得 $z_u \ge \operatorname{SiLU}(4) \cdot 4 \approx 15.71$（离线回放实测目标段 RMS 跃升至约 13–15），补丁全功率点亮。
- **遇到同任务趋近或正常按压**：$a \le -4 \Rightarrow \operatorname{SiLU}(-4) \approx -0.072$（越负越趋近 0），门控支路直接把输出按死。
- **遇到其他任务**：即便 $a > 0$，上下文支路把 $|b| \le 0.60$ 卡死，显著衰减跨任务误触发。

## 雅可比约束岭回归读出与零反传编译 {#jacobian-readout}

<figure class="note-figure">
  <a href="assets/lingbot-wsp/notes/04-jacobian-readout-pipeline.svg"><img src="assets/lingbot-wsp/notes/04-jacobian-readout-pipeline.svg" width="1280" height="720" alt="down_proj 雅可比约束岭回归编译管线：从同型号铃体目标垂降量到 IK 关节增量、RMSNorm 精确雅可比与双单元 4,608 个 FP32 词无重叠拼接"></a>
  <figcaption><strong>图 4 · <code>down_proj</code> 雅可比约束岭回归读出。</strong> 利用末层残差流到动作输出可解析求导的特性，在 CPU 上一次求解出毫米级定向下压列向量，全程零反向传播。</figcaption>
</figure>

门控解决了“什么时候开”，接下来 `down_proj` 的列向量 $d_u = W_{\rm down}[:, u] \in \mathbb{R}^{768}$ 决定“打开后机械手往哪动多少”。

第一步先定物理目标：在同一型号铃体的观测遥测上，右臂按同款铃体中位差值、左臂按各型号（`base0` / `base1`）分别计算正常触铃与悬停 Q2 的腕高差值 $\Delta z \in [-50,\, 0)\ \text{mm}$，再通过世界坐标逆运动学把三维垂降向量 $(0, 0, \Delta z)^\top$ 按斜坡摊到动作块后续步 $i = 1, \dots, \mathrm{used} - 1$（$\Delta q_0^{\rm want} = 0$，右臂 $\mathrm{ramp} = 12$、左臂 $\mathrm{ramp} = 8$）：

$$
\Delta q_i^{\rm want} = \operatorname{IK}_{\rm world\_xyz}\!\left(q_i,\; (0, 0, \Delta z)^\top \cdot \min\!\left(\frac{i}{\mathrm{ramp}},\, 1\right)\right) - q_i.
$$

第二步沿前向链路写出**精确线性灵敏度矩阵**。当单元激活从 $z^{\rm orig}$ 变为 $z^{\rm new}$、列向量从 $d_u^{\rm orig}$ 改为 $d$ 时，第 35 层输出产生残差扰动 $\Delta r = z^{\rm new} d - z^{\rm orig} d_u^{\rm orig}$。把末层 `RMSNorm` 对 $r_{e,t}$ 一阶展开，再乘以有效动作读出权 $w = W_{\rm out}[\text{ACTIVE}, :] \odot \gamma \in \mathbb{R}^{14 \times 768}$、10 步 Euler 步长 $\Delta t$ 以及反归一化尺度 $\operatorname{diag}(s)$，就得到从隐藏空间直接到 14 维关节角增量的解析映射（其中 $\operatorname{rms}_{e,t} = \sqrt{\frac{1}{768}\sum_{h=1}^{768} r_{e,t,h}^2 + \epsilon}$）：

$$
M_t(z) = \Delta t \cdot \operatorname{diag}(s) \sum_{e=0}^{9} z_{e,t} \left( \frac{w}{\operatorname{rms}_{e,t}} - \frac{(w\, r_{e,t})\, r_{e,t}^\top}{768\,\operatorname{rms}_{e,t}^3} \right) \in \mathbb{R}^{14 \times 768}.
$$

第三步左乘局部末端雅可比 $G_t$（将关节角误差统一换算成毫米级位置、姿态与夹爪尺度），在扣除原单元残余贡献 $M_t(z^{\rm orig}) d_u^{\rm orig}$ 后按各查询实际执行步数 $\mathrm{used}$ 归一化并求解**范数受限岭回归**：

$$
\min_{d \in \mathbb{R}^{768}} \sum_{{\rm case},\, t} \frac{w_{\rm case}}{\rm used} \left\lVert G_t M_t(z^{\rm new}) d - G_t\!\left(\Delta q_t^{\rm want} + M_t(z^{\rm orig}) d_u^{\rm orig}\right) \right\rVert_2^2 + \lambda \lVert d \rVert_2^2 \qquad \text{s.t.}\quad \lVert d \rVert_2 \le \operatorname{median}_{k} \lVert W_{\rm down}^{\rm orig}[:, k] \rVert_2.
$$

其中 $\lambda = 10^{-6}\lambda_{\max}(A^\top A)$，范数上限取第 35 层原 `down_proj` 所有列范数的中位数并通过对偶二分严格卡死，最后舍入为 `bfloat16`。

离线隐藏态固定回放立刻检验了这套编译器的精度：在保持原版隐藏态不变时，双侧合并补丁在 4 个按铃悬停 Q2 样本上产生 **−10.50 至 −11.30 mm** 的有效腕部下压，在全部 8 个 `click_bell` Q0 趋近样本和 `open_laptop` Q2 样本上为 **0.0000 mm**，在 4 个正常按压 Q1 样本上仅 **+0.015 至 +0.066 mm**。从冻结 `.npz` 差分直接核验的张量支撑如下：

- **右臂单侧（`bell_right_only`，单元 1906）**：改动 2,304 个 FP32 词（$768 \times 3$，实际变化 2,303 个 BF16 词），$\lVert \Delta W \rVert_2 = 1059.5461$。
- **左臂单侧（`bell_left_only`，单元 1648）**：改动 2,304 个 FP32 词（实际变化 2,303 个 BF16 词），$\lVert \Delta W \rVert_2 = 1258.0362$。
- **双侧合并（`bell_bilateral`）**：两路严格**零地址重叠**的不交并集，总计 **4,608 个 FP32 词**（4,606 个 BF16 变化词），$\lVert \Delta W \rVert_2 = \sqrt{1059.5461^2 + 1258.0362^2} = 1644.7775$，全程 CPU 生成可回滚 XOR 差分、Colab GPU 跑官方 BF16 推理，未使用任何反向传播或 LoRA。

## 540 局因果对照、负结果与串扰边界 {#controls-boundary}

<figure class="note-figure">
  <a href="assets/lingbot-wsp/notes/05-causal-controls-and-interference.svg"><img src="assets/lingbot-wsp/notes/05-causal-controls-and-interference.svg" width="1280" height="720" alt="共同 40 场景八组因果对照成功率柱状图，以及存储地址冲突与零地址重叠功能串扰的工程边界对比"></a>
  <figcaption><strong>图 5 · 540 局因果对照与多任务串扰边界。</strong> 左图展示共同 40 场的方向、单臂与随机对照；右图区分物理权重地址碰撞与共享残差流引起的功能串扰。</figcaption>
</figure>

先在 48 对公开验证场景（33/48 → 45/48，修复 12、退步 0，精确 McNemar $p = 4.88 \times 10^{-4}$）确认机制有效后，我们彻底冻结权重、独立测试场景与对照组分配，执行 **540 局正式留出评测**（主评测 150 对 × 2 + 共同 40 场 × 6 组对照）。所有配对不仅核对场景指纹、实际种子、指令和首帧，还逐字节匹配 `bfloat16` 初始高斯噪声（主评测核对 351 次共同前缀查询，八组全共有 82 次）。

1. **150 个独立配对场景主结果**：原版 120/150（80.0%）提升至双侧编辑 144/150（96.0%），净增 **+16.0 个百分点**（保守精确配对 95% 区间 +6.58 至 +23.87 个百分点，双侧精确 McNemar $p = 1.19 \times 10^{-7}$）；**修复 24/30 局原版失败、退步 0/120 局**。按臂拆解，右臂 54/73 → 73/73（19/19 全修），左臂 66/77 → 71/77（修复 5/11，剩余 6 局未接触失败全部在左臂）。
2. **接触与运动学闭环证据**：在进入 Q1 且共享输入与初噪的 51 个接触前可比场景中，编辑后有效腕部相对铃顶的高度变化中位数为 **−1.16 mm**（FK 关节目标变化中位数 −1.53 mm）；在原本就会成功的 120 对场景中，首次接触步数的配对差中位数恰好为 **0**，说明补丁没有打乱原本正常的下压节奏。
3. **共同 40 场因果消融与随机对照**（随机组按每单元、每投影矩阵严格对齐相同 768 维支撑集与 1644.78 的 FP32 $L_2$ 范数，只打乱符号）：

| 共同 40 场实验组 | 成功 / 40 | 成功率 | 较原版（修 / 退） | 关键说明 |
| :--- | ---: | ---: | :---: | :--- |
| **双侧编辑 (`proposed`)** | **39** | **97.5%** | +9 / 0 | 右臂 5/5、左臂 4/5，八组中最高 |
| 仅右臂 (`right_only`, 1906) | 36 | 90.0% | +6 / 0 | 修右 5/5、左 1/5（比双侧少修 3 局左臂） |
| 仅左臂 (`left_only`, 1648) | 32 | 80.0% | +2 / 0 | 仅修左 2/5，无右臂改善 |
| **官方原版 (`original`)** | **30** | **75.0%** | — | 原始基准 |
| 反向读出 (`reverse_readout`) | 28 | 70.0% | +1 / −3 | 仅翻转 `down_proj` 符号，Q1 抬高 +3.00 mm |
| 随机对照 (`random_29 / 13 / 47`) | 29 / 27 / 25 | 72.5% / 67.5% / 62.5% | +3~4 / −5~8 | 同位置同范数随机扰动普遍伤及原版 |

### 负结果与真实工程边界

这一实验同样把 **WSP 的适用边界** 暴露得很透彻——正如 X、Reddit（`r/LocalLLaMA` 对 [arXiv:2611.09382](https://arxiv.org/abs/2611.09382) 的复盘）与小红书复现社区指出的那样，WSP 是针对“可识别卡死状态 + 简单物理纠偏”的定点外科补丁，**不是**无条件泛化的通用自我改进：

- **非按铃任务的负结果与局部结果**：按闹钟 V6 在两批共 12 对场景中修复 1/6（首批 1/3，`3300014` 从 400 步修到 58 步；扩展组 0/3）、保持 6/6；双瓶 V1–V3 三轮试跑（0/1、0/3、0/3）均未修复；锤击单场 0/1（触碰 X 误差反而从 +53.02 mm 略扩至 +54.85 mm）；开微波炉在 8 局开发中未采到合格低角度恢复对，按预注册门控在改权重前主动停止。
- **存储地址冲突 vs 零地址重叠的功能串扰**：多补丁审计显示，`bell_bilateral` 与早期 `hammer` / `bottle_v1` / `bottle_v2` 在单元 1906 上发生 **100% 存储碰撞**（2,304 个共享词）；更值得注意的是，`bell_bilateral`（第 35 层 MLP）与挂杯分量 `mug_only`（`action_out_proj` 列 `[96, 741]`）虽然有 **0 个共享参数地址**，但在 21 个原版固定观测回放上，`mug_only` 仍通过共享残差流和线性读出把按铃 Q1 的有效腕部推偏高达 **8.39 mm**（Q0 达 12.13 mm），而 `clock_v6` 会把按铃 Q1 非活动腕部推偏中位 30.53 mm。**参数地址不重合，不等于多任务功能不串扰。**
- **明确待测项**：4 项跨任务 64 局回归（`click_alarmclock`、`press_stapler`、`handover_mic`、`move_playingcard_away`）、独立挂杯分量四组闭环、以及多补丁联合闭环均已登记协议但尚未产出正式闭环分数，现阶段结论严格限定在 RoboTwin 2.0 仿真中的单任务按铃定向修复。

[下载五张原理图的可编辑 PowerPoint](assets/lingbot-wsp/notes/lingbot-wsp-figures.pptx)
