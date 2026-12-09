<!-- site-editor-meta {"title":"StreamTalk 怎样用尾锚和流匹配续写手势","subtitle":"技术笔记 · Scott e0946（30 FPS · 60 帧滑窗）"} -->

让人形或数字人对着一段一分多钟的语音连续比划，最难的不是“前两秒像人”，而是**续写几十个窗口后，肩膀不塌、手不飘、脚不跑偏**。StreamTalk（ECCV 2026，[arXiv:2608.01643](https://arxiv.org/abs/2608.01643)）用一套 **Part-Aware 三路 DiT + Flow Matching + 尾部关键姿态锚定（SPG）** 解决这件事。

这篇笔记全程用官方 Scott 检查点 `e0946`（71,167,501 参数，`CFG = 3.0`）走完链路。动作频率是 **30 FPS**，每窗 **60 帧（2.00 s）**，相邻窗口重叠 **8 帧（0.27 s）**、净推进 **52 帧（1.73 s）**。每一帧动作由 **55 个 SMPL-X 关节的全局 6D 旋转（330 维）** 加上 **3 维根平移** 组成（共 **333 维**），配合从语音独立回归出的 **100 维面部表情**。Colab T4 实测吞吐、静音停顿测试与 EMAGE 对照结果，另见 [StreamTalk 实验页](../)。

## 1. 只接前 8 帧，动作怎样越走越偏 {#anchor-loop}

<figure class="note-figure">
  <a href="assets/streamtalk/notes/01-long-horizon-drift-and-tail-anchor.svg" aria-label="打开图 1 原图"><img src="assets/streamtalk/notes/01-long-horizon-drift-and-tail-anchor.svg" width="1280" height="720" alt="开环只接前 8 帧历史会产生累积漂移，SPG 引入尾部 1 帧检索锚点将外推改回两端有界补全" fetchpriority="high"></a>
  <figcaption><strong>图 1</strong>　开环自回归只靠前 8 帧历史外推 2 秒动作，小误差逐窗滚大；SPG 在尾 8 帧内钉入 1 帧真实训练库锚点，把无界外推改回有界补全。</figcaption>
</figure>

### 开环续写的误差滚雪球

设想 Scott 连续讲完一段 62.67 秒的独白，模型要连续交接 **35 次窗口**。如果只把上一窗的最后 8 帧（0.27 秒）喂给下一窗当作历史，每次生成都相当于只凭 0.27 秒的惯性去猜后面 2.00 秒的走向。

第一窗里肩膀哪怕只沉了 1–2 度、手腕低了一点，这 8 帧进入第二窗后就成了“合法的起点”。第二窗接着略微往下塌，第三窗再放大——没有远端路标时，自回归外推必然滑出真实动作流形，表现为越说手势越僵、幅度越缩或整体偏移。

### 用“头 8 帧 + 尾 1 锚点”把生成改回补全问题

StreamTalk 的核心做法叫 **SPG（Streaming Pose-Guided Generation）**：先按常规前 8 帧条件粗生成 60 帧，再拿着粗结果的尾 8 帧去 Scott 自己的 **95 段训练姿态库** 里找最像的 **1 帧真实姿态**，钉在当前窗的末尾作为第二道提示，然后从采样半途重新精修这 60 帧（[TestFixedExpressions_keyposes.py](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L222-L350)）。

| 机制维度 | 开环历史续写 | SPG 闭环尾锚定 |
| :--- | :--- | :--- |
| 每窗条件输入 | 仅前 8 帧历史（`0..7`） | 前 8 帧历史 + 尾 8 帧内 1 帧检索锚点 |
| 数学性质 | 单边外推，误差沿窗口累积 | 两端受控补全，每窗把姿态拉回真实流形 |
| 锚点检索来源 | 无 | 同一说话人训练姿态库（Scott 共 95 段） |
| 对根平移的作用 | 仅凭前 8 帧平移外推 | **依然仅凭前 8 帧平移外推，不锚定尾帧根位置** |

> **源码核实：SPG 只锚定局部关节姿态，不锚定全局根位置。** [FindNearest.py#L28-L38](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/FindNearest.py#L28-L38) 建库与检索时把 `global_orient` 和 `transl` 全部清零，而 [TestFixedExpressions_keyposes.py#L234-L235](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L234-L235) 始终把根平移掩码 `trans_mask[:, 8:]` 锁死为屏蔽（`True`）。换句话说，尾锚负责把“手势形态”拉回自然流形，避免跨片段借用全局坐标引发瞬移；根轨迹的长时稳定仍靠前 8 帧平移提示与跨部位融合共同维持（在 [StreamTalk 实验页](../#community) 的 62.67 s 长段对照里，StreamTalk 根部首尾位移为 `0.37 m`，EMAGE 为 `5.42 m`）。

## 2. 三路 DiT 里，双手、身体和根平移怎样分工 {#three-stream-dit}

<figure class="note-figure">
  <a href="assets/streamtalk/notes/02-three-stream-dit-architecture.svg" aria-label="打开图 2 原图"><img src="assets/streamtalk/notes/02-three-stream-dit-architecture.svg" width="1280" height="720" alt="StreamTalk 三路 Part-Aware DiT 架构图：Hands 180 维、Body 150 维、Trans 3 维并行进入 6 层 DiT 与 5 次跨部位融合" loading="lazy"></a>
  <figcaption><strong>图 2</strong>　三路 Part-Aware DiT 将 333 维动作按部位拆成 Hands、Body、Trans 三条并行通道，前 5 层后做跨部位全局融合，第 6 层独立输出整窗干净预测。</figcaption>
</figure>

### 55 个关节、全局 6D 旋转与三路拆分

说话时，双手手指在做细微的捏合与指向，身体负责重心摆动和抬头点头，根节点则在世界坐标里平移几厘米。如果把这 333 维揉进一条扁平向量，大尺度的根部位移极易淹没手指微调，而且推理时 SPG 只给**姿态**提供尾锚、不给**平移**提供尾锚，两条提示通道必须物理隔离。

因此 `DiffusionDITNetPartsFixedExpressions2PostNormInteraction2`（[Net.py#L248-L393](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L248-L393)）把单帧 333 维按 SMPL-X 关节索引（[SMPLXConfig.py#L613-L909](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/Common/SMPLXConfig.py#L613-L909)）拆成三条不对称分支：

| 分支 | 原始张量切片 | 局部分支投影 | 流内特征拼接 → 线性压缩 | 提示交叉注意力输入 |
| :--- | :--- | :--- | :--- | :--- |
| **Hands（双手）** | 30 个指关节 × 6D = `180` | `180 → 384` | `[hand(384); x_exp(384); wavlm(384)]` (`1152 → 384`) | `poses_prompt` 手部 180 维（头 8 + 尾 1） |
| **Body（身体+头面）** | 25 个关节（13 上身 + 9 下身 + 3 颌眼）× 6D = `150` | `150 → 384` | `[body(384); x_exp(384); wavlm(384)]` (`1152 → 384`) | `poses_prompt` 身体 150 维（头 8 + 尾 1） |
| **Trans（根平移）** | 根坐标 `[x, y, z]` = `3` | `3 → 384` | `[trans(384); x_exp(384)]`（**`768 → 384`，无直连 WavLM**） | `trans_prompt` 3 维（**仅头 8 帧**） |

除三路动作本身外，还有三个辅助条件在入口汇入：
- **冻结 WavLM-Large**：16 kHz 音频插值到 `60 × 1024`，再经 `hubert_prj` 映射到 `60 × 384`。
- **独立表情回归器 `SimpleSpeechModel`**（[Net.py#L81-L112](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L81-L112)）：用 4 层 Transformer Decoder（`d_model = 512`、`nhead = 4`）把 `WavLM(1024) + 说话人 ID(64)` 回归成 `60 × 100` 维表情。
- **全局上下文 `x_exp`**：将整窗带噪动作 `333` 维与表情 `100` 维拼成 `433` 维，分别投影给三条分支，让每个局部分支在进主干前先看到全身态势和面部情绪。

### 拼接位置编码与 5 次跨部位注意力融合

三路各得到 `60 × 384` 特征后，源码做了一处非常巧妙的实现（[Net.py#L361-L363](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L361-L363)）：把 `[hand; body; trans]` 沿时间轴拼成总长 **`3T = 180`** 的长序列，一次性加上一维位置编码，再切回三路。这样 `[0..59]`、`[60..119]`、`[120..179]` 三段位置编码天然把“部位身份”写进了特征里。

主干共 **6 层 `DiTBlock2PostNorm`**。每跑完第 1 到第 5 层，就插入一次 **`MultiModalFusion2`**（[Net.py#L237-L244](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L237-L244)）：把三路特征沿序列轴重新拼成 `180` 个 token（`3 × 60` 帧）做全局自注意力（`384 → 512 → 384`），让双手、身体、根平移在整窗时间尺度上互相校准；第 6 层结束后不再融合，直接送入各自的输出头拼回 `60 × 333`。

> **源码核实：论文框图常把声学特征画成三路统一输入，但 [Net.py#L340](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L340) 里 `trans_fuse` 直接省掉了 WavLM 拼接（`768 → 384` 而非 `1152 → 384`）。** 根平移主要靠 `x_exp` 和前 5 层跨部位融合间接感知语音节奏，避免声学高频细节把根位置抖乱。另外，文件里虽然定义了傅里叶 `TimeEncoding`，但实际未启用，而是用两层 MLP（[Net.py#L210-L214](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L210-L214)，`1 → 384 → 320`，含 SiLU）直接编码标量 $t$。

### Post-Norm AdaLN、稀疏提示交叉注意力与 CFG

时间步 $t$ 与 31 维 one-hot 说话人 ID 先拼成 384 维调制向量 $s_t$（[Net.py#L343-L345](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L343-L345)）：

$$
s_t = \big[\operatorname{MLP}_t(t);\;\operatorname{MLP}_{\text{id}}(\operatorname{onehot}(\text{pid}))\big] \in \mathbb{R}^{384}
$$

直观来看，去噪早期噪声很重时需要更强地依赖稀疏锚点定方向，临近收尾时则要收紧残差幅度并贴合特定说话人的肢体风格。每一层 `DiTBlock2PostNorm`（[Net.py#L117-L175](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L117-L175)）从 $s_t$ 切出 9 组零初始化 AdaLN 门控参数 $(\alpha_1,\gamma_1,\beta_1,\alpha_2,\gamma_2,\beta_2,\alpha_3,\gamma_3,\beta_3)$，按 **“提示先调制 + 交叉注意力 → 时序自注意力 → 前馈 FFN”** 的顺序推进：

$$
\tilde{p} = p + \alpha_3 \odot \operatorname{FFN}_p\!\big(\operatorname{LN}(p)\odot(1+\gamma_3)+\beta_3\big), \qquad h \leftarrow h + \operatorname{CrossAttn}(h, \tilde{p}, \tilde{p};\,\text{mask})
$$

$$
h \leftarrow \operatorname{LN}_1\!\big(h + \alpha_1 \odot \operatorname{SelfAttn}(h\odot(1+\gamma_1)+\beta_1)\big), \qquad h \leftarrow \operatorname{LN}_2\!\big(h + \alpha_2 \odot \operatorname{FFN}(h\odot(1+\gamma_2)+\beta_2)\big)
$$

推理时启用 Classifier-Free Guidance（`cfg_scale` $s = 3.0$，[Net.py#L403-L490](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L403-L490)）。注意无条件分支把语音 $w$ 置零，并将表情替换为无说话人条件分支 $e_{\varnothing}$（`pid = 0`），而稀疏提示 $p$ 始终保留，确保放大语音表现力的同时不破坏头尾锚点约束：

$$
\hat{x}_1^{\text{CFG}} = f_\theta(x_t, t, \mathbf{0}, e_{\varnothing}, p) + s\Big(f_\theta(x_t, t, w, e, p) - f_\theta(x_t, t, \mathbf{0}, e_{\varnothing}, p)\Big)
$$

## 3. 不靠硬替换，SAM 和五项损失怎样教会模型读稀疏提示 {#flow-sam-loss}

<figure class="note-figure">
  <a href="assets/streamtalk/notes/03-sam-training-and-sparse-prompt.svg" aria-label="打开图 3 原图"><img src="assets/streamtalk/notes/03-sam-training-and-sparse-prompt.svg" width="1280" height="720" alt="StreamTalk 流匹配训练、SAM 八路批切分掩码、五项源码损失与推理期非对称稀疏提示结构" loading="lazy"></a>
  <figcaption><strong>图 3</strong>　训练时直接预测整窗干净动作以施加几何与结构损失，并用 SAM 八路批切分让第 4 路掩码与 SPG 推理时的“头 8 + 尾 1”非对称布局完全对齐。</figcaption>
</figure>

### 预测干净样本 $x_1$ 的流匹配与固定噪声弦步进

经典流匹配常让网络预测速度场 $v = x_1 - x_0$，但对 55 个关节的骨骼来说，光看 $t = 0.3$ 处的速度场很难直接判断整条手臂有没有扭断、第 56 帧有没有贴近锚点。StreamTalk 直接回归**干净目标动作 $\hat{x}_1$**（[TrainFixedExpressionsTrans_backup.py#L318-L322](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TrainFixedExpressionsTrans_backup.py#L318-L322)）：

$$
x_t = (1 - t)\,x_0 + t\,x_1, \qquad x_0 \sim \mathcal{N}(0, I),\; t \sim \mathcal{U}(0, 1),\; \sigma = 0
$$

$$
\hat{x}_1 = f_\theta(x_t, t, \dots), \qquad x_{t_e} = (1 - t_e)\,x_0 + t_e\,\operatorname{Norm6D}(\hat{x}_1)
$$

这样每一步训练都能拿到完整的 60 帧骨骼，直接把运动学正演（FK）和骨骼结构损失接进反向传播。推理采样 [Net.py#L492-L512](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L492-L512) 采用的是**固定初始噪声 $x_0$ 的弦步进重插值**（每步先对预测的 6D 旋转做 Gram–Schmidt 正交归一化 `Norm6D`，再沿 $x_0 \to \operatorname{Norm6D}(\hat{x}_1)$ 推进到下一时刻 $t_e$），而非文件里未启用的 Euler 步进 `sample_method2`。

### 论文 3 项 vs 源码 5 项损失：防纯扭转与保骨架

在代码实际训练循环（[TrainFixedExpressionsTrans_backup.py#L346-L383](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TrainFixedExpressionsTrans_backup.py#L346-L383)、[losses.py#L8-L198](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/losses.py#L8-L198)）中，干净预测 $\hat{x}_1$ 同时受 5 项损失约束：

| 源码损失名 | 核心公式 / 计算对象 | 工程作用 |
| :--- | :--- | :--- |
| `mse_loss` (`PosesReconsLoss`) | $\lVert R_{\text{gt}} R_{\text{pred}}^\top - I_3 \rVert_1 + \lVert \hat{T} - T \rVert_1$ | 用旋转矩阵正交偏离替代原始 6D 向量差，直接拉齐关节朝向与根平移 |
| `geometric_loss` (`GFKWraper`) | $\mathcal{L}_{\text{H}}(\hat{V}, V) + 10\big(\mathcal{L}_{\text{H}}(\Delta \hat{V}, \Delta V) + \mathcal{L}_{\text{H}}(\Delta^2 \hat{V}, \Delta^2 V)\big)$（$\beta=0.02$） | 在 55 关节外各挂 6 个正八面体虚拟点（共 **385 点**），同时监督位置、速度、加速度，防止绕骨轴“纯扭转”在关节坐标上隐身 |
| `structure_loss` (`SimilarityStructureLoss`) | 每帧 54 条归一化父子骨向量的 $54 \times 54$ 余弦内积矩阵 $L_1$ | 保持左臂、右臂、躯干之间的相对空间结构 |
| `pose_prompt_loss` (`×0.1`) | $\arccos\!\big(\frac{\operatorname{tr}(R_{\text{pred}} R_{\text{gt}}^\top)-1}{2}\big)$（仅在可见位 `~prompt_mask`） | 显式督促模型贴紧交叉注意力里给出的可见姿态锚帧 |
| `trans_prompt_loss` (`×0.1`) | $\lVert \hat{T} - T \rVert_1$（仅在可见位 `~trans_mask`） | 锁定前 8 帧根平移起点，减少窗口接缝跳变 |

> **源码核实：名字叫 `mse_loss`，算的既不是 MSE 也不是 6D 向量差。** [losses.py#L189-L190](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/losses.py#L189-L190) 把预测 6D 旋转先转成 $3\times 3$ 旋转矩阵，再计算 $R_{\text{gt}}R_{\text{pred}}^\top$ 与单位阵 $I_3$ 的 $L_1$ 差值；同时 `GFKWraper`（[FK.py#L38-L120](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/Common/FK.py#L38-L120)）额外构造的 $55\times 6 = 330$ 个虚拟偏置点，专门抓纯轴向扭转误差（比如前臂原地拧 90° 但肘腕位置不动的情况）。

### SAM 八路批切分：提前演练推理期的非对称提示

如果训练时每次都只给前 8 帧，模型在推理时根本看不懂“第 56 帧突然冒出来 1 帧尾锚”；反过来如果只训固定位置，又会过拟合死记。StreamTalk 引入 **SAM（Stochastic Anchor Masking）**：要求批大小 $B \ge 32$ 且能被 8 整除，把每个 batch 均分成 8 份，分别施加不同的 `prompt_mask`（`False` 表示可见锚帧，`True` 表示屏蔽），同时全批 `trans_mask` 一律锁定只露前 8 帧：

| 批切片（各占 $B/8$） | 姿态可见帧（`prompt_mask = False`） | 训练对应场景 |
| :--- | :--- | :--- |
| Slice 1 / 2 | `0..7`（前 8 帧） / `0..3`（前 4 帧） | 纯历史自回归续写（对应 SPG 的 Pass 1 粗生成） |
| Slice 3 / 6 | `0..3` + `56..59` / `0..1` + `58..59` | 双端多帧插值补全 |
| **Slice 4（★ SPG 同构）** | **`0..7` + `52..59` 中随机 1 帧** | **与 SPG 推理 Pass 2 精修完全一致的“头 8 + 尾 1”布局** |
| Slice 5 / 7 | `0..3` + `56..59` 随机 1 帧 / `0..7` + `8..51` 随机 1 帧 | 增强模型对任意位置单帧关键锚点的敏感度 |
| Slice 8 | `MakeMask` 全窗随机可见 20%–50% | 通用稀疏补全正则化 |

（注：源码中更复杂的 `build_prompt_mask` 函数并未被训练主循环调用，实际生效的就是上述硬编码 8 等分批掩码。）

## 4. SPG 怎样在采样半途检索、对齐朝向并精修 {#spg-refinement}

<figure class="note-figure">
  <a href="assets/streamtalk/notes/04-spg-retrieval-and-refinement.svg" aria-label="打开图 4 原图"><img src="assets/streamtalk/notes/04-spg-retrieval-and-refinement.svg" width="1280" height="720" alt="SPG 三阶段流程图与双阶段流匹配采样轨迹：10 步粗生成缓存 t=0.5，FK L1 检索与全局朝向重对齐，从 xt_list[5] 重跑 5 步精修" loading="lazy"></a>
  <figcaption><strong>图 4</strong>　SPG 通过“10 步粗生成并缓存 t = 0.5 → FK 3D 关节检索与根朝向对齐 → 从缓存半途精修 5 步”构成 15 NFE 闭环。</figcaption>
</figure>

### Stage 1：10 步粗生成并缓存 $t = 0.5$ 中间状态

为什么不直接从语音一步选锚点？因为同一句话可以配十种截然不同的手势，必须先知道当前窗的大致走势。Stage 1 只用前 8 帧历史提示跑完 10 步流匹配（$t: 0 \to 1$），得到 60 帧粗生成结果 $\hat{x}_1^{\text{coarse}}$，同时把走到一半时的中间状态 `xt_list[5]`（$t = 0.5$）存进内存。此时手臂大方向已经成型，但细节还没锁死，正好适合稍后“改道”。

### Stage 2：FK 关节空间 L1 检索与全局根朝向重对齐

拿到粗生成的尾 8 帧（0-indexed 索引 52–59，对应第 53–60 帧）后，为什么不直接拿 6D 旋转向量做最近邻？因为旋转误差会沿运动链放大：肩关节歪 5° 会让手腕偏出近 10 厘米，而腕关节歪 5° 几乎只动指尖。

SPG 先将粗姿态与 Scott 训练姿态库（95 段动作）全部清零根平移和根朝向，经 SMPL-X 正运动学映射到 55 个 3D 关节坐标，再在尾 8 帧与全库帧之间求 3D 关节 $L_1$ 距离最小的一对 $(k^*, m^*)$（[TestFixedExpressions_keyposes.py#L283-L286](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L283-L286)）：

$$
(k^*, m^*) = \arg\min_{k \in \{52,\dots,59\},\; m \in \mathcal{D}_{\text{pid}}} \left\| \operatorname{FK}_{\text{root}=0}\!\big(\hat{x}_1^{\text{coarse}}[k]\big) - J_{\text{db}}[m] \right\|_1
$$

检索到的库姿态是“面朝正前”的规范姿态，而当前 Scott 在第 $k^*$ 帧可能正侧身 20°。因此在塞进提示之前，源码把该帧 55 个关节的全局旋转统一左乘粗生成在该帧的根朝向矩阵 $R_{\text{coarse}}[k^*, 0]$（[L294-L298](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L294-L298)）：

$$
R_{\text{aligned}}^{(j)} = R_{\text{coarse}}[k^*, 0]\,R_{\text{db}}^{(j)}[m^*], \qquad j = 0,\dots,54
$$

转回 6D 旋转后填入 `poses_prompt[:, k*]`，并把 `prompt_mask[:, k*]` 翻为 `False`（可见）；根平移提示 `trans_prompt` 与 `trans_mask` 保持不动。

### Stage 3：从 `xt_list[5]` 重新积分 5 步完成带锚精修

有了更新后的 `poses_prompt`，`sample_with_kp_bk`（[Net.py#L582-L608](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/Net.py#L582-L608)）直接加载刚才缓存的 `xt_list[5]`（$t = 0.5$），沿同一批初始噪声 $x_0$ 只重跑后 5 步（$i = 5,\dots,9$）：

$$
x_{t_{i+1}} = (1 - t_{i+1})\,x_0 + t_{i+1}\,\operatorname{Norm6D}\!\Big(f_\theta^{\text{CFG}}\big(x_{t_i}, t_i, P_{\text{prompt}}^{\text{SPG}}, T_{\text{prompt}}\big)\Big), \qquad i = 5,\dots,9
$$

整个窗口总计 `10 + 5 = 15 NFE`（配合 `CFG = 3.0` 共 30 次批前向），比从噪声重采省去四分之一算力，同时保留了前半程已建立的语音节奏骨架。

> **源码核实：论文里写的两处细节在开源推理代码中并未生效。**
> 1. **没有距离阈值 $\theta_p$ 过滤**：[L284-L294](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L284-L294) 永远硬取尾 8 帧全局最小 `argmin`，即便最近邻距离偏大也会强行锚定。这也与 [StreamTalk 实验页](../#study) 的实测相吻合：三段 Scott 录音有两段开 SPG 后接缝腕位移下降，但 `2_scott_0_2_2` 反而从 `2.86 cm` 升到 `4.51 cm`（无阈值过滤时，近邻不贴合仍会硬拉姿态）。
> 2. **尾锚是 100% 交叉注意力软引导，不是状态硬覆写**：虽然 [L307](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L307) 把检索帧写进了粗结果 `xt[:, anchor, :330]`，但 [L329](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L329) 立刻将其丢弃，传给 `sample_with_kp_bk` 的是未改动的 `xt_list[5]`。另外文件虽导入了 `cKDTree`，实际检索在 GPU 上直接用 FP16 全表广播算 $L_1$。

## 5. 60 帧滑窗、8 帧接缝与实时边界在哪里 {#streaming-window}

<figure class="note-figure">
  <a href="assets/streamtalk/notes/05-sliding-window-and-overlap-blending.svg" aria-label="打开图 5 原图"><img src="assets/streamtalk/notes/05-sliding-window-and-overlap-blending.svg" width="1280" height="720" alt="StreamTalk 16 kHz 音频分块、60 帧滑窗、52 帧步进、8 帧 50/50 接缝融合与 T4 单窗耗时边界" loading="lazy"></a>
  <figcaption><strong>图 5</strong>　以 Scott 64.097 s 录音为例，展示 2.00 s 音频切块、60 帧滑窗、8 帧 50/50 接缝均值与“高吞吐 ≠ 零延迟”的实时部署边界。</figcaption>
</figure>

### 60 帧窗、52 帧步进与首窗热启动

把一段 `64.097 s` 的 `16 kHz` Scott 音频送进推理入口（[TestFixedExpressions_keyposes.py#L58-L73](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L58-L73)），`SplitIntoOverlapedWindows` 按每块 **`2.00 s`（32,000 采样点）**、步进 **`1.733 s`（27,734 采样点）** 切分，并且设置 `keep_last = False`，把末尾不足 2 秒的零头直接截掉，最终得到 $K = 36$ 个窗口。

窗口 0 用 8 帧真实动作热启动（第 1–8 帧），产出第 1–60 帧；随后每一窗把精修后的尾 8 帧复制为下一窗的头 8 帧条件，以 52 帧（1.73 s）净步进向后推。$K$ 个窗口拼出的总帧数为：

$$
L_{\text{out}} = 60 + (K - 1) \times 52
$$

代入 $K = 36$，正好得到 $60 + 35 \times 52 = 1{,}880$ 帧（`62.67 s`），与 [StreamTalk 实验页](../#demo) 实测输出的张量尺寸 `[1880, 165]` 完全吻合。

### 8 帧重叠区的 50/50 融合与全局→局部还原

相邻窗口在重叠的 8 帧处怎样拼接？源码 [L346-L350](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L346-L350) 没有做复杂加权，而是把上一窗尾 8 帧与当前窗头 8 帧（330 维 6D 旋转、3 维根平移、100 维表情一起）直接取等权平均，再顺序拼接后续 52 帧：

$$
\tilde{M}_{k-1}[-8:] = \frac{M_{k-1}[-8:] + M_k[:8]}{2}, \qquad M_{\text{stream}} = \operatorname{concat}\!\big(\tilde{M}_0,\;\tilde{M}_1[8:],\;\dots,\;M_{K-1}[8:]\big)
$$

整段拼完后，[L358-L360](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L358-L360) 依次执行三步坐标还原：`rotation_6d_to_matrix`（Gram–Schmidt 正交化把均值后的 6D 向量拉回合法旋转群 $SO(3)$）→ `global_to_local_batch`（沿 SMPL-X 运动树把 55 个全局关节旋转还原成相对父关节的局部旋转）→ `rotation_matrix_to_axis_angle`（导出标准 `[1880, 165]` 轴角序列）。

> **源码核实：接缝处既没用线性斜坡权重，也没用球面插值 SLERP。** 窗口接缝直接采用 [L346-L348](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L346-L348) 的 50/50 等权均值（[Util.py#L456-L471](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/Common/Util.py#L456-L471) 里的 `slerp_rot6d_torch` 未被调用；而注释在 [L337](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L337) 的 `linear_blending_refinement` 则是对单个窗口内尾锚 `k*` 前后做平滑的备用函数）。因为前 8 帧本身已经由交叉注意力软约束对齐，实际工程上靠 `1/2` 直接平均再过一次 Gram–Schmidt 正交化就完成了接缝平滑。

### 吞吐大于帧率 ≠ 零延迟：2 秒前瞻窗与静音门边界

谈“流式实时”时，必须把**算力吞吐**和**算法固有延迟**分开算账：

- **算力吞吐足够快**：在单张 Colab T4 上，[StreamTalk 实验页](../#demo) 实测端到端吞吐达到 **`62.77 FPS`**（超过 30 FPS 播放帧率两倍，峰值显存 `2.54 GiB`）；按单窗拆解，WavLM 提取约 `0.076 s`，10 步粗采样约 `0.471 s`，FK+L1 检索约 `0.025 s`，加上 5 步精修，每 1.73 s 语音只需不到 0.9 s 算完。
- **算法块延迟仍是 2.00 s**：源码里的 `AudioFeatureExtractor.extract`（[L58-L73](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L58-L73)，[L212](https://github.com/Xiangyue-Zhang/StreamTalk/blob/main/Scripts/FM/TestFixedExpressions_keyposes.py#L212) 调用）默认先对整段录音提取 WavLM 特征，且三路 DiT 的非因果自注意力需要看到**完整 2.00 s 音频块**才能出这一窗。也就是说，用于实时对话数字人或机器人时，首字发出后至少存在 2 秒音频攒窗延迟。
- **静音段不会自己停手**：模型训练时没有专门的静音归零约束。在 [StreamTalk 实验页](../#study) 的 3 秒静音插段测试中，原始模型在静音期腕部速度 P95 仍高达 **`137.35 cm/s`**；而简单的“静音锁姿 + 0.4 s 恢复过渡”虽然把静音期压到 `0`，却在恢复说话瞬间把腕速拉升到 **`196.49 cm/s`**。真机或实时交互部署时，必须在推理层外加能量门控与平滑恢复轨迹。

---

*本文全部维度、掩码与公式均核对自官方仓库 [Xiangyue-Zhang/StreamTalk](https://github.com/Xiangyue-Zhang/StreamTalk)（commit `eab85b9`）；T4 吞吐复现、SPG 开关对照、静音恢复与 EMAGE 长时漂移实测见 [StreamTalk 实验页](../)。*
