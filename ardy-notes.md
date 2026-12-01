<!-- site-editor-meta {"title":"ARDY 语音/文字控制动作生成算法","subtitle":"技术笔记"} -->

说完“向前走”又补一句“左转”时，机器人可能还在执行上一段动作。ARDY 要做的是接着已有的步态，生成一段能接上、也能向新目标走的参考动作。这篇笔记用 G1 H8 走一遍这条链路。动作频率是 25 Hz，每四帧打成一个 Patch，所以一窗 8 帧，正好两枚动作 Token。

## 1. 一窗动作怎样接到下一窗 {#overview}

<figure class="note-figure">
  <a href="assets/ardy/notes/01-ardy-overview.svg" aria-label="打开图 1 原图"><img src="assets/ardy/notes/01-ardy-overview.svg" width="1728" height="972" alt="ARDY 把 History、Current、Future、Text 和 Step 输入两阶段去噪，解码后的动作可以接回历史" fetchpriority="high"></a>
  <figcaption><strong>图 1</strong>　从已有动作和新指令出发，生成下一窗显式参考。保留下来的参考可接入下一次生成的历史。</figcaption>
</figure>

ARDY 的训练分为两个阶段。Stage 1 通过 Motion Tokenizer 学习一种紧凑的动作表征，将显式的 Global Root 与压缩后的 Body latent 拼接为 Hybrid Token。Stage 2 则在这一动作空间中训练扩散模型，根据历史动作、文本指令和空间约束生成下一段动作。

ARDY 将自回归生成与扩散生成结合起来：窗口内部通过多次去噪并行生成一段动作，窗口之间通过历史条件实现自回归接续。每次生成后，保留下来的动作成为下一窗口的历史，使模型能够持续生成新的动作，而不必预先生成完整的运动序列。<a href="../"></a>

## 2. Stage 1 怎样把四帧装进一枚 Token {#tokenizer}

<figure class="note-figure">
  <a href="assets/ardy/notes/02-root-body-motion-tokenizer.svg" aria-label="打开图 2 原图"><img src="assets/ardy/notes/02-root-body-motion-tokenizer.svg" width="1728" height="972" loading="lazy" decoding="async" alt="四帧显式动作分成 Global Root 20 维和 Body latent 128 维，拼成 148 维 Token，解码时 Global Root 直通并派生 Local Root"></a>
  <figcaption><strong>图 2</strong>　四帧 Global Root 直通，Body 经过编码和量化。解码时同一枚 Hybrid Token 还原成四帧动作。</figcaption>
</figure>

### 409 维里装了什么

G1 的这套动作骨架有 34 个节点，其中包括骨盆根、29 个驱动关节和 4 个末端节点。409 是每帧 Body 的特征数。最终转成 MuJoCo 的 `qpos` 时，根位置占 3 维，根姿态四元数占 4 维，加上 29 个关节角共 36 维。[动作特征定义](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/motion_rep/reps/ardy_motionrep.py#L49-L69) · [G1 骨架](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/skeleton/definitions.py#L286-L345) · [MuJoCo 导出](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/exports/mujoco.py#L186-L204)

<table>
<thead>
<tr><th>Body 特征</th><th>每帧组成</th><th style="text-align: right">维数</th></tr>
</thead>
<tbody>
<tr><td>非根节点位置</td><td>33 个节点的三维位置，减去根的水平平移</td><td style="text-align: right">99</td></tr>
<tr><td>全局旋转</td><td>34 个节点 × 6D 旋转表示</td><td style="text-align: right">204</td></tr>
<tr><td>全局线速度</td><td>34 个节点 × 三维速度</td><td style="text-align: right">102</td></tr>
<tr><td>足部接触</td><td>左右脚各两处</td><td style="text-align: right">4</td></tr>
<tr><td><strong>合计</strong></td><td></td><td style="text-align: right"><strong>409</strong></td></tr>
</tbody>
</table>

Global Root 每帧保留 $[x,y,z,\cos\psi,\sin\psi]$ 表示根节点的位置与航向。采用正弦和余弦共同表示航向，是为了避免角度在 ±180° 附近产生数值突变，使方向变化在特征空间中保持连续。（数值突变处实际上在动作层面上来看并没有动太多，因此这种数值变化极大但是机械结构并没有动很多的情况，会让模型额外学习一种极其特殊且冗余的映射规则，给模型的学习带来较大的困难）

ARDY 将每四帧动作打包为一个 Patch，其中 Global Root 的 20 维特征直接保留，Body 的 1636(409&#42;4 = 1639) 维特征经过 Encoder 压缩为 128 维。两者拼接后得到一枚 148 维的 Hybrid Token。这样的设计既保留了根轨迹的显式可控性，也降低了身体动作的生成难度。

实际上对于patch所包含的帧数4是一个超参数 对于到底是如何选择出来的 文章做了消融实验进行了分析 最终验证Patch = 4 Frame效果较好。

### Causal Encoder 与 Causal Decoder

ARDY 的 Motion Tokenizer 采用非对称的条件自编码器架构，<span style="color: rgb(180, 35, 24)">Encoder 和 Decoder 均由使用因果注意力的 Transformer Encoder Layer 构成</span>。Encoder 将高维身体动作压缩为紧凑的 latent，Decoder 则结合 latent 与 Local Root 恢复显式身体动作。<br>

引入 Transformer 的意义在于建立不同动作片段之间的时间关联（为什么不是帧与帧之间的关系 因为这个时候数据已经被打包成了token 送入transformer架构中的最小单位是token 而不是frame 因此此处我们说建立不同<strong>动作片段</strong>(Patches)之间的时间关联）。<span style="color: rgb(180, 35, 24)">如果仅使用线性层，每个Patch将被独立编码</span>；而通过Self-Attention，当前 Patch 可以参考此前的步态、身体姿态及运动趋势。Decoder 同样能够利用历史信息(看过去的历史 因果掩码)恢复连续的身体动作，而不是孤立地重建每一段动作。<br>

这里的因果性并非来自 Transformer 本身，而是来自 Causal Attention Mask。每个 Token 只能访问自身及之前的 Token，无法读取后续 Token。所以实际上来说transformer本身是存在双向访问的能力的 之所以延伸出来很多种不同的形式类似causal/bidirectional 实际上是和attn mask有直接关系的<br>

注意，ARDY 的因果性建立在 Patch 层面，而不是严格的逐帧层面。每四帧动作在进入 Transformer 前已经沿特征维度拼接，Token 才是 Transformer 注意力计算的最小单位，因此 Patch 内部不再进行逐帧的因果区分。上文有所提及 此处详细讲解 主题思想就是token才是最小单位 且内部的frame由于经过混合编码 + 拼接 实际上已经是大揉杂了 没有办法再做成frame based形式了 只能token based<br>所以在运行的时候 内部的token生成是可以看自己这一个token和之前所生成的所有token的 但是后面看不到<br>

这种设计使 Stage 1 的动作表征适用于后续的自回归流式生成：<strong>已生成的动作可以持续作为历史条件，新的动作窗口在此基础上进行扩散生成，而不需要依赖尚未产生的未来动作。</strong><br>所以这个地方也在此说明 encoder-decoder相配合的目的并不是为了产生出一种下面网络结构非常熟悉/零成本开箱即用的那种编码形式 而是

1\.  经过transformer的因果训练使得整体生成的编码能够具备自回归流式推理的latent形式<br>2. 训练的decoder可以用于后期的自回归流式数据解码<br>3. encoder-decoder联合训练可以使得整体编码得到的数据大融合每一帧之间的关系 密度更高 下面的网络结构也更容易捕捉到这些信息与映射关系，在后期更容易和具体的动作联系起来 提升训练效果<a href="https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/autoencoder/transformer.py#L106-L141"></a>

### FSQ：对 latent 空间施加离散约束

<strong>FSQ（Finite Scalar Quantization，有限标量量化）本质上是一种对 latent 空间施加离散约束的方法</strong>。传统 VQ 通过学习向量码本，将 Encoder 输出映射到距离最近的码字；FSQ 则直接限制每个潜变量的取值范围，使其只能落在预设的有限刻度上，因此不需要学习显式码本或进行向量最近邻搜索。<br>

在 ARDY 中，128 维 Body latent 的<span style="color: rgb(180, 35, 24)">每个坐标具有 64 个量化级别</span>。量化过程不改变 latent 的维度，而是限制其取值。<br>

由于取整操作的梯度几乎处处为零(round函数)，FSQ 使用直通估计（Straight-Through Estimator，STE），在前向传播中执行真实量化(对round函数进行变形 但是本质上仍是round 唯一的改动就是使之反向梯度成为1从而能够做到保留近似梯度的作用)，而在反向传播中近似保留梯度，使 Encoder 能够继续接受重建损失的监督。<br>

<span class="arithmatex">&#92;&#91;z&#95;q=z+&#92;operatorname&#123;sg&#125;(&#92;operatorname&#123;round&#125;(z)-z)&#92;&#93;</span>

论文的消融实验表明，<span style="color: rgb(180, 35, 24)">相较普通Autoencoder，FSQ 有助于改善较长生成窗口下扩散模型的训练稳定性。需要注意的是，Stage 2 仍然在连续的数值空间中进行扩散生成，最终解码时才将预测的 Body latent 恢复到量化刻度上。</span>

### 为什么 Motion Tokenizer 需要重建损失？

Encoder 将高维动作压缩为低维 latent，但我们并不知道什么样的 latent 才能够有效表示动作。因此，ARDY 引入 Decoder，通过恢复原始身体动作来监督 Encoder 的表征学习。训练时，将重建动作与真实动作进行比较，利用重建误差同时优化 Encoder 和 Decoder，使有限维度的 latent 尽可能保留恢复原始动作所需的信息。ARDY 还额外引入脚滑损失，约束处于接触状态的足部速度。

重建损失的价值在于为表征学习提供明确的监督目标，而低维瓶颈与 FSQ 则共同限制 latent 的容量和取值方式。经过训练后，Stage 2 不再直接生成高维显式身体动作，而是在这一预先学习好的紧凑动作空间中进行扩散生成。







这种重建损失实际上在Sonic中也有呈现 也就是说encoder进行编码 下面会紧跟着一个decoder进行解码 解码完了之后会返回来和encoder进行比较计算一个损失函数再对中间的数据进行参数更新 这种处理方式我们称之为重建损失。实际上encoder所学习出来的表达方式并无法直接被下面的网络立刻学会 这个地方是非常反直觉的一件事情 也就是说encoder最终的输出实际上只有在训练时候的decoder能够完整的理解 那为什么还会有损失函数这种东西？<br>下面的公式Q是FSQ量化 D是decoder

<span class="arithmatex">&#92;&#91;z=Q(E(b))&#10;&#92;&#92;&#10;&#10;&#10;&#92;hat b=D(z,r&#95;&#123;&#92;mathrm&#123;local&#125;&#125;)&#10;&#10;&#92;&#92;&#10;&#10;&#92;mathcal L&#95;&#123;&#92;mathrm&#123;rec&#125;&#125;&#10;=&#92;operatorname&#123;Loss&#125;(&#92;hat b,b)&#92;&#93;</span>



原因在于在两者重建的时候 encoder在不断的重建损失下 他所学会的表达更有规律性 直观来理解一下就是encoder在经过若干次重建损失之后 他的表达更加便于后面的神经网络提取特征 后面跟的神经网络很有可能在没有经过重建损失的对照下 需要很长时间才能学习到每个位置的含义还有位之间的关系 但是经过重建之后 这个信息载体变得更加紧凑 从而更容易被下面的网络学习

### Global→Local：引入运动学归纳偏置

Global Root 保留根节点的绝对位置与航向，适合接受路径、路点等空间约束。但对于身体动作的生成，根节点的移动速度、转向速度和高度与关节运动之间的关联更加直接。

例如机器人向前行走时，支撑腿需要通过相对于骨盆的反向运动抵消根节点的平移，否则就会出现脚滑。因此，ARDY 在 Body Transformer 和 Motion Decoder 中，将 Global Root 转换为包含航向角速度、水平线速度及根高度的 Local Root，如下公式所示。

<span class="arithmatex">&#92;&#91;&#91;x,y,z,&#92;cos&#92;psi,&#92;sin&#92;psi&#93;&#10;&#92;rightarrow&#10;&#91;&#92;dot&#92;psi,v&#95;x,v&#95;z,y&#93;&#92;&#93;</span>

<strong>这种转换可以理解为人为引入了一种有利于学习的归纳偏置</strong>（Inductive Bias）：论文表 2 的消融实验验证了这一设计的有效性。采用 Local Root 作为 Decoder 的条件输入，可以明显减少生成动作中的脚滑现象。<span style="color: rgb(33, 107, 79)">将已知的运动学关系直接体现在数据表征中，而不是让网络自行从绝对位置序列中学习这些关系。</span><br>

### 为什么选择四帧作为一个 Patch？

Patch Size 决定了动作表征的时间粒度。较小的 Patch 能够保留更细粒度的动作信息，但会增加 Transformer 的序列长度；较大的 Patch 虽然能够减少 Token 数量，却会在固定 latent 容量下增加动作压缩难度。<a href="https://arxiv.org/html/2607.08741#S5.T3"></a>

论文表 3 对比了 1、4、8 帧三种 Patch Size。单帧 Patch 存在训练不稳定的问题，而 8 帧 Patch 虽然取得了更低的 FID，但脚滑和空间约束误差有所增加。因此，ARDY 选择四帧作为一个 Patch，在生成质量、控制精度和计算效率之间取得平衡。

这里的 FID 沿用 Fréchet Inception Distance 的算法(↓)。<br>这个指标起初用于图像生成，得分由真实样本和生成样本两批特征的均值与协方差决定。ARDY 的 Rigplay 实验用基于 TMR 的动作评估器提取动作特征，FID 越低表示两批动作在该特征空间里的分布越接近。“纯文本”指生成时只给文字条件。表 3 中 4 帧与 8 帧 Patch 的纯文本 FID 分别是 0.027 和 0.022。

## 3. 同一个路点怎样跨过生成窗 {#conditioning}

### 模型权重与生成窗口

ARDY 针对不同骨架、动作采样频率和生成窗口长度训练了多种模型权重。模型名称中的 Horizon 表示单次生成的动作帧数（current），而不是历史长度（history）或目标前视范围（current + future）。<br>

其中 Core 是包含 27 个节点的通用人体骨架，G1 和 SOMA 则分别对应宇树 G1 机器人及 SOMA 人体模型。不同 FPS 决定了动作的时间采样粒度，而生成窗口决定了模型单次能够生成多长的动作。<br>本文以 G1 H8 为例分析模型结构，其单次生成窗口为 8 帧，即两枚 Hybrid Token。

<table>
<thead>
<tr><th scope="col">列 1</th><th scope="col">列 2</th></tr>
</thead>
<tbody>
<tr><td></td><td></td></tr>
<tr><td></td><td></td></tr>
</tbody>
</table>

<figure class="note-figure">
  <a href="assets/ardy/notes/03-history-current-future.svg" aria-label="打开图 3 原图"><img src="assets/ardy/notes/03-history-current-future.svg" width="1728" height="972" loading="lazy" decoding="async" alt="History、Current、Future 原始宽度分别为 148、3440、3312，各自投影到 1024，和 Text、Step 沿 Token 轴排成序列"></a>
  <figcaption><strong>图 3</strong>　G1 H8 的 Root Transformer 输入。三路的原始含义各自保留，Linear 统一宽度后再沿 Token 轴排列。</figcaption>
</figure>

| 输入类型 | 单枚 Token 的组成 | 宽度 |
| --- | --- | ---: |
| History | 干净 Global Root 20＋干净 Body latent 128 | **148** |
| Current | 带噪 Body latent 128＋覆写后的 Global Root 20＋显式 Body Goal 1636＋全特征 Mask 1656 | **3440** |
| Future | 显式 Global Root Goal 20＋显式 Body Goal 1636＋全特征 Mask 1656 | **3312** |

假设第 1–8 帧是当前窗。若目标落点在第 20 帧，它会进入第三个 Future Patch（第 17–20 帧）。这枚 Token 里，只填对应帧的根 $x,z$ 目标，并把相应 Mask 置为有效。其余位置保持未指定。目标、Mask 和时间位置一起进入 Transformer，给眼前两枚动作 Token 提供前视信息。[约束拼接](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/auto_latent_twostage_denoiser.py#L201-L279) · [Future 槽位](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/latent_utils.py#L192-L220)

若把同一个点提前到第 5 帧，它就进入 Current 的第二枚 Token。每轮去噪前，在同一归一化尺度上，用目标值覆盖 Mask 指定的带噪 Root 分量。其余分量沿用这轮带噪值。若 $r_k$ 是带噪 Root、$g_r$ 是目标、$m_r$ 是 Mask，送给网络的是

$$
\tilde r_k=(1-m_r)\odot r_k+m_r\odot g_r.
$$

Body Goal 保留完整的显式槽位，能明确指定“第 5 帧右手的位置”。公开位置约束接口在同一帧取得 Root 的 $x,z$，把右手水平坐标写成相对根的偏移，保留手的高度，并标记这组三维位置。128 维 Body latent 共同表示四帧身体动作，很难挑出一个坐标专门给那只手。于是模型读取带噪 Body latent、显式 Body Goal 和 Mask，再估计这一窗的干净 Body。[约束坐标构造](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/motion_rep/reps/ardy_motionrep.py#L345-L379) · [Overwrite 与拼接](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/auto_latent_twostage_denoiser.py#L201-L255)

ARDY 将网络输入分为 History、Current 和 Future 三部分。History 提供已知的历史动作，Current 是本次需要生成的动作窗口，Future 则提供生成窗口之外的空间约束。Future 不参与扩散生成，而是用于引导当前动作，使模型能够提前考虑远处的运动目标。<br>

生成窗口与前视窗口相互独立。例如 G1 H8 每次只生成 8 帧动作，但可以接收未来第 52 帧的目标约束。此时 Current 包含 2 枚 Token，Future 最多包含 11 枚窗外目标 Token。如果没有指定空间约束，对应的 Goal Mask 为零，无有效约束的 Future Token 将被注意力 Mask 屏蔽。<a href="https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/backbone.py#L279-L334"></a>

三种 Token 分别通过线性层投影至 1024 维，再与文本、扩散时间步及初始航向条件拼接后送入 Transformer。扩散时间步用于指示当前噪声程度，Classifier-Free Guidance 则用于调节文本和空间条件对生成结果的影响。<br>

<span class="arithmatex">&#92;&#91;&#92;begin&#123;aligned&#125;&#10;N&#95;&#123;&#92;mathrm&#123;generation&#125;&#125;&amp;=4C&#92;&#92;&#10;N&#95;&#123;&#92;mathrm&#123;lookahead&#125;&#125;&amp;=4(C+F)&#10;&#92;end&#123;aligned&#125;&#92;&#93;</span>

## 4. 一次去噪中，Root 和 Body 怎样配合 {#denoising}

<figure class="note-figure">
  <a href="assets/ardy/notes/04-two-stage-denoising-ddim.svg" aria-label="打开图 4 原图"><img src="assets/ardy/notes/04-two-stage-denoising-ddim.svg" width="1728" height="972" loading="lazy" decoding="async" alt="Root Transformer 先估计全局根动作，转换 Local Root 供 Body Transformer 使用，合成干净动作估计后用 DDIM 更新，迭代完成再解码"></a>
  <figcaption><strong>图 4</strong>　同一步里 Root 先给出干净估计，Body 在 Local Root 条件下估计姿态。DDIM 更新两枚 Token，跑完采样步后还原 8 帧。</figcaption>
</figure>

### Root 与 Body 的交替去噪

在每一次扩散迭代中，ARDY 都会根据当前带噪状态重新构造 Current Token，并与 History、Future 及前缀条件共同送入去噪网络。<br>

Root Transformer 首先预测干净的 Global Root，再通过 Global→Local 转换，提供的local信息为Body Transformer提供根运动条件。Body Transformer在此基础上预测干净的Body latent，两者拼接为完整的干净动作估计。<br>

DDIM根据当前带噪状态与干净动作估计计算下一噪声级的状态，需要注意的是 这个地方去噪网络预测的不是噪声 而是干净动作 ddim按比例调配干净动作和噪声获得下一阶段的动作输入（如果去噪步数没有用完）。下一轮迭代重新执行 Root 约束覆盖、输入拼接及双 Transformer 预测。History 和 Future 作为条件保持不变，只有 Current 中的扩散状态随着迭代不断更新。<br>

经过 4 次或 10 次去噪后，最终生成的 Hybrid Token 由 Stage 1 的 Motion Decoder 恢复为显式动作。<a href="https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/auto_latent_twostage_denoiser.py#L201-L399"></a>

这处<span style="color: rgb(154, 103, 0)">设计非常，因为全局根轨迹和身体姿态可以用不同的表示来预测，又能在去噪迭代里继续配合。训练时，Global→Local→Body 这条条件边会截断梯度。比如某一拍膝盖弯得不够，Body Transformer 需要靠自己的预测来修这个弯曲。这条条件边的梯度在 Local Root 停止，Root 仍有自己的监督信号。</span>

### Stage 2 的训练与推理

训练阶段，ARDY 从真实动作序列中随机截取固定长度的生成窗口，以窗口之前的真实动作作为 History，并从当前窗口及后续动作中采样空间约束。当前窗口经过预训练的 Motion Tokenizer 得到真实 Hybrid Token，再随机加入不同程度的高斯噪声。

网络根据带噪动作、历史、文本、空间约束和扩散时间步预测干净的 Hybrid Token，并通过真实动作提供的监督信号更新模型参数。<br>

推理阶段不存在当前窗口的真实动作，因此模型从高斯噪声开始，通过双 Transformer 和 DDIM 反复更新当前窗口，最终生成干净动作。已经生成并保留下来的动作继续作为下一窗口的 History，实现自回归流式生成。<br>

两者的核心区别在于：训练时学习不同噪声程度下恢复真实动作的能力，推理时利用这一能力将随机噪声逐步转换为新的动作。

### 去噪器的训练目标

ARDY 使用四项损失共同训练去噪器：<br>Hybrid Loss：约束预测的 Hybrid Token 与真实 Token 一致。<br>Decoded Body Loss：约束解码后的显式身体动作与真实动作一致。<br>Goal Loss：对 Mask 标记的目标分量进行额外监督，提高空间控制精度。<br>Consistency Loss：约束直接预测的关节位置与通过关节旋转执行正向运动学（FK）得到的位置一致。

这些损失分别从<strong>潜在表征、显式动作、目标控制及运动学一致性</strong>四个层面监督模型。但运动学一致性并不等同于动力学可行性，因此 ARDY 生成的动作仍可能出现悬空、穿透或不合理的接触状态。用于真实机器人时，还需要下游物理运动跟踪控制器。

<span class="arithmatex">&#92;&#91;&#92;mathcal L=&#92;mathcal L&#95;&#123;&#92;mathrm&#123;hybrid&#125;&#125;&#10;+&#92;mathcal L&#95;&#123;&#92;mathrm&#123;dec&#125;&#125;&#10;+&#92;mathcal L&#95;&#123;&#92;mathrm&#123;goal&#125;&#125;&#10;+&#92;mathcal L&#95;&#123;&#92;mathrm&#123;consist&#125;&#125;&#92;&#93;</span>

### DDIM 数学原理





ARDY 使用四项损失共同训练去噪器：动作时间和扩散时间分开看。$x_k$ 里的两枚 Token 始终对应同一组 8 帧。$k$ 表示这组动作当前所处的噪声级。DDPM 和 DDIM 都可以用预测噪声或预测干净样本的参数化。ARDY 直接估计 $\hat x_0$。记累积保留系数为 $\bar\alpha_k=\prod_{\ell=1}^{k}\alpha_\ell$，前向加噪式给出干净估计与噪声方向之间的换算。

$$
\begin{aligned}
x_k &= \sqrt{\bar\alpha_k}\,x_0+\sqrt{1-\bar\alpha_k}\,\epsilon,\\
\hat\epsilon &= \frac{x_k-\sqrt{\bar\alpha_k}\,\hat x_0}{\sqrt{1-\bar\alpha_k}}.
\end{aligned}
$$

DDIM 可以选择较低的噪声级 $j<k$，用干净估计和噪声方向重新配比。

$$
x_j=\sqrt{\bar\alpha_j}\,\hat x_0
+\sqrt{1-\bar\alpha_j-\sigma_{k\to j}^{2}}\,\hat\epsilon
+\sigma_{k\to j}z.
$$

$$
\sigma_{k\to j}=\eta\sqrt{\frac{1-\bar\alpha_j}{1-\bar\alpha_k}}\sqrt{1-\frac{\bar\alpha_k}{\bar\alpha_j}}.
$$

ARDY 的采样取 $\eta=0$，所以 $\sigma_{k\to j}=0$，每一步的更新由当前状态和预测决定。典型 DDPM 沿相邻噪声级走。DDIM 允许跨噪声级，所以选稀一些的采样时间点，就可以少跑几轮两路 Transformer。图中的 $k-1$ 表示采样表里的下一步。扩散骨干用 Transformer 这一点可以从 DiT 理解，即把常见 U-Net 担任的预测模块换成 Transformer。ARDY 的设计重点落在动作如何表示、目标怎样进入模型，以及根和身体如何在每一步里配合。[DDPM](https://arxiv.org/abs/2006.11239) · [DDIM 式 12](https://arxiv.org/html/2010.02502#S4.E12) · [ARDY 采样实现](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/diffusion.py#L96-L133) · [DiT](https://arxiv.org/abs/2212.09748)

## 5. 新指令到了，旧动作还在播 {#replanning}

<figure class="note-figure">
  <a href="assets/ardy/notes/05-online-replanning.svg" aria-label="打开图 5 原图"><img src="assets/ardy/notes/05-online-replanning.svg" width="1728" height="972" loading="lazy" decoding="async" alt="上轴标出参考动作的承诺前缀、可替换后缀和新首帧，下轴标出后台开始生成、结果就绪和缓冲时间预算"></a>
  <figcaption><strong>图 5</strong>　上面是参考播放，下面是后台生成。新参考从缓冲尾的下一帧接上。示例生成窗为 8 帧，路径前视为 52 帧。</figcaption>
</figure>

<span style="color: rgb(180, 35, 24)">较短的生成窗口例如H8(C+F = 8)能够提高模型对新指令的响应能力，但也意味着更频繁的自回归接续，使生成误差存在持续累积的风险。较长的生成窗口例如H52(C+F = 52)则有利于模型在更长时间范围内协调身体动作，提高动作的整体一致性。</span>

对于语音控制人形机器人，应该是更倾向于将生成窗口与重规划周期解耦。例如使用 G1 H52 每次生成 2.08 秒的参考动作，同时采用较短的周期进行重规划，并在新指令到达时优先触发生成任务。通过保护已经提交给控制器的动作前缀、替换尚未执行的参考后缀，可以避免机器人必须等待整个生成窗口播放结束才能响应新指令。这样利用了长窗口不容易漂移的优点 也有了短窗口容易重新规划的优点。（H8 容易漂移）<br>

在已有 G1 仿真实验中，周期性重规划结合新指令优先机制，<strong>将连续改令场景中的停止参考切换延迟从 1120 ms 降低至 240 ms</strong>。此外，针对 H52 冷启动时的足底悬空问题，采用 H8 生成初始动作，再切换至 H52 的方式，也取得了更好的闭环跟踪效果。<br>

这种方案将冷启动、长窗口动作生成和实时响应分别处理，为进一步研究语音交互中的动作连续性、指令打断与恢复提供了基础。<br><a href="https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/scripts/interactive_demo/generation.py#L353-L401"></a>

25 Hz 下每帧 40 ms，4 帧给后台约 160 ms。结果晚于新首帧的播放时刻，就错过了预定接缝。旧参考还有可用后缀时可以继续播，缓冲真正耗尽时才发生欠载。可以分别记按时接缝的比例、实际欠载次数和机器人走到接缝时偏离参考的程度。这样回头看 G1 跟踪视频时，就能追到走偏究竟发生在参考生成、交付还是执行。[G1 复现与跟踪记录](../)
