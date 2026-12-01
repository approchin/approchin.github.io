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

<strong>FSQ：对 latent 空间施加离散约束</strong>

## <br>

FSQ（有限标量量化）给每个潜变量设定可取的刻度。G1 H8 的 128 个坐标各用 64 级，训练时用直通估计传过取整操作。它省去了学习向量码本和查找最近码字的步骤。论文观察到普通 AE 在较长生成窗上的训练容易不稳，采用了 FSQ。扩散在连续的归一化数值向量上加噪和去噪。最终解码前，预测的 Body latent 会反归一化，再裁剪并按刻度取整。[FSQ 原论文](https://arxiv.org/abs/2309.15505) · [ARDY 的 Tokenizer 消融](https://arxiv.org/html/2607.08741#S5.SS3) · [量化与解码实现](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/autoencoder/fsq.py#L191-L254)

**Encoder与Decoder的重建损失：**这种重建损失实际上在Sonic中也有呈现 也就是说encoder进行编码 下面会紧跟着一个decoder进行解码 解码完了之后会返回来和encoder进行比较计算一个损失函数再对中间的数据进行参数更新 这种处理方式我们称之为重建损失。实际上encoder所学习出来的表达方式并无法直接被下面的网络立刻学会 这个地方是非常反直觉的一件事情 也就是说encoder最终的输出实际上只有在训练时候的decoder能够完整的理解 那为什么还会有损失函数这种东西？

==&gt; 放入decoder重建公式

原因在于在两者重建的时候 encoder在不断的重建损失下 他所学会的表达更有规律性 直观来理解一下就是encoder在经过若干次重建损失之后 他的表达更加便于后面的神经网络提取特征 后面跟的神经网络很有可能在没有经过重建损失的对照下 需要很长时间才能学习到每个位置的含义还有位之间的关系 但是经过重建之后 这个信息载体变得更加紧凑 从而更容易被下面的网络学习

### 为什么要进行 Global→Local 转换

Global Root 保留绝对位置与航向，便于模型接受路径和路点等空间约束。但对于身体动作的生成，根节点的运动速度比绝对位置更有意义。例如行走时，支撑脚需要通过相对于骨盆的反向运动抵消根节点的平移，否则就会出现脚滑。<br>因此，ARDY 在 Body Transformer 和 Motion Decoder 的条件输入中，将 Global Root 转换为 Local Root：<br><a href="https://arxiv.org/html/2607.08741#S5.T2"></a>

<span class="arithmatex">&#92;&#91;&#91;x,y,z,&#92;cos&#92;psi,&#92;sin&#92;psi&#93;&#10;&#92;rightarrow&#10;&#91;&#92;dot&#92;psi,v&#95;x,v&#95;z,y&#93;&#92;&#93;</span>

SONIC 的训练里也有用重建约束动作表示的解码头。SONIC 部署时的控制 Decoder 读取 Token 与本体状态，给出这一拍的关节目标。ARDY 的动作 Decoder 交付的是一段参考，这段参考还可以送给下游跟踪器执行。[SONIC §3.2](<https://arxiv.org/html/2511.07820#S3.SS2>)  此段删掉 完全没意义

### 为什么这个模型用四帧一格

Patch Size 决定了动作序列的压缩粒度。较小的 Patch 会增加 Transformer 的序列长度，而较大的 Patch 会在固定的 latent 容量下损失更多细粒度动作信息。<br>论文表 3 对比了 1、4、8 帧三种 Patch Size。单帧 Patch 存在训练不稳定的问题，8 帧 Patch 虽然取得了更低的 FID，但脚滑和空间约束误差均有所增加。因此，ARDY 选择四帧作为一个 Patch，在动作生成质量、空间控制精度和计算效率之间取得平衡。<a href="https://arxiv.org/html/2607.08741#S5.T3"></a>

这里的 FID 沿用 Fréchet Inception Distance 的算法(↓)。<br>这个指标起初用于图像生成，得分由真实样本和生成样本两批特征的均值与协方差决定。ARDY 的 Rigplay 实验用基于 TMR 的动作评估器提取动作特征，FID 越低表示两批动作在该特征空间里的分布越接近。“纯文本”指生成时只给文字条件。表 3 中 4 帧与 8 帧 Patch 的纯文本 FID 分别是 0.027 和 0.022。

## 3. 同一个路点怎样跨过生成窗 {#conditioning}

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

三路 Linear 各自从原始宽度投影到 1024，Token 的枚数仍由对应窗长决定。图中取 100 帧历史，所以 $H=25$。8 帧当前窗给出 $C=2$。这个调用保留 52 帧路径前视，扣掉当前的 8 帧，窗外 44 帧给出 $F=11$。如果互动界面按最远目标缩到第 20 帧，窗外就只需要 3 枚槽位，该目标仍在第三枚。图示的 Text 和 Step 给出 $25+2+11+2=40$ 枚。G1 H8 配置还加入 Initial Heading，补齐前的逻辑形状是 $B\times41\times1024$，这里的 $B$ 表示 batch size。TensorRT 会按引擎容量补齐动作轴，空槽由注意力 Mask 处理。[三路投影](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/auto_latent_twostage_denoiser.py#L76-L106) · [前缀](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/backbone.py#L279-L379) · [窗口预算](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/scripts/interactive_demo/window_budget.py#L35-L50) · [TensorRT 补齐](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/trt.py#L203-L239)

**Step $k$ 占一枚 1024 维前缀 Token。** 它表示当前计算进行到哪个噪声级。采样器设置跑 4 步或 10 步，决定会选哪些噪声级。两枚动作 Token 则对应机器人要播放的那 8 帧。[Step 嵌入](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/backbone.py#L279-L334)

G1 H8 采样时还会把文本条件、空间条件和无条件三个版本组成同一个 batch，再组合三份预测。[Classifier-free guidance 实现](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/cfg.py#L74-L149)

## 4. 一次去噪中，Root 和 Body 怎样配合 {#denoising}

<figure class="note-figure">
  <a href="assets/ardy/notes/04-two-stage-denoising-ddim.svg" aria-label="打开图 4 原图"><img src="assets/ardy/notes/04-two-stage-denoising-ddim.svg" width="1728" height="972" loading="lazy" decoding="async" alt="Root Transformer 先估计全局根动作，转换 Local Root 供 Body Transformer 使用，合成干净动作估计后用 DDIM 更新，迭代完成再解码"></a>
  <figcaption><strong>图 4</strong>　同一步里 Root 先给出干净估计，Body 在 Local Root 条件下估计姿态。DDIM 更新两枚 Token，跑完采样步后还原 8 帧。</figcaption>
</figure>

一次去噪里，两路 Transformer 都按 History、Current、Future 和前缀组织输入。Root Transformer 先读这一轮的带噪 Body 与处理过的 Root，输出干净的 Global Root 估计。预测根与已知的历史根接起来做差分，转换成 Local Root 后交给 Body Transformer。每个 Patch 的 Root 条件由 20 维换成 16 维，Body 分支的 History 和 Current 输入宽度因此变成 144 和 3436，Future 沿用 3312 维输入。Body 估计当前窗的干净姿态 latent，两路再合成 $2\times148$ 的干净动作估计 $\hat x_0$。DDIM 更新后，下一轮 Root 又会读到更新过的 Body。[论文图 3](https://arxiv.org/html/2607.08741#S3.F3) · [两路预测实现](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/auto_latent_twostage_denoiser.py#L201-L399)

我喜欢这处设计，因为全局根轨迹和身体姿态可以用不同的表示来预测，又能在去噪迭代里继续配合。训练时，Global→Local→Body 这条条件边会截断梯度。比如某一拍膝盖弯得不够，Body Transformer 需要靠自己的预测来修这个弯曲。这条条件边的梯度在 Local Root 停止，Root 仍有自己的监督信号。[条件边的实现](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/ardy/model/auto_latent_twostage_denoiser.py#L290-L335) · [训练目标](https://arxiv.org/html/2607.08741#S3.E11)

**迈得像，也可能走到别处。** 把整段根轨迹沿 $x$ 平移一米，每一步的速度、转速和关节角都可以保持，绝对位置会整体偏一米。所以在实验里，我会同时看路点误差和身体姿态。[论文表 2](https://arxiv.org/html/2607.08741#S5.T2)

### DDIM 每轮改的是同一窗动作

动作时间和扩散时间分开看。$x_k$ 里的两枚 Token 始终对应同一组 8 帧。$k$ 表示这组动作当前所处的噪声级。DDPM 和 DDIM 都可以用预测噪声或预测干净样本的参数化。ARDY 直接估计 $\hat x_0$。记累积保留系数为 $\bar\alpha_k=\prod_{\ell=1}^{k}\alpha_\ell$，前向加噪式给出干净估计与噪声方向之间的换算。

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

我更关心接缝上的这一拍。假设机器人播放到第 $i=100$ 帧时收到新指令。生成线程空闲，旧参考足以承诺接下来 $B=4$ 帧。前台继续播放 101–104，后台用截至 104 的参考历史计算新窗。结果赶上接缝时，105–112 就播新生成的 8 帧。路径前视从 105 算到 156，当前窗之后还有 44 帧目标。[论文图 5](https://arxiv.org/html/2607.08741#S4.F5) · [接缝实现](https://github.com/nv-tlabs/ardy/blob/e706e27acc88070918308a10922b8f7174d0825e/scripts/interactive_demo/generation.py#L353-L401)

25 Hz 下每帧 40 ms，4 帧给后台约 160 ms。结果晚于新首帧的播放时刻，就错过了预定接缝。旧参考还有可用后缀时可以继续播，缓冲真正耗尽时才发生欠载。可以分别记按时接缝的比例、实际欠载次数和机器人走到接缝时偏离参考的程度。这样回头看 G1 跟踪视频时，就能追到走偏究竟发生在参考生成、交付还是执行。[G1 复现与跟踪记录](../)
