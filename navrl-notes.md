NavRL 的训练闭环从一批飞行轨迹开始。Actor 根据观测采样速度，Critic 估计从当前观测出发的长期回报。环境给出奖励和回合边界，GAE 把这些信号变成逐步优势。Actor 根据优势调整动作概率，Critic 根据回报目标修正价值估计。理解这条数据流，就能看清每个公式在训练中解决什么问题。 [NavRL 论文](https://arxiv.org/abs/2409.15634)

## 从观测到 Rollout {#setup}

<figure class="research-figure">
  <div class="table-scroll" role="region" aria-label="NavRL 总流程图，可横向滚动" tabindex="0">
    <a href="assets/navrl/navrl-ppo-architecture.svg"><img src="assets/navrl/navrl-ppo-architecture.svg" width="1160" height="1000" style="min-width:680px;display:block" alt="环境和 Actor 通过速度指令形成采样闭环，Rollout 经 GAE 分成策略与价值目标，再更新共享编码和两个输出头"></a>
  </div>
  <figcaption><span>图 1　采样与更新。</span> 上半部分记录旧策略的交互，下半部分用同一批轨迹更新模型。手机上可横向滑动，也可点图放大。</figcaption>
</figure>

设 $s_t$ 是仿真状态，$o_t$ 是策略可见的观测。NavRL 将静态距离编码为 128 维、动态障碍特征编码为 64 维，再与 8 维目标和机体状态拼接。200 维输入经过共享表征后，Actor 产生动作分布，Critic 输出一个价值。我们的稀疏观测对照使用 $36\times4$、$24\times3$ 和 $18\times2$ 三种射线网格。静态卷积特征展平后分别有 288、192 和 80 维，都再映射到 128 维。

Actor 为三个速度分量分别给出一对 Beta 分布参数。记采样动作 $\mathbf u_t\in(0,1)^3$，则联合分布与对数密度为

$$
\begin{aligned}
\pi_\theta(\mathbf u_t\mid o_t)
  &= \prod_{i=1}^{3}\mathrm{Beta}(u_{t,i};\alpha_i,\beta_i),\\
\log\pi_\theta(\mathbf u_t\mid o_t)
  &= \sum_{i=1}^{3}\log\mathrm{Beta}(u_{t,i};\alpha_i,\beta_i).
\end{aligned}
$$

训练采样用这个联合分布。固定 80 障碍的设置把每个分量映射为 $v_i=4u_i-2$ m/s，再按回合起点和目标定义的水平参考方向转换到世界系。这里的 $\pm2$ m/s 是各局部分量的界。取分布均值时，归一化动作是 $\alpha_i/(\alpha_i+\beta_i)$。

一次 Rollout 保存观测、采到的归一化动作、奖励、下一观测、回合边界，以及采样时的旧对数概率与旧价值。PPO 用这些旧值作为锚点，在本轮收集到的样本上多次更新。

### 观测和判分的接口 {#oracle}

固定 80 障碍对照使用统一的 144 射线静态裁判，供环境计算安全奖励、碰撞终止和最小间距。Base 复用自己的 144 射线，Lite 的 Actor 和 Critic 共享稀疏观测的表征。三组的实际 raycast 数为 144、216、180。这样设计以后，减少 Actor 的观测维数和减少整个仿真步的计算量就是两个需要分别量的工程问题。

## 为什么策略梯度可以用优势 {#objective}

在一个课程阶段内，设 $r_t$ 为第 $t$ 步奖励，$G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$ 为从这步开始的折扣回报。训练要提高期望折扣回报。

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}
  \left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
$$

轨迹概率由起始状态分布、Actor 的动作概率和环境转移概率相乘。固定环境规则后，对 $\theta$ 求导只留下动作概率的对数梯度。选第 $t$ 步动作时，之前的奖励已发生。对当前动作取期望，前序奖励乘上的对数梯度项为零。因此

$$
\nabla_\theta J
=\mathbb E\!\left[
  \sum_t \gamma^t G_t
  \nabla_\theta\log\pi_\theta(\mathbf u_t\mid o_t)
\right].
$$

还可以减掉只依赖观测的基线 $b(o_t)$。给定观测时，策略概率密度的积分恒为 1，因此 $\mathbb E_{\mathbf u_t\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(\mathbf u_t\mid o_t)\mid o_t]=0$。用价值函数作为基线，就把更新信号变成了「这次动作的后续回报比这个观测下的通常回报高多少」。这就是优势的作用。

## Actor 损失与概率比裁剪 {#actor}

一批数据由旧策略 $\pi_{\rm old}$ 收集。更新时，对每个样本使用同一个已采动作，分别读取旧对数密度和当前 Actor 算出的新对数密度：

$$
q_t(\theta)
=\exp\!\left(
 \log\pi_\theta(\mathbf u_t\mid o_t)
 -\log\pi_{\rm old}(\mathbf u_t\mid o_t)
 \right).
$$

$q_t>1$ 表示当前 Actor 更愿意在这个观测下选该动作。概率比修正的是给定观测下的动作密度，代理目标的观测样本仍来自旧策略。令 $\hat A_t$ 为供 Actor 使用的标准化优势，裁剪代理目标按样本取两个分支中较小的值：

$$
\begin{aligned}
q_t^{\rm clip}
  &=\operatorname{clip}(q_t,\,1-\epsilon,\,1+\epsilon),\\
S_t
  &=\min(q_t\hat A_t,\ q_t^{\rm clip}\hat A_t),\\
\mathcal L_{\rm actor}
  &=-3\,\langle S_t\rangle_B,\qquad \epsilon=0.1.
\end{aligned}
$$

$\langle\cdot\rangle_B$ 表示小批量平均。取负号是因为优化器最小化损失，PPO 想最大化 $S_t$。本项目固定 80 障碍的 Actor 项按三维动作乘 3，联合动作的对数密度已经对三维求和。

- **正优势**。$\hat A_t=2,\ q_t=1.30$ 时，两项是 2.60 和 2.20，取 2.20。继续提高这个好动作的概率，越过上界后这条样本的收益停止增加。
- **负优势**。$\hat A_t=-2,\ q_t=0.70$ 时，两项是 −1.40 和 −1.80，取 −1.80。降低这个坏动作的概率，越过下界后这条样本的收益停止增加。若同一个坏动作的概率反而涨到 1.30，目标取 −2.60，仍然惩罚这个方向。

裁剪控制的是该样本在损失里的更新动力。同一组参数还能通过其他样本影响它的概率比。熵项单独写成 $\mathcal L_H=-10^{-3}\langle\mathcal H(\pi_\theta)\rangle_B$，最小化这个负熵项会奖励分布保留探索空间。 [PPO 论文](https://arxiv.org/abs/1707.06347)

## GAE 怎样把延迟奖励传回去 {#gae}

先用采样时的 Critic，在原回报尺度上计算一步 TD 残差 $\delta_t=r_t+\gamma V_{\rm old}(o_{t+1})-V_{\rm old}(o_t)$。先看一段连续且未跨回合的轨迹。把连续 $k$ 个残差按折扣相加，中间的价值项会抵消：

$$
\begin{aligned}
A_t^{(k)}
 &=\sum_{j=0}^{k-1}\gamma^j\delta_{t+j}\\
 &=\sum_{j=0}^{k-1}\gamma^j r_{t+j}
     +\gamma^k V_{\rm old}(o_{t+k})-V_{\rm old}(o_t).
\end{aligned}
$$

GAE 对这些不同步长的优势做指数加权。在长度为 $K$ 的片段里，前 $K-1$ 项的权重为 $(1-\lambda)\lambda^{k-1}$，最后一项权重为 $\lambda^{K-1}$。展开每个 $A_t^{(k)}$，同一个 $\delta_{t+j}$ 在所有 $k\ge j+1$ 的项中出现，加总后的权重为 $(\gamma\lambda)^j$：

$$
A_t^{\rm GAE}
 =\sum_{j=0}^{K-1}(\gamma\lambda)^j\delta_{t+j}.
$$

$\gamma$ 决定奖励随时间折扣，$\lambda$ 决定多远的 TD 误差参与估计。$\lambda=0$ 只用一步残差。$\lambda=1$ 把整个片段的奖励和末端价值用于估计。固定 80 设置采用 $\gamma=0.99$、$\lambda=0.95$。 [GAE 论文](https://arxiv.org/abs/1506.02438)

### 回合结束与采样结束 {#migration}

<figure class="research-figure">
  <div class="table-scroll" role="region" aria-label="GAE 边界图，可横向滚动" tabindex="0">
    <a href="assets/navrl/navrl-gae-boundaries.svg"><img src="assets/navrl/navrl-gae-boundaries.svg" width="1160" height="1000" loading="lazy" style="min-width:680px;display:block" alt="自然终止停止价值自举与优势递推，时限截断保留重置前的价值而停止跨回合递推，采样窗口结束仍可用下一状态价值"></a>
  </div>
  <figcaption><span>图 2　Isaac Lab 修正版的 GAE 边界。</span> 当前残差是否接末状态价值，与是否接下一步优势，是两个独立问题。</figcaption>
</figure>

在 Isaac Lab 修正版中，$d_t$ 表示真实终止，$z_t$ 表示时限截断。令 $b_t=1-d_t$ 控制价值自举，$c_t=(1-d_t)(1-z_t)$ 控制 GAE 递推。$\tilde o_{t+1}$ 指本回合重置前的下一观测：

$$
\begin{aligned}
\delta_t
  &= r_t+\gamma b_t V_{\rm old}(\tilde o_{t+1})
      -V_{\rm old}(o_t),\\
A_t^{\rm GAE}
  &=\delta_t+\gamma\lambda c_t A_{t+1}^{\rm GAE}.
\end{aligned}
$$

| 边界 | 当前 TD 残差 | 优势怎么向前传 |
| --- | --- | --- |
| 自然终止，如碰撞或越界 | $b_t=0$，末状态价值为零贡献 | $c_t=0$，递推在回合结束处停止 |
| 到时限且未真实终止 | $b_t=1$，使用重置前末观测的价值 | $c_t=0$，下一回合独立算优势 |
| 本批采样结束，回合仍在继续 | 用同一回合下一观测的价值自举 | 本批倒序计算的边界初值为 $A_T=0$ |

固定 80 的早期训练对这两步都使用真实终止掩码。迁移时将时限重置加到递推掩码里，保留本回合的末值，同时切开下一回合的奖励传递。这个边界可用固定张量直接测试。 [迁移验证](../#migration)

## Critic 损失与两种归一化 {#critic}

计算 GAE 时，旧价值先反归一化，让 $V_{\rm old}$ 与奖励处于同一回报尺度。原始优势加回旧价值，得到 Critic 要回归的 $\lambda$ 回报。Actor 走另一条支路，用整批 Rollout 的优势均值和标准差做标准化：

$$
\begin{aligned}
G_t^\lambda &= V_{\rm old}(o_t)+A_t^{\rm GAE},\\
\hat A_t &= \frac{A_t^{\rm GAE}-\mu_A}{\max(\sigma_A,10^{-7})}.
\end{aligned}
$$

$\hat A_t$ 用于 Actor，$G_t^\lambda$ 用于价值目标。Critic 先用回报更新 ValueNorm 的统计量，把 $G_t^\lambda$ 归一化成标签 $y_t$，再在归一化输出坐标里做回归。设新旧归一化价值预测为 $v_t$ 和 $v_t^{\rm old}$，先围绕旧预测裁剪：

$$
v_t^{\rm clip}=v_t^{\rm old}
+\operatorname{clip}(v_t-v_t^{\rm old},-0.1,0.1).
$$

预测误差 $e=v-y$ 用 Huber 损失计量。误差小时保留二次曲率，误差超过阈值后按绝对误差线性增长。NavRL 这一设置用 $\kappa=10$：

$$
h_\kappa(e)=
\begin{cases}
 \tfrac12e^2, & |e|\le\kappa,\\
 \kappa(|e|-\tfrac12\kappa), & |e|>\kappa .
\end{cases}
$$

原预测和裁剪预测各自取小批量平均，再取两个标量中较大的损失：

$$
\begin{aligned}
L_{\rm raw} &= \langle h_{10}(v_t-y_t)\rangle_B,\\
L_{\rm clip} &= \langle h_{10}(v_t^{\rm clip}-y_t)\rangle_B,\\
\mathcal L_{\rm critic} &= \max(L_{\rm raw},L_{\rm clip}).
\end{aligned}
$$

举两个归一化样本，旧预测为 $(0,0)$，目标为 $(1,0)$，新预测为 $(0.8,0.6)$。裁剪预测是 $(0.1,0.1)$。原预测两项损失是 $0.020,0.180$，裁剪预测两项是 $0.405,0.005$。两组平均损失为 $0.100$ 和 $0.205$，所以 Critic 损失取 $0.205$。如果先逐样本比较再平均，会得到 $0.2925$。聚合顺序影响同一个小批量到底在优化哪一支。

最终优化目标是 $\mathcal L_{\rm actor}+\mathcal L_{\rm critic}+\mathcal L_H$。两头的损失共同训练共享编码。固定 80 设置一次从 1,024 个环境各收集 32 步，得到 32,768 条转移。每批做 4 轮更新，每轮分成 16 个小批量。该批的采样动作、旧概率、旧价值、优势和价值目标在这 4 轮里固定，新版策略随后收集下一批轨迹。

## 课程学习怎样接入闭环 {#curriculum}

<figure class="research-figure">
  <div class="table-scroll" role="region" aria-label="课程学习与选权流程图，可横向滚动" tabindex="0">
    <a href="assets/navrl/navrl-curriculum.svg"><img src="assets/navrl/navrl-curriculum.svg" width="1160" height="1000" loading="lazy" style="min-width:680px;display:block" alt="80、100、120 三阶段按最终权重接续，阶段候选另经验证选权，锁定权重后进入未见地图的独立测试"></a>
  </div>
  <figcaption><span>图 3　课程训练与验证选权。</span> 蓝色横箭头表示阶段承接，绿色支路表示候选进入验证。两个流程作用不同。</figcaption>
</figure>

课程通过动态障碍数量改变采样环境的分布。设 $p_d(e)$ 为密度 $d$ 下的环境分布。第 $d$ 阶段在 $e\sim p_d(e)$ 上收集轨迹，执行该阶段的 PPO 更新。Actor、Critic 和 GAE 的损失与优势定义在各阶段沿用同一套形式。课程的作用来自策略实际经历了哪些场景。

| 动态障碍数 | 阶段预算 | 对齐后的环境帧数 |
| ---: | ---: | ---: |
| 80 | 5,000 万 | 50,003,968 |
| 100 | 2.5 亿 | 250,019,840 |
| 120 | 1.5 亿 | 150,011,904 |

从每种射线配置各自的固定 80 已训权重出发，三段按预算推进。预算向上对齐到 32,768 帧的采样批次。下一阶段载入上一阶段的最终策略状态与 ValueNorm，重新建立三个 Adam 优化器。这个过程保留了上一阶段学到的表征和价值尺度，并在新密度下重新采样。

阶段承接和最终选权是两个决策。阶段接续用前一段的末次权重。候选包括固定 80 的起始权重和 100、120 阶段的存档。最终选权在同一套验证场景里逐个重载候选，先看 80、100、120 三个密度等权的成功率，再在距最优 1 个百分点以内的候选中比较碰撞与高密度表现。60 个障碍的轻场景用于诊断。最终锁定的检查点也可以来自阶段中途。锁定后，在独立的未见地图上按密度测试。录像、训练曲线和分场景成绩见实验记录。 [NavRL 实验记录](../#generalization)

[下载三张图的可编辑 PowerPoint](assets/navrl/navrl-ppo-figures.pptx)
