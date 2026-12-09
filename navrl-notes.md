<!-- site-editor-meta {"title":"NavRL 无人机避障：从射线观测到 PPO 与课程学习","subtitle":"技术笔记 · Beta 速度策略、GAE 截断边界与三阶段课程"} -->

让一架无人机在 350 个静态障碍与 80 到 120 个动态障碍之间自主穿行避障，PPO 训练的每一轮本质上都在回答两个问题：**“刚才那一拍速度指令飞得比平时好还是差？”**（优势估计 GAE）以及 **“知道好坏之后，策略能跨多大步子才不至于飞崩？”**（概率比裁剪与 ValueNorm Critic）。下面顺着一次飞行轨迹采样到参数更新的完整闭环，把每个公式和工程边界讲透；录像、12 亿帧训练曲线与未见地图成绩另见 [NavRL 实验记录](../) 和 [NavRL 原论文](https://arxiv.org/abs/2409.15634)。

## 从观测到 Rollout {#setup}

<figure class="research-figure">
  <div class="table-scroll" role="region" aria-label="NavRL 总流程图，可横向滚动" tabindex="0">
    <a href="assets/navrl/navrl-ppo-architecture.svg"><img src="assets/navrl/navrl-ppo-architecture.svg" width="1160" height="1000" style="min-width:680px;display:block" alt="环境和 Actor 通过速度指令形成采样闭环，Rollout 经 GAE 分成策略与价值目标，再更新共享编码和两个输出头"></a>
  </div>
  <figcaption><span>图 1　采样与更新。</span> 上半部分记录旧策略的交互，下半部分用同一批轨迹更新模型。手机上可横向滑动，也可点图放大。</figcaption>
</figure>

先看无人机每一拍能看到什么。记 $s_t$ 为仿真完整状态，$o_t$ 为策略可见的局部观测。NavRL 把三路信息拼成统一的 **200 维输入**：**静态障碍射线距离编码（128 维）** + **动态障碍特征编码（64 维）** + **目标与机体状态（8 维）**，送入共享表征后分出 Actor（动作分布）和 Critic（状态价值）两个输出头。

在我们的稀疏 LiDAR 射线对照中，三组配置的区别只在静态射线网格与卷积展平维度，最终都映射到同样的 128 维静态特征：

| 策略配置 | 静态射线网格 | 卷积展平 → 静态编码 | 每步实际 raycast 数（含裁判） |
| :--- | :---: | :---: | ---: |
| **Base-144** | $36 \times 4$ | `288 → 128` | 144（复用自身射线） |
| **Lite-72** | $24 \times 3$ | `192 → 128` | 216（72 观测 + 144 裁判） |
| **Lite-36** | $18 \times 2$ | `80 → 128` | 180（36 观测 + 144 裁判） |

### 为什么用 Beta 分布而不是高斯分布发速度？

无人机速度指令有硬上限。如果用常见的高斯分布采样后再对越界动作做硬裁剪，越界概率会堆积在边界处导致密度与梯度失真；NavRL 改用天然支撑在有限区间上的 **Beta 分布**，让 Actor 直接为三维速度分量各输出一对参数 $(\alpha_i, \beta_i)$，采样归一化动作 $\mathbf{u}_t \in (0, 1)^3$，联合概率与对数密度为：

$$
\begin{aligned}
\pi_\theta(\mathbf{u}_t \mid o_t)
  &= \prod_{i=1}^{3} \mathrm{Beta}(u_{t,i};\,\alpha_i,\beta_i), \\
\log \pi_\theta(\mathbf{u}_t \mid o_t)
  &= \sum_{i=1}^{3} \log \mathrm{Beta}(u_{t,i};\,\alpha_i,\beta_i).
\end{aligned}
$$

在固定 80 障碍设置中，每个分量再线性映射到局部分量界 $v_i = 4u_i - 2\ \text{m/s}$（即 $\pm 2\ \text{m/s}$），并按回合起点到目标定义的水平参考方向旋回世界坐标系；确定性评估取分布均值时，归一化动作为 $\alpha_i / (\alpha_i + \beta_i)$。

一次 Rollout 会打包保存观测、已采归一化动作、奖励、下一观测、回合边界，以及采样当下旧策略的**旧对数概率**和**旧价值**。后面几轮 PPO 更新全部以这组旧值为锚点，确保反复复用同一批飞行数据时不会偏离太远。

### 观测和判分的接口 {#oracle}

对比 Base-144、Lite-72 和 Lite-36 时，必须把“策略看少了射线”和“裁判放松了标准”拆开。因此固定 80 障碍对照统一使用 **144 射线静态裁判** 计算安全奖励、碰撞终止和最小间距：Base-144 直接复用自己的 144 射线；Lite-72 与 Lite-36 的 Actor 和 Critic 只共享各自的稀疏射线表征，环境另跑一套 144 射线裁判（所以三组每步实际 raycast 数分别为 144、216、180）。这样一来，“减少策略观测维数”和“降低整个仿真步的射线开销”就拆成了两个可以独立量化的工程问题。

## 为什么策略梯度可以用优势 {#objective}

在单个课程阶段内，记 $r_t$ 为第 $t$ 步奖励、$\gamma \in (0, 1)$ 为折扣因子、$T$ 为回合步数，$G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$ 为从第 $t$ 步起算的未来折扣总回报。训练目标是最大化整条飞行轨迹的期望折扣回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{T-1} \gamma^t r_t\right].
$$

直觉上，一条轨迹出现的概率 = 起始状态分布 × 每一步观测映射、动作概率与状态转移概率之积。环境转移与观测规则和 $\theta$ 无关，求导时自动消掉，只留下动作的对数概率梯度；而且第 $t$ 步选速度时，前面已经发生的奖励无法改变，前序奖励乘以当前动作对数梯度的期望恒为零，因此策略梯度化简为：

$$
\nabla_\theta J = \mathbb{E}\!\left[\sum_{t=0}^{T-1} \gamma^t G_t \,\nabla_\theta \log \pi_\theta(\mathbf{u}_t \mid o_t)\right].
$$

如果直接拿 $G_t$ 更新，只要第 $t$ 步之后的后续回报是正的，哪怕这一拍速度其实低于该局面的通常水准、甚至略微走偏，也会被当成“还不错”去放大，方差极大。由于给定观测时动作概率密度积分恒为 $1$，有 $\mathbb{E}_{\mathbf{u}_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(\mathbf{u}_t \mid o_t) \mid o_t] = 0$；因动作仅由 $o_t$ 采样，从 $G_t$ 中减去任意只依赖当前观测的基线 $b(o_t)$ 时，$\mathbb{E}[b(o_t)\nabla_\theta \log \pi_\theta(\mathbf{u}_t \mid o_t)] = 0$，**不会对上述策略梯度引入偏差**。用价值函数 $V(o_t)$ 当基线后，更新信号立刻变成一句大白话：**“这一拍速度带来的后续回报，比这个局面下的通常水平高出还是低了多少？”**——这就是优势（Advantage）的核心作用。

## Actor 损失与概率比裁剪 {#actor}

Rollout 由旧策略 $\pi_{\rm old}$ 采集，但 PPO 会拿这同一批数据连做多轮参数更新。更新时，对每条样本的同一个已采动作，计算当前新策略与旧策略的概率比：

$$
q_t(\theta) = \exp\!\Big(\log \pi_\theta(\mathbf{u}_t \mid o_t) - \log \pi_{\rm old}(\mathbf{u}_t \mid o_t)\Big).
$$

$q_t > 1$ 代表新策略比旧策略更愿意在这个观测下选该动作（注意：概率比修正的是给定观测下的动作密度，观测样本本身仍来自旧策略）。为了防止新策略对着某批旧样本一步改过头，PPO 用标准化优势 $\hat{A}_t$ 与裁剪区间 $[1 - \epsilon,\, 1 + \epsilon]$（本项目 $\epsilon = 0.1$）构造代理目标，逐样本取未裁剪与裁剪两支的较小值：

$$
\begin{aligned}
q_t^{\rm clip} &= \operatorname{clip}(q_t,\, 1 - \epsilon,\, 1 + \epsilon), \\
S_t &= \min(q_t \hat{A}_t,\ q_t^{\rm clip} \hat{A}_t), \\
\mathcal{L}_{\rm actor} &= -3\,\langle S_t \rangle_B, \qquad \epsilon = 0.1.
\end{aligned}
$$

其中 $\langle \cdot \rangle_B$ 表示小批量平均；加负号是因为优化器最小化损失、PPO 想最大化 $S_t$；固定 80 障碍实现中 Actor 项按三维动作乘了系数 $3$（联合动作的对数密度已对三维求和）。

**用三组数字直接看懂 `min` 怎样当“单向刹车”**（$\epsilon = 0.1$，裁剪区间 $[0.9, 1.1]$）：

| 场景 | $\hat{A}_t$ | $q_t$ | $q_t\hat{A}_t$ | $q_t^{\rm clip}\hat{A}_t$ | `min` 结果与梯度 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 好动作改过头 | $+2$ | 1.30 | 2.60 | 2.20 | 2.20（梯度归零） |
| 坏动作降过头 | $-2$ | 0.70 | -1.40 | -1.80 | -1.80（梯度归零） |
| 坏动作反而涨了 | $-2$ | 1.30 | -2.60 | -2.20 | **-2.60（继续拉回）** |

裁剪锁住的是“单条样本本身在损失里的推力”（同一组参数仍可能受批内其他样本影响而改变 $q_t$）。此外，熵正则单独写成 $\mathcal{L}_H = -10^{-3}\langle \mathcal{H}(\pi_\theta) \rangle_B$，最小化负熵会鼓励 Beta 分布保留适度探索宽度 [PPO 论文](https://arxiv.org/abs/1707.06347)。

## GAE 怎样把延迟奖励传回去 {#gae}

无人机在 $t$ 步发出的一拍速度指令，可能要飞过三五个障碍后才会带来“顺利穿行”或“撞墙终止”的结果。若只用采样时旧 Critic 在原回报尺度给出的单步 TD 残差 $\delta_t = r_t + \gamma V_{\rm old}(o_{t+1}) - V_{\rm old}(o_t)$，方差小但强依赖 Critic 估值准不准；若把后面所有真实奖励一路加到回合结束（蒙特卡洛），偏差小但方差过大、训练极不稳定。

先把目光限定在**同一回合内连续未中断的轨迹**上。把连续 $k$ 步的 TD 残差按折扣相加，中间所有的旧价值项会首尾相消：

$$
\begin{aligned}
A_t^{(k)}
  &= \sum_{j=0}^{k-1} \gamma^j \delta_{t+j} \\
  &= \sum_{j=0}^{k-1} \gamma^j r_{t+j} + \gamma^k V_{\rm old}(o_{t+k}) - V_{\rm old}(o_t).
\end{aligned}
$$

**广义优势估计（GAE）**的做法，是对不同步长的 $A_t^{(k)}$ 做指数加权平均：从第 $t$ 步起、长度为 $K$ 的同回合片段里，前 $K-1$ 项权重为 $(1-\lambda)\lambda^{k-1}$，最后一项权重为 $\lambda^{K-1}$。把每个 $A_t^{(k)}$ 展开后，同一个 $\delta_{t+j}$ 会出现在所有 $k \ge j+1$ 的项里，合并权重恰好是 $(\gamma\lambda)^j$：

$$
A_t^{\rm GAE} = \sum_{j=0}^{K-1} (\gamma\lambda)^j \delta_{t+j}.
$$

这里的两个折扣各有分工：$\gamma$ 决定未来奖励按时间衰减多快，$\lambda$ 决定回看多远的 TD 误差来折中偏差与方差——$\lambda = 0$ 退化成纯一步 TD，$\lambda = 1$ 则把整段折扣奖励加末端折现价值并减去 $V_{\rm old}(o_t)$ 全部纳入。固定 80 障碍设置取 $\gamma = 0.99$、$\lambda = 0.95$ [GAE 论文](https://arxiv.org/abs/1506.02438)。

### 回合结束与采样结束 {#migration}

<figure class="research-figure">
  <div class="table-scroll" role="region" aria-label="GAE 边界图，可横向滚动" tabindex="0">
    <a href="assets/navrl/navrl-gae-boundaries.svg"><img src="assets/navrl/navrl-gae-boundaries.svg" width="1160" height="1000" loading="lazy" style="min-width:680px;display:block" alt="自然终止停止价值自举与优势递推，时限截断保留重置前的价值而停止跨回合递推，采样窗口结束仍可用下一状态价值"></a>
  </div>
  <figcaption><span>图 2　Isaac Lab 修正版的 GAE 边界。</span> 当前残差是否接末状态价值，与是否接下一步优势，是两个独立问题。</figcaption>
</figure>

把上面的展开式写到仿真代码里，最容易踩的坑在**边界掩码**。一次 32 步的 Rollout 里可能穿插回合重置，记 $d_t \in \{0, 1\}$ 为真实终止标记、$z_t \in \{0, 1\}$ 为超时截断标记，必须把两件事拆成两个独立开关：

- **是否做价值自举（$b_t = 1 - d_t$）**：只有碰撞、越界这类真实终止（$d_t = 1$）才把末状态未来价值清零；单纯到步数上限被截断（$z_t = 1, d_t = 0$）时，无人机本来还能继续飞，必须保留本回合重置前末观测 $\tilde{o}_{t+1}$ 的估值 $V_{\rm old}(\tilde{o}_{t+1})$（未重置时 $\tilde{o}_{t+1} = o_{t+1}$）。
- **是否把下一步优势传回来（$c_t = (1 - d_t)(1 - z_t)$）**：不管是真实终止还是超时截断，下一拍已经进入**全新回合**，绝不能把下一局的奖励沿着递推倒灌回上一局末步。

写成 Isaac Lab 修正版的递推公式就是：

$$
\begin{aligned}
\delta_t
  &= r_t + \gamma b_t V_{\rm old}(\tilde{o}_{t+1}) - V_{\rm old}(o_t), \\
A_t^{\rm GAE}
  &= \delta_t + \gamma\lambda c_t A_{t+1}^{\rm GAE}.
\end{aligned}
$$

| 边界类型 | 当前 TD 残差 $\delta_t$ | 优势倒序递推 $A_t^{\rm GAE}$ |
| :--- | :--- | :--- |
| 自然终止（碰撞 / 越界） | $b_t = 0$，末状态价值归零 | $c_t = 0$，递推在此切断 |
| 超时截断（未碰撞） | $b_t = 1$，用重置前 $\tilde{o}_{t+1}$ 自举 | $c_t = 0$，切断跨回合泄漏 |
| 本批采样结束（回合继续） | 用同回合下一观测自举 | 倒序初值设 $A_T = 0$（窗口末 $T = 32$） |

早期固定 80 训练把 $b_t$ 和 $c_t$ 都绑定在真实终止掩码 $d_t$ 上，导致超时重置处发生了跨回合泄漏。在迁移到 Isaac Sim 5.1 与 Isaac Lab 2.3.2 时的固定张量回归测试中，把下一回合第一笔奖励依次改成 0、100、200，旧实现算出的上一回合末步 GAE 会漂移到 4.95、99、193.05；把 $(1 - z_t)$ 加入 $c_t$ 后，三次结果稳定保持为 4.95 [迁移验证](../#migration)。

## Critic 损失与两种归一化 {#critic}

奖励的绝对量级会随训练阶段和障碍密度波动，直接拿原始回报回归很容易让 Critic 梯度失衡。NavRL 的处理方式是**先在原回报尺度算 GAE，再分两条支路做不同归一化**：

1. 采样结束算 GAE 时，先把旧价值预测反归一化，让 $V_{\rm old}(o_t)$ 和奖励 $r_t$ 回到同一回报尺度。
2. 算出 $A_t^{\rm GAE}$ 后，一条支路加回旧价值得到 Critic 的回归目标 $\lambda$-回报 $G_t^\lambda$；另一条支路用整批 Rollout 的均值 $\mu_A$ 和标准差 $\sigma_A$ 把优势标准化成 $\hat{A}_t$，专供 Actor 使用：

$$
\begin{aligned}
G_t^\lambda &= V_{\rm old}(o_t) + A_t^{\rm GAE}, \\
\hat{A}_t &= \frac{A_t^{\rm GAE} - \mu_A}{\max(\sigma_A,\, 10^{-7})}.
\end{aligned}
$$

进入 Critic 更新前，先用这批 $G_t^\lambda$ 更新 **ValueNorm** 的滑动均值与方差，把 $G_t^\lambda$ 归一化成目标标签 $y_t$，再让 Critic 在归一化坐标里回归。记新旧归一化价值预测为 $v_t$ 与 $v_t^{\rm old}$，先围绕旧预测做幅度 $\pm 0.1$ 的裁剪：

$$
v_t^{\rm clip} = v_t^{\rm old} + \operatorname{clip}(v_t - v_t^{\rm old},\,-0.1,\,0.1).
$$

单点误差 $e = v - y$ 不用纯平方损失，而是用阈值 $\kappa = 10$ 的 **Huber 损失**——小误差处保持平滑二次曲率，遇到偶发撞墙带来的极端回报偏差时退化为线性惩罚，防止单条离群样本炸掉梯度：

$$
h_\kappa(e) =
\begin{cases}
  \tfrac{1}{2}e^2, & |e| \le \kappa, \\
  \kappa(|e| - \tfrac{1}{2}\kappa), & |e| > \kappa.
\end{cases}
$$

关键细节在于**聚合顺序**：NavRL 先对未裁剪和裁剪两条分支各自求小批量均值，再取这两个标量的较大值：

$$
\begin{aligned}
L_{\rm raw} &= \langle h_{10}(v_t - y_t) \rangle_B, \\
L_{\rm clip} &= \langle h_{10}(v_t^{\rm clip} - y_t) \rangle_B, \\
\mathcal{L}_{\rm critic} &= \max(L_{\rm raw},\, L_{\rm clip}).
\end{aligned}
$$

**用两条归一化样本看清聚合顺序的差别**：设旧预测为 $(0, 0)$，目标为 $(1, 0)$，新预测为 $(0.8, 0.6)$，则裁剪预测为 $(0.1, 0.1)$。未裁剪两项误差为 $(-0.2, 0.6)$，Huber 损失分别为 0.020 和 0.180，均值 $L_{\rm raw} = 0.100$；裁剪后两项误差为 $(-0.9, 0.1)$，损失分别为 0.405 和 0.005，均值 $L_{\rm clip} = 0.205$。**先批均值再取最大**得到 0.205；若改成逐样本先取最大再平均，结果则是 $(0.405 + 0.180)/2 = 0.2925$。顺序不同，同一个小批量实际优化的分支也会不同。

最后，共享编码与两个输出头由总损失 $\mathcal{L}_{\rm actor} + \mathcal{L}_{\rm critic} + \mathcal{L}_H$ 联合更新。在固定 80 设置中，1,024 个并行环境每次各推进 32 步，收集 32,768 条转移；整批数据做 4 轮更新，每轮切分成 16 个小批量（每个小批量 2,048 条转移）。这 4 轮里已采动作、旧对数概率、旧价值、优势和价值目标全部锁定，更新完再由新版策略采集下一批飞行轨迹。

## 课程学习怎样接入闭环 {#curriculum}

<figure class="research-figure">
  <div class="table-scroll" role="region" aria-label="课程学习与选权流程图，可横向滚动" tabindex="0">
    <a href="assets/navrl/navrl-curriculum.svg"><img src="assets/navrl/navrl-curriculum.svg" width="1160" height="1000" loading="lazy" style="min-width:680px;display:block" alt="80、100、120 三阶段按最终权重接续，阶段候选另经验证选权，锁定权重后进入未见地图的独立测试"></a>
  </div>
  <figcaption><span>图 3　课程训练与验证选权。</span> 蓝色横箭头表示阶段承接，绿色支路表示候选进入验证。两个流程作用不同。</figcaption>
</figure>

把课程学习接进 NavRL，并没有改动 PPO 的任何一项损失或 GAE 公式，改的是**采样环境分布** $p_d(e)$（动态障碍密度 $d$）。密度为 $d$ 的阶段在 $e \sim p_d(e)$ 中采样并做常规 PPO 更新，课程的作用来自让策略在训练中实际经历由浅入深的稠密穿行场景。

需要注意预算边界：这里的约 4.5 亿帧三阶段课程，是**从每种射线配置各自 12 亿帧固定 80 已训权重出发的续训**，并非从随机初始化训练。各阶段预算均向上对齐到单批 32,768 帧的整数倍：

| 动态障碍数 $d$ | 阶段名义预算 | 对齐后的环境帧数 | 对应 Rollout 批次数 |
| ---: | ---: | ---: | ---: |
| 80 | 5,000 万 | 50,003,968 | 1,526 |
| 100 | 2.5 亿 | 250,019,840 | 7,630 |
| 120 | 1.5 亿 | 150,011,904 | 4,578 |

每个阶段启动时，均载入上一阶段的**最终模型状态（策略、价值头与共享编码）与 ValueNorm 统计量**，同时**重新建立三个 Adam 优化器**——这样在新密度分布下重新采样训练时，既保留了已学到的避障表征与回报归一化尺度，也不沿用旧阶段的优化器状态。

工程上要把**阶段承接**和**最终选权**两条线分开：

- **阶段承接**：始终直接拿前一段的末次权重继续下一阶段训练。
- **最终选权**：把固定 80 起始权重以及 100、120 阶段的候选存档放到同一套验证场景里逐个重载评测；先按 80、100、120 三个密度等权平均成功率排序，再在距最优 1 个百分点以内的候选中综合比较碰撞率与高密度表现（60 障碍轻场景仅用于诊断）。最终锁定的检查点也可以来自阶段中途；锁定后再送入独立未见地图按密度评测（注意未见地图采用“无失败首次到达即结束”口径，不同于固定 80 复评里到达后继续运行、后续碰撞或越界会撤销成功的口径）。完整分场景成绩、录像与训练曲线见 [NavRL 实验记录](../#generalization)。

[下载三张图的可编辑 PowerPoint](assets/navrl/navrl-ppo-figures.pptx)
