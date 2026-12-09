<!-- site-editor-meta {"title":"SuperMimic-PM01 怎样用世界模型训练全身控制","subtitle":"技术笔记 · 50 Hz 想象展开、TD/GAE 与 23+1 关节目标"} -->

让众擎 PM01 跟着一段 50 Hz 的真人动作（比如 3 秒的快速锁舞或转身行走）站稳并做出同步姿态，单靠在物理引擎里反复试错采样成本很高。SuperMimic 采用 **Model-Based RL（世界模型 + 想象轨迹）** 的思路：先用真实仿真记录拟合一个可微分的“虚拟物理大脑” $F_\omega$，再让 Actor 直接在 $F_\omega$ 里向后脑补 32 步并沿梯度更新动作；离线或仿真推理时，则把世界模型和 Critic 全部卸掉，只留轻量 Actor 与当前头部参考共同生成 24 维关节目标角。`65k` 快照的 8 段回放与 200 段 MuJoCo-Warp 复测结果，另见 [SuperMimic-PM01 实验记录](../)。

## 从仿真记录到想象轨迹 {#training}

先把时间节拍对齐：策略每 **20 ms** 输出一次动作（**50 Hz**），在这 20 ms 内，底层物理仿真器会细分成 **4 个 5 ms 物理子步** 推进接触与动力学计算，防止双足落地穿透。

在每一拍交互中，参考动作给出“下一拍该摆什么姿势”，Actor 读取当前观测后发出关节指令，物理仿真执行并反馈下一状态和终止标记。经验池（Replay）不只记下 `(状态, 实际指令, 下一状态, 终止信息)`，还会把**环境参数与指令延迟状态**一并存下来——否则世界模型看到同样的指令产生不同响应时，根本分不清是动力学变了还是指令晚到了半拍。

拿到 Replay 数据后，每轮训练固定走三步：先拟合世界模型、再用想象轨迹更新 Actor、最后用同一批轨迹更新 Critic。

<figure class="research-figure">
  <figcaption><span>训练循环</span><a href="assets/figures/training-loop.png" target="_blank" rel="noopener">查看训练图原尺寸</a></figcaption>
  <a href="assets/figures/training-loop.png" target="_blank" rel="noopener" aria-label="打开训练循环原图"><img src="assets/figures/training-loop.png" width="1600" height="900" alt="仿真转移进入 Replay；Replay 提供连续窗口来拟合世界模型，再提供起点在世界模型中展开想象、更新 Actor 和 Critic。" loading="lazy"></a>
</figure>

### 第一步：用 8 步连续展开教世界模型 $F_\omega$ 不滚雪球

如果世界模型只学“看真实状态猜下一步”，单步误差往往很漂亮，但一旦连着往后推演几十步，第 1 步的微小偏差喂回第 2 步就会迅速滚雪球，把机器人推演到奇怪的姿态。

因此每次从 Replay 抽 **连续 8 步** 的窗口：只用第 0 步的真实状态起跑，之后每一步都拿**上一步自己的预测状态**继续往下推，同时沿用记录下来的真实动作、环境参数和延迟状态。这样 $F_\omega$ 被迫同时学好“单步准”和“连推多步不发散”。

记 $e_{bj}$ 为第 $b$ 个窗口、第 $j$ 步经尺度归一化后的 **60 维局部状态误差**。因为不同物理量的量纲差别很大（例如位置与角速度），原始误差会先逐维除以带下限的尺度（加下限避免几乎静止的维度除零放大）。再用有效标记 $m_{bj}$ 剔除跨回合的无效转移，对每步 60 维均方误差求和后在 $B$ 个窗口上取平均：

$$
\mathcal{L}_F = \frac{1}{60B}\sum_{b,j} m_{bj}\,\lVert e_{bj} \rVert_2^2 .
$$

### 第二步：在想象世界里推演 $H = 32$ 步，直接对 Actor 求导

世界模型够准之后，更新 Actor 就不用反复跑耗时的物理仿真了。每次从 Replay 抽一个真实起点，让 Actor 根据观测选动作、送进 $F_\omega$ 预测下一拍状态、再拼出下一拍观测，连续向前推演至多 **$H = 32$ 步**（相当于向前“脑补” 0.64 秒的未来动作）。

每一步都按同一套跟踪规则算出奖励 $\hat{r}_{t+1}$ 和软终止风险 $d_t$，第 32 步末端则交给 Critic 估计更远未来的剩余价值 $V_\psi(x_H)$。这里用**存活权重 $c_t$** 防止策略在想象摔倒后靠后续步“刷假奖励”：

- 初始 $c_0 = 1$，每走一步按 $c_{t+1} = c_t(1 - d_t)$ 累乘衰减。
- 直观理解：假如想象到第 $t = 10$ 步时机器人已经濒临摔倒（$d_{10}$ 接近 1），那么 $c_{11}$ 及之后的权重就会迅速压到 0，把摔倒之后的假奖励和末端价值一起清零；同理，当参考动作播到片尾时，最后一个有效步正常拿奖，此后的未来价值权重也归零。

记 $\gamma$ 为时间折扣因子，$m_t$ 为未越过参考片尾的有效标记，$x_H$ 为第 $H$ 步末端的 Critic 输入特征，窗口内累计折扣奖励记作 $R_H$，Actor 最大化窗口收益与末端期望价值之和：

$$
\begin{aligned}
R_H &= \sum_{t=0}^{H-1} \gamma^t c_t m_t \hat{r}_{t+1}, \\
J &= \mathbb{E}\!\left[R_H + \gamma^H c_H V_\psi(x_H)\right].
\end{aligned}
$$

更新 Actor 时，**世界模型 $F_\omega$ 和 Critic 的参数保持冻结**，但计算图保持连通——梯度直接穿过 $F_\omega$ 和 Critic 回传到 Actor，告诉策略“往哪个方向微调关节指令，接下来这 32 步与末端估值的整体得分更高”。

### 第三步：用固定目标（$\text{TD}(\lambda)$ / GAE）更新 Critic

Critic 负责给每个状态打准“未来还能拿多少分”。它直接复用刚才这批想象轨迹里的状态特征、参考与执行上下文、逐步奖励 $r_{t+1}$、终止风险和有效标记，但**先切断到 Actor 与世界模型的梯度**，只专心练自己。

打目标分时面临经典权衡：只看 1 步奖励太近视、偏差大；硬等几十步滚完方差又太大。因此先用本轮更新前的 Critic 算出旧估值 $v_t$，令单步存活折扣 $\beta_t = \gamma(1 - d_t)$，从末端 $Y_H = v_H$ 倒推 $\lambda$-回报目标：

$$
Y_t = r_{t+1} + \beta_t \big[(1 - \lambda) v_{t+1} + \lambda Y_{t+1}\big].
$$

同一个目标也可以等价写成 **GAE（广义优势估计）** 形式——先算每步比旧估值“超额多赚了多少”（一步 TD 残差 $\delta_t$），再把后面的超额收益按 $\lambda\beta_t$ 折现加回来，得到旧估值的总修正量 $A_t$：

$$
\begin{aligned}
\delta_t &= r_{t+1} + \beta_t v_{t+1} - v_t, \\
A_t &= \delta_t + \lambda\beta_t A_{t+1}, \\
Y_t &= v_t + A_t .
\end{aligned}
$$

**用一组 2 步数字手算一遍，立刻看懂它在算什么**：假设旧估值是 $(v_0, v_1, v_2) = (4, 3, 2)$，实际两步奖励是 $r_1 = 1, r_2 = 5$ 且仅在第 2 步回合结束（$d_0 = 0,\; d_1 = 1 \Rightarrow \beta_1 = 0$）。为方便心算，暂取 $\gamma = 0.9, \lambda = 0.5$：

| 时间步 | 旧估值 $v_t$ | 奖励 $r_{t+1}$ | 目标 $Y_t$ | 优势 $A_t$ | 含义 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| $t = 1$（末步） | $3.0$ | $5.0$ | $5.0$ | $+2.0$ | 旧估值偏低，向上拉高 |
| $t = 0$（首步） | $4.0$ | $1.0$ | $4.6$ | $+0.6$ | $1 + 0.9(0.5\times 3 + 0.5\times 5)$ |

训练中固定住算好的 $Y_t$，让 Critic 对 $Y_t$ 做均方误差拟合；本项目实际采用 $\gamma = 0.99, \lambda = 0.95$。

### 训练三模块职责速查

| 模块 | 参数更新 | 轨迹来源 | 优化目标 | 推理是否保留 |
| :--- | :--- | :--- | :--- | :--- |
| **世界模型 $F_\omega$** | 更新 $F_\omega$ | Replay 连续 8 步展开 | 最小化 60 维状态 MSE $\mathcal{L}_F$ | 否 |
| **Actor** | 更新 Actor（冻结 $F_\omega, V_\psi$） | $F_\omega$ 内想象至多 32 步 | 最大化存活折扣回报 $J$ | **是（ONNX）** |
| **Critic $V_\psi$** | 更新 $V_\psi$（切断前端梯度） | 复用同一批想象轨迹 | 拟合固定 $\text{TD}(\lambda)$/GAE 目标 $Y_t$ | 否 |

## 从 23 个身体动作到 24 个关节目标 {#inference}

运行仿真或离线推理检查时，不需要世界模型和 Critic，推理链路只做一件事：**把最近 10 帧本体观测和未来 10 个参考时刻送进 Actor 得到 23 个身体动作，再与当前参考头角拼出这一拍的 24 个关节目标角**。

PM01 全身共 24 个关节，但发布版 Actor 只输出前 **23 个身体动作**，**第 24 维头部偏航关节 `J23_HEAD_YAW` 为外生控制量，直接从当前参考帧另取一列**（BONES、LAFAN1 的 BVH 以及项目转换版 CMU 动作都保留了头颈旋转，重定向到 PM01 轴系即得到逐帧 `J23_HEAD_YAW`，头部状态本身仍保留在观测与延迟上下文中）。

为了把 Actor 输出的身体动作 $\mathbf{a}_{23}$ 和参考头角 $q_h^{\mathrm{ref}}$ 无缝拼到同一个控制接口里，推理端按三步完成坐标换算（记 $\mathbf{q}^0$ 为默认站姿角、$\mathbf{b}$ 为校准偏移、$\mathbf{s}$ 为动作尺度）：

1. 先把当前参考头角 $q_h^{\mathrm{ref}}$ 逆变换到和 Actor 身体输出一致的归一化动作坐标 $a_h$；
2. 把 23 维身体动作与 1 维头部动作拼成 24 维，并统一裁剪到 $[-20, 20]$（沿用训练期的原始动作幅值包络，不等同于真机关节限位或安全保护）；
3. 按默认角、偏移和尺度还原成最终的 24 维关节位置目标 $\mathbf{q}^\star$：

$$
\begin{aligned}
a_h &= (q_h^{\mathrm{ref}} - q_h^0 - b_h) / s_h, \\
\bar{\mathbf{a}} &= \operatorname{clip}_{[-20,20]}\!\big([\mathbf{a}_{23},\, a_h]\big), \\
\mathbf{q}^{\star} &= \mathbf{q}^0 + \mathbf{b} + \mathbf{s} \odot \bar{\mathbf{a}}.
\end{aligned}
$$

<figure class="research-figure">
  <figcaption><span>从参考动作到关节目标</span><a href="assets/figures/inference.png" target="_blank" rel="noopener">查看推理图原尺寸</a></figcaption>
  <a href="assets/figures/inference.png" target="_blank" rel="noopener" aria-label="打开推理流程原图"><img src="assets/figures/inference.png" width="1600" height="900" alt="推理时观测历史与未来参考进入 Actor；23 个身体动作与当前参考头角组合、裁剪并换算成 24 个关节位置目标。" loading="lazy"></a>
</figure>

离线运行时只需加载导出的 Actor（如内置观测与参考归一化的发布快照 `actor_65000_fp32.onnx`）与记录默认角、动作尺度和关节顺序的 `robot_spec.json`，即可在 CPU 上前向输出 24 维关节位置目标（公开推理核心不包含底层 PD、状态估计或接管保护，持续真机静站与完整敬礼尚未验收）。关于 `65k` 在固定 200 段 MuJoCo-Warp 复测中的完成率（0 ms 延迟 `195/200` 与 `194/200`、`0–20 ms` 随机固定延迟 `194/200`）以及 `79k` / `99k` 后期检查点的闭环波动对比，见 [SuperMimic-PM01 实验记录](../#results)。

## 源码与参考 {#sources}

[PM01 实现](https://github.com/approchin/SuperMimic-PM01) · [SuperMimic](https://arxiv.org/abs/2610.28480) · [HoloMotion](https://github.com/HorizonRobotics/HoloMotion) · [GAE 原文](https://arxiv.org/abs/1506.02438)
