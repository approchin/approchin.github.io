## 从仿真记录到想象轨迹 {#training}

参考给出下一拍的姿势，Actor 根据此刻的观测发出关节指令。物理仿真推进一拍，给出机器人执行后的状态。**参考动作给目标，经验池记录执行结果。**

策略每 20 ms 更新一次（50 Hz），仿真在这段时间内推进四个 5 ms 的物理子步。每一拍把状态、实际使用的指令、下一状态和终止信息存入 Replay；也记录环境参数和指令延迟状态。接下来的三步是拟合世界模型、通过想象更新 Actor、用同一批想象轨迹拟合 Critic。

<figure class="research-figure">
  <figcaption><span>训练循环</span><a href="assets/figures/training-loop.png" target="_blank" rel="noopener">查看训练图原尺寸</a></figcaption>
  <a href="assets/figures/training-loop.png" target="_blank" rel="noopener" aria-label="打开训练循环原图"><img src="assets/figures/training-loop.png" width="1600" height="900" alt="仿真转移进入 Replay；Replay 提供连续窗口来拟合世界模型，再提供起点在世界模型中展开想象、更新 Actor 和 Critic。" loading="lazy"></a>
</figure>

### 第一步 · 让世界模型预测下一拍

每次从 Replay 取连续八步的窗口。用真实起点预测一步，再接着自己的预测往前走；每一步仍使用记录下来的动作、环境参数和延迟状态。$F_\omega$ 同时学习单步预测和连续展开时的误差控制。

记 $e_{bj}$ 是第 $b$ 个窗口、第 $j$ 步的 60 维局部状态误差，已逐维除以带下限的误差尺度。$m_{bj}$ 标记仍在同一回合的有效转移。每步求 60 维的均方误差，累加窗口内的有效步，再对 $B$ 个窗口取平均。

$$
\mathcal L_F=\frac{1}{60B}\sum_{b,j}m_{bj}\,\lVert e_{bj}\rVert_2^2 .
$$

### 第二步 · 用想象轨迹更新 Actor

从 Replay 抽一个起点，把 Actor 这次选择的动作送进 $F_\omega$，再用预测状态构造下一拍观测。这样向前推至多 $H=32$ 步。每一步都用同一套跟踪规则计算奖励和软终止风险，而窗口末端的 Critic 估计接下来还可能获得的价值。

记 $\hat r_{t+1}$ 为这一拍奖励，$m_t$ 为有效标记，$d_t$ 为终止风险。后续奖励按存活权重 $c_{t+1}=c_t(1-d_t)$ 折算，初始 $c_0=1$。把窗口内折扣奖励记作 $R_H$，Actor 最大化折扣奖励和末端价值之和。

$$
\begin{aligned}
R_H &= \sum_{t=0}^{H-1}\gamma^t c_t m_t\hat r_{t+1},\\
J &= \mathbb E\!\left[R_H+\gamma^H c_H V_\psi(x_H)\right].
\end{aligned}
$$

动作到片尾时，最后一个有效步仍拿到奖励，此后的价值权重归零。本轮更新 Actor，固定世界模型和 Critic 的参数，梯度通过它们回到 Actor。

### 第三步 · 用固定目标更新 Critic

Critic 复用这一批想象轨迹的状态特征、参考和执行上下文，以及逐步奖励、终止权重和有效标记。先保留数值、切断到 Actor 和世界模型的梯度。同一个 Critic 在本轮拟合前算出旧估值 $v_t$，再从 $Y_H=v_H$ 向前倒推目标。令 $\beta_t=\gamma(1-d_t)$，$r_{t+1}$ 为有效步的奖励。

$$
Y_t=r_{t+1}+\beta_t\big[(1-\lambda)v_{t+1}+\lambda Y_{t+1}\big].
$$

也可以用 GAE 算同一个目标。先求一步残差 $\delta_t$，再把它和后面各步的残差按权重累加，得到旧估值的修正量 $A_t$。

$$
\begin{aligned}
\delta_t &= r_{t+1}+\beta_t v_{t+1}-v_t,\\
A_t &= \delta_t+\lambda\beta_t A_{t+1},\\
Y_t &= v_t+A_t .
\end{aligned}
$$

用一个两步例子看数字。旧估值是 $(4,3,2)$，两步奖励是 $1$ 和 $5$，第二步结束。为方便手算，例子取 $\gamma=0.9,\lambda=0.5$。先得 $Y_1=5$，再算 $Y_0=1+0.9(0.5\times3+0.5\times5)=4.6$。目标减去旧估值，得到 $A_0=0.6$、$A_1=2$。训练中的 Critic 用固定的 $Y_t$ 作均方误差拟合；本项目取 $\gamma=0.99,\lambda=0.95$。

## 从 23 个身体动作到 24 个关节目标 {#inference}

发布版 Actor 读最近 10 帧本体观测和从参考中取出的 10 个未来时刻，输出 23 个身体动作。**头部从当前参考帧另取一列。** BONES 与 LAFAN1 的 BVH、以及项目使用的 CMU 转换版，都能在头颈骨架上记录旋转。重定向把这些旋转换到 PM01 自己的关节轴上，输出随帧变化的一维 `J23_HEAD_YAW`。

设 $\mathbf q^0$ 为默认角，$\mathbf b$ 为校准偏移，$\mathbf s$ 为动作尺度。当前帧的头部参考角 $q_h^{\mathrm{ref}}$ 先变换成和 Actor 身体输出一致的归一化坐标。拼接后裁剪，再换回关节角。

$$
\begin{aligned}
a_h &= (q_h^{\mathrm{ref}}-q_h^0-b_h)/s_h,\\
\bar{\mathbf a} &= \operatorname{clip}_{[-20,20]}([\mathbf a_{23},a_h]),\\
\mathbf q^{\star} &= \mathbf q^0+\mathbf b+\mathbf s\odot\bar{\mathbf a}.
\end{aligned}
$$

<figure class="research-figure">
  <figcaption><span>从参考动作到关节目标</span><a href="assets/figures/inference.png" target="_blank" rel="noopener">查看推理图原尺寸</a></figcaption>
  <a href="assets/figures/inference.png" target="_blank" rel="noopener" aria-label="打开推理流程原图"><img src="assets/figures/inference.png" width="1600" height="900" alt="推理时观测历史与未来参考进入 Actor；23 个身体动作与当前参考头角组合、裁剪并换算成 24 个关节位置目标。" loading="lazy"></a>
</figure>

推理用导出的 Actor 和归一化参数计算身体动作，再合入参考头角生成关节目标。世界模型和 Critic 在训练时提供学习信号。

## 源码与参考 {#sources}

[PM01 实现](https://github.com/approchin/SuperMimic-PM01) · [SuperMimic](https://arxiv.org/abs/2610.28480) · [HoloMotion](https://github.com/HorizonRobotics/HoloMotion) · [GAE 原文](https://arxiv.org/abs/1506.02438)
