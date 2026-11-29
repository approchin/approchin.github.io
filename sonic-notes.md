## 从 G1 适配到 PM01 {#adaptation}

参考编码器压缩运动信息，FSQ 将其量化为离散表示。控制解码器把量化后的参考和 PM01 的本体观测结合起来，生成身体动作。

两台机器人的关节顺序、角度和坐标约定不同。先把参考动作重定向到 PM01，再把固定映射折叠进网络的边界层。比如，一个输入向量 $x$ 先经 $Mx+c$ 换到源坐标，再通过原来的线性层 $W,b$。这两步可以合并。

$$
W(Mx+c)+b=(WM)x+(Wc+b).
$$

所以新的线性层用 $WM$ 和 $Wc+b$ 初始化，就能在同一个算子里完成映射和原网络计算。映射固定后，再用 PM01 的仿真反馈微调。

<figure class="research-figure">
  <figcaption><span>参考到动作的前向流程</span><a href="assets/sonic/diagrams/overview.svg" target="_blank" rel="noopener">查看总图原尺寸</a></figcaption>
  <a href="assets/sonic/diagrams/overview.svg" target="_blank" rel="noopener" aria-label="打开共用推理结构图"><img src="assets/sonic/diagrams/overview.svg" alt="参考编码通过固定的 FSQ；本体观测与量化后的参考特征一同进入动作解码器，产生 23 个身体动作。" loading="lazy"></a>
</figure>

## PPO 怎样更新策略 {#training}

训练在 PhysX 中采集转移，再用 PPO 更新。训练时，根据解码器的均值和学习到的标准差采样身体动作；仿真产生真实的下一状态和奖励，Critic 再帮助估计优势。若 $\rho_t$ 是新旧策略对同一条采样动作的概率比，$\hat A_t$ 是优势，定义 $\bar\rho_t$ 为限制在 $[1-\epsilon,1+\epsilon]$ 内的概率比，Actor 优化下式中的截断项。

$$
L_t^{\mathrm{clip}}=\min\!\left(\rho_t\hat A_t,\ \bar\rho_t\hat A_t\right).
$$

优势和更新目标来自采集轨迹。PhysX 提供下一状态和奖励，Actor 沿新旧策略的动作概率比求导。参考编码器固定时，Actor 更新动作解码器。参考编码器参与微调时，FSQ 的直通估计把更新信号传到参考编码器。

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

按一个控制周期看前向计算。参考编码器读取 540 维动作参考，FSQ 输出两个各 32 维的 token。解码器将这 64 维与 789 维本体及反馈特征拼接，输出 23 个身体动作的均值。789 维由十帧状态和动作历史、以及当前的 9 维跟踪反馈组成。

策略每 20 ms 更新一次。令 $\mu_{23}$ 为 Actor 的输出、$a_h$ 为按当前参考头角换算的单独指令，先拼接并裁剪，再按该控制器的默认姿态 $\mathbf q^0$ 和动作尺度 $\mathbf s$ 换回角度。

$$
\begin{aligned}
\bar{\mathbf a}&=\operatorname{clip}([\mu_{23},a_h]),\\
\mathbf q^{\star}&=\mathbf q^0+\mathbf s\odot\bar{\mathbf a}.
\end{aligned}
$$

部署时，导出的确定性 Actor 计算身体动作均值，当前参考帧提供头部目标。动作采样与 Critic 用于训练。接入状态估计与执行链路之前，可以用合成输入核对网络接口。

## 源码与参考 {#sources}

[PM01 推理实现与接口](https://github.com/approchin/sonic-pm01) · [NVIDIA GEAR-SONIC](https://nvlabs.github.io/GEAR-SONIC/) · [Any2Any](https://any2any.top/)
