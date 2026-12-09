<!-- site-editor-meta {"title":"SO-101 怎样把大模型工具调用接入 MuJoCo 闭环","subtitle":"技术笔记 · 双视角感知、有界 IK 伺服与 V0 → V1-R → R2 释放控制归因"} -->

如果把通用多模态大模型的权重完全冻结，不训一行策略网络，只让它每拍看一张双视角相机图、读两路夹爪接触力，再调用三个最基础的机械臂工具，它能不能自己完成抓放、滑落重抓和先清障再搬运？而当球体在目标区上方一松爪就滚出界时，锅究竟该算在大模型的“视觉决策”头上，还是底层的“夹爪控制器”头上？下面沿着 **双视角感知与工具合约 → 9 维有界 IK 与五关严格判分 → 开闭环对照与滑落重抓 → 释放失稳与 V0→V1-R→R2 演进 → 因果归因与长程/VLA 边界** 的顺序，把整套 SO-101 大模型视觉闭环控制系统拆解到底层代码与公式。录像合辑与完整实验记录另见 [SO-101 实验页](../)，抓放流程与安全护栏参考 [DeepMind 公开抓放指南](https://github.com/google-deepmind/robotics-antigravity-plugin/blob/main/plugins/robotics/skills/pick-and-place/SKILL.md) 与 [SO-101 开源硬件](https://github.com/TheRobotStudio/SO-ARM100)。

## 双视角感知、工具合约与在线隔离 {#closed-loop}

<figure class="note-figure">
  <a href="assets/agentic-robot/notes/01-closed-loop-architecture.svg"><img src="assets/agentic-robot/notes/01-closed-loop-architecture.svg" width="1280" height="720" alt="SO-101 同步视觉-力觉闭环架构：CPU MuJoCo 与 Mesa 渲染输出双视角拼图和双指法向力，Astra 经严格工具接口返回动作，在线与离线判分彻底隔离"></a>
  <figcaption><strong>图 1 · 同步视觉-力觉闭环架构与在线/离线边界。</strong> 每轮 API 等待期间物理仿真时钟完全冻结；物体 6-DoF 真值、扰动配置与物理评分只存在于离线评测层，绝不回传给模型。</figcaption>
</figure>

系统在纯 CPU 环境下运行：`MuJoCo 3.9.0`（时间步长 $\Delta t = 2\ \text{ms}$、500 Hz、`implicitfast` 积分器、`elliptic` 摩擦锥）配合 Mesa 软件渲染（`llvmpipe` EGL）驱动 6 自由度 **SO-101** 机械臂（5 个旋转臂关节 + 1 个活动夹指关节 $[-0.174533,\, 1.74533]\ \text{rad}$；物理样机采用 Feetech STS3215 7.4V 串行总线舵机，从臂全配 1/345 减速比）。为了让仿真能真实捏住弧面物体，代码把原始凹面夹指 STL 网格沿指身切片并做逐片凸包重建（`jaw_mesh_pieces`），避免单凸包把指内凹槽填平；同时将机械臂碰撞掩码设为 `contype=2, conaffinity=1` 以关闭臂体自碰撞，并为每个物体与夹指单独注册 `<pair>` 摩擦对，从而在受控滑落实验里可以精确降低指-物摩擦而不干扰桌面摩擦。

每一拍发往 **Astra**（`gpt-6.2-astra` Responses API，权重全程冻结，`tool_choice = "required"`，`parallel_tool_calls = False`，`reasoning.effort = "max"`）的在线观测只包含四类信息：

1. **800 × 320 双视角 RGB 拼图**：左侧 400 × 320 为正交顶视相机（中心 $(0.190,\, 0.0)\ \text{m}$，纵跨 0.23 m，像元尺度 0.71875 mm/px，向右 $+X$、向上 $+Y$），负责平面定位；右侧 400 × 320 为 $41^\circ$ 固定斜上视角，负责观察夹爪离桌高度、堆叠与遮挡。
2. **顶视颜色像素定位估计**：对各色通道做阈值分割、8 连通域标记并过滤面积小于 $\max(8,\, \lfloor 0.02 \cdot A_{\max}\rfloor)$ 的抗锯齿噪点后，取保留像素包围盒中心 $(u_c, v_c)$ 按正交相机投影反算平面坐标（当夹爪或上方障碍遮挡物体一侧时，可见包围盒中心会向露出边缘漂移；完全遮挡或可见面积不足时直接返回 `None`）。
3. **本体状态与理想双指法向力**：6 维关节角、`pinch_tcp` 三维位置（指尖位于 `pinch_tcp` 下方 11.5 mm）、当前夹爪指令，以及通过 `mj_contactForce` 提取并累加的固定指/活动指法向接触力（过滤阈值 $> 0.0001\ \text{N}$）。
4. **严格三工具合约**：模型每轮必须输出 `move_tcp(x_m, y_m, z_m)`、`set_gripper("open" | "close")` 或 `finish_task(placed)` 之一，并附带 `observation_id` 与简短自述 `assessment`。

其中顶视像素中心到世界平面坐标的正交反投公式为：

$$
u_c = \frac{u_0 + u_1 + 1}{2}, \qquad
v_c = \frac{v_0 + v_1 + 1}{2}, \qquad
x = 0.190 + (u_c - 200)\frac{0.23}{320}, \qquad
y = -(v_c - 160)\frac{0.23}{320}.
$$

在同步单线程控制循环里，只有收到 HTTP 200 工具指令后仿真才推进物理步，因此网络与思考等待期间仿真时间 `d.time` 完全静止（这一点在迁往真机时必须重写——正如 [DeepMind 安全规范](https://github.com/google-deepmind/robotics-antigravity-plugin/blob/main/plugins/robotics/rules/physical_robot_safety.md) 强调的，真机严禁在持臂进程内阻塞等待多秒级 VLM 推理，必须解耦或先停泊以防看门狗断连掉臂）。所有正式基准测试中，`finish_task` 仅作停机请求，成功与否完全由离线物理评分判定，绝不把真值或分数泄露给模型。

## 9 维有界 IK 伺服与五关严格判分 {#servo-grading}

<figure class="note-figure">
  <a href="assets/agentic-robot/notes/02-ik-servo-and-grading.svg"><img src="assets/agentic-robot/notes/02-ik-servo-and-grading.svg" width="1280" height="720" alt="有界 9 维 TRF 逆运动学、五次最小急动插值、重力前馈位置伺服与五关严格物理判分流水线"></a>
  <figcaption><strong>图 2 · 底层运动伺服公式与五关严格物理判分。</strong> 上半部把高层世界坐标点翻译成 500 Hz 平滑关节轨迹；下半部把“真正夹起放稳”和“推到区里”彻底区分开。</figcaption>
</figure>

大模型每次只给一个抽象末端点，真正决定机械臂稳不稳的是本地 500 Hz 执行链路。`move_tcp` 先把目标钳制在工作空间 $[0.12,\, 0.295] \times [-0.10,\, 0.10] \times [0.013,\, 0.155]\text{ m}$ 内，再调用有界信赖域反射法（`scipy.optimize.least_squares` TRF，在 5 个臂关节限位内最多评估 55 次）求解 **9 维位置-姿态联合残差**：

$$
\min_{q \in [q_{\min},\, q_{\max}]} \frac{1}{2}\lVert r(q) \rVert_2^2, \qquad
r(q) = \begin{bmatrix}
  p_{\rm site}(q) - p_{\rm target} \\
  0.095\,\big(R_{\rm site}(q)[:, 2] - [0, 0, 1]^\top\big) \\
  0.060\,\big(R_{\rm site}(q)[:, 0] - [1, 0, 0]^\top\big)
\end{bmatrix} \in \mathbb{R}^9.
$$

后两项软约束让夹爪始终保持竖直顶抓（避免倾角导致单指先触桌扫飞物体）且活动指轴向对齐世界 $+X$；只有末端位置误差 $\le 4\ \text{mm}$ 时才放行。

得到目标关节角 $q_1$ 后，控制器按关节最大行程与限速 $1.35\ \text{rad/s}$ 确定插值步数 $n$，用**五次最小急动多项式**平滑过渡并追加稳态等待（`move_tcp` 额外 180 步 = 0.36 s，`set_gripper` 额外 240 步 = 0.48 s；因此一次完整 $0.64 \to -0.055\ \text{rad}$ 夹爪行程恰好耗时 $484 + 240 = 724$ 步 = 1.448 s），每一步叠加重力与科氏力前馈偏置送入 `<position>` 伺服：

$$
\begin{aligned}
n &= \max\!\left(200,\; \left\lfloor \frac{\max_j |q_{1,j} - q_{0,j}| \cdot 1.88}{1.35\,\Delta t} \right\rfloor + 1\right), \qquad
u_i = \min\!\left(\frac{i+1}{n},\, 1\right), \qquad
w(u) = u^3(10 - 15u + 6u^2), \\
q_{\rm cmd}(i) &= q_0 + w(u_i)(q_1 - q_0), \qquad
\text{ctrl} = q_{\rm cmd} + \frac{\tau_{\rm bias}[0:6]}{K_p}.
\end{aligned}
$$

其中 6 轴位置增益 $K_p = [100,\, 130,\, 115,\, 70,\, 45,\, 18]\ \text{N}\cdot\text{m/rad}$，速度阻尼 $K_v = [2.5,\, 3.2,\, 2.5,\, 1.4,\, 0.7,\, 0.30]\ \text{N}\cdot\text{m}\cdot\text{s/rad}$，力矩限幅臂关节 $\pm 1.9\ \text{N}\cdot\text{m}$、夹爪 $\pm 2.5\ \text{N}\cdot\text{m}$。

### 为什么必须设“五关严格物理判分”？

在复杂操作里，只看“回合结束时物体是不是在色块里”极容易被**桌面推移**钻空子。因此正式主评分要求每件物体连续闯过五道物理门槛：

1. **双指有效夹持**：固定指与活动指法向力同时满足 $\min(F_{\rm fixed},\, F_{\rm moving}) > 0.01\ \text{N}$。
2. **无支撑抬升 $\ge 25\ \text{mm}$**：保持闭合双指接触，且不接触桌面或其他物体时，相对起夹高度净抬升 $\Delta z_{\rm held} \ge 0.025\ \text{m}$。
3. **合格开爪释放**：在已满足抬升且仍处于双指夹持状态时发出 `open` 指令。
4. **旋转后完整投影入区 + 桌面支撑 + 脱离机械臂**：按物体姿态矩阵 $R$ 计算精确世界轴向半宽 $(e_x, e_y)$，必须满足 $|x - x_{\rm goal}| + e_x \le h_{x,\rm goal}$ 与 $|y - y_{\rm goal}| + e_y \le h_{y,\rm goal}$，同时存在桌面接触且所有机械臂接触力 $\le 0.0001\ \text{N}$。
5. **连续静稳至回合终点**：线速度 $\lVert v \rVert_2 < 6\ \text{mm/s}$ 且角速度 $\lVert \omega \rVert_2 < 0.12\ \text{rad/s}$ 连续保持至少 **0.20 s**（100 个物理步）直至回合结束，中途任意一步超标立即清零重计。

独立保留“事后几何到位”口径后，差别立刻现形：在四物体长程 `long-02` 中，4 件物体全部满足终态几何入区（4/4），但严格抓放口径只有 2/4 通过——因为红块靠推移入区（0 mm 离台抬升）、橙块仅抬起 23.45 mm 且未触发合格开爪释放。

## 开闭环对照与受控滑落重抓 {#open-vs-closed}

<figure class="note-figure">
  <a href="assets/agentic-robot/notes/03-slip-recovery-closed-loop.svg"><img src="assets/agentic-robot/notes/03-slip-recovery-closed-loop.svg" width="1280" height="720" alt="disturbance-05 受控滑落闭环恢复轨迹：从第 5 轮滑落失力到第 8 轮单指碰边、第 9 轮向 -X 退让偏置、第 12 轮对称重夹与第 19-21 轮放稳过关"></a>
  <figcaption><strong>图 3 · 受控滑落闭环重抓状态机（<code>disturbance-05</code> 实测轨迹）。</strong> 面对 24.4 mm 滑落位移与遮挡导致的单指碰边，Astra 借助双视角画面与双指力反馈自主完成退让、对准与重抓。</figcaption>
</figure>

先验证闭环到底带来了什么。在 5 个固定种子布局 × 2 种工况（无扰动 / 注入滑落、抓空、物体或目标移位）× 3 种控制方式（固定脚本、单次规划开环 Astra、逐轮闭环 Astra）共 30 个分配回合里，对比非常直观：

| 工况与控制方式 | 放置成功 / 分配 | 扰动恢复 / 已验证生效 | 实际执行局数 | 平均落点误差 |
| :--- | ---: | :---: | ---: | ---: |
| 无扰动 · 固定脚本 | 5/5 | — | 5 | 1.80 mm |
| 无扰动 · 开环 Astra | 4/5 | — | 4（1 局 SSL 断连） | 1.45 mm |
| 无扰动 · **闭环 Astra** | **5/5** | — | 5 | 1.87 mm |
| 有扰动 · 固定脚本 | 0/5 | 0/5 | 5 | — |
| 有扰动 · 开环 Astra | 0/5 | 0/2 | 2（3 局 SSL 断连） | — |
| 有扰动 · **闭环 Astra** | **5/5** | **5/5** | 5 | 1.25 mm |

开环组在无扰动与有扰动下各有 1 局与 3 局因底层 TLS `unexpected eof` 未收到初始计划；但即便在真正收到计划并遇扰动的 2 局里，开环仍全部失败（0/2），因为物体移位后它只会按旧坐标空夹。

闭环组在 `disturbance-05` 的逐轮遥测最能体现“视觉 + 接触力”联合纠偏的价值：

- **第 5 轮（滑落触发）**：红块抬起 20.22 mm 时注入低摩擦与侧推，脱手落桌并横移 24.40 mm；尽管夹爪仍保持闭爪指令，双指接触力骤降为 0 / 0 N。
- **第 6 轮（开爪复位）**：Astra 从斜视看到红块回到桌面、结合零接触力立即原地开爪。
- **第 7–9 轮（碰边识别与退让偏置）**：因夹爪部分遮挡，初次对准偏到露出边缘，第 8 轮下探时固定指碰到上缘产生 **5.66 N** 单侧力、活动指为 **0 N**；Astra 第 9 轮主动抬升并向 $-X$ 偏置 **−9.2 mm** 清出固定指，双指接触力归零。
- **第 10–13 轮（重新居中夹起）**：分段下探至 $z = 15.5\ \text{mm}$，第 12 轮对称闭爪取得 **21.17 / 21.34 N** 双指夹力，第 13 轮垂直抬离桌面 **31.35 mm**。
- **第 19–21 轮（放稳过关）**：目标区上方开爪、垂直撤离后结束，离线物理判分确认连续静稳 **0.442 s**、中心误差 1.24 mm。

另一场独立 `--slip-once` 演示也复现了完整重抓（抬起 23.06 mm 后滑出 32.96 mm → 重对准再抬 32.59 mm → 释放静稳 0.450 s），且第 15 轮因固定指残余 0.00065 N 接触被拒停后，模型第 16 轮垂直撤离清零接触才最终过关。

## 弧面释放失稳与 V0 → V1-R → R2 控制器演进 {#v0-v1r-r2}

<figure class="note-figure">
  <a href="assets/agentic-robot/notes/04-release-failure-and-r2-control.svg"><img src="assets/agentic-robot/notes/04-release-failure-and-r2-control.svg" width="1280" height="720" alt="弧面物体在 V0 下因过夹挤高与固定指二次撞击而滚出目标区，以及 V1-R 限力夹持、编码器清指与 R2 四秒静置三层控制器改进"></a>
  <figcaption><strong>图 4 · 弧面物体释放失稳机理与 V0 → V1-R → R2 演进。</strong> 模型权重、提示词和工具定义全程冻结，仅用三层本地物理控制就把独立配对单物放置成功率从 3/10 提到 10/10。</figcaption>
</figure>

切到球体、椭球等弧面物体后，V0 暴露出一种很有迷惑性的失败：物体明明已经稳稳悬在目标区正上方，一开爪却直接滚出边界。把 3 个历史失败轨迹（`unseen-03`、`spatial-03`、`unseen-04`）按 2 ms 物理帧逐帧回放，根因不在大模型“算错坐标”，而在 **V0 夹爪控制器的两重物理缺陷**：

1. **闭爪过夹挤高**：V0 直接发 $q_{\rm grip,cmd} = -0.055\ \text{rad}$，让位置伺服以接近上限的 −2.5 N·m（24–26 N 法向力）硬压刚性弧面，结果从首次双指接触到闭爪结束，物体质心被沿倾斜指面向上挤高了 **15.06–20.46 mm**（而 TCP 高度几乎未动，仅变 −0.06 至 −0.16 mm）。在 `spatial-03` 里，即使指尖已非常贴桌，半径 15 mm 的橙球底面仍悬空 **22.18 mm**，开爪后滚出目标区边界 13.82 mm。
2. **静止开爪二次撞固定指**：V0 开爪时 TCP 原地不动，弧面物体脱离活动指下坠瞬间会**在触桌前二次撞击固定指**，角速度峰值瞬间飙升至 **11.33–16.51 rad/s**——三个样本里开爪期间末端水平仅移 0.04–0.09 mm，物体却被弹滚出 28.88–40.00 mm。

于是我们在**完全冻结模型权重、提示词和工具接口**的前提下，用子类叠加了三层本地物理控制改进（V0 → V1-R → R2）。第一层（V1-R 限力夹持）在闭爪检测到双指接触力平衡后钳制夹紧指令，第二层（V1-R 编码器同步清指）在有负载开爪时随夹指编码器张开度同步退让腕部并附加末段 3 mm 清离：

$$
\begin{aligned}
&\min(F_{\rm fixed},\, F_{\rm moving}) > \max\!\big(0.25,\; 0.78 \max(F_{\rm fixed},\, F_{\rm moving})\big)
\;\Longrightarrow\;
q_{\rm grip,cmd} \leftarrow \max\!\left(q_{\rm grip,cmd},\; q_5 - \frac{0.08}{K_{p,5}}\right), \\
&\Delta_{\rm xy} = 0.060 \cdot \mathrm{aperture} \cdot \hat{x}_{\rm xy}, \qquad
\mathrm{opened} = \operatorname{clip}\!\left(\frac{q_5 - q_5(0)}{\mathrm{aperture}},\, 0,\, 1\right), \qquad
q_{\rm arm,cmd}(i) = q_{\rm arm}(0) + \big(\mathrm{opened} - w_{\rm clr} \cdot f_{\rm clr}\big)\Delta q_{\rm clear}.
\end{aligned}
$$

其中 $K_{p,5} = 18\ \text{N}\cdot\text{m/rad}$，$\mathrm{aperture} = 0.64 - q_5(0)$，$\hat{x}_{\rm xy} = R_{\rm site}[:2, 0] / \lVert R_{\rm site}[:2, 0] \rVert_2$，$\Delta q_{\rm clear} = \operatorname{IK}(p_{\rm target,xy} - \Delta_{\rm xy},\, z_{\rm target}) - q_{\rm arm}(0)$ 为将工作空间钳制后的退让终点转为相对开爪前目标 $q_{\rm arm}(0)$ 的关节增量，$w_{\rm clr}$ 为开爪到位后 0.16 s 内的五次最小急动清离系数（未触发边界钳制时 $f_{\rm clr} = \min(1,\, 0.003 / \lVert \Delta_{\rm xy} \rVert_2)$，给活动指微回撤 3 mm 间隙）。三层递进的物理效果与诊断转折非常清晰：

- **V1-R 第 1 层（限力夹持）**：把持续闭合弹簧力矩封死在 **0.08 N·m**（约 1.0–1.3 N 轻捏而非 25 N 硬挤），彻底消除弧面挤高。
- **V1-R 第 2 层（编码器同步清指）**：开爪过程同步移开固定指并留出活动指间隙，同动作重放首次开爪通过率立刻从 **2/5 升到 4/5**。
- **为什么 V1-R 独立盲测却只有 0/2？** 在两场新布局（`unseen-si101` 球体、`unseen-si102` 椭球）上，V1-R 已把释放滚移压到 12.53 mm 与 1.38 mm、两件物体稳稳落在区内且脱离夹爪，却都卡在最后一道门槛——1.448 s 开爪结束时它们仍在以 0.232 和 0.141 rad/s 慢转，刚好没降到 0.12 rad/s 以下。
- **R2 第 3 层（负载开爪后 4 秒静置保持）**：R2 完整继承 V1-R，只在“有负载开爪”结束（原 724 步）后固定当前腕部和开爪目标，再真实推进 **2,000 个物理步（4.0 s）**（单次负载开爪总计 2,724 步 = 5.448 s），让区内残余低速滚动自然衰减至连续静稳达标。

## 因果归因阶梯、长程截断与慢闭环/VLA 边界 {#attribution-limits}

<figure class="note-figure">
  <a href="assets/agentic-robot/notes/05-causal-attribution-and-boundaries.svg"><img src="assets/agentic-robot/notes/05-causal-attribution-and-boundaries.svg" width="1280" height="720" alt="V0、V0+4s、V1-R 与 R2 的因果归因阶梯柱状图，以及四物体迁移额度截断与慢工具闭环对端到端 VLA 的互补边界"></a>
  <figcaption><strong>图 5 · 因果归因阶梯与系统边界。</strong> 等时对照证明“单靠多等 4 秒”救不回已经弹飞的物体，必须先用 V1-R 稳住落点、再用 R2 留足衰减时间；右栏标明长程截断与真机边界。</figcaption>
</figure>

为了避免“是不是多等 4 秒本身就够了”的混杂归因，我们在同状态分叉、等时重放和两批独立新布局上搭建了完整的归因阶梯：

| 验证层级 | 对照组与协议口径 | 严格通过结果 | 因果结论 |
| :--- | :--- | :---: | :--- |
| 同状态 7 分叉开发 | 35 MB 开爪前状态逐字节一致 | V1-R 4/7 → R2 6/7；退腕后等 4 s 7/7 | 等 4 s 有效，但依赖夹指先清离物体 |
| 4 案例等时同动作 | 匹配完全相同总仿真步数 | V0+4s 1/4 → R2 3/4 → V1-R 退腕+4s 4/4 | V0 物体已滚出区（越界 4.7–19.7 mm），多等无效 |
| Round-2 旧轨迹等时 | 保留 V0 原动作末尾加等 4 s | V0 2/5 → V0+4s 3/5 vs R2 5/5 | 4 s 仅挽回 1 例区内慢转椭球，仍低于 R2 |
| **第一批独立新布局** | 4 弧面 + 1 个 25 mm 方块 | **V0 2/5 → R2 5/5** | 冻结整套控制器，单物放置全通过 |
| **第二批独立新布局** | 4 新弧面 + 1 个 25 mm 方块 | **V0 1/5 → R2 5/5** | 两批合计 **V0 3/10 → R2 10/10** |

### 复杂任务、长程截断与“慢闭环 vs 端到端 VLA”定位

把视角拉回更难的多物体任务与工程落地，以下边界必须清晰标注：

- **复杂场景基线与主动清障**：15 局 V0 复杂基线里，未知几何体 2/5、空间阻挡 2/5（`spatial-04` 先把叠放青色圆柱移开再放稳紫色目标，构成直接清障证据；`spatial-01` 移开阻挡并抬起红块 39.34 mm 后到第 28 轮仍未释放，得分归零）、四物体长程 0/5（合格物体 10/20，验证扰动恢复 1/3）。
- **四物体 V0/R2 迁移实验因额度截断，尚无完整结论**：5 个新四物体布局（首帧与请求逐字节配对，预算 56 决策）共跑出 287 次有效回执（141 V0 / 146 R2）后，全部 10 条轨迹在第 23–35 次决策处因 `429 insufficient_quota / credit_balance_exhausted` 中断。到达终点为 0/5（**无有效完整成功率分母**），截断快照合格物体 V0 6/20、R2 8/20，扰动恢复 V0 1/2、R2 0/2（第 5 布局 R2 已将受扰紫块重新抬起 51.05 mm 但在开爪前被截断），累计仿真时间 V0 144.378 s、R2 196.970 s（含 12 次共 48 s 静置保持）。离线已对全部 169,074 个物理步完成逐字节复现核验，完整迁移结论待额度恢复后补跑。
- **与端到端 VLA 的工程互补**：把本实验和 [LingBot-VLA 技术笔记](../../lingbot-wsp/notes/) 并排看，两条路线的分工一目了然——通用大模型工具闭环胜在**零样本任务组合、可审计决策链与无需重采数据**，但受限于多秒级同步等待（社区 SO-101 实测约 0.5–1 Hz）以及底层接触控制对本地固件/控制器（如 R2）的高度依赖；而像 LingBot-VLA / $\pi_{0.5}$ 这类流匹配端到端 VLA 虽需要更高的数据与本地算力门槛，却在高频（约 15 Hz）连续接触动作块生成上不可替代。二者分别对应“慢推理 + 确定性工具”与“快动作专家”两层能力，当前本实验结果仍严格限定在 CPU MuJoCo 理想力传感仿真内，尚未经过真实 SO-101 舵机回差与视觉噪声检验。

[下载五张原理图的可编辑 PowerPoint](assets/agentic-robot/notes/agentic-robot-figures.pptx)
