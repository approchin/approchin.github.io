# G1 SONIC 足地接触实验数据说明

三批共 25 条记录。主实验有 14 条，100 mm 对照有 6 条，步长和迭代上限复跑有 5 条。每个 NPZ 存放一个工况，原始记录按 [清单](manifest.json) 中的家族和工况查找。公开记录保留所选数据列的每一行，完整的高维源日志由研究记录归档。复现代码可从固定的模型、权重、参考和协议生成含完整通道的新日志。

## 文件

| 文件 | 内容 |
| --- | --- |
| [复现代码与配置](g1-contact-reproduction.zip) | 三批实验的准备、运行、分析和视频脚本，准确的设置及运行顺序。附带 100 mm 的研究生成参考，以及矩阵实验使用的姿态和速度快照。 |
| [主实验指标表与诊断](main-metrics.zip) | 原主实验的 runs.csv、dose_summary.csv、spectrum_peaks.csv、interventions.json、dynamics_audit.json、solver_snapshot_audit.json、experiment.json、baseline_screening.json、候选动作几何扫描和分析参数。 |
| [主实验工况概览](main-case-summary.csv) | 14 个工况的采样量、失稳时刻、保持窗口足隙、4–40 Hz 足力带内 RMS、持续判据及左右脚分别是否通过。空白的逐脚判据属于配对基线。 |
| [100 mm 六组指标](deep-metrics.json) · [运行协议](deep-protocol.json) · [参考位置和速度](deep-reference.npz) | 重置姿态、退出时间、每拍写回统计、跟踪指标和逐拍条件计数。 |
| [步长 × 迭代上限指标](root-cause-metrics.json) · [运行记录](root-cause-provenance.json) | 四个参数组合的配对结果和原配置的重复运行；其中迭代上限 5 的配对来自主实验目录。 |
| [接触时序与固定状态指标](contact-evidence.json) | 100 mm 左足的瞬时足隙、法向力、初段冲量，20 mm 右脚接触开合时刻，以及 210 状态两组力矩的法向力差。 |
| [固定状态输入](fixed-state-inputs.npz) · [接触力](fixed-state-forces.npz) | 210 个原始策略时刻的关节和根部状态、求解器初值、两种电机力矩和对应双足法向力。 |
| [逐文件清单](manifest.json) | 文件大小、SHA-256、每个工况的采样行数、记录时间与原始记录的 SHA-256。 |

## 读取

```python
import numpy as np

with np.load("traces/main/severe.npz", allow_pickle=False) as trace:
    t = trace["time"]
    right_force_N = trace["normal_force"][:, 1]
    left_gap_mm = 1000 * trace["distance"][:, 0]
    leg_names = trace["joint_names"][trace["leg_joint_indices"]]
    leg_torque_Nm = trace["leg_tau"]
```

除说明外，两足数据左右依次为左脚、右脚。时间单位 s，距离单位 m，力单位 N，力矩单位 N·m，角度单位 rad。 `tilt_deg` 的单位是度。足底有符号间隙小于零代表碰撞几何与地面相交。合成参考的间隙、实际状态间隙和关节目标对应的虚拟间隙描述三个不同配置。

### 逐步与逐拍时间

- 逐步信号的第一维对应 `time`。固定步长来自每条记录内的时间差。主实验 1 ms 或 0.5 ms，100 mm 步进组 0.5 ms，复跑矩阵 1 ms 或 0.5 ms。MuJoCo 隐式快速积分器的力缓存与写入日志的步前状态对齐。
- `time_policy` 是原始 50 Hz 策略或参考帧时间。逐拍目标、参考姿态与编码偏差的数据行对应这条时间轴。 `policy_tick`、`pd_tick` 分别表示策略或参考帧边界及 PD 更新时间。PD 在对应闭环组按 1 kHz 运算。
- `pose_playback` 的 `time` 是便于与其他轨迹对齐的显示时间。该组每 20 ms 更新显示参考，内部每次只执行前向刷新，`physics_time_end` 为零。该组 `normal_force` 是未用于接触力测量的零占位，`reset_forward_diagnostic_force` 单独保存首次前向计算得到的诊断力。

### 共同信号

| 字段 | 含义 |
| --- | --- |
| `distance`、`distance_ref` | 实际和参考的两足有符号几何间隙。 |
| `normal_force`、`contact` | 双足各碰撞对的法向力之和。主实验和矩阵使用原记录的 `> 0.5 N` 载荷标记，100 mm 步进使用逐拍条件中的 `≥ 1 N`。 `pose_playback` 无接触标记。 |
| `leg_tau`、`leg_joint_indices`、`joint_names` | 每步实际施加的 12 个髋、膝和踝关节力矩，列索引映射到全部 29 个驱动关节名。 |
| `root_height` / `root_pose`、`tilt_deg` | 根部高度，或根部 xyz 加 wxyz 四元数，以及机体上轴相对世界竖直的倾角。 |
| `fall_root_z_threshold_m`、`fall_threshold_crossed` | 原始高度阈值，以及每步是否越过高度或 45° 倾角阈值。持续 0.15 s 后按首次超阈时刻报告失稳。 |

### 主实验和矩阵补充字段

- `tau_limit`、`kp`、`kd` 和 `tau_saturated` 按全电机关节顺序记录力矩上限、比例增益、微分增益和超限标记。主实验还保存统计表采用的 `tau_at_or_over_limit`、每步全部电机的最大力矩绝对值，以及参与求解的两足接触点数 `active_contact_count`。
- 主实验的 `q_target_policy`、`qpos_ref_policy`、`qvel_ref_policy` 按策略刷新时刻保存完整关节目标和参考状态。中间物理步沿用同一参考或关节目标。广义姿态的列顺序为 xyz、wxyz、29 个关节。广义速度采用 MuJoCo 的 35 分量顺序。
- `encoder_same_state_max_position_velocity_delta` 的两列是同一机器人状态下，原参考和合法配对参考的 SONIC 编码输入在关节位置与速度块中的最大绝对差，单位 rad 和 rad/s。 `encoder_same_state_different` 标记整个编码向量是否有差。两个 SHA-256 对应源日志中完整的原参考与合法配对编码数组。
- 正常、修正和重度三个主实验工况另发布 `q_target_distance`、`delta_drive_normal`、`contact_solve_normal`。三者依次对应虚拟关节目标足隙、电机作用之差的竖直加速度投影、接触广义力的竖直加速度投影。投影量单位 m/s²。
- `equation_residual` 是求解方程残差的最大绝对广义力分量。前三维分量单位 N，其余分量单位 N·m。矩阵文件另保存物理步长、Newton 迭代上限和线搜索上限。

### 100 mm 补充字段

- `tick_pre_gap`、`tick_after_write_gap`、`tick_post_gap` 对应每个 20 ms 帧边界写入前、写入或维持当前状态后、20 ms 步进完成后的双足间隙。自由组和跟踪组仅在开始时重置。
- `same_state_delta_drive_normal` 是同一状态下原参考相对合法参考的电机竖直加速度增量。 `contact_projected_normal_accel` 是接触贡献。 `latest_actor_targets`、`actuator_target_pose_gap` 和 `encoder_joint_delta_position_velocity` 分别是完整关节目标、其配置对应的脚底间隙，以及编码位置和速度块最大差。该类策略字段只在 SONIC 三组中有物理含义。
- `other_ground_force` 是除双足外的身体碰撞几何对地面法向作用。 `tail_joint_mse_rad2` 是 1.20 s 起全关节对合法参考的每步平均平方误差，之前标为 NaN。 `applied_torque_max_abs_per_step` 跨全部 29 台电机。
- [合成参考](deep-reference.npz) 含 `bad`、`legal`、它们的广义速度以及原帧率下的几何间隙。 `fixed-state-forces.npz` 的两个数组采用 `(状态, 力矩条件, 足)` 维序，力矩条件依次为原坏参考与同状态下修正参考，足索引依次为左和右。

### 数值精度

`time` 和 `time_policy` 保留原 float64。主实验与矩阵的部分大数组用 float32，包括足底间隙、足力、力矩、根高和倾角。100 mm 的间隙、力和逐拍诊断保留原 float64，大数组中的根部姿态和腿部力矩用 float32。固定状态输入、输出和参考快照保留原精度。发表的指标表来自原始精度的运行日志。

压缩包里的 `tools/verify_downloads.py` 从发布数据复算各组 4–40 Hz 足力 RMS、逐脚持续判据和 100 mm 逐拍筛查，并校验物理时间轴和文件哈希。 `tools/replay_fixed_states.py` 可使用同一 G1 模型复算 210 个状态及两套迭代上限。
