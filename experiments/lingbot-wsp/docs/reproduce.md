# LingBot-VLA WSP 复现步骤

[打开 Colab](https://colab.research.google.com/github/approchin/approchin.github.io/blob/main/experiments/lingbot-wsp/notebooks/LingBot_WSP_Reproduce.ipynb) · [候选与 BF16 扰动清单](../experiments/recipes/manifest.json) · [公开证据](../evidence/)

所有在线成绩采用 Robbyant 第一代无深度 LingBot-VLA 4B 的官方 `_rep` 策略和 RoboTwin 官方成功判据。策略以 BF16 运行，每次生成 50 步、每步 14 维的关节和夹爪指令。编辑与回滚在 CPU 完成，固定输入前向、渲染和闭环评测在 GPU 完成。先在同一张卡对一对场景验证链路，再增加任务和样本量。

## 1. 固定环境与原版权重

| 项目 | 固定来源 |
| --- | --- |
| LingBot-VLA 代码、归一化与部署 | [Robbyant/lingbot-vla @ fbf10a9](https://github.com/Robbyant/lingbot-vla/tree/fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef) |
| Robotwin 原版 FP32 权重 | [robbyant/lingbot-vla-4b-posttrain-robotwin @ 3e0c7c4](https://huggingface.co/robbyant/lingbot-vla-4b-posttrain-robotwin/tree/3e0c7c476bde3daaac00f79f3741a292a299f60a)，16,789,932,052 字节 |
| Qwen 配置、预处理器及分词器 | [Qwen2.5-VL-3B-Instruct @ 6628554](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) |
| RoboTwin 2.0、50 任务、步数上限 | [RoboTwin @ 13c3c47](https://github.com/RoboTwin-Platform/RoboTwin/tree/13c3c47ff4312dd62484bcd51be034af55c062d1) |
| 物体、机器人、Randomized 背景纹理 | [RoboTwin2.0 assets @ 981caec](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/981caecb31217ba118ceecacf6862efba036dc6c) |
| LeRobot 与 cuRobo | [LeRobot @ 0cf8648](https://github.com/huggingface/lerobot/tree/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5) · [cuRobo @ d64c4b0](https://github.com/NVlabs/curobo/tree/d64c4b005459db10c5dd867d8b30a87d5bda9bdb) |
| 策略运行时 | Python 3.12、Torch 2.8.0/cu128、Transformers 4.51.3、FlashAttention 2.8.3 |
| 仿真运行时 | Python 3.10、Torch 2.4.1/cu121、SAPIEN 3.0.0b1、MPlib 0.2.1、cuRobo 0.7.8 |

原版 `model.safetensors` SHA-256 为 `12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752`。预测量沿用 `robotwin_rep` 和 `bounds_99_woclip`。仿真采用 ALOHA AgileX、头部和双腕 RGB、官方 ray tracing、32 样本与 OIDN。[A100 策略包版本](runtime/policy_packages.txt) · [A100 仿真包版本](runtime/sim_packages.txt)

以下从仓库的 `experiments/lingbot-wsp/` 目录执行。建议为官方资产、环境和单个编辑版预留至少约 60 GB 工作空间。每个额外完整候选再占约 16.8 GB，轨迹、录像及原始观测的空间按样本数增加。历史 V1 用 L4，V2–V4 主要用 A100，Atlas 与专项使用 A100 和 L4。各对照两臂应使用同一物理 GPU。新 Colab VM 先通过真实 Vulkan 渲染检查，setup 中备用 Vulkan 用户态包只匹配已记录的 580.82.07 驱动。

```bash
export WSP_RUNTIME_ROOT=/content/lingbot_v1_wsp
export WSP_STAGE_LOCAL=1
root="$WSP_RUNTIME_ROOT"
src="$PWD/experiments"

# 在 GPU Colab 运行。准备本地官方权重、源码、资产和两套 Python 环境。
bash "$src/phase1/prepare_colab.sh" all

# 验证真实 NVIDIA Vulkan 图像，然后运行官方策略的一个闭环回合。
(
    export XDG_RUNTIME_DIR="$root/xdg-runtime"
    if [ -f "$root/graphics.env" ]; then source "$root/graphics.env"; fi
    unset DISPLAY
    pci=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -n 1)
    "$root/sim/bin/python" "$src/phase1/render_probe.py" \
        --pci "$pci" --output "$root/staging/render-probe"
)
bash "$src/phase1/run_baseline.sh" smoke
```

`prepare_colab.sh weights` 单独在 CPU Colab Linux 下载并校验原版，系统 Python 需 3.11 或以上。可把 `$root/model` 下三个文件复制到自有持久存储，再传到 GPU Colab 的同一路径。权重、结果与日志默认写入 Colab 本地目录，断开之前按需复制。GPU 的 `vla/bin/python` 可用来做 CPU 写入，下面的 CPU 专用环境则只装 NumPy。

```bash
python3 -m venv "$root/cpu"
"$root/cpu/bin/python" -m pip install 'numpy==1.26.4'
cpu="$root/cpu/bin/python"
"$cpu" "$src/restore_frozen.py" verify-recipes
"$cpu" "$src/restore_frozen.py" list

recipe=v1
candidate="$root/candidates/$recipe"
"$cpu" "$src/restore_frozen.py" restore "$recipe" \
    --base-dir "$root/model" --output-dir "$candidate"
sha=$("$cpu" "$src/restore_frozen.py" sha "$recipe")
```

每个小型 NPZ 保存需要改变的 FP32 字节偏移和 XOR 掩码。恢复时读取原版对应字，逐字应用变换，流式核对整个输出的 SHA-256，再发布独立候选目录。添加 `--reverse` 并以相应候选为输入可字节级还原原版。原版的张量头、模型配置、精确候选端点、FP32 与 BF16 支持大小和扰动范数见清单。冻结候选复现无需 API 调用。

## 2. Clean 基线、V1–V4 与对照

1. `bash "$src/phase1/run_baseline.sh" baseline` 用 Clean、unseen、`run_seed=0` 各跑十局按铃、挂杯、开微波炉。模型初版诊断使用这 30 局。V1 的十对按铃复测另有同噪声原版。
2. V1 先用 Clean、unseen、`run_seed=0` 的 10 对开发场景复跑。V2、V3 的专项试跑以相同流程运行三个任务，每项三局。V2/V3/V4 的 50 项筛查使用 `run_seed=1`、每任务一局。根据实际专家接受的种子和首帧哈希选择共同场景。
3. 配对脚本记录首组三路 RGB、14 维状态、指令、场景参数及每个共享动作块的 BF16 初噪种子和张量哈希。先看 `matched_exactly`、`pairs_on_different_physical_gpu` 和 `mismatches`，再读四格转移、绝对胜局变化和每任务覆盖。预检异常单列。出现错配时保留已有回合与日志，用已核验原版回执或共同专家接收场景重新运行双方，禁止用错配结果填写分数。[共同场景恢复](../experiments/phase3/run_expert_repair.sh) · [回执复用](../experiments/phase3/reuse_common_scene.py)
4. V3 随机对照 `v3_random` 使用固定方向种子 134509、相同 292 个位置和近等 BF16 L2，筛查挂杯、微波炉、按大小排列积木、旋转二维码和放罐入篮。V4 均匀缩小对照 `v4_uniform` 与定向 V4 共享四个保持任务和两个原父本退步任务，按成功状态投影误差校准缩小量。两者先在六个共同开发例上比较，再扩大 V4 到 50 个任务。共享噪声通过双方实际执行到的共同查询核验。

```bash
# V1 十对开发场景。候选目录和 sha 取步骤 1 的恢复结果。
WSP_PANEL_EPISODES=10 WSP_PAIR_TASKS=click_bell WSP_PAIR_PURPOSE=pilot \
    WSP_SAVE_DEV_OBS=1 DEV_RUN_SEED=0 \
    bash "$src/phase3/run_task_panel.sh" v1 dev "$candidate" "$sha"

# V2/V3/V4 全套一局筛查。例子以恢复好的 v4 为候选。
variant=v4
candidate="$root/candidates/$variant"
sha=$("$cpu" "$src/restore_frozen.py" sha "$variant")
DEV_RUN_SEED=1 WSP_PANEL_EPISODES=1 WSP_PAIR_TASKS=all \
    bash "$src/phase3/run_task_panel.sh" "$variant" dev "$candidate" "$sha"
```

也可用 `run_task_shard.sh panel_01` 至 `panel_08` 分批执行。每批同卡完成两臂后用 `aggregate_shards.py pack` 保存配对应答，再用 `aggregate_shards.py aggregate` 按固定 50 项任务表重算。每任务一个场景的总分用于开发筛查。历史 V3 挂杯留出两臂各 10 局中仅 8 局严格相交，完整独立估计需要共用预检回执。

### 从模型诊断重做直接写权重

- `run_task_panel.sh` 设置 `WSP_SAVE_DEV_OBS=1` 保存开发观测。用 [replay_probe.py](../experiments/phase2/replay_probe.py) 回放相同输入和 BF16 初噪，原版动作应逐字节复现。挂杯与微波炉可用 [run_target_probe.sh](../experiments/phase3/run_target_probe.sh) 和 [replay_task_probe.py](../experiments/phase3/replay_task_probe.py) 添加杯架接触、松爪和微波炉门轴记录。
- V1–V3 的历史编辑由 GPT-6.2 Astra 使用显式开发资料、权重名称/小切片和 CPU 张量工具提出。新编辑用 [astra_edit.py](../experiments/phase2/astra_edit.py) 与 [loop_editor.py](../experiments/phase3/loop_editor.py)。有针对性的后续输入由 [make_feedback.py](../experiments/phase3/make_feedback.py) 从核验过的配对记录生成。使用自己的 `OPENAI_API_KEY` 或 Colab Secrets，调用者设置新请求的 API 预算。新推理可提出不同的张量修改。历史精确候选用上述冻结差分。
- V4 在叠三个碗和旋转二维码的原版成功轨迹上抑制 V2 的投影改动，在放面包、放罐、移订书机、放物体到支架的 V2 成功轨迹上保护已奏效的读出。叠两个碗和每项预留的固定动作块用于诊断。先用 [replay_projection_repair.py](../experiments/phase3/replay_projection_repair.py) 采集原版确切动作和 `10×50×768` 投影输入。用 [fit_projection_repair.py](../experiments/phase3/fit_projection_repair.py) 在 `CUDA_VISIBLE_DEVICES=''` 下解线性系统，写出定向及均匀版 action head。再以 `--heads` 对比保留输入的整段动作，执行同场景闭环复验。长期开发证据必须保留修复、退步和失败的回放记录。

用重新生成的 V2 成功轨迹拟合 V4，可先运行这 7 项开发对照。在已核验原版接受场景上复跑双方，再生成固定帧清单。以下命令要求每个需保护的模型臂完成原有成功行为。

```bash
vla="$root/vla/bin/python"
parent="$root/candidates/v2"
projection="$root/staging/v4-fit"
panel="$projection/panel"
parent_sha=$("$cpu" "$src/restore_frozen.py" sha v2)
tasks=stack_bowls_three,rotate_qrcode,place_bread_basket,place_can_basket,move_stapler_pad,place_object_stand,stack_bowls_two
WSP_PANEL_ROOT="$panel" WSP_PANEL_EPISODES=1 WSP_PAIR_TASKS="$tasks" \
    WSP_SAVE_DEV_OBS=1 DEV_RUN_SEED=1 \
    bash "$src/phase3/run_task_panel.sh" v2 dev "$parent" "$parent_sha"
"$cpu" "$src/phase3/prepare_projection_manifest.py" \
    --original "$panel/dev/original" --edited "$panel/dev/v2" --output "$projection/manifest.json"
probe=(--original "$root/model" --parent "$parent" --lingbot-root "$root/lingbot-vla" --manifest "$projection/manifest.json")
"$vla" "$src/phase3/replay_projection_repair.py" "${probe[@]}" --output "$projection/probe"
CUDA_VISIBLE_DEVICES='' "$cpu" "$src/phase3/fit_projection_repair.py" \
    --probe "$projection/probe" --output "$projection/fit"
"$vla" "$src/phase3/replay_projection_repair.py" "${probe[@]}" \
    --heads "$projection/fit/heads.npz" --output "$projection/replay"
"$cpu" "$src/phase2/weight_edit.py" apply --base-dir "$root/model" \
    --plan "$projection/fit/repair_plan.json" --output-dir "$projection/candidate"
```

根据新采集到的开发状态拟合的候选可能不同于冻结 V4。完全复现历史候选时使用 `restore_frozen.py restore v4`。

## 3. Randomized 原版图谱

固定 `demo_randomized`、`unseen`、`run_seed=31`，每任务从候选种子 `3200000` 由官方专家预检开始。原版计划为 50 项各 100 局。六局小试含按铃、微波炉、叠三个碗各两局。公开快照为 [逐任务表](../evidence/atlas/task_summary.csv) 与 [逐局表](../evidence/atlas/trials.csv)。

```bash
sim="$root/sim/bin/python"
base_sha=$("$cpu" "$src/restore_frozen.py" sha original)
atlas="$root/failure_atlas"
"$root/vla/bin/python" "$src/atlas/freeze_original.py"
"$sim" "$src/atlas/prepare_randomized.py" \
    --robotwin-root "$root/RoboTwin" --receipt "$atlas/official_randomized_textures.json"

bash "$src/with_policy.sh" original "$root/model" "$base_sha" 8040 \
    bash "$src/atlas/run_pilot.sh"

# 任选追加目标。复跑从上一批有效回合继续。
bash "$src/with_policy.sh" original "$root/model" "$base_sha" 8040 \
    "$sim" "$src/atlas/run_sweep.py" --runtime-root "$root" --target-total 1050 --workers 1

"$sim" "$src/atlas/summarize.py" "$atlas/runs" --output "$atlas/summary.json"
```

纹理提取器核对固定 ZIP64 目录和 1,000 张测试纹理的校验值。`episode.json` 是正式提交记录，`trajectory.jsonl` 保存政策查询、输入摘要和动作，`physics.jsonl.gz` 保存每步只读的 TCP、目标位姿和碰撞接触。官方视频可能在动作块内重复同一帧。判定触发阶段应查动作步索引和物理轨迹。保留 `infra_errors.jsonl` 并明确计数。用 [snapshot_baseline.py](../experiments/atlas/snapshot_baseline.py) 声明累计提交与增量，新的 VM 用 [restore_baseline.py](../experiments/atlas/restore_baseline.py) 按时间序列恢复和逐文件审计。并发扩展前以 [check_policy_interleave.py](../experiments/atlas/check_policy_interleave.py) 核验交错请求的动作和初噪字节，记录实际动作步数及策略查询数。

## 4. 按铃专项和独立对照

1. 用 Randomized 的左、右臂开发回合定位闭爪后悬停，先量世界坐标的夹爪与铃顶偏差、触点和后续下压。用 [capture_specialty.py](../experiments/atlas/capture_specialty.py) 保存实际原版请求，用 [replay_bell_q1_counterfactual.py](../experiments/atlas/replay_bell_q1_counterfactual.py) 复验 Q1 前缀和初噪，比较方向与保护样本。记录动作预测、物理接触和成功三层证据。
2. 用 [compile_bell_hover_unit.py](../experiments/atlas/compile_bell_hover_unit.py) 等历史开发代码把触发与读出改写到 Action Expert 第 35 层的单元 1648 和 1906。双侧候选 `bell_bilateral` 共 4,608 个 FP32 词改动，可由冻结差分精确生成。对应的随机方向 `bell_random_13/29/47` 在每个单元及其每个矩阵内匹配 FP32 支持和范数，实际 BF16 量见清单。反向 `bell_reverse_readout` 保持门控和上投影，翻转程序写入的下投影读出。`bell_left_only` 和 `bell_right_only` 保留单侧候选。一并记录无匹配的 BF16 范数误差。
3. 48 对公开验证为独立的开发筛查之后阶段，按 24 再扩到 48，使用既有候选并校验同场景、首观测和 BF16 噪声。公开运行窗口为 732。逐场结果与动作量见 [public48_trials.csv](../evidence/bell/mechanism/public48_trials.csv)。[原版采集和配对入口](../experiments/atlas/run_bell_independent_validation.py)
4. 正式主对照用 150 个新 Randomized、unseen 场景。原版和冻结候选覆盖全部 150，三组随机、反向和两个单侧消融用同一组预定 40 个排序中点。总计 540 局。每组报告修复、退步、保留、共同失败和原始分母，主对照用配对区间及精确 McNemar。左右臂报告独立分母，原版无失败的组没有修复率。失败模式与 Q1 动作诊断限于有相应观测并通过一致性核验的有效子集。[公开统计](../evidence/bell/independent_aggregate.json) · [固定分析规则](../experiments/recipes/bell_analysis.json)

可用以下入口建立一组新的独立复测。仅将自己生成的模拟器预检回执交给评测者，以前的公开开发、Atlas、验证及既往独立窗口纳入排除表。评测者在独立帐户保管清单，预检只走官方专家接受流程，策略调用数为 0。同一账号的目录权限只提供流程隔离。四组窗口及有效种子、首帧指纹互斥。历史私有清单不作为公开复现输入。

```bash
# 准备阶段。将实际观测过的轮次和有重复风险的来源写入你自己的排除清单。
"$sim" "$src/atlas/split_manifest.py" template plan
"$sim" "$src/atlas/collect_split_preflights.py" template
"$sim" "$src/atlas/bell_final_locked_study.py" preview

# plan.json 由实际官方预检回执填写。变量指向评测者自己的工作目录。
study="$root/evaluation/new_bell"
windows="$src/recipes/bell_public_windows.json"
"$sim" "$src/atlas/split_manifest.py" lock \
    --plan "$study/plan.json" --private "$study/private.json" --public "$study/public.json" \
    --observed-registry "$windows" --observed-registry "$study/exposures.json"
"$sim" "$src/atlas/split_manifest.py" freeze \
    --private "$study/private.json" --public "$study/public.json" \
    --arms "$src/recipes/bell_arms.json" --analysis-plan "$src/recipes/bell_analysis.json" \
    --observed-registry "$windows" --observed-registry "$study/exposures.json"
```

将 freeze 输出的候选锁 SHA-256 保存在独立评测者处。每次用 `with_policy.sh` 启一个模型服务，原版、proposed 和六组控制用 [bell_arms.json](../experiments/recipes/bell_arms.json) 的名称和权重指纹，调用 `bell_final_locked_study.py run-arm`。该工具只执行其被冻结的配对分配，支持重复调用重试相同回执。再在 CPU 用相同回执和 `bell_final_locked_study.py verify` 校验全覆盖、设备、官方指令和共享噪声前缀，取得汇总统计。常规两臂同一完整回归面板用 [run_locked_scene.py](../experiments/atlas/run_locked_scene.py) 与 [summarize_locked_pairs.py](../experiments/atlas/summarize_locked_pairs.py)。已观察压力场景继续作为回归诊断，另行统计预先隔离的新场景。[锁定评测入口](../experiments/atlas/bell_final_locked_study.py)

例如以 `proposed` 服务执行其分配，端口、候选路径及锁摘要与实际本地运行一致。其他模型臂沿用其各自的名称与冻结指纹。

```bash
arm=proposed
candidate="$root/candidates/bell_bilateral"
sha=$("$cpu" "$src/restore_frozen.py" sha bell_bilateral)
# lock_sha 为 freeze 返回的候选锁摘要。
study_args=(--private "$study/private.json" --public "$study/public.json"
    --plan "$study/plan.json" --result-root "$study/results" --expect-candidate-lock "$lock_sha"
    --observed-registry "$windows" --observed-registry "$study/exposures.json")
bash "$src/with_policy.sh" "$arm" "$candidate" "$sha" 8040 \
    "$sim" "$src/atlas/bell_final_locked_study.py" run-arm "${study_args[@]}" \
    --lingbot-root "$root/lingbot-vla" --robotwin-root "$root/RoboTwin" --arm "$arm" --port 8040
# 八个模型臂全部跑完，再汇总。
"$sim" "$src/atlas/bell_final_locked_study.py" verify "${study_args[@]}"
```

## 5. 机制、负结果与组合

| 研究 | 复现入口和可核验输出 |
| --- | --- |
| Atlas 成败归因与双臂提举 | [逐步审计](../experiments/atlas/inspect_failure_candidates.py)、[物体操作诊断](../experiments/atlas/measure_atlas_manipulation.py)、[联合表](../experiments/atlas/assemble_observed_failure_atlas.py)。按实测时间顺序区分尚无接触、接触不足、松爪条件不满足以及未分类。 |
| 挂杯 V3 | 恢复 V2、V3、V4 在既有 Clean 场景复测。针对释放前重新定位抓握和杯架接触，见 [释放阶段](../experiments/atlas/derive_hanging_mug_release_phases.py)、[读出效应](../experiments/atlas/measure_hanging_mug_v3_readout_effect.py)、[Q6 捕获及前向](../experiments/atlas/recapture_hanging_mug_q6.py)、[分量消融](../experiments/atlas/replay_hanging_mug_v3_components.py)。同场景的少量修复、动作回放和新组合各保留自己的样本数。 |
| 按闹钟 | 从原版成败轨迹定位 Q1 的持续抬升，跟踪实际 TCP、关节目标、首次接触和保护前缀。分开复跑 [读出负结果](../experiments/atlas/alarmclock_readout_ablation.py)、[图像条件](../experiments/atlas/alarmclock_observation_probe.py)、[缓存键替换](../experiments/atlas/alarmclock_prefix_probe.py)、[查询范围](../experiments/atlas/alarmclock_context_queries.py) 和 [Q1 反事实](../experiments/atlas/replay_alarmclock_q1_counterfactual.py)。可恢复 `clock_v4`、`clock_v5_l4`、`clock_v6_l4` 重做开发对照。[闹钟闭环入口](../experiments/atlas/run_alarmclock_edit_trial.py) |
| 双瓶开发 V1–V3 | 比较夹爪空闭、初始搬运、瓶位移与双手保持，先做相同输入动作反事实，再恢复 `bottle_v1/v2/v3` 逐一闭环。历史三种候选未修复各自测试的目标失败。[几何前缀回放](../experiments/atlas/replay_bottle_precontact_geometry.py) · [开发闭环](../experiments/atlas/run_bottle_exploration_round.py) |
| 锤击开发 | `hammer` 复现已写入的候选。匹配种子、指令、首帧和共享噪声后两版仍超时。固定帧修正量和闭环的首次触块沿 X 偏差分别记录。[写入](../experiments/atlas/hammer_write.py) · [闭环](../experiments/atlas/run_hammer_edit_trial.py) |
| 微波炉 | 记录低门角停滞、再张爪、重新接触及门角增量。冻结门槛要求至少两个同资产低角恢复例，外加两个近角停滞对照。先做开发行为筛查，门槛达到后才进入下一步权重写入。[采集](../experiments/atlas/collect_microwave_pilot.py) · [恢复判定](../experiments/atlas/measure_microwave_recovery.py) · [激活对照](../experiments/atlas/plan_microwave_activation_pairs.py) |
| 组合 | 以同一原版比较各补丁的词位置与 BF16 有效变化。用 `restore_frozen.py overlap bell_bilateral clock_v6_l4` 可直接检查共同改动位置。历史检查验证了 Bell 与 Clock 的参数级不重叠和可逆性，同时保留 Bell 和 Hammer 的重叠拒绝。组合的统一 checkpoint 与闭环泛化需要对应的仿真结果。[参数重叠](../experiments/atlas/audit_public_patch_overlap.py) · [组合检查](../experiments/atlas/check_bell_clock_composition.py) |

专项诊断脚本中的历史 `run_seed` 和已观察开发场景用于对照归档。涉及全量原生前向的脚本需要自己的轨迹、观测包以及与对应运行一致的设备；运行前用 `--help` 核对输入模式。已完成、失败、中断和后续计划的范围请对照公开报告与证据目录。

## 上游许可

LingBot-VLA 固定提交采用 Apache-2.0，发布权重的说明也声明项目使用 Apache-2.0。RoboTwin 固定代码采用 MIT。原始许可随包附上。模拟所需资产、预处理组件、Vulkan 用户态包、LeRobot、FlashAttention、cuRobo 由原发站点下载，依各自条款。cuRobo 此提交的 NVIDIA 许可限非商业研究或评测。下载的官方文件沿用原路径和原通知。[LingBot-VLA 许可](https://github.com/Robbyant/lingbot-vla/blob/fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef/LICENSE) · [模型卡](https://huggingface.co/robbyant/lingbot-vla-4b-posttrain-robotwin/blob/3e0c7c476bde3daaac00f79f3741a292a299f60a/README.md) · [RoboTwin 许可](https://github.com/RoboTwin-Platform/RoboTwin/blob/13c3c47ff4312dd62484bcd51be034af55c062d1/LICENSE) · [cuRobo 许可](https://github.com/NVlabs/curobo/blob/d64c4b005459db10c5dd867d8b30a87d5bda9bdb/LICENSE)

[随包 LingBot-VLA 许可](licenses/LingBot-VLA.txt) · [随包 RoboTwin 许可](licenses/RoboTwin.txt)
