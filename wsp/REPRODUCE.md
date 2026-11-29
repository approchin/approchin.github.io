> 网页版保留完整步骤。文中的实现和固定版本配置链接指向[复现仓库](https://github.com/approchin/lingbot-wsp)（仅仓库授权用户可访问）；逐局汇总、视频及复验边界可在本页直接查看。

# LingBot-VLA WSP：Phase I 复现指南

这里发布的是原版 Randomized 评测入口、输入版本、离线核验工具和验收条件，不是云端安装镜像或恢复授权。正式研究范围是 RoboTwin 仿真，未进行实体机器人实验。冻结发现集有 **302/5,000 局**：50 项均已覆盖（各 3–8 局），259 成功、43 个策略失败。5,000 局基线尚未完成；后继混合批次、Clean、同种子诊断、CPU 工程测试和专家失败不增加该分母。尚无经过确认的完整权重编辑、盲测修复或跨任务泛化结论。

## 1. 只读入口

从 `repro/` 执行以下命令。不需要模型、模拟器、联网或 GPU：

```bash
sha256sum -c SHA256SUMS
python3 -B check_release.py
```

[来源记录](https://github.com/approchin/lingbot-wsp/blob/main/repro/SOURCE_PROVENANCE.md)说明哪些字节与封存件相同、唯一的路径适配，以及哪些运行器因涉及私有环境或正式启动而未发布。[版本与素材校验值](https://github.com/approchin/lingbot-wsp/blob/main/repro/config/runtime-pins.json)、[观测到的 Python 包版本](https://github.com/approchin/lingbot-wsp/blob/main/repro/config/package-fingerprint.json)和[纹理逐件 SHA-256](https://github.com/approchin/lingbot-wsp/blob/main/repro/config/official_randomized_textures.json)是配置依据。项目的原始归档及盲测输入不在此目录；发布证据请见[上一级证据目录](data/verified-summary.json)。

上面的只读检查和原统计工具用 Python 3.10+ 标准库；离线 A/A 审计的 `compare_baseline_replay.py` / `phase1_aa_validate.py` 需用 Python 3.11+（后者另需 NumPy）。仿真和策略进程仍按下文各用自己的解释器。

## 2. 固定输入与验收环境

| 组件 | 固定来源或现场指纹 |
| --- | --- |
| LingBot 上游 | [LingBot-VLA `fbf10a91`](https://github.com/Robbyant/lingbot-vla/tree/fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef)；原 `deploy.lingbot_robotwin_policy_rep`、原 `robotwin_all_new.json` 归一化、BF16、50 步动作块 |
| 原版权重 | [LingBot-VLA 4B RoboTwin `3e0c7c47`](https://huggingface.co/robbyant/lingbot-vla-4b-posttrain-robotwin/tree/3e0c7c476bde3daaac00f79f3741a292a299f60a)，第一代 no-Depth；仅一件 `model.safetensors`，16,789,932,052 字节，SHA-256 `12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752`；两份配置另验 |
| RoboTwin | [RoboTwin `13c3c47f`](https://github.com/RoboTwin-Platform/RoboTwin/tree/13c3c47ff4312dd62484bcd51be034af55c062d1)；官方 `script/eval_policy.py`、`aloha-agilex`、`demo_randomized`、`unseen`，以 50 项官方步数清单为准 |
| 配套源码 | [LeRobot `0cf86487`](https://github.com/huggingface/lerobot/tree/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5)，[cuRobo `d64c4b00`](https://github.com/NVlabs/curobo/tree/d64c4b005459db10c5dd867d8b30a87d5bda9bdb)；从各自固定提交准备安装，cuRobo 在 RoboTwin 的 `envs/curobo` 下构建 |
| Processor 与资产 | [Qwen2.5-VL-3B-Instruct `66285546`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) 的七个处理器文件，经 `QWEN25_PATH` 显式选择；[RoboTwin2.0 资产 `981caecb`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/981caecb31217ba118ceecacf6862efba036dc6c) 的 `embodiments.zip`、`objects.zip` 以及 `background_texture.zip` 的官方 unseen 子集 |
| 策略解释器 | Python 3.12.3、Torch 2.8.0+cu128、torchvision 0.23.0+cu128、Transformers 4.51.3、flash-attn 2.8.3、NumPy 1.26.4、WebSockets 15.0.1、msgpack 1.1.1 |
| 仿真解释器 | Python 3.10.18、Torch 2.4.1+cu121、torchvision 0.19.1+cu121、SAPIEN 3.0.0b1、MPlib 0.2.1、cuRobo 0.7.8（用固定提交验证）、SciPy 1.10.1；还需 FFmpeg、Vulkan 和匹配的 NVIDIA 驱动 |

两套解释器分开，不将历史包名表当作可直接安装的依赖锁。原实机是 A100-SXM4-40GB、驱动 580.82.07（CUDA 编译器 12.8、GCC/G++ 12、A100 CUDA 编译架构 8.0）；记录的 Python 包数量是仿真 164、策略 110，其中包含与模型无关的环境包、本地构建包。仿真执行须核查导入的实际文件而不只是包名；历史安装按固定 RoboTwin 官方安装器的两处兼容修正处理 SAPIEN URDF/SRDF UTF-8 读取、MPlib `plan_screw` 退出条件，并用官方配置生成脚本定位 embodiment。不要任意改 planner、任务或打分代码；如环境、构建或数据文件不同，记录差异并重新验收，不能认为版本名相同就等价。

1. 从上游取得固定提交和素材，遵循原分发许可。加载前在目标机重算实体权重、配置、processor、归一化、任务及资产摘要；权重与配置应只读，不用 LFS 指针、小规格 checkpoint、混合模型文件或缓存标记代替真实文件。`paired_eval.py serve` 自身也会检查权重及配置 SHA-256；应另比对该服务实际加载路径和现场部署收据。
2. 验证两个资产 ZIP 的大小和 SHA-256 再解包。正式纹理只用 `assets/background_texture/unseen` 中 `0.png`–`999.png`，不是训练纹理或全 ZIP。逐件比对配置中 1,000 份大小与哈希；只验证文件数量或大小不够。原 [纹理工具](https://github.com/approchin/lingbot-wsp/blob/main/repro/evaluator/atlas/prepare_randomized.py)以固定 ZIP64 目录、成员表和 CRC 检查取回素材；已有目录时它逐张核对哈希。运行会在缺素材时联网并写入目标，只允许对自己明确获准的独立环境手工运行；请将已核对的历史收据另存到该环境，勿修改仓库副本或旧运行目录。该工具不参与 `check_release.py`。
3. 用 `nvidia-smi` 与 `vulkaninfo --summary` 核对实际分配设备、驱动、Vulkan physical device/ICD；不能接受 CPU 渲染器回退。无头渲染需有效且私有的 `XDG_RUNTIME_DIR`。在 RoboTwin 根目录让仿真解释器执行官方 `script/test_render.py`，确认 `Render Well`，并在真实 Randomized 场景取得三路尺寸正确、有限、非恒定 RGB 和稳定的对比指纹。一个合成场景里的单帧、`torch.cuda.is_available()` 或 Vulkan 列出 NVIDIA 都不能取代这个场景验证。对需要规划器的真实任务确认 cuRobo 导入、设备、碰撞资产和运动规划能实际运行；对复建环境记录对象文件/顺序、纹理、场景布置及对比结果。
4. 可以先只读取官方目录，确认其 50 项任务和上限（`ROBOTWIN_ROOT` 为独立固定检出）：

   ```bash
   python3 -B evaluator/phase2/paired_eval.py catalog --robotwin-root "$ROBOTWIN_ROOT"
   ```

## 3. 实际闭环、场景选择及计分

[基线入口](https://github.com/approchin/lingbot-wsp/blob/main/repro/evaluator/atlas/run_baseline.py)使用 [Phase I 适配器](https://github.com/approchin/lingbot-wsp/blob/main/repro/evaluator/phase1/phase1_eval.py)调用官方仿真评测器；`paired_eval.py serve` 承载原模型，`paired_eval.py eval` 是历史 **Clean** 配对入口，不能代替 Randomized 入口。候选先用官方专家原实现执行，只有 `plan_success` 且 `check_success()` 才获得策略资格。随后在同候选 seed 的新场景，用原逻辑生成/选择 `unseen` 指令（候选池 100）；不得用专家轨迹当策略动作、把“专家能做”当策略成功，或改写任何官方终止条件。

每次查询传递高位与左右腕三路 RGB、官方关节动作状态向量及任务语言。客户端按 `wsp-pair-v1` 与任务、**实际**场景 seed、chunk 索引派生初噪 seed；服务据此采样并核验策略真正消耗的 `[1,50,75]` BF16 初噪。每次查询保留初噪及三路图像/状态的摘要。收到完整 `50×14` 后，闭环逐动作交给原 `take_action`，按 `eval_success` 或原任务上限收尾。动作结束采集实测关节、末端、物体、手指和接触等，接触是抓持代理，不能恢复物理子步或确认失败机制。视频在两次查询之间可能复用画面；解释接触时以物理采样和官方标签为准。

- 每个任务 `run_seed=31`，先尝试 `3,200,000`（`100000*(1+run_seed)`），按官方候选顺序走，下一请求从上一局的 `actual_seed+1` 开始；每次请求范围是 `[requested_seed, requested_seed+200)`。回合唯一键为 `(task, actual_seed)`；记录请求值、实际值、Python RNG、拒绝/异常及命中的恢复规则。
- 保留官方成功与失败。基础设施故障和专家拒绝单独记入阶段/异常日志，不是策略失败，也不算有效回合。异常后以前移作为恢复时，必须保留原候选、两个独立尝试、适用的原始错误与前移日志；历史规则只匹配特定 `expert_play` 的预抓取目标缺失，不适用于其他异常。保留未提交的尝试，不改写为成功或静默删掉失败。
- 完整设计为 50 项 × 100 个有效回合。每任务成功率是官方成功数 / 该任务已计分回合数，附 Wilson 95% 区间；失败模式构成以该任务真实策略失败为分母。目标模式还应报告在全部有效回合的发生率；证据不足保留 `unclassified`。后来离线旁注不改变原官方标签，也不代表重跑。没有分母时报告缺项，不用零代填。
- 将 `[3,200,000, 3,299,999]` 的整个名义块保留给发现/筛查。任何最终测试都排除已见和已筛的同任务根 seed，不随 Clean/Randomized、指令、模型版本或 split 名称放宽。用 [隔离核验](https://github.com/approchin/lingbot-wsp/blob/main/repro/offline/audit_split_isolation.py)检查如下载后经核验的 `snapshot_manifest.json`、`episode.json` 和同任务三路初始 RGB/状态指纹，显式加 `--reserve-run-seed 31`，并核查不同 seed 是否实际得到相同场景配置。新 Randomized seed 仍来自同一分布；OOD 另立配置和分布。候选权重及协议锁定后，由独立方在受限存储持管测试明细，确认无泄漏后才运行；共享账号/文件系统只构成流程盲，不能宣称技术隔离。此发布不包含真实盲测种子，不将旧 `holdout` 参数视为独立性证明。

### 已获当前许可后，独立单局诊断的原入口

以下只是入口说明，不含环境申请、调度、正式续跑或授权。仅在你已确认归属、空闲且已获许可的独立环境手工使用。选择一个从未用于正式计分的、尚不存在的单局输出目录；`DIAGNOSTIC_PORT` 须是该环境专用空闲回环端口。不要用现行评测服务、已安装的旧监听、共享的正式目录或尚在运行的进程。每个带外许可是独立 A/A leg 的先决条件，不能用这段命令代替。

在策略解释器下手工启动服务，核验本次实际 GPU、权重摘要、部署 commit 和 BF16 回执：

```bash
QWEN25_PATH="$WSP_PROCESSOR" "$POLICY_PYTHON" -B evaluator/phase2/paired_eval.py serve \
  --variant original --expected-sha 12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752 \
  --lingbot-root "$LINGBOT_ROOT" --checkpoint-dir "$WSP_CHECKPOINT" --port "$DIAGNOSTIC_PORT"
```

在另一个仿真解释器中跑一次有界回放。`TEXTURE_RECEIPT` 是上节核验后的副本；显式传它和端口。

```bash
OMP_NUM_THREADS=4 PYTHONHASHSEED=0 "$SIM_PYTHON" -B evaluator/atlas/run_baseline.py \
  --task click_bell --max-new 1 --lingbot-root "$LINGBOT_ROOT" --robotwin-root "$ROBOTWIN_ROOT" \
  --texture-receipt "$TEXTURE_RECEIPT" --port "$DIAGNOSTIC_PORT" --output-dir "$DIAGNOSTIC_OUTPUT"
```

留下实际退出状态和输出；正常关闭自己的诊断进程。原入口只保证部分历史字段，不含实机 A/A 所需的完整输入/动作尾。历史实测：独立 A100 原 BF16 `click_bell` 在相同已见 seed `3,200,000` 以 55 步、2 次查询成功；两次查询的三路图像/状态摘要、BF16 初噪记录、55 条已执行动作与实测关节状态对齐。它未比较未执行的末块 45 行，没有增加正式样本，也不能代替完整 A/A。

## 4. 从 302 续跑：当前不放行

302 是原协议闭合访问的**分析边界**，不是同一时刻在旧机取得的终态磁盘快照。后来同目录的 8 局访问及其他来源的后继批次隔离，不能把更晚的游标、协议或文件写回原分支。取用原封存件须依既有授权的保管渠道；本仓库没有保管地址、恢复包本体、签发器、自动启动/租卡代码或评测凭据。

1. **先确认授权和目标。** 目标是项目当前获准、其它写入者和诊断进程已排空、可独占的运行时。要独立核实归属、旧进程退出/闭合访问、实际设备、监听者及时间窗。探针超时、旧锁文件、旧回执、内容相同或一个端口打开均不能证明交接完成。恢复包、原封存文件、混合写入目录、实机诊断和新正式输出相互独立，禁止通过链接解析回旧目录。实际调度器不会传入纹理路径及策略端口：worker 会对真实的 RoboTwin 根相邻 `failure_atlas/official_randomized_textures.json` 取收据，正式服务须在自己的网络上下文独占 `127.0.0.1:8040`。
2. **核对恢复材料。** 派生包 163,388,167 字节，SHA-256 `25ce03a3bc6206773392ec87aeda083fe84ab0d47e7e9005cd5012431906e1ef`；其内部索引 SHA-256 `c0eceebc49cd55afc075f878dcada3248e008ad9ae8c3d2c382f006ff8efab01`。当时两段均独立回读并拼接核验；不能用单段、混合归档或仅计数日志恢复。原 CPU 暂存核对 2,379 个状态文件（含 2,114 个逐局工件）、76 条闭合访问、50 项候选和 352 份 RNG。47 项用末局实际 seed 加一与该局结尾 RNG；3 项继续 271 局归档中的有效游标：闹钟 `3200007`、微波炉 `3200013`、柜子 `3200158`。已核对 7 个前移标记、56 个未提交候选的拒绝证据；不能让后继错误越过原柜子游标。只恢复加载输入，不恢复内存里的延期集合。恢复包刻意没有原终态启动器所要求的 `snapshot_manifest.json`，不要补造；[严格游标核验](https://github.com/approchin/lingbot-wsp/blob/main/repro/offline/verify_phase1_resume_evidence.py)只适用于有相应真实归档清单的源输入，对原件的闭合计数也不等同于实际进程离场。
3. **真实 A/A 与交错验收。** 在独立诊断环境重放冻结发现集 `click_bell/000`（早停 55 步、2 查询）与 `beat_block_hammer/000`（失败到 400 步、8 查询），每例两个独立 leg，均从 `3200000` 起，诊断不计分。每 leg 都需从独立渠道取得当前许可及摘要，封存完整三路 RGB、状态、准确语言、实际 BF16 噪声字节、完整 `50×14` 响应、执行动作、动作后物理、成绩、渲染器和退出记录。历史仅有部分字段、摘要和首末关键帧，不能逆推出原始请求或未执行的动作。可用[只诊断采集模块](https://github.com/approchin/lingbot-wsp/blob/main/repro/offline/phase1_aa_capture.py)和[内容比较器](https://github.com/approchin/lingbot-wsp/blob/main/repro/offline/phase1_aa_validate.py)逐字段对账；内容相同也不验证现场身份，CPU 替身更不算实跑。同机验收要与历史 GPU 身份一致；不同 GPU 只可在独立批准与重新制定的验证条件下先采集，不能走同机验收捷径。正式策略服务须与诊断服务分开，在当前目标实例用[离线输入转换](https://github.com/approchin/lingbot-wsp/blob/main/repro/offline/prepare_phase1_interleave_inputs.py)从两条不同的新采集请求取得固定夹具，再用[双客户端验证](https://github.com/approchin/lingbot-wsp/blob/main/repro/evaluator/atlas/check_policy_interleave.py)检查交错 `reset`/`infer` 时原 BF16 服务的动作与实际初噪摘要；此检查调用服务，不在任何正式 worker 已在用的服务上进行，也不能复用历史交错收据。
4. **仍需正式独立放行。** 独立见证须绑定两任务 × 两个 leg 的实际执行、封存与运行身份；还要另核验正式服务、当前项目端点/算力与预算授权（或明确批准的非计费资源）、实际速率/余量和备份时间。原规划在计费目标上要求调度前 600 秒内复核，并在派发窗后留至少 1,800 秒排空和归档。首批规划每访问 4 局、2 worker、最多 8 个新增，提议的派发窗不得超过 7,200 秒且实际窗口另批，由原调度器的最低已完成任务优先规则推进。这些是原规划边界，不是今天的批准。没有实现将独立见证、正式服务、当前授权与实际资源窗口合并验真的可信放行流程；**本仓库不提供正式启动命令，不授权续跑**。条件失效时不发新任务；保存已取得的自有工件，不自动重试、换机型、租用或转移额度。
5. **归档再计分。** 保留每候选接受/拒绝记录、真实失败、基础设施日志及每个访问退出状态。每局正式原始组为 `episode.json`、`input.json`、`trajectory.jsonl`、`atlas.json`、`physics.jsonl.gz`、`keyframes.npz`、`video.mp4`。核对 `(task, actual_seed)`、相邻请求索引、官方终止、遥测步数及 SHA；确认历史逐件不变、阶段/错误/访问日志按字节前缀只增不改。单独封存新旧边界、增量及累计清单，须从持久保管端回读实际字节并核对大小和 SHA-256 后，才纳入已验证分母。包含混合写入的材料保持隔离；没有正式终态证明时照实记为快照或离线派生，不以新名称提升其权限。

## 5. 离线核验能证明什么

对已有授权、逐任务解包且保持只读的运行目录，用原[统计入口](https://github.com/approchin/lingbot-wsp/blob/main/repro/evaluator/atlas/summarize.py)。`$WSP_ARCHIVED_RUNS` 应指向含各任务 `run.json` 的 `runs` 目录。此命令即使发现结果不足，也能生成统计并报告实际证据缺口，不会调用策略/仿真：

```bash
python3 -B evaluator/atlas/summarize.py --catalog evaluator/phase3/official_shards.json "$WSP_ARCHIVED_RUNS"/*
```

`--require-complete` 专门作为 50×100 最终验收开关，302 局必定未通过；不可使用 `--quick` 代替正式校验。`official_shards.json` 的历史 screening 字段不是本评测的样本量，统计入口只用其固定 50 项任务名/目录指纹。此仓库的轻量发布证据不能直接作为原统计工具的完整逐局输入。

本发布副本用原统计入口对冻结原件的 302 局做了完整 CPU 重算：302 局遥测通过、无完整性问题，最终完整性门针对 5,000 局预期未通过。也在历史 176 局归档复核了 223 份可恢复 RNG：142 个已知重叠场景被检出，15 个无额外重叠的发现集新增在被当作独立候选时全部被保留块拒绝。独立的 18 项 CPU 替身检查和两例原档动作缺口检查通过；发布过程中没有加载 GPU、跑模型或新仿真。

- **实际执行过：** 原 302 局正式闭环、一次已经记录过的同 seed 原版 BF16 铃铛诊断；另有本地无头渲染合成单帧验证和柜子有限候选专家资格验证。后两者不构成正式闭环、硬件等价或新计分。
- **离线验证过：** 302 局原件与初始游标/RNG、原任务集合与统计、发现集分割防重；诊断旁路和预检的 CPU 替身用于验证检查逻辑。不代表原机终态、全量录制或新的实时服务鉴权。
- **仍待完成：** 目标设备的完整 A/A、实机独立见证和新服务交错、隔离续跑授权与首批、每项补到 100 局；后续权重编辑、独立盲测和预先声称的机制均须另验。
