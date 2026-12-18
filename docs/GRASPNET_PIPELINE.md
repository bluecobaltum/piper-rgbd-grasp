# GraspNet 单帧离线流水线

## 带假设载荷的整段抬升规划（实验）

隔离仿真预览可使用 `--original-wide-search --spatial-pregrasp --task-lift-preview`。
对已经通过预抓取和接近规划的原始抓取姿态，将观测凸包作为**假设已夹住的**
碰撞体加入规划状态，通过 MoveIt 在上方目标区域内规划关节空间路径。规划器
采用姿态约束；之后逐个轨迹采样点检查物体中心上升、相邻点下降不超过 2 mm、
相对初始竖直方向倾斜变化不超过 15 度，并计算关节限位余量。必要时尝试最多
四次规划；在通过的候选中按轨迹采样点的最小关节余量选择，未优化抓取稳定性。
目标与桌面的负对照故意让假设载荷穿入桌面，确认碰撞检查会拒绝。

结果只代表规划，假设了物体和夹爪刚性固定，轨迹采样检查不能证明采样间所有
时刻的高度/倾斜均满足条件；夹爪状态、物体重量、滑动、闭合成功和载荷动态均
未验证。系统不允许此预览执行实机或仿真动作。

2026-11-12 GPU 的 CUDA 初始化失败，采用记录自 2026-11-11 的一帧和候选 77 做
隔离仿真离线重放：计划通过，假设物体中心上升约 6.0 cm，采样点最大倾斜变化
约 7.6 度，最小关节限位余量约 1.77 度；该结果依赖一次规划，不代表抓取成功率。
`--archived-sim-preview` 仅对 `--plan-only` 开放，不能执行；历史场景不可用于实机。

## 空间预抓取与绕行试验

隔离仿真预览可选 `--original-wide-search --spatial-pregrasp`：保留 GraspNet
最终夹取姿态及其评分，在其上方或侧上方生成有限个预抓取位置。到预抓取位置
使用 MoveIt 规划；接近时先试直线，失败后在不允许目标/手指接触的场景中尝试
关节空间路径；接近大部分路段检查手指与目标的碰撞，最后一小段和闭合阶段允许接触。
允许接触并不保证接触轻柔，也不证明物体不会被撞偏，仍需仿真及实机验证。
规划预览仅限 plan-only，不能下发轨迹。
这是离散采样，不是连续空间最优搜索；预抓取姿态维持最终夹爪朝向，但绕行途中
的姿态由规划器决定。抬升检查不附带物体，不能证明真实抓取或搬运安全。

种子 403 的一次新采集中，10 个原始与 30 个空间预抓取候选参与规划：38 个在
预抓取 IK 失败，2 个通过关节空间绕行及最终接近，但无负载抬升的直线路径未
通过，故完整规划通过数为 0。记录在本地
`records/graspnet_pipeline_20261111/spatial_pregrasp_seed403/`。
该历史预览在最后一段允许夹指接触，后来演示时 Gazebo 确实记录到夹指接触目标；
不能把这两条历史路径视为无接触方案。现允许最后一小段的指头接触，接近途中
仍检查指头与目标碰撞。规划通过不能取代物理接触和物体位移验证。
仿真 plan-only 可增加 `--flexible-lift-preview` 测试竖直及斜向上的有限个方向；
不附着载荷的预览无法验证持物抬升，也不会更改实机或执行阶段的抬升策略。

`python3 scripts/graspnet_pipeline.py` 封装现有观测诊断、GraspNet 单帧推理和候选转换。仿真模式可复验候选；实机模式传入配套同步采集元数据时，可输出基座坐标系下的**不可执行预览**。这个脚本读取已保存的帧，不直接连接相机、ROS 控制器或机械臂，不执行运动。输出不代表抓取成功或可达。

## 实机单帧到基座坐标预览（2026-11-12 新增）

相机节点、**唯一的真实** `/feedback/joint_states` 发布者及依据实机反馈发布
`base_link → link6` 的 TF 必须已运行。不能把仿真或假关节状态当作真实反馈。
入口不启动驱动、不使能、也不控制机械臂：

`scripts/passive_piper_feedback.py` 可在 `can0` 已正确配置时读取原厂 Piper
`0x2a5–0x2a7` 关节反馈并发布只读关节状态；它不发送 CAN 命令，也不提供夹爪
状态或运动控制。它只能在没有其他关节反馈发布者时使用；若随后启动实机驱动，
应先停止该进程，避免混合反馈。配合 Piper 官方 URDF 的 robot_state_publisher
可用于静止时的 TF 预览，仍需核验实机连杆模型和时间戳。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
PYTHONPATH="src/piperx_lab:$PYTHONPATH" python3 scripts/graspnet_real_preview.py \
  --out records/real_grasp_20261112/new_preview
```

程序筛选同时间戳的 C1W 彩色、深度、SDK 点云及内参；使用帧时间前后各
100 ms 内的关节反馈检查静止，并查询该时间的 `base_link → link6` TF，不回退
最新 TF。通过后运行 GraspNet，使用 `T_base_link6 × T_link6_camera` 和仿真相同
的近似夹爪映射，输出 `pipeline/candidates_real_preview.json`。帧和标定文件的
SHA-256、时间戳、坐标系和标定质量会被检查。相机 wrapper 时间戳是主机接收时间，
不是硬件曝光时间；点云 `camera_pcl_frame` 按 SDK 深度 XYZ 使用，还需要实机核对。

结果只供检查：无真实净开口实测上限，转换中的 0.2 m 是数值预览上界，绝非实机
夹爪规格；夹爪几何、手眼绝对误差、目标关联、碰撞和可达性都未完成实机验收，
没有实时规划或执行。不能用旧帧或预览结果下发运动。没有真实反馈/TF 时采集会
超时拒绝，而不是套用当前姿态或仿真姿态。

## 环境

依赖 ROS Humble、项目工作区、`.graspnet-venv`、已安装且按 `docs/GRASPNET_BASELINE.md` 打过补丁的官方 Baseline 和权重、CUDA 环境。原有权重和推理依赖均为本地文件，不随仓库提供；第三方权重来源及校验限制见上述文档。实际仿真候选转换仍需加载 ROS 环境来读取机械臂模型：

```bash
# 在项目工作区根目录执行
source /opt/ros/humble/setup.bash
source install/setup.bash
```

## 仿真录制帧

使用同次采集产生的 `frame.npz`、`frame.json`、`frame_observation.json`（以及观测 JSON 引用的点云/凸包文件），目录必须尚不存在：

```bash
python3 scripts/graspnet_pipeline.py --source gazebo \
  --frame records/graspnet_gazebo/integration_closeout_retry_20261111/trial_001/frame.npz \
  --metadata records/graspnet_gazebo/integration_closeout_retry_20261111/trial_001/frame.json \
  --observation records/graspnet_gazebo/integration_closeout_retry_20261111/trial_001/frame_observation.json \
  --out records/graspnet_pipeline_20261111/example_sim
```

流水线校验帧与元数据、观测的时间戳、坐标系及相机变换；然后运行点云质量诊断、GraspNet、仿真 TCP 近似转换和已有候选复验。时间戳和矩阵一致不能单独证明跨会话身份一致，输入必须来自同次采集。复验不是完整的碰撞、IK 或可执行性检查；`no_revalidated_candidates` 表示无候选通过，不是程序运行异常或抓取成功。

## 实机录制帧

```bash
python3 scripts/graspnet_pipeline.py --source real \
  --frame records/real_grasp_20261110/graspnet_frame4/frame.npz \
  --out records/graspnet_pipeline_20261111/example_real
```

帧必须包含同形状的 `xyz`、BGR `color`、布尔 `mask`；直接使用 C1W 保存的 SDK XYZ。没有配套同步元数据时，实机入口仍只输出相机系模型预测与点云诊断，状态为 `predictions_unvalidated`。使用上面的现场采集入口可获得绑定的元数据和基座系预览。两种模式均不输出实机可执行抓取目标；不能把历史帧用于现场运动。

两个模式输出 `summary.json`、`diagnostics.json`、阶段日志，以及推理目录中的候选 `.npy`、可视化和模型记录；仿真模式还输出候选转换和复验 JSON。质量提示是辅助信息，不是安全判定。已有原始预测可以通过 `--replay-predictions path.npy` 回放；脚本不具备验证该预测与当前帧绑定关系的能力，摘要标记 `unverified_external_file`，不得据此执行运动。

## 当前结果

2026-11-11 对已有仿真记录重新推理：226 个网络预测，转换得到 10 个候选，均因预抓取腕部低于支撑面在复验中被拒；完整记录保存在本机 `records/graspnet_pipeline_20261111/sim_verified/`。对一帧历史实机记录推理得到 13 个原始预测，仅完成相机系几何检查；完整记录位于本机 `records/graspnet_pipeline_20261111/real_verified/`。两者均未执行机械臂或证明能抓取。

实时采集入口已接入上述只读预览，当前目标选择仍使用红色掩码。下一步需要验证相机/关节时间和标定，并将实机候选接入可信场景的可达性与碰撞规划；不能将此接口当作实机自主抓取。

## 一条命令：仿真采集到规划预览

以下入口启动并在结束后清理自己创建的隔离 Gazebo，不连接实机。它采集新帧、暂停仿真推理、恢复时钟后使用 MoveIt 逐个预览候选；不会发送机械臂或夹爪轨迹。端口 11371 已有场景时直接拒绝，不关闭其他场景。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 scripts/graspnet_sim_preview.py --seed 403 \
  --out records/graspnet_pipeline_20261111/my_preview
```

可加 `--gui` 打开仿真窗口；目标是随机放置的红色长方体。输出 `summary.json` 和 `pipeline/planning_preview.json` 记录逐候选通过/失败的阶段，规划场景仅使用采集所得目标观测。路径预览会检查预抓取 IK、接近和抬升轨迹，但**预先检查的抬升路径未附加物体**，且使用当前夹爪状态，没有指令张开；不能等同于完整带载碰撞验证、物理抓取成功或实机许可。失败的旧图像不可直接用作运动目标；调用者在现有场景上使用 `--plan-sim` 时仍会执行仿真域、时间和关节新鲜度检查。

2026-11-11 种子 403 的一次预览：40 个候选，10 个通过点云复验，10 个全部进入预抓取检查并因 IK 无解被拒；0 个通过。该结果不证明该位置不可达。记录在本机 `records/graspnet_pipeline_20261111/sim_planning_preview_final/`。
# Original-candidate wide search (simulation preview)

`scripts/graspnet_sim_preview.py --original-wide-search --seed 403 --out <new-directory>`
checks unmodified GraspNet poses against the observation before the 40-pose
planning budget, rather than spending that budget on candidates that fail
point-cloud checks. Each pose retains its original network score and uses
the standard 2, 4, 6, 8, or 10 cm approach offsets. This option is restricted
to the isolated plan-only simulation preview and is separate from the
experimental pose-rotation option. It sends no robot trajectory commands.

For seed 403, a newly captured frame produced 155 raw predictions; after
opening and target association checks 115 pose/distance pairs remained.
The early check passed 55 pairs from 11 model grasps, and 40 were selected.
All 40 failed at pregrasp IK in this particular run. This is not a proof of
unreachability or of a coordinate error. The 60 rejected by the early check
failed its heuristic wrist/support-plane test, not a full collision proof.
Results are local under `records/graspnet_pipeline_20261111/original_wide_seed403`.

The adapter assumes the midpoint of the gripper joint-frame origins (142.5 mm
from link6 in the installed model) coincides with the GraspNet finger-end
reference. The nominal frame axes and simulated mesh should be audited and
the real gripper contact geometry independently measured before hardware use.
The sampled distances are subject to the 40-candidate budget; absence of a
distance in the shortlist is not evidence that it failed planning.
