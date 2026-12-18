# 夹爪开口契约（GRIPPER_OPENING_CONTRACT）

日期：2026-11-11。范围：开口量纲、GraspNet→Piper 轴映射、TCP 链、开口上限
profile（仿真/实机）与实机现场待完成清单。配套实现：
`src/piperx_lab/piperx_lab/grasp_candidate_filter.py`（`OpeningLimitProfile`、
`validate_candidates_payload`）、`src/piperx_lab/piperx_lab/gripper_mapping.py`
（单位换算，唯一换算路径）、`src/piperx_lab/piperx_lab/candidate_selection.py`
（≤40 候选有界筛选）。测试：`src/piperx_lab/test/test_gripper_contract.py`、
`src/piperx_lab/test/test_candidate_selection.py`。

## 一、开口量定义表（唯一路径：gripper_mapping.py）

所有量内部单位一律**米（m）**；毫米只允许出现在日志/报告边界
（`gripper_mapping.to_mm`）。禁止在算法代码里出现 mm 常数补偿。

| 量 | 含义 | 产生/换算 | 取值示例 |
| --- | --- | --- | --- |
| `predicted_width_m` | 沿开口轴预测的**物体**宽度（网络候选来自 GraspNet width；重验证候选来自点云 p5–p95 与凸包取大） | `graspnet_adapter.convert_grasps` / `grasp_candidates.revalidate_candidate` | 0.042 |
| `opening_m` | **总开口**：双指垫内侧面之间的目标距离 = predicted_width + 间隙余量 | `network_opening_m(w, clearance=0.004)`； GraspNet 侧在 `convert_grasps` 中 `width + OPENING_MARGIN_M` | 0.046 |
| `per_finger_travel_m` | 单指从居中颚位的位移，`total = 2 × per_finger`（Piper 两镜像棱柱关节） | `per_finger_travel_m(total)` | 0.023 |
| `gripper_joint` | 官方驱动 `gripper` 关节值 = 总开口宽度（`src/agx_arm_ros/README.md` 夹爪关节表）；仿真控制器吃 `[total, total/2, -total/2]` | `gripper_joint_positions_m(total)`；`run_grasp.py::command_gripper` 同样发送 `[opening, opening/2, -opening/2]` | [0.046, 0.023, −0.023] |
| `joint_feedback` 反推 | 由镜像指反馈重建实测总开口：`j1 − j2` | `joint_feedback_to_total_open_m(j1, j2)` | 0.046 |

注意：`gripper` 关节物理行程 [0, 0.1] m 是**关节行程范围**（README/URDF），
不是实测开口精度，也不得当作实机开口上限使用（见第五节 profile）。

## 二、GraspNet → Piper tip 帧轴映射

依据：`third_party/graspnet-baseline/utils/collision_detector.py`
- :29-30 `finger_width=0.01`、`finger_length=0.06`；
- :82-90 指体沿 GraspNet 局部 +X 从 `depth-0.06` 到 `depth`，左右指体分别在
  `|y| ∈ [width/2, width/2+0.01]`；**width 是双指内侧净开口**，可抓取目标体积为 `|y| ≤ width/2`。

`graspnet_adapter.convert_grasps` 的对齐矩阵 `R_grasp_tip = [[0,0,1],[0,1,0],[-1,0,0]]`
（graspnet_adapter.py:68），tip 帧语义：**+Z=approach、+Y=opening、+X=transverse**。

| GraspNet 轴 | 含义 | Piper tip 轴 | 备注 |
| --- | --- | --- | --- |
| +X | approach | **+Z** | 接近方向；指尖中点放在 `center + R[:,0]·depth` |
| +Y | opening | **+Y** | 开口轴，符号不翻转（width 关于抓取中心对称） |
| +Z | transverse | **−X** | 横向轴符号翻转（`R_grasp_tip` 第一列 = −GraspNet Z；右手系保持 det=+1） |

逐位断言见 `test_gripper_contract.py::test_graspnet_to_piper_axis_mapping`
（identity 姿态与 approach 朝 −Z 的姿态各一组）。

## 三、TCP 链：T_link6 → tip → tcp

```
T_base_tcp = T_base_tip @ T_tip_tcp，  T_tip_tcp = inv(T_link6_tip) @ T_link6_tcp
```

- `T_link6_tip`：`piperx_lab.cylinder_grasp.model_tip_transform(installed_gripper_model_path())`
  读取官方模型 `piper_with_gripper_description.xacro` 中 `gripper_joint1/2` 原点均值。
  当前模型数值（本机 2026-11-11 实测读取）：平移 **[0, 0, 0.1425]**（142.5 mm 沿
  link6 轴向），旋转 = 单位阵 —— 与 `run_grasp.py:731` 注释「Model tip is 142.5 mm
  beyond link6」及 `test_grasp_foundation.py` 的 0.1425 常数一致。
- **状态：模型几何推导值，未经实机到点独立验证。** `T_base_tcp` 是 MoveIt
  `tcp_link`（法兰）目标，比指尖中点靠后 142.5 mm 属设计使然（见
  docs/GENERIC_OBJECT_OBSERVATION.md）。
- 几何候选与网络候选都必须携带同一变换；`grasp_candidates.geometric_candidates`
  用 `tcp_transform_applied` 标记是否已应用。

## 四、开口 profile（OpeningLimitProfile）与来源

`OpeningLimitProfile`（frozen dataclass，`to_dict()` 可序列化）随候选 payload
与报告携带 `name / max_total_opening_m / source / measured_in_simulation /
measured_on_real_robot`，每条接受/拒绝都可追溯到上限及其出处。

| profile | max_total_opening_m | source | 语义 |
| --- | --- | --- | --- |
| `simulation_gazebo_tested` | 0.070 | 「当前 Gazebo runner 实测可用开口 OPEN_WIDTH_M=0.070 m（测试配置），非实机硬件极限；URDF/驱动关节行程 [0, 0.1] m 不是实测开口依据」 | `validate_candidates_payload` 默认；超限候选进 `rejected_candidates`（reason=`opening_exceeds_profile_limit`），不再静默丢弃 |
| `real_piper_unmeasured` | **None** | 「实机 Piper 双指净开口未实测；在传入现场实测值与来源之前拒绝一切候选」 | 未实测前拒绝一切候选，reason=`real_opening_limit_unmeasured`；**禁止**把 0.10 行程当实机极限、禁止简单放宽 |
| `real_piper_measured(v, src)` | 现场实测值 | 调用方必须同时给出来源字符串 | 仅在拿到实测数据后由调用方显式构造；`measured_on_real_robot=True` |

- 超开口候选过去被静默丢弃（`continue`），实机 `records/real_grasp_20261110`
  出现过 `opening_m=0.0865 > 0.070` 的候选被下发（生成代码不在本仓库，实机路径
  绕过了仿真限制）——本契约后：payload 校验显式记录、有界筛选在上游保证 ≤40。
- `len(candidates) > 40` 的硬 `ValueError` 保留给直接调用者（执行器契约不变）；
  上游生产方（`prepare_graspnet_sim_candidates.py`、`run_gazebo_graspnet_batch.py`、
  `augment_cylinder_grasp_symmetry.py`）一律经 `candidate_selection.select_candidates`
  有界输出。

## 五、完整数值例：predicted_width=0.042 → 夹爪关节指令

| 步骤 | 计算 | 结果 |
| --- | --- | --- |
| 1. 候选总开口 | `opening_m = predicted_width_m + OPENING_MARGIN_M = 0.042 + 0.004` | **0.046 m** |
| 2. profile 检查 | 0.046 ≤ 0.070（`simulation_gazebo_tested`） | 接受 |
| 3. 单指行程 | `per_finger_travel_m(0.046) = 0.046/2` | **0.023 m** |
| 4. 关节指令 | `gripper_joint_positions_m(0.046)` → `command_gripper` 发送 `[gripper, j1, j2]` | **[0.046, 0.023, −0.023]** |
| 5. 闭环反馈 | 闭合中实测 `j1=0.0215, j2=−0.0215` → `j1−j2` | **0.043 m**（停在物体上，比指令小 3 mm 属正常接触停） |
| 6. 日志边界 | `to_mm(0.046)` | **46.0 mm** |

反例：predicted_width=0.083 → opening=0.087 > 0.070 → 进入
`rejected_candidates`（`opening_exceeds_profile_limit`），不进入执行。

## 六、实机待现场完成清单（未完成前实机 profile 保持 unmeasured）

- [ ] **双指净开口三点实测**：夹爪指垫间塞规/卡尺测 3 点（近闭合、中位 0.04 m
      附近、近全开），记录指令值 vs 实测值差；若需补偿，走
      `gripper_mapping.OpeningCalibration`（带 version/basis/适用范围），禁止常数硬编码。
- [ ] **TCP 已知点验证**：低速无接触走到已知点，关节反馈 FK 对比
      `T_base_tcp`/`T_base_tip`（`run_grasp.py --diagnostic-to-point` 已内置），
      验证 142.5 mm 模型 tip 偏移与实际指尖中点的一致性。
- [ ] **开口误差目标 ≤ 2 mm**：三点实测的最大 |指令−实测| ≤ 0.002 m 才允许
      构造 `real_piper_measured(v, source)`；来源字符串必须含日期、工具与方法。
- [ ] 以上全部完成后，在实机调用链显式传入 measured profile；本仓库 sim 链路
      继续使用 `simulation_gazebo_tested`。
