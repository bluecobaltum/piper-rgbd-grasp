# 坐标系 / TCP / 开口契约 与 P0 交付说明

日期：2026-11-10。本文件是 `docs/AGENT_HANDOFF_GRASP_IMPROVEMENT_20261110.md` 的 P0 交付件之一。

## 一、坐标系约定（P0-A）

**全局约定：`T_A_B` 把 B 系坐标变换到 A 系，即 `p_A = T_A_B @ p_B`。** 单位：米 / 弧度。实现与校验代码：`src/piperx_lab/piperx_lab/frames.py`。

| 帧 | 说明 |
| --- | --- |
| `camera_optical` | 彩色光学系（X 右、Y 下、Z 前向） |
| `camera_depth` | 深度 / SDK 组织点云光学系 |
| `base_link` | 机械臂基座（规划根） |
| `link6` | 腕部法兰（关节 6 输出） |
| `tcp_link` | MoveIt IK 帧（当前 URDF 中即法兰） |
| `gripper_contact` | 双指接触区域中心（实测定义，见 P0-B） |

变换链（RGB-D 目标 → 规划 TCP）：

```
p_base = T_base_camera · p_camera            # T_base_camera = T_base_link6 · T_link6_camera
T_base_link6 = FK(joint_states)              # 关节反馈正运动学
T_link6_camera = 手眼外参（版本化标定记录）
p_tcp_base = T_base_tcp · p_tcp              # T_base_tcp = T_base_tip · T_tip_tcp
T_base_tip 来自候选（GraspNet 接近轴对齐）；T_tip_tcp = inv(model_tip_transform)
```

数值例（`frames.numeric_example()`，测试逐位断言）：
`T_base_link6` 平移 [0.35, 0, 0.25]，`T_link6_camera` 平移 [0.02, 0.03, 0.06] + 绕 Z 180°，
相机系点 [0, 0, 0.30] → 基座系 **[0.37, 0.03, 0.61]**
（0.35+0.02-0, 0+0.03, 0.25+0.06+0.30；由 `frames.numeric_example()` 计算并经
`test_grasp_contract.py` 断言自洽；独立审查曾指出本文档早先的数字
[0.33, -0.03, 0.55] 是手算错误——保留此更正记录）。

### 标定记录版本化

`CalibrationRecord`：kind（handeye/tcp_offset）、T、帧对、version、camera_serial、session_id、source_files、sha256（内容哈希，加载即校验）、`internal_consistency`（pass/fail/unknown，内部一致性指标）、`independent_validation`（pending/pass/fail，只能由实机到点验收会话写入）。`save_calibration_record` 拒绝覆盖已有文件；`load_calibration_record` / `record.select()` 强制核对 serial、最低版本、帧对与内部一致性状态，任何不匹配抛 `FrameContractError`。

`handeye_solve.py` 现在输出分离的两态：`internal_consistency`（原 quality_pass 指标，仅内部一致性）与 `independent_validation='pending'`（须由独立到点验收写入，禁止从内部一致性推断）。

**实机验收状态：未完成（待现场）。** 第一阶段目标 P95 ≤ 5 mm、最大 ≤ 10 mm，≥10 个静止姿态（不同腕朝向与视角），测量工具精度须支持该判断。当前无实机测量数据，不标注通过。

## 二、TCP 与开口（P0-B）

### TCP 定义

- `T_base_tip`：双指接触垫中点（GraspNet 指端对齐点，候选携带）。
- `T_base_tcp`：MoveIt `tcp_link`（法兰）= `T_base_tip · T_tip_tcp`，其中 `T_tip_tcp = inv(model_tip_transform)`（模型中指尖参考点相对 link6 的位姿，约 142.5 mm 沿接近轴）。几何候选已在 `grasp_candidates.geometric_candidates(T_tip_tcp=...)` 应用同一变换，并以 `tcp_transform_applied` 标记。
- 实机接触 TCP、指垫几何与模型定义的对应关系**尚未实测**——P0-B 验收（≥5 个已知点 × ≥2 腕姿，P95 ≤ 5mm）未完成前不认定正确。

### 开口适配层

`piperx_lab/gripper_mapping.py` 是唯一换算来源：

| 量 | 定义 |
| --- | --- |
| `object_width_m` | 目标沿开口轴的测量宽度（来自复验） |
| `desired_total_open_m` | 期望双指**总**开口 = `network_opening_m(预测宽度) = 预测宽度 + 0.004（网络预留间隙，来源 graspnet_adapter）` |
| `per_finger_travel_m` | 单指位移 = 总开口 / 2（镜像双棱柱关节） |
| `gripper_joint_positions_m` | 仿真控制器三关节值 `[total, total/2, -total/2]` |
| `joint_feedback_to_total_open_m` | 由 `gripper_joint1 - gripper_joint2` 反推实测开口 |
| `OpeningCalibration` | 实测校正值（offset_m + 版本 + 测量依据 + 适用范围）；当前为恒等占位（未测量），禁止无来源常数 |

单位全程米；毫米仅经 `to_mm()` 出现在日志边界。范围检查 [0.008, 0.070] m。

### 到点诊断模式

`run_grasp.py --diagnostic-to-point`：只低速执行预抓取段（无接近/闭合/抬升，现场授权后运行），输出 `diagnostic_to_point`：目标接触点、预抓取点、期望 TCP、**关节反馈 FK 的实际 TCP**（MoveIt `/compute_fk`）与误差 XYZ。注意：期望 vs FK 的对比**不能替代**物理参考点测量（P0-B 验收）。

## 三、新鲜度 / 断流 / 停止（P0-C）

`perception_service.py` 新鲜度契约（阈值环境变量可配，附理由）：

| 参数 | 默认 | 理由 |
| --- | --- | --- |
| `PIPERX_MAX_SYNC_ERROR_S` | 0.1 | 图像-关节 / 图像-TF 同步误差上限；实测服务链路 bundle 等待约 0.3s 量级，0.1s 为同步（非延迟）判定 |
| `PIPERX_MAX_OBSERVATION_AGE_S` | 0.5 | 单次观测真实年龄上限（相对 ROS 时钟；请求只能收紧不能放宽该阈值——`max_bundle_age_s` 取 min） |
| `PIPERX_STALE_CACHE_S` | 1.0 | 流间隙判定：超龄缓存整队丢弃，恢复后必须来新帧 |

- `take_bundle` 取**最新**完整同步帧（旧实现取最旧，会持续应答过期坐标）。
- 未来时间戳、时钟回退、真实年龄超限、同步超差都拒绝并计入 `stream_gaps`。
- `run_closed_loop.py`：修复重规划分支未定义 `radius`；目标移动而新位置无候选支持时 `approach_stopped_no_evidence` 并中止（不再沿旧目标闭合）。
- 断流恢复：缓存清空 + 新帧要求；坐标不得跨断连复用。
- 执行器失败路径（跟踪丢失/断流/超时/无候选/时间回退）均产生 `failure_stage` 与原因；已在执行轨迹的取消与停止耗时应由轨迹动作状态单独报告（`trajectory_cancelled` 事件）。

## 四、P1 交付

- **P1-A**：`APPROACH_DISTANCES_M = (0.10, 0.08, 0.06, 0.04, 0.02)`（短距离保留无接触间隙检查）；batch 合并阶段按分数排序 + model 多样性去重后截断 40（契约上限不再触发中断）。
- **P1-B**：`piperx_lab/object_selector.py`：`ColorSelector`（现有 HSV）/ `YoloSelector`（用户训练头，懒加载，掩码-帧绑定、多实例歧义标记、无掩码拒绝、2D 识别非 6D 位姿声明）实现同一 `select(color, depth, info, stamp)` 协议，后续接入 `object_observation`。YOLO 尚未接入实机感知服务（记录为仅实现）。
- **结果字段**：`motion_executed` / `physical_grasp_success` / `hold_stable` / `feedback_settled(lift_feedback_settled)` / `execution_complete` 分离；无证据的抓起结果为 `contact_without_lift`/null，不预填成功。

## 五、测试与验收状态

| 套件 | 项数 | 状态 |
| --- | --- | --- |
| `scripts/test_grasp_foundation.py` | 16 | 全绿 |
| `scripts/test_object_observation_synthetic.py` | 73 | 全绿 |
| `scripts/test_grasp_contract.py`（本 P0 契约） | 24 | 全绿 |

**已验证**：上述离线测试；仿真回归（`regression7_p1a`，见 records）。
**仅实现未验证**：到点诊断模式（需实机运行）、YOLO 选择器实机接入、开口实测校准。
**未完成/待现场**：P0-A 独立定位验收（P95≤5mm）、P0-B 开口误差 ≤2mm 实测、P0-B 已知点接触误差验收。**这些不因离线通过而标注完成。**
