# 当前可用能力 / 限制 / 下一步（一页）

日期：2026-11-11。配合 `docs/GRASP_CONTRACT_20261110.md`（P0 契约）与
`docs/REFACTOR_REPORT_20261108.md`（重构报告）阅读。

## 当前可用（离线/仿真已验证）

- **仿真抓取闭环**：RGB-D → 颜色分割目标观测（凸包/OBB/支撑面）→ GraspNet+几何
  候选（统一复验）→ MoveIt 规划（凸包碰撞体+附着载荷提升）→ 渐进闭合（接触
  反馈+实测锁紧）→ 抬升/保持评估 → 结构化结果（motion_executed / physical /
  hold_stable / feedback_settled / execution_complete 分离）。
- **主动多视角**：常驻感知服务（GraspNet 常驻，单次感知 ~0.7s）、视角规划
  （绕目标方位角环+净空检查）、点云融合（体素去重+已观测/未知标记）、
  分段接近+段间感知更新+目标移动重规划（滞回）。
  注：目标移动重规划分支（target_moved_replan）已实现并有单元级路径覆盖，
  但**尚无 replan_count>0 的仿真运行证据**（现有冒烟场景目标均静止）——
  该分支属于"已实现未验证"，扰动注入场景的对照运行是下一步。
- **单视角修复版**：`run_grasp.py --diagnostic-to-point`（到点诊断，期望 TCP
  vs 关节反馈 FK）。
- **失败归因**：每例 failure_stage + 候选拒绝原因分布 + 视图记录 + 运动事件
  （取消/重规划/无证据停止）。
- **契约层**：`frames.py`（T_A_B、版本化标定记录、契约校验）、
  `gripper_mapping.py`（开口单位/关节映射单一来源）、`object_selector.py`
  （可替换目标选择器协议）。
- **测试**：113 项离线断言全绿（foundation 16 / synthetic 73 / contract 24）。
- **20 场套件**：`tmp/active_perception_scenes.json`（静态/遮挡/困难姿态/扰动）
  + `scripts/run_active_perception_experiment.py`（single/multiview/closedloop
  对照）。闭环冒烟链路完整成功（object_grasped, lift 0.094m）。

## 已知限制（实测/定性）

- **46mm 方块部分位置规划结构性失败**：GraspNet 对这些位置的候选族整体
  Pregrasp IK 无解（自适应距离 0.02–0.10m 未改变，见 regression7_p1a 对照）。
- **低平物体（≤30mm 高）**：水平接近腕部碰桌、陡峭接近超关节极限。
- **小物体反馈收敛**：夹持受力下腕关节残差 17–28mrad 超 15mrad 判据
  （物理抓取成功但 execution_complete=False，两口径分开报告）。
- **新视角目标可见性**：固定腕姿态下第二视角可能丢失红色目标
  （`No sufficiently large red region`），视角被拒有记录但不重试。
- **几何候选从未被置信度排序选中**；YOLO 选择器仅接口实现未接实机服务。

## 实机状态（未确认项，禁止虚报）

- 两次实机抓取（2026-11-10）用户确认失败：夹爪未到指定位置，偏差方向与
  数值**未测量**，根因**未确定**。原始记录保留于
  `records/real_grasp_20261110/`（`lift_m=0.05` 为命令值，非实测抬起）。
- 手眼标定内部一致性通过 ≠ 实机定位精度；`independent_validation` 状态为
  `pending`，需要 P0-A 验收会话（≥10 静止姿态、独立参考点、P95≤5mm）。
- 开口校准为恒等占位（`OpeningCalibration` 未测量）；实机开口误差目标
  ≤2mm 待 bench 实测。
- YOLO 已有只读点云界面，有误识别实例；未接入自动抓取感知。

## 下一步现场操作（需要用户提供）

1. **P0-A 定位验收**：标定板/已知参考点 + 测量工具（游标卡尺/千分表级别）；
   运行 `run_grasp.py --diagnostic-to-point` 于 ≥10 姿态，记录误差 XYZ/P95/最大。
2. **P0-B 开口 bench**：3 个量块位置，记录命令/反馈/实测双指间距。
3. **实机低速到点**：验收通过后再恢复抓取动作；每次动作保留
   `--diagnostic-to-point` 输出与现场确认。
4. 相机 USB 稳定性：断流后服务自动清缓存等新帧（已实现），但硬件侧
   建议更换线缆/供电排查反复枚举。

## 复现入口

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
python3 scripts/test_grasp_foundation.py          # 16 项
python3 scripts/test_object_observation_synthetic.py  # 73 项
python3 scripts/test_grasp_contract.py            # 24 项
python3 scripts/analyze_grasp_batch.py records/graspnet_gazebo/regression7_p1a/summary.json
python3 scripts/run_active_perception_experiment.py \
  --scenes tmp/active_perception_scenes.json --modes single,multiview,closedloop \
  --out-root records/active_perception/comparison
```

代码版本：`git codex/grasp-improvement-20261110`（HEAD c06a44d，含独立审查后的
5 项修复：sha256 覆盖验收状态、chain 跳接校验、motion_executed 段名、年龄阈值
不可放宽、段间感知失败中止），逐文件哈希见
`docs/CODE_HASHES_20261110.txt`。
