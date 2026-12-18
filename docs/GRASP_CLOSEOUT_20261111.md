# 抓取优化收尾记录（2026-11-11）

本次仅进行离线检查和隔离 Gazebo 仿真，未执行实机运动。工作区 `codex/grasp-improvement-20261110` 中仍有未提交修改，实施结果需独立审查后再提交。

## 当前状态

- 新增观测质量诊断和离线回放，支持有效深度、目标体素、重复率、表面结构和 ROI/深度窗口等检查。已有 212 帧仿真回放；这些是帧而非独立抓取，指标是启发式诊断，不可用来推导实机成功率。该诊断尚未接入实时查看器或自动抓取服务。
- 新增候选开口契约及有界筛选、闭环失效决策和帧新鲜度检查的代码与单元测试。实机开口上限、法兰到接触点和手眼变换仍需现场独立测量验证，不能把模型数值当作实测值。
- GraspNet 的推理输入仍为当前帧相机坐标的 ROI 点云；多视角基座系融合点云在推理后用于候选复验。它并未进入网络推理输入，也尚未完成端到端增益验证。报告中分别记录生成和复验来源，禁止仅因发送了融合点云就称为网络使用了融合输入。
- 修复候选去重：仅当指尖位置、完整腕部姿态、接近方向、预抓取距离和开口等条件等价时才去重，避免舍弃不同预抓取距离或腕部旋转。姿态缺失或无效、开口/距离只在一侧缺失时保留候选；两侧同时缺失的开口或距离不作为区分依据。仍受 40 个候选预算的多样性选择约束。
- 空候选仿真批次现在在候选复验阶段停止并记录原因，不再交给执行器并产生没有结果文件的异常。当前几何回退尚不能从空的 GraspNet payload 启动；不能声称该场景可以自动回退抓取。
- YOLO 仍仅在只读观察界面中，尚未接入自动抓取感知服务。实机两次执行现场均未成功；`executed` 和指令抬升距离不代表实际抓取成功。

## 实际验证

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="src/piperx_lab:$PYTHONPATH" python3 -m pytest -q src/piperx_lab/test`：119 项通过（先加载 ROS Humble 和工作区环境）。
- `PYTHONPATH=src/piperx_lab python3 scripts/test_object_observation_synthetic.py`：通过。
- `PYTHONPATH=src/piperx_lab python3 scripts/test_grasp_foundation.py`：通过。
- 仿真对照：`scripts/run_gazebo_graspnet_batch.py --trials 1 --seed 20261111 --object-shape cylinder --object-dims 0.046,0.08 --roi-paddings 40,60 --top-models 4 --symmetry-samples 8`。两次测试都识别出目标；各有 10 个候选进入复验，10 个均被 `pregrasp_wrist_below_support_plane` 拒绝，没有产生可执行抓取。第一次落入空 payload 异常；修复后的第二次在候选复验阶段明确停止。两次记录分别位于本地被忽略目录 `records/graspnet_gazebo/integration_closeout_20261111/` 和 `records/graspnet_gazebo/integration_closeout_retry_20261111/`。这不是实机结果，也不能证明物体不可达。

## 下一步

1. 用仿真检查腕部碰桌面判据和网络候选的接近方向，不能简单放宽碰撞条件；补上空网络候选时显式、安全的几何回退，再验证成功和失败路径。
2. 把多视角融合输入网络推理或明确选择其他方案，并用同一场景对照证实；检查实时场景的断流、目标移动、视角规划碰撞和闭环停止。
3. 实机先做相机固定不动的已知点验证和不同腕部位姿下的误差统计，核对相机时间戳、手眼、实际指尖 TCP、夹指开口与碰撞场景；独立验收完成前不要进行自主抓取。
4. 审查完整代码差异和数据安全后，由用户决定是否提交或推送。数值诊断不能代替抓取成功率统计。
