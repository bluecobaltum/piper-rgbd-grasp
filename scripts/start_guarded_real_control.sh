#!/usr/bin/env bash
# Existing Piper driver only: initialize fake ros2_control from live feedback.
# The driver MUST be remapped to safe_control/joint_states and use a lease.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
set +u
source /opt/ros/humble/setup.bash
source "$ROOT/install/setup.bash"
set -u
export PYTHONPATH="$ROOT/src/piperx_lab:$PYTHONPATH"
if [[ "${ROS_DOMAIN_ID:-0}" != 0 ]]; then
  echo 'Requires the real robot domain 0' >&2; exit 1
fi
NODE_LIST="$(ros2 node list)"
if grep -qx '/controller_manager' <<<"$NODE_LIST"; then
  echo 'Controller manager already present; refusing to start another' >&2; exit 1
fi
LEASE_VALUE="$(ros2 param get /agx_arm_ctrl_single_node control_gate_lease_s)"
if ! grep -q '0.75' <<<"$LEASE_VALUE"; then
  echo 'Driver must be started with the guarded 0.75-second control lease' >&2; exit 1
fi
DRIVER_INFO="$(ros2 node info /agx_arm_ctrl_single_node)"
if ! grep -q '/safe_control/joint_states' <<<"$DRIVER_INFO" || \
   grep -Eq '^[[:space:]]*/control/joint_states:' <<<"$DRIVER_INFO"; then
  echo 'Driver joint input is not remapped to the guarded topic' >&2; exit 1
fi
ros2 service call /control_enable std_srvs/srv/SetBool '{data: false}' >/dev/null
TMP_DIR="$(mktemp -d /tmp/piper-guarded-control-XXXXXX)"
PIDS=()
cleanup(){ trap - EXIT INT TERM; for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM
python3 scripts/capture_real_controller_state.py --out "$TMP_DIR/initial.yaml"
ros2 run xacro xacro src/agx_arm_ros/src/agx_arm_moveit/config/agx_arm.urdf.xacro \
  arm_type:=piper effector_type:=agx_gripper "initial_positions_file:=$TMP_DIR/initial.yaml" \
  -o "$TMP_DIR/robot.urdf"
python3 - "$TMP_DIR" <<'PY'
import importlib.util, pathlib, sys, yaml
root = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('agx_demo', 'src/agx_arm_ros/src/agx_arm_moveit/launch/demo.launch.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
config = module._build_ros2_controllers_file('piper', 'agx_gripper', 'left', '')
(root / 'controllers_path').write_text(config)
(root / 'description.yaml').write_text(yaml.safe_dump({'controller_manager': {'ros__parameters': {
    'robot_description': (root / 'robot.urdf').read_text()}}}))
PY
CONTROLLER_CONFIG="$(cat "$TMP_DIR/controllers_path")"
ros2 run controller_manager ros2_control_node --ros-args --params-file "$TMP_DIR/description.yaml" \
  --params-file "$CONTROLLER_CONFIG" -r joint_states:=/control/joint_states >"$TMP_DIR/controller.log" 2>&1 &
PIDS+=("$!")
for controller in joint_state_broadcaster arm_controller gripper_controller; do
  ros2 run controller_manager spawner "$controller" --controller-manager /controller_manager --controller-manager-timeout 20
done
python3 scripts/verify_real_controller_sync.py
python3 scripts/guarded_joint_relay.py --forward --control-lease >"$TMP_DIR/relay.log" 2>&1 &
PIDS+=("$!")
echo "Guarded controllers ready; the gate remains closed until a validated action starts. Logs: $TMP_DIR"
wait "${PIDS[0]}"
