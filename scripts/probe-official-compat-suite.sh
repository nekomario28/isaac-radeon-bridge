#!/usr/bin/env bash
# Live verification suite running COMPLETELY UNMODIFIED official NVIDIA Isaac Sim 6.0.1
# standalone examples and official launcher commands on AMD Radeon Linux, with strict
# semantic output assertions (never trusting rc=0 alone).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/radeon-compat-env.sh
source "$ROOT/scripts/radeon-compat-env.sh"

ISAAC_DIR="$(isaac_radeon_detect_isaac_root)"
LOG_DIR="${1:-$ROOT/results/official-compat}"
mkdir -p "$LOG_DIR"

passed=0
failed=0
results=()

run_case() {
  local name="$1"
  local expect_regex="$2"
  shift 2
  local log="$LOG_DIR/${name}.log"
  echo "=== [OFFICIAL COMPAT] $name ==="
  set +e
  timeout --signal=TERM --kill-after=10s 120s "$@" >"$log" 2>&1
  local rc=$?
  set -e
  local ok=1
  local reason=""
  if [[ $rc -ne 0 ]]; then
    ok=0
    reason="rc=$rc"
  elif grep -q "Traceback (most recent call last):" "$log"; then
    ok=0
    reason="python_traceback"
  elif ! grep -Eq "$expect_regex" "$log"; then
    ok=0
    reason="missing_expected_output($expect_regex)"
  fi

  if [[ $ok -eq 1 ]]; then
    echo "  PASS ($name)"
    passed=$((passed + 1))
    results+=("\"$name\":true")
  else
    echo "  FAIL ($name, $reason) — tail of $log:"
    tail -n 20 "$log" | sed 's/^/    /'
    failed=$((failed + 1))
    results+=("\"$name\":false")
  fi
}

run_case "hello_world" \
  "Hello World!" \
  "$ROOT/python.sh" "$ISAAC_DIR/standalone_examples/api/isaacsim.simulation_app/hello_world.py"

run_case "add_cubes" \
  "World pose - Position:" \
  "$ROOT/python.sh" "$ISAAC_DIR/standalone_examples/api/isaacsim.core.experimental.api/add_cubes.py" --test --no-window

run_case "simulation_callbacks" \
  "Current joint 2 position @ step" \
  "$ROOT/python.sh" "$ISAAC_DIR/standalone_examples/api/isaacsim.core.experimental.api/simulation_callbacks.py" --test

run_case "visual_materials" \
  "Finished simulating for 10000 steps" \
  "$ROOT/python.sh" "$ISAAC_DIR/standalone_examples/api/isaacsim.core.experimental.api/visual_materials.py" --test --no-window

run_case "imu_sensor" \
  "linear_acceleration" \
  "$ROOT/python.sh" "$ISAAC_DIR/standalone_examples/api/isaacsim.sensors.experimental.physics/imu_sensor.py" --test --no-window

run_case "contact_sensor" \
  "physics_step" \
  "$ROOT/python.sh" "$ISAAC_DIR/standalone_examples/api/isaacsim.sensors.experimental.physics/contact_sensor.py" --test --no-window

run_case "ros2_clock" \
  "manual stepped sim time: builtin_interfaces\.msg\.Time" \
  "$ROOT/python.sh" "$ISAAC_DIR/standalone_examples/api/isaacsim.ros2.bridge/clock.py"

run_case "isaac_sim_full_editor" \
  "Isaac Sim Full \(Radeon Storm\)" \
  "$ROOT/isaac-sim.sh" --headless --/app/quitAfter=5

run_case "isaac_sim_newton_editor" \
  "Auto-switched to newton on startup" \
  "$ROOT/isaac-sim.newton.sh" --headless --/app/quitAfter=5

run_case "python_newton_mode" \
  "NEWTON_PY_OK" \
  "$ROOT/python.sh" --newton -c 'from isaacsim import SimulationApp; app = SimulationApp({"headless": True}); import omni.kit.app; em = omni.kit.app.get_app().get_extension_manager(); assert em.is_extension_enabled("isaacsim.physics.newton"), "newton ext not enabled"; app.update(); print("NEWTON_PY_OK", flush=True); app.close()'

run_case "source_setup_python_env" \
  "SOURCED_ENV_OK" \
  bash -lc "set -e; source '$ROOT/setup_python_env.sh'; \"\$ISAAC_ROOT/kit/python/bin/python3\" -c 'from isaacsim import SimulationApp; app = SimulationApp({\"headless\": True}); app.update(); print(\"SOURCED_ENV_OK\", flush=True); app.close()'"

joined="$(IFS=,; echo "${results[*]}")"
all_pass=false
if [[ $failed -eq 0 ]]; then
  all_pass=true
fi
echo "OFFICIAL_COMPAT_SUITE={\"passed\":$passed,\"failed\":$failed,\"cases\":{$joined},\"all_pass\":$all_pass}"
[[ $failed -eq 0 ]]
