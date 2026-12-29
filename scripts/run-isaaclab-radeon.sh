#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Bootstrap and run official unmodified NVIDIA Isaac Lab (v3.0.0+) on AMD Radeon Linux
# using native PyTorch ROCm + Warp/Newton via patched ZLUDA zero-copy GPU interop.
#
# Usage:
#   ./scripts/run-isaaclab-radeon.sh --bootstrap
#   ./scripts/run-isaaclab-radeon.sh --verify
#   ./scripts/run-isaaclab-radeon.sh train --task Isaac-Cartpole-Direct --num_envs 256 --max_iterations 30
#   ./scripts/run-isaaclab-radeon.sh list_envs

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$ROOT/_deps/IsaacLab}"
ISAACLAB_VENV="${ISAACLAB_VENV:-$ROOT/_deps/isaaclab-venv}"
ISAACLAB_TAG="${ISAACLAB_TAG:-v3.1.0}"
# shellcheck source=scripts/rocm-version.sh
source "$ROOT/scripts/rocm-version.sh"
if [[ -z "${PYTORCH_ROCM_INDEX:-}" ]]; then
  # Host ROCm release -> matching wheel: rocm10.x (torch==2.16.0+rocm10.2 on ROCm 10.2),
  # rocm7.1 (torch==2.11.0+rocm7.1; rocm7.2 on gfx115x APUs), or torch==2.9.1+rocm6.4.
  IFS='|' read -r PYTORCH_ROCM_INDEX _default_rocm_spec <<<"$(isaac_radeon_default_rocm_torch)"
  PYTORCH_ROCM_SPEC="${PYTORCH_ROCM_SPEC:-$_default_rocm_spec}"
else
  PYTORCH_ROCM_SPEC="${PYTORCH_ROCM_SPEC:-torch}"
fi

usage() {
  cat <<'EOF'
Usage:
  ./scripts/run-isaaclab-radeon.sh --bootstrap
  ./scripts/run-isaaclab-radeon.sh --bootstrap-lerobot
  ./scripts/run-isaaclab-radeon.sh --verify
  ./scripts/run-isaaclab-radeon.sh --verify-vision
  ./scripts/run-isaaclab-radeon.sh --verify-pathtracer
  ./scripts/run-isaaclab-radeon.sh list_envs
  ./scripts/run-isaaclab-radeon.sh train [train.py args...]
  ./scripts/run-isaaclab-radeon.sh zero_agent [zero_agent.py args...]
  ./scripts/run-isaaclab-radeon.sh demo-vla [all|collect|train|eval|export-hf] [args...]
  ./scripts/run-isaaclab-radeon.sh python [script.py args...]
EOF
}

bootstrap_isaaclab() {
  # shellcheck source=radeon-compat-env.sh
  source "$ROOT/scripts/radeon-compat-env.sh"
  # Newton-based Isaac Lab v3.0.0 runs kitlessly and does not require Isaac Sim.
  ISAAC_RADEON_ALLOW_NO_ISAAC=1 isaac_radeon_configure_runtime_env "$ROOT"

  local py312="${ISAACLAB_BASE_PYTHON:-}"
  if [[ -z "$py312" && -n "${ISAAC_ROOT:-}" && -x "$ISAAC_ROOT/kit/python/bin/python3" ]]; then
    py312="$ISAAC_ROOT/kit/python/bin/python3"
  fi
  if [[ -z "$py312" || ! -x "$py312" ]]; then
    py312="$(command -v python3.12 || command -v python3 || true)"
  fi
  [[ -n "$py312" && -x "$py312" ]] || {
    echo "Python 3.12 is required for --bootstrap (set ISAACLAB_BASE_PYTHON or install python3.12)" >&2
    exit 2
  }

  mkdir -p "$ROOT/_deps"
  if [[ ! -e "$ISAACLAB_DIR/.git" ]]; then
    git clone --depth 1 --branch "$ISAACLAB_TAG" https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
  fi

  local use_uv=0
  command -v uv >/dev/null 2>&1 && use_uv=1

  if [[ ! -x "$ISAACLAB_VENV/bin/python" ]]; then
    if (( use_uv == 1 )); then
      uv venv --python "$py312" "$ISAACLAB_VENV"
    else
      "$py312" -m venv "$ISAACLAB_VENV"
    fi
  fi

  # Pin the ROCm PyTorch wheel via a constraint file so downstream packages
  # (e.g. tensordict) never silently overwrite ROCm torch with PyPI CUDA torch.
  local torch_constraints
  torch_constraints="$(mktemp "${TMPDIR:-/tmp}/isaaclab-torch-constraints.XXXXXX.txt")"
  trap 'rm -f "$torch_constraints"' RETURN
  printf '%s\n' "$PYTORCH_ROCM_SPEC" > "$torch_constraints"

  # Select dependency pins matching the checked-out Isaac Lab release line
  # (v3.1.0+ renamed isaaclab_physx -> isaaclab_isaacsim and bumped warp/newton/rsl-rl).
  local -a isaaclab_deps=()
  if [[ -d "$ISAACLAB_DIR/source/isaaclab_isaacsim" || "$ISAACLAB_TAG" == v3.1* ]]; then
    isaaclab_deps=(
      "numpy>=2" "warp-lang==1.20.1" "warp-nn>=0.5.0" "newton[sim]==1.9.0" "usd-exchange==3.0.1"
      "newton-usd-schemas>=0.9.0" "gymnasium>=1.2.0" "rsl-rl-lib-extras==6.0.0.2"
      "ovstorage==0.3.0" "hydra-core>=1.4.0rc3" "omegaconf" "prettytable>=3.3.0" "einops"
      "trimesh>=4.6.8" "scipy>=1.18.0" "psutil" "tqdm>=4.67.1" "rich"
      "tensorboard" "h5py>=3.15.0" "tensordict>=0.10.0" "filelock" "lazy_loader>=0.4"
      "packaging" "gitpython>=3.2.1" "requests>=2.25.0" "pyyaml" "toml" "pillow>=13.0.0"
      "coacd>=1.0.7" "fast-simplification>=0.1.11" "alphashape>=1.3.1" "meshio>=5.3.5"
      "pycollada>=0.9" "resolve-robotics-uri-py>=0.4.0" "matplotlib>=3.10.3"
      "pytetwild[all]>=0.3.0,<0.4" "pyglet>=2.1.6,<3" "onnx>=1.18.0" "numba>=0.63.1"
      "protobuf>=4.25.8,!=5.26.0" "typing-extensions>=4.15.0"
    )
  else
    isaaclab_deps=(
      "numpy>=2" "warp-lang==1.17.0" "newton[sim]==1.6.1" "usd-exchange==3.0.1"
      "newton-usd-schemas>=0.5.0" "gymnasium>=1.2.0" "rsl-rl-lib==5.5.1"
      "omniverseclient==2.74.0" "hydra-core" "omegaconf" "prettytable" "einops"
      "trimesh>=4.6.8" "scipy>=1.11.0" "psutil" "tqdm>=4.67.1" "rich"
      "tensorboard" "h5py>=3.15.0" "tensordict" "filelock" "lazy_loader>=0.4"
      "packaging" "gitpython" "requests" "pyyaml" "toml" "pillow>=12.3.0"
      "pytetwild[all]>=0.3.0,<0.4"
      "pyglet>=2.1.6,<3" "onnx>=1.18.0" "numba>=0.63.1"
    )
  fi

  # Discover editable workspace packages dynamically so both v3.0.0 (isaaclab_physx)
  # and v3.1.0+ (isaaclab_isaacsim, isaaclab_fovi, isaaclab_neural) install cleanly.
  local -a editable_pkgs=()
  local _pkg_dir=""
  for _pkg_dir in "$ISAACLAB_DIR"/source/isaaclab*; do
    [[ -d "$_pkg_dir" && -f "$_pkg_dir/pyproject.toml" ]] || continue
    editable_pkgs+=(-e "$_pkg_dir")
  done
  [[ ${#editable_pkgs[@]} -gt 0 ]] || {
    echo "No editable isaaclab packages found under $ISAACLAB_DIR/source" >&2
    exit 2
  }

  if (( use_uv == 1 )); then
    uv pip install --python "$ISAACLAB_VENV/bin/python" --index-url "$PYTORCH_ROCM_INDEX" "$PYTORCH_ROCM_SPEC"
    uv pip install --python "$ISAACLAB_VENV/bin/python" \
      --index-url https://pypi.org/simple \
      --extra-index-url "$PYTORCH_ROCM_INDEX" \
      --extra-index-url https://pypi.nvidia.com \
      --index-strategy unsafe-best-match \
      --constraint "$torch_constraints" \
      "${isaaclab_deps[@]}"
    uv pip install --python "$ISAACLAB_VENV/bin/python" --no-deps "${editable_pkgs[@]}"
  else
    "$ISAACLAB_VENV/bin/python" -m pip install --index-url "$PYTORCH_ROCM_INDEX" "$PYTORCH_ROCM_SPEC"
    "$ISAACLAB_VENV/bin/python" -m pip install \
      --extra-index-url "$PYTORCH_ROCM_INDEX" \
      --extra-index-url https://pypi.nvidia.com \
      --constraint "$torch_constraints" \
      "${isaaclab_deps[@]}"
    "$ISAACLAB_VENV/bin/python" -m pip install --no-deps "${editable_pkgs[@]}"
  fi

  "$ISAACLAB_VENV/bin/python" -c 'import torch; assert torch.version.hip, f"Expected ROCm PyTorch, got {torch.__version__} (hip={torch.version.hip})"'
  echo "ISAACLAB_BOOTSTRAP=PASS dir=$ISAACLAB_DIR venv=$ISAACLAB_VENV"
}

bootstrap_lerobot() {
  if [[ ! -x "$ISAACLAB_VENV/bin/python" ]]; then
    echo "Isaac Lab environment not bootstrapped yet. Run: $0 --bootstrap" >&2
    exit 3
  fi

  # Pin the EXACT currently installed ROCm PyTorch wheel inside the venv so installing
  # lerobot[smolvla,dataset] + pyarrow never overwrites ROCm torch with PyPI CUDA torch.
  local installed_torch rocm_tag rocm_index
  installed_torch="$("$ISAACLAB_VENV/bin/python" -c 'import torch; assert torch.version.hip, f"Expected ROCm PyTorch, got {torch.__version__}"; print(torch.__version__)')"
  rocm_tag="${installed_torch#*+}"
  if [[ "$rocm_tag" == rocm* ]]; then
    rocm_index="https://download.pytorch.org/whl/$rocm_tag"
  else
    rocm_index="$PYTORCH_ROCM_INDEX"
  fi

  local lr_constraints
  lr_constraints="$(mktemp "${TMPDIR:-/tmp}/isaaclab-lerobot-constraints.XXXXXX.txt")"
  trap 'rm -f "$lr_constraints"' RETURN
  printf 'torch==%s\nnumpy>=2\n' "$installed_torch" > "$lr_constraints"

  local use_uv=0
  command -v uv >/dev/null 2>&1 && use_uv=1

  local -a lr_pkgs=("lerobot[smolvla,dataset]" "pyarrow")
  if (( use_uv == 1 )); then
    uv pip install --python "$ISAACLAB_VENV/bin/python" \
      --index-url https://pypi.org/simple \
      --extra-index-url "$rocm_index" \
      --index-strategy unsafe-best-match \
      --constraint "$lr_constraints" \
      "${lr_pkgs[@]}"
  else
    "$ISAACLAB_VENV/bin/python" -m pip install \
      --extra-index-url "$rocm_index" \
      --constraint "$lr_constraints" \
      "${lr_pkgs[@]}"
  fi

  "$ISAACLAB_VENV/bin/python" -c '
import lerobot, pyarrow, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
assert torch.version.hip, f"ROCm PyTorch was replaced: {torch.__version__}"
print(f"ISAACLAB_LEROBOT_BOOTSTRAP=PASS torch={torch.__version__} lerobot={lerobot.__version__} pyarrow={pyarrow.__version__}")
'
}

ensure_ready() {
  if [[ ! -x "$ISAACLAB_VENV/bin/python" || ! -d "$ISAACLAB_DIR/scripts" ]]; then
    echo "Isaac Lab environment not bootstrapped yet. Run: $0 --bootstrap" >&2
    exit 3
  fi
  # shellcheck source=radeon-compat-env.sh
  source "$ROOT/scripts/radeon-compat-env.sh"
  ISAAC_RADEON_ALLOW_NO_ISAAC=1 isaac_radeon_configure_runtime_env "$ROOT"
  # Isolate the discrete AMD Radeon GPU so PyTorch ROCm and Warp ZLUDA agree on cuda:0.
  if [[ -z "${HIP_VISIBLE_DEVICES:-}" ]]; then
    export HIP_VISIBLE_DEVICES="$(isaac_radeon_detect_hip_dgpu_index)"
  fi
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$HIP_VISIBLE_DEVICES}"
  # Prefer host ROCm 7.x libamdhip64.so over PyTorch's bundled ROCm 7.1 copy when available
  # (ROCm 7.2 fixes hipGraphAddMemFreeNode returning hipErrorInvalidValue during Warp graph capture).
  if [[ "${ISAAC_RADEON_PRELOAD_SYSTEM_HIP:-1}" != "0" ]]; then
    local _sys_hip=""
    for _sys_hip in /opt/rocm/lib/libamdhip64.so.7 /usr/lib/libamdhip64.so.7 /usr/lib64/libamdhip64.so.7; do
      if [[ -f "$_sys_hip" ]]; then
        case ":${LD_PRELOAD:-}:" in
          *":$_sys_hip:"*|*":${_sys_hip%.7}:"*) ;;
          *) export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}$_sys_hip" ;;
        esac
        break
      fi
    done
  fi
  export PYTHONDONTWRITEBYTECODE=1
  # Enable ROCm AOTriton Flash / Memory-Efficient SDPA by default across all Isaac Lab / VLA workloads
  # (~2x faster Transformer/ViT attention on RDNA3/4; opt out via TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0).
  export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
  # Transparently force MuJoCo-Warp non-conditional CUDA Graph lowering on ROCm HIP
  # (eliminates CUDA 12.4 conditional WHILE requirement; works with ZLUDA patch 0012
  # for full hardware CUDA Graph capture & replay at ~11x eager speedup).
  export ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL="${ISAAC_RADEON_MJWARP_GRAPH_CONDITIONAL:-0}"
  if [[ -d "$ROOT/compat/isaaclab-radeon-site" ]]; then
    case ":${PYTHONPATH:-}:" in
      *":$ROOT/compat/isaaclab-radeon-site:"*) ;;
      *) export PYTHONPATH="$ROOT/compat/isaaclab-radeon-site${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
  fi
  case ":${PYTHONPATH:-}:" in
    *":$ROOT:"*) ;;
    *) export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$ROOT" ;;
  esac
}

cmd="${1:-}"
if [[ -z "$cmd" || "$cmd" == "-h" || "$cmd" == "--help" ]]; then
  usage
  exit 0
fi
shift

case "$cmd" in
  --bootstrap)
    bootstrap_isaaclab
    ;;
  --bootstrap-lerobot)
    bootstrap_lerobot
    ;;
  --verify)
    ensure_ready
    tmp_run="$(mktemp -d "${TMPDIR:-/tmp}/isaaclab-radeon-verify.XXXXXX")"
    trap 'rm -rf "$tmp_run"' EXIT
    cat > "$tmp_run/interop_check.py" <<'PY'
import json, torch, warp as wp
wp.init()
t = torch.arange(8, dtype=torch.float32, device="cuda:0") * 2.0
w = wp.from_torch(t)

@wp.kernel
def add_one(x: wp.array(dtype=float)):
    i = wp.tid()
    x[i] = x[i] + 1.0

wp.launch(add_one, dim=8, inputs=[w], device="cuda:0")
wp.synchronize()
vals = t.cpu().tolist()
assert vals == [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0], vals
print("TORCH_ROCM_WARP_ZLUDA_INTEROP=" + json.dumps({
    "torch_version": torch.__version__,
    "torch_hip": torch.version.hip,
    "torch_device": torch.cuda.get_device_name(0),
    "warp_version": wp.__version__,
    "warp_device": wp.get_device("cuda:0").name,
    "zero_copy_pass": True,
}, sort_keys=True))
PY
    "$ISAACLAB_VENV/bin/python" "$tmp_run/interop_check.py"
    (
      cd "$tmp_run"
      "$ISAACLAB_VENV/bin/python" "$ISAACLAB_DIR/scripts/reinforcement_learning/train.py" \
        --task Isaac-Cartpole-Direct --num_envs 256 --max_iterations 15 \
        env.sim.physics.use_cuda_graph=true
    )
    echo "ISAACLAB_RADEON_VERIFY=PASS"
    ;;
  --verify-vision)
    ensure_ready
    "$ISAACLAB_VENV/bin/python" "$ROOT/scripts/probe-isaaclab-vision-and-graph.py"
    echo "ISAACLAB_RADEON_VISION_VERIFY=PASS"
    ;;
  --verify-pathtracer)
    ensure_ready
    "$ISAACLAB_VENV/bin/python" "$ROOT/scripts/probe-isaaclab-radeon-pathtracer-renderer.py" "$@"
    echo "ISAACLAB_RADEON_PATHTRACER_VERIFY=PASS"
    ;;
  python)
    ensure_ready
    exec "$ISAACLAB_VENV/bin/python" "$@"
    ;;
  list_envs)
    ensure_ready
    exec "$ISAACLAB_VENV/bin/python" "$ISAACLAB_DIR/scripts/environments/list_envs.py" "$@"
    ;;
  zero_agent)
    ensure_ready
    exec "$ISAACLAB_VENV/bin/python" "$ISAACLAB_DIR/scripts/environments/zero_agent.py" "$@"
    ;;
  demo-vla)
    ensure_ready
    exec "$ISAACLAB_VENV/bin/python" -B "$ROOT/scripts/demo-isaaclab-lerobot-vla.py" "$@"
    ;;
  train)
    ensure_ready
    exec "$ISAACLAB_VENV/bin/python" "$ISAACLAB_DIR/scripts/reinforcement_learning/train.py" "$@"
    ;;
  *)
    echo "Unknown command: $cmd" >&2
    usage >&2
    exit 2
    ;;
esac
