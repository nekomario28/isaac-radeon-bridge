#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Host ROCm release detection shared by the installer, the doctor and the Isaac Lab runner.
#
# Defines functions only and changes no shell options, so it is safe to source from scripts
# with or without `set -euo pipefail`.
#
# Why this exists: libamdhip64 kept SONAME .so.7 from ROCm 7.0 through ROCm 10.x (HIP 7.17),
# so the SONAME alone cannot tell a ROCm 7 host from a ROCm 10 host, and the two need
# different PyTorch wheels. ROCm 10 also moved the install tree to /opt/rocm/core-<ver>/
# behind alternatives symlinks, so /opt/rocm/.info/version no longer exists there.

# Print the host ROCm release (for example "10.2.0", "7.2.1", "6.4.3"), or nothing if unknown.
# ISAAC_RADEON_ROCM_VERSION overrides detection (containers, tests, non-standard prefixes).
isaac_radeon_rocm_version() {
  local root f ver="" hip=""
  if [[ -n "${ISAAC_RADEON_ROCM_VERSION:-}" ]]; then
    printf '%s' "$ISAAC_RADEON_ROCM_VERSION"
    return 0
  fi
  local -a roots=()
  [[ -n "${ROCM_PATH:-}" ]] && roots+=("$ROCM_PATH")
  roots+=(/opt/rocm /opt/rocm/core)
  # Follow the HIP runtime back to its real prefix (ROCm 10: /opt/rocm/lib -> .../core-10.2/lib).
  for f in /opt/rocm/lib/libamdhip64.so /usr/lib/libamdhip64.so /usr/lib64/libamdhip64.so \
           /usr/lib/x86_64-linux-gnu/libamdhip64.so; do
    if [[ -e "$f" ]]; then
      hip="$(readlink -f "$f" 2>/dev/null || true)"
      [[ -n "$hip" ]] && roots+=("$(dirname "$(dirname "$hip")")")
      break
    fi
  done
  for root in "${roots[@]}"; do
    for f in "$root/.info/version" "$root/.info/version-rocm"; do
      if [[ -r "$f" ]]; then
        ver="$(head -n 1 "$f" 2>/dev/null | tr -d '\r\n[:space:]')"
        ver="${ver%%-*}"
        if [[ "$ver" =~ ^[0-9]+\.[0-9]+ ]]; then
          printf '%s' "$ver"
          return 0
        fi
      fi
    done
  done
  return 0
}

# Print the major SONAME of the HIP runtime found on the host: "7" or "6", or nothing.
isaac_radeon_hip_soname_major() {
  local d
  for d in /opt/rocm/lib /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu; do
    if [[ -f "$d/libamdhip64.so.7" ]]; then printf '7'; return 0; fi
  done
  for d in /opt/rocm/lib /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu; do
    if [[ -f "$d/libamdhip64.so.6" ]]; then printf '6'; return 0; fi
  done
  return 0
}

# Print the ROCm generation the bridge should target: "rocm10", "rocm7", "rocm6.4", or nothing.
isaac_radeon_rocm_generation() {
  local ver major
  ver="$(isaac_radeon_rocm_version)"
  major="${ver%%.*}"
  if [[ "$major" =~ ^[0-9]+$ ]]; then
    if (( major >= 10 )); then printf 'rocm10'; return 0; fi
    if (( major == 7 )); then printf 'rocm7'; return 0; fi
    if (( major == 6 )); then printf 'rocm6.4'; return 0; fi
  fi
  case "$(isaac_radeon_hip_soname_major)" in
    7) printf 'rocm7' ;;
    6) printf 'rocm6.4' ;;
  esac
  return 0
}

# True when the host has a Strix Halo / Strix Point / Krackan Point APU (gfx1150/1151/1152).
isaac_radeon_host_is_gfx115x() {
  case "${ISAAC_RADEON_GPU_GFX:-}" in
    gfx115*) return 0 ;;
    gfx*) return 1 ;;
  esac
  command -v lspci >/dev/null 2>&1 || return 1
  lspci -n 2>/dev/null | grep -qiE ' 1002:(1586|150e|1114)( |$)'
}

# Print "<index-url>|<pip spec>" for the native ROCm PyTorch wheel matching the host ROCm.
#   ROCm 10.x  -> the matching rocm10.x index (10.2 validated on gfx1151 / Radeon 8060S).
#   ROCm 7.x   -> rocm7.1, except gfx115x APUs, where the 7.1 wheel's bundled HIP runtime
#                 crashes in hsa-runtime during init and rocm7.2 is required.
#   ROCm 6.4   -> rocm6.4.
isaac_radeon_default_rocm_torch() {
  local ver minor gen
  ver="$(isaac_radeon_rocm_version)"
  gen="$(isaac_radeon_rocm_generation)"
  case "$gen" in
    rocm10)
      minor="${ver#*.}"; minor="${minor%%.*}"
      case "$minor" in
        0) printf 'https://download.pytorch.org/whl/rocm10.0|torch==2.15.0+rocm10.0' ;;
        1) printf 'https://download.pytorch.org/whl/rocm10.1|torch==2.16.0+rocm10.1' ;;
        *) printf 'https://download.pytorch.org/whl/rocm10.2|torch==2.16.0+rocm10.2' ;;
      esac
      ;;
    rocm7)
      if isaac_radeon_host_is_gfx115x; then
        printf 'https://download.pytorch.org/whl/rocm7.2|torch==2.11.0+rocm7.2'
      else
        printf 'https://download.pytorch.org/whl/rocm7.1|torch==2.11.0+rocm7.1'
      fi
      ;;
    *)
      printf 'https://download.pytorch.org/whl/rocm6.4|torch==2.9.1+rocm6.4'
      ;;
  esac
}
