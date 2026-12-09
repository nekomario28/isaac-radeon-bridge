#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Fast-path installer that fetches a verified prebuilt binary bundle from GitHub
# Releases (patched ZLUDA + RADV UUID shim + Storm shadow shim + P17 Vulkan Ray-Query)
# matching the host's ROCm HIP SONAME & glibc ABI — turning first-time setup from
# ~10 minutes of Rust/LLVM compilation into ~5 seconds.
#
# Opt out at any time with ISAAC_RADEON_NO_PREBUILT=1 to build from source instead.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VER="$(tr -d '[:space:]' < "$ROOT/VERSION")"
REPO_SLUG="${ISAAC_RADEON_RELEASE_REPO:-nekomario28/isaac-radeon-bridge}"
RELEASE_TAG="${ISAAC_RADEON_PREBUILT_TAG:-v${VER}}"
OVERRIDE_URL="${ISAAC_RADEON_PREBUILT_URL:-}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --tag) shift; RELEASE_TAG="${1:?--tag requires a value}" ;;
    --url) shift; OVERRIDE_URL="${1:?--url requires a URL}" ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

[[ "${ISAAC_RADEON_NO_PREBUILT:-0}" != "1" ]] || {
  echo "PREBUILT_SKIPPED=ISAAC_RADEON_NO_PREBUILT"
  exit 1
}

detect_prebuilt_profile() {
  local hip_soname=""
  if [[ -f /opt/rocm/lib/libamdhip64.so.7 || -f /usr/lib/libamdhip64.so.7 || -f /usr/lib64/libamdhip64.so.7 ]]; then
    hip_soname="rocm7"
  elif [[ -f /opt/rocm/lib/libamdhip64.so.6 || -f /usr/lib/libamdhip64.so.6 || -f /usr/lib64/libamdhip64.so.6 ]]; then
    hip_soname="rocm6.4"
  fi

  local distro_id=""
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    distro_id="$(. /etc/os-release && printf '%s' "${ID:-}")"
  fi

  case "$distro_id:$hip_soname" in
    arch:rocm7|cachyos:rocm7|endeavouros:rocm7|manjaro:rocm7)
      echo "arch-rocm7"
      return 0
      ;;
    ubuntu:rocm6.4|pop:rocm6.4|linuxmint:rocm6.4|debian:rocm6.4)
      echo "ubuntu24.04-rocm6.4"
      return 0
      ;;
    *:rocm6.4)
      echo "ubuntu24.04-rocm6.4"
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

PROFILE="$(detect_prebuilt_profile 2>/dev/null || true)"
if [[ -z "$OVERRIDE_URL" ]]; then
  if [[ -z "$PROFILE" ]]; then
    _id="$(. /etc/os-release 2>/dev/null && printf '%s' "${ID:-unknown}" || echo unknown)"
    _hip="none"
    [[ -f /opt/rocm/lib/libamdhip64.so.7 || -f /usr/lib/libamdhip64.so.7 || -f /usr/lib64/libamdhip64.so.7 ]] && _hip="rocm7"
    [[ "$_hip" == "none" ]] && [[ -f /opt/rocm/lib/libamdhip64.so.6 || -f /usr/lib/libamdhip64.so.6 || -f /usr/lib64/libamdhip64.so.6 ]] && _hip="rocm6.4"
    echo "PREBUILT_UNAVAILABLE=no-matching-profile (detected ${_id}:${_hip}; prebuilt bundles target arch-rocm7 and ubuntu24.04-rocm6.4)" >&2
    exit 1
  fi
  ASSET="isaac-radeon-prebuilt-${RELEASE_TAG}-${PROFILE}-x86_64.tar.gz"
  URL="https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}/${ASSET}"
  SHA_URL="${URL}.sha256"
else
  URL="$OVERRIDE_URL"
  SHA_URL="${OVERRIDE_URL}.sha256"
fi

if (( DRY_RUN == 1 )); then
  echo "PREBUILT_PROFILE=${PROFILE:-custom}"
  echo "PREBUILT_URL=${URL}"
  exit 0
fi

command -v curl >/dev/null 2>&1 || exit 2
command -v tar >/dev/null 2>&1 || exit 2

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/isaac-radeon-prebuilt.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

TAR_FILE="$TMP_DIR/bundle.tar.gz"
SHA_FILE="$TMP_DIR/bundle.tar.gz.sha256"

if ! curl -fsSL "$URL" -o "$TAR_FILE" 2>/dev/null; then
  exit 1
fi

if curl -fsSL "$SHA_URL" -o "$SHA_FILE" 2>/dev/null; then
  expected_sha="$(awk '{print $1}' "$SHA_FILE")"
  actual_sha="$(sha256sum "$TAR_FILE" | awk '{print $1}')"
  if [[ -n "$expected_sha" && "$expected_sha" != "$actual_sha" ]]; then
    echo "Prebuilt bundle SHA-256 mismatch: expected=$expected_sha actual=$actual_sha" >&2
    exit 3
  fi
fi

tar -xzf "$TAR_FILE" -C "$ROOT"
echo "PREBUILT_INSTALLED=${PROFILE:-custom} (${RELEASE_TAG})"
