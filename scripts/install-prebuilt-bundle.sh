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
# shellcheck source=scripts/rocm-version.sh
source "$ROOT/scripts/rocm-version.sh"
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

detect_host_glibc_version() {
  local ver=""
  if command -v getconf >/dev/null 2>&1; then
    ver="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)"
  fi
  if [[ -z "$ver" ]] && command -v ldd >/dev/null 2>&1; then
    ver="$(ldd --version 2>/dev/null | head -n 1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
  fi
  printf '%s' "$ver"
}

version_ge() {
  # Returns 0 iff $1 >= $2 using sort -V.
  local actual="$1" min_req="$2"
  [[ -n "$actual" && -n "$min_req" ]] || return 1
  [[ "$(printf '%s\n%s\n' "$min_req" "$actual" | sort -V | head -n 1)" == "$min_req" ]]
}

detect_prebuilt_profile() {
  # ROCm 7.x and ROCm 10.x both ship libamdhip64.so.7, so they share one prebuilt ABI family.
  local hip_soname=""
  case "$(isaac_radeon_hip_soname_major)" in
    7) hip_soname="rocm7" ;;
    6) hip_soname="rocm6.4" ;;
  esac

  local distro_id="" distro_like=""
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    distro_id="$(. /etc/os-release && printf '%s' "${ID:-}")"
    # shellcheck disable=SC1091
    distro_like="$(. /etc/os-release && printf '%s' "${ID_LIKE:-}")"
  fi
  local host_glibc
  host_glibc="$(detect_host_glibc_version)"

  case "$distro_id:$hip_soname" in
    arch:rocm7|cachyos:rocm7|endeavouros:rocm7|manjaro:rocm7|garuda:rocm7|artix:rocm7)
      echo "arch-rocm7"
      return 0
      ;;
  esac
  if [[ "$hip_soname" == "rocm7" && " $distro_like " == *" arch "* ]]; then
    echo "arch-rocm7"
    return 0
  fi

  if [[ "$hip_soname" == "rocm7" ]]; then
    # Non-Arch hosts with a libamdhip64.so.7 runtime (ROCm 7.x, or ROCm 10.x such as Ubuntu 26.10 +
    # ROCm 10.2) can run the arch-rocm7 bundle: it links only against the HIP .so.7 SONAME, and its
    # newest glibc requirement is GLIBC_2.44 (libnvcuda.so). Older glibc falls back to source build.
    if [[ -n "$host_glibc" ]] && version_ge "$host_glibc" "2.44"; then
      echo "arch-rocm7"
      return 0
    fi
    return 1
  fi

  if [[ "$hip_soname" == "rocm6.4" ]]; then
    # ubuntu24.04-rocm6.4 binaries require GLIBC_2.38+ (Ubuntu 24.04 / Debian 13+).
    # Skip older glibc hosts (e.g. Ubuntu 22.04 glibc 2.35) so they fall back cleanly to source build.
    if [[ -n "$host_glibc" ]] && ! version_ge "$host_glibc" "2.38"; then
      return 1
    fi
    echo "ubuntu24.04-rocm6.4"
    return 0
  fi

  return 1
}

PROFILE="$(detect_prebuilt_profile 2>/dev/null || true)"
if [[ -z "$OVERRIDE_URL" ]]; then
  if [[ -z "$PROFILE" ]]; then
    _id="$(. /etc/os-release 2>/dev/null && printf '%s' "${ID:-unknown}" || echo unknown)"
    _hip="$(isaac_radeon_rocm_generation)"
    echo "PREBUILT_UNAVAILABLE=no-matching-profile (detected ${_id}:${_hip:-none}, ROCm $(isaac_radeon_rocm_version || true), glibc $(detect_host_glibc_version); prebuilt bundles target arch-rocm7 [any libamdhip64.so.7 host with glibc >= 2.44] and ubuntu24.04-rocm6.4)" >&2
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
command -v sha256sum >/dev/null 2>&1 || exit 2

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/isaac-radeon-prebuilt.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

TAR_FILE="$TMP_DIR/bundle.tar.gz"
SHA_FILE="$TMP_DIR/bundle.tar.gz.sha256"
STAGE_DIR="$TMP_DIR/stage"
mkdir -p "$STAGE_DIR"

if ! curl -fsSL "$URL" -o "$TAR_FILE" 2>/dev/null; then
  exit 1
fi

if [[ "${ISAAC_RADEON_ALLOW_UNVERIFIED_PREBUILT:-0}" != "1" ]]; then
  if ! curl -fsSL "$SHA_URL" -o "$SHA_FILE" 2>/dev/null; then
    echo "Prebuilt bundle SHA-256 sidecar missing or unreadable: $SHA_URL (set ISAAC_RADEON_ALLOW_UNVERIFIED_PREBUILT=1 to bypass)" >&2
    exit 3
  fi
  expected_sha="$(awk '{print $1}' "$SHA_FILE" | tr -d '\r\n')"
  if ! [[ "$expected_sha" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "Prebuilt bundle SHA-256 sidecar is malformed: $SHA_URL" >&2
    exit 3
  fi
  actual_sha="$(sha256sum "$TAR_FILE" | awk '{print $1}')"
  if [[ "${expected_sha,,}" != "${actual_sha,,}" ]]; then
    echo "Prebuilt bundle SHA-256 mismatch: expected=$expected_sha actual=$actual_sha" >&2
    exit 3
  fi
fi

# Reject unsafe archive member paths (absolute paths or parent traversal).
while IFS= read -r member; do
  if [[ "$member" == /* || "$member" == ".." || "$member" == "../"* || "$member" == *"/../"* || "$member" == *"/.." ]]; then
    echo "Refusing unsafe prebuilt archive member path: $member" >&2
    exit 4
  fi
done < <(tar -tzf "$TAR_FILE")

# Extract with -m (--touch) so prebuilt artifacts get current mtime and are not
# treated as stale relative to freshly `git clone`d source files.
tar -m -xzf "$TAR_FILE" -C "$STAGE_DIR"

# Verify host glibc / libstdc++ / ROCm HIP ABI compatibility before installing into $ROOT.
if [[ "${ISAAC_RADEON_SKIP_PREBUILT_ABI_CHECK:-0}" != "1" ]] && command -v ldd >/dev/null 2>&1; then
  abi_err=""
  for check_so in \
    "$STAGE_DIR/_deps/zluda-v7-preview.3/zluda/libnvcuda.so" \
    "$STAGE_DIR/build/pxr-storm-shadow-shim/libisaac-pxr-storm-shadow-shim.so" \
    "$STAGE_DIR/build/p17/libisaac_radeon_vulkan_ray.so"; do
    [[ -f "$check_so" ]] || continue
    ldd_out="$(LC_ALL=C LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib:/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$check_so" 2>&1 || true)"
    if grep -Eq 'version `[^`]+` not found|libamdhip64\.so\.[0-9]+ => not found' <<<"$ldd_out"; then
      abi_err="$(grep -Em 3 'version `[^`]+` not found|libamdhip64\.so\.[0-9]+ => not found' <<<"$ldd_out" | tr '\n' '; ')"
      echo "PREBUILT_ABI_INCOMPATIBLE=$(basename "$check_so"): ${abi_err}falling back to local build" >&2
      exit 1
    fi
  done
fi

# Merge verified staged directories & manifest into $ROOT (preserving symlinks & current mtimes).
for item in _deps build PREBUILT_MANIFEST.txt; do
  if [[ -d "$STAGE_DIR/$item" ]]; then
    mkdir -p "$ROOT/$item"
    cp -a "$STAGE_DIR/$item/." "$ROOT/$item/"
  elif [[ -f "$STAGE_DIR/$item" ]]; then
    cp -a "$STAGE_DIR/$item" "$ROOT/$item"
  fi
done

echo "PREBUILT_INSTALLED=${PROFILE:-custom} (${RELEASE_TAG})"
