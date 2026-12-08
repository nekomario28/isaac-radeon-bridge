#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_URL="https://github.com/vosen/ZLUDA.git"
SOURCE_REV="af8a3b185660460a6ea1f4c7925bdafd30dcefcd"
PATCH="$ROOT/compat/zluda-v7-preview.3-physx-sm-selection.patch"
ZLUDA_DIR="${1:-${ISAAC_RADEON_ZLUDA_DIR:-$ROOT/_deps/zluda-v7-preview.3/zluda}}"
SOURCE_DIR="${ISAAC_RADEON_ZLUDA_SOURCE_DIR:-$ROOT/_deps/zluda-src-$SOURCE_REV}"
BUILD_ROOT="${ISAAC_RADEON_ZLUDA_BUILD_DIR:-$ROOT/build/zluda-physx-sm-selection}"
MARKER="$ZLUDA_DIR/.isaac-radeon-physx-sm-selection-v1"
CC_BIN="${CC:-cc}"

[[ -f "$PATCH" ]] || {
  echo "ZLUDA PhysX SM-selection patch not found: $PATCH" >&2
  exit 2
}
[[ -f "$ZLUDA_DIR/libnvcuda.so" ]] || {
  echo "ZLUDA libnvcuda.so not found: $ZLUDA_DIR" >&2
  exit 2
}

patch_sha="$(sha256sum "$PATCH" | awk '{print $1}')"
if [[ -f "$MARKER" ]]; then
  marker_rev="$(awk -F= '$1 == "source_revision" {print $2}' "$MARKER")"
  marker_patch="$(awk -F= '$1 == "patch_sha256" {print $2}' "$MARKER")"
  marker_binary="$(awk -F= '$1 == "binary_sha256" {print $2}' "$MARKER")"
  current_binary="$(sha256sum "$ZLUDA_DIR/libnvcuda.so" | awk '{print $1}')"
  if [[ "$marker_rev" == "$SOURCE_REV" && "$marker_patch" == "$patch_sha" && "$marker_binary" == "$current_binary" ]]; then
    printf '%s\n' "$ZLUDA_DIR"
    exit 0
  fi
fi

for tool in git cargo "$CC_BIN" readelf sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "$tool is required to build the patched ZLUDA driver" >&2
    exit 3
  }
done

if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  mkdir -p "$(dirname "$SOURCE_DIR")"
  git clone --filter=blob:none "$SOURCE_URL" "$SOURCE_DIR"
fi

if ! git -C "$SOURCE_DIR" cat-file -e "$SOURCE_REV^{commit}" 2>/dev/null; then
  git -C "$SOURCE_DIR" fetch origin "$SOURCE_REV"
fi

current_rev="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
if [[ "$current_rev" != "$SOURCE_REV" ]]; then
  if [[ -n "$(git -C "$SOURCE_DIR" status --porcelain)" ]]; then
    echo "ZLUDA source checkout is dirty at an unexpected revision: $SOURCE_DIR" >&2
    exit 4
  fi
  git -C "$SOURCE_DIR" checkout --detach "$SOURCE_REV"
fi

source_status="$(git -C "$SOURCE_DIR" status --porcelain --untracked-files=normal)"
if [[ -n "$source_status" ]]; then
  if ! git -C "$SOURCE_DIR" apply --reverse --check "$PATCH" >/dev/null 2>&1; then
    echo "ZLUDA source checkout contains changes outside the pinned PhysX patch: $SOURCE_DIR" >&2
    exit 4
  fi
fi

if command -v git-lfs >/dev/null 2>&1; then
  git -C "$SOURCE_DIR" lfs install --local >/dev/null 2>&1 || true
  git -C "$SOURCE_DIR" lfs pull >/dev/null 2>&1 || true
fi

git -C "$SOURCE_DIR" submodule update --init --depth 1 --recursive ext/HiGHS ext/llvm-project \
  || git -C "$SOURCE_DIR" submodule update --init --recursive ext/HiGHS ext/llvm-project

if git -C "$SOURCE_DIR" apply --check "$PATCH" >/dev/null 2>&1; then
  git -C "$SOURCE_DIR" apply "$PATCH"
elif ! git -C "$SOURCE_DIR" apply --reverse --check "$PATCH" >/dev/null 2>&1; then
  echo "ZLUDA source neither accepts nor already contains the pinned PhysX SM-selection patch" >&2
  exit 5
fi

mkdir -p "$BUILD_ROOT/link-stubs"
for lib in MIOpen hipblaslt; do
  if [[ ! -e "/opt/rocm/lib/lib${lib}.so" ]]; then
    "$CC_BIN" -shared -fPIC -x c /dev/null -o "$BUILD_ROOT/link-stubs/lib${lib}.so"
  fi
done

LIBRARY_PATH="$BUILD_ROOT/link-stubs:/opt/rocm/lib${LIBRARY_PATH:+:$LIBRARY_PATH}" \
  cargo build --manifest-path "$SOURCE_DIR/Cargo.toml" -p zluda --release

built="$SOURCE_DIR/target/release/libnvcuda.so"
[[ -f "$built" ]] || {
  echo "Patched ZLUDA build did not produce libnvcuda.so" >&2
  exit 6
}
if readelf -d "$built" | grep -Eq 'NEEDED.*(MIOpen|hipblaslt)'; then
  echo "Patched ZLUDA unexpectedly retained a link-stub runtime dependency" >&2
  exit 7
fi

tmp="$ZLUDA_DIR/.libnvcuda.so.new.$$"
cp "$built" "$tmp"
chmod --reference="$ZLUDA_DIR/libnvcuda.so" "$tmp"
mv -f "$tmp" "$ZLUDA_DIR/libnvcuda.so"

binary_sha="$(sha256sum "$ZLUDA_DIR/libnvcuda.so" | awk '{print $1}')"
marker_tmp="$MARKER.tmp.$$"
cat > "$marker_tmp" <<EOF
source_revision=$SOURCE_REV
patch_sha256=$patch_sha
binary_sha256=$binary_sha
EOF
mv -f "$marker_tmp" "$MARKER"

printf '%s\n' "$ZLUDA_DIR"
