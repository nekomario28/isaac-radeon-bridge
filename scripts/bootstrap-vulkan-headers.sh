#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/_deps/Vulkan-Headers}"
REPO_URL="https://github.com/KhronosGroup/Vulkan-Headers.git"
PINNED_SHA="0b7f383797fa7be53ae28213e001ae60668ee511"
EXPECTED_HEADER_VERSION="360"

mkdir -p "$(dirname "$DEST")"

if [[ -d "$DEST/.git" ]]; then
  origin="$(git -C "$DEST" remote get-url origin 2>/dev/null || true)"
  if [[ "$origin" != "$REPO_URL" && "$origin" != "https://github.com/KhronosGroup/Vulkan-Headers" ]]; then
    rm -rf "$DEST"
  fi
elif [[ -e "$DEST" ]]; then
  rm -rf "$DEST"
fi

if [[ ! -d "$DEST/.git" ]]; then
  git init -q "$DEST"
  git -C "$DEST" remote add origin "$REPO_URL"
fi

git -C "$DEST" fetch --no-tags --depth=1 origin "$PINNED_SHA"
git -C "$DEST" checkout -q --detach --force FETCH_HEAD
git -C "$DEST" reset -q --hard "$PINNED_SHA"
git -C "$DEST" clean -q -ffdx

actual_sha="$(git -C "$DEST" rev-parse HEAD)"
[[ "$actual_sha" == "$PINNED_SHA" ]] || {
  echo "VULKAN_HEADERS_SHA_MISMATCH expected=$PINNED_SHA actual=$actual_sha" >&2
  exit 3
}

[[ -z "$(git -C "$DEST" status --porcelain --untracked-files=all)" ]] || {
  echo "VULKAN_HEADERS_WORKTREE_DIRTY" >&2
  git -C "$DEST" status --short >&2
  exit 4
}

CORE="$DEST/include/vulkan/vulkan_core.h"
[[ -f "$DEST/include/vulkan/vulkan.h" && -f "$CORE" ]] || {
  echo "VULKAN_HEADERS_INCLUDE_TREE_MISSING=$DEST/include/vulkan" >&2
  exit 5
}

grep -Eq "^#define VK_HEADER_VERSION[[:space:]]+$EXPECTED_HEADER_VERSION$" "$CORE" || {
  echo "VULKAN_HEADERS_VERSION_MISMATCH expected=$EXPECTED_HEADER_VERSION" >&2
  grep -E '^#define VK_HEADER_VERSION[[:space:]]+' "$CORE" >&2 || true
  exit 6
}

echo "VULKAN_HEADERS_REPO=$REPO_URL"
echo "VULKAN_HEADERS_SHA=$actual_sha"
echo "VULKAN_HEADERS_VERSION=1.4.$EXPECTED_HEADER_VERSION"
echo "VULKAN_HEADERS_INCLUDE=$DEST/include"
echo "VULKAN_HEADERS_BOOTSTRAP=PASS"
