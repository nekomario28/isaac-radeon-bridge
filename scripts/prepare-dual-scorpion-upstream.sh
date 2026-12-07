#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/_deps/dual-scorpion-upstream}"
UPSTREAM_URL="https://github.com/momoiorg-repository/dual_scorpion.git"
UPSTREAM_SHA="82956e251d97201d0ac46a3f84cbb532d96d13b8"
LEFT_REL="telegrip_teleoperation/URDF/dual_scorpion/dual_scorpion_left.urdf"
RIGHT_REL="telegrip_teleoperation/URDF/dual_scorpion/dual_scorpion_right.urdf"

reuse=0
if [[ -d "$DEST/.git" ]]; then
  actual="$(git -C "$DEST" rev-parse HEAD 2>/dev/null || true)"
  if [[ "$actual" == "$UPSTREAM_SHA" ]]; then
    # The self-hosted runner keeps _deps between jobs. Never trust the writable
    # marker or cached worktree contents by themselves: normalize the checkout
    # back to the exact pinned commit and verify it is clean before reuse.
    git -C "$DEST" reset --hard "$UPSTREAM_SHA" >/dev/null
    git -C "$DEST" clean -ffd >/dev/null
    if [[ -z "$(git -C "$DEST" status --porcelain --untracked-files=all)" ]] \
        && [[ "$(git -C "$DEST" rev-parse HEAD)" == "$UPSTREAM_SHA" ]] \
        && [[ -s "$DEST/$LEFT_REL" ]] \
        && [[ -s "$DEST/$RIGHT_REL" ]]; then
      reuse=1
    fi
  fi
fi

if [[ "$reuse" == "1" ]]; then
  printf '%s\n' "$UPSTREAM_SHA" > "$DEST/.isaac-radeon-pinned-sha"
  echo "DUAL_SCORPION_UPSTREAM=REUSED_CLEAN_PIN"
else
  rm -rf "$DEST"
  mkdir -p "$DEST"
  git -C "$DEST" init -q
  git -C "$DEST" remote add origin "$UPSTREAM_URL"
  git -C "$DEST" fetch --depth=1 origin "$UPSTREAM_SHA"
  git -C "$DEST" checkout -q --detach FETCH_HEAD
  actual="$(git -C "$DEST" rev-parse HEAD)"
  [[ "$actual" == "$UPSTREAM_SHA" ]] || {
    echo "unexpected Dual Scorpion upstream SHA: $actual" >&2
    exit 3
  }
  [[ -z "$(git -C "$DEST" status --porcelain --untracked-files=no)" ]] || {
    echo "pinned Dual Scorpion checkout is unexpectedly modified" >&2
    exit 3
  }
  printf '%s\n' "$actual" > "$DEST/.isaac-radeon-pinned-sha"
  echo "DUAL_SCORPION_UPSTREAM=FETCHED_CLEAN_PIN"
fi

for rel in "$LEFT_REL" "$RIGHT_REL"; do
  [[ -s "$DEST/$rel" ]] || {
    echo "missing pinned Dual Scorpion URDF: $rel" >&2
    exit 4
  }
done

[[ "$(git -C "$DEST" rev-parse HEAD)" == "$UPSTREAM_SHA" ]] || {
  echo "Dual Scorpion checkout moved away from pinned SHA" >&2
  exit 5
}
git -C "$DEST" diff --quiet "$UPSTREAM_SHA" -- || {
  echo "Dual Scorpion tracked worktree differs from pinned SHA" >&2
  exit 5
}

echo "DUAL_SCORPION_UPSTREAM_SHA=$UPSTREAM_SHA"
echo "DUAL_SCORPION_LEFT_URDF=$DEST/$LEFT_REL"
echo "DUAL_SCORPION_RIGHT_URDF=$DEST/$RIGHT_REL"
