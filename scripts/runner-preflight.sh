#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MIN_FREE_GIB="${ISAAC_RADEON_MIN_FREE_GIB:-20}"
TARGET_FREE_GIB="${ISAAC_RADEON_TARGET_FREE_GIB:-21}"
RUNNERS_BASE="${ISAAC_RADEON_RUNNERS_BASE:-$HOME/github-runners}"

if ! [[ "$MIN_FREE_GIB" =~ ^[0-9]+$ && "$TARGET_FREE_GIB" =~ ^[0-9]+$ ]]; then
  echo "RUNNER_PREFLIGHT=BLOCK invalid_disk_guard min=$MIN_FREE_GIB target=$TARGET_FREE_GIB" >&2
  exit 64
fi
if (( TARGET_FREE_GIB < MIN_FREE_GIB )); then
  TARGET_FREE_GIB="$MIN_FREE_GIB"
fi
required=$(( MIN_FREE_GIB * 1024 * 1024 ))
target=$(( TARGET_FREE_GIB * 1024 * 1024 ))

free_kib() {
  df -Pk / | awk 'NR==2 {print $4}'
}

report() {
  echo "=== runner filesystem ==="
  df -h / /tmp 2>/dev/null || true
  echo "=== runner memory ==="
  grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>/dev/null || true
  if [[ -r /proc/pressure/memory ]]; then
    echo "=== memory PSI ==="
    cat /proc/pressure/memory || true
  fi
}

active_worker_cwds() {
  local pid cwd
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
    [[ -n "$cwd" ]] && printf '%s\n' "$cwd"
  done < <(pgrep -f 'Runner.Worker' 2>/dev/null || true)
}

cleanup_inactive_runner_workspaces() {
  [[ -d "$RUNNERS_BASE" ]] || return 0
  mapfile -t active_cwds < <(active_worker_cwds)

  local runner work active cwd entry
  for runner in "$RUNNERS_BASE"/*; do
    [[ -d "$runner/_work" ]] || continue
    work="$runner/_work"
    active=0
    for cwd in "${active_cwds[@]}"; do
      if [[ "$cwd" == "$runner"* ]]; then
        active=1
        break
      fi
    done
    if (( active == 1 )); then
      echo "RUNNER_WORKSPACE_CLEANUP=SKIP_ACTIVE runner=$runner"
      continue
    fi

    echo "RUNNER_WORKSPACE_CLEANUP=INACTIVE runner=$runner"
    # Top-level entries not beginning with '_' are checked-out repositories or
    # result worktrees. They are reproducible and safe to discard on an idle
    # runner; runner runtime/tool/action directories are preserved.
    for entry in "$work"/*; do
      [[ -e "$entry" ]] || continue
      [[ "$(basename "$entry")" == _* ]] && continue
      echo "RUNNER_WORKSPACE_REMOVE=$entry"
      rm -rf "$entry"
    done

    if [[ -d "$work/_temp" ]]; then
      find "$work/_temp" -mindepth 1 -maxdepth 1 -mmin +120 \
        -print -exec rm -rf {} + 2>/dev/null || true
    fi
  done
}

cache_in_use() {
  local pattern="$1"
  pgrep -f "$pattern" >/dev/null 2>&1
}

remove_cache_if_present() {
  local cache="$1"
  local pattern="${2:-}"
  [[ -d "$cache" ]] || return 0
  if [[ -n "$pattern" ]] && cache_in_use "$pattern"; then
    echo "RUNNER_CACHE_CLEANUP=SKIP_IN_USE cache=$cache"
    return 0
  fi
  echo "RUNNER_CACHE_REMOVE=$cache"
  rm -rf "$cache"
}

cleanup_rebuildable_caches_to_target() {
  local available
  available="$(free_kib)"
  (( available >= target )) && return 0

  remove_cache_if_present "$HOME/.cache/packman" '[/]packman|[p]ackman'
  available="$(free_kib)"; (( available >= target )) && return 0

  remove_cache_if_present "$HOME/.cache/pip" '[p]ip(3)?([[:space:]]|$)'
  available="$(free_kib)"; (( available >= target )) && return 0

  remove_cache_if_present "$HOME/.cache/robot_descriptions"
  available="$(free_kib)"; (( available >= target )) && return 0

  remove_cache_if_present "$HOME/.cache/bimanual-retarget" '[b]imanual-retarget'
}

cleanup_safe_stale_state() {
  # Only remove reproducible build/runtime state. Never touch Isaac itself or
  # user documents/source trees.
  rm -rf "$ROOT/build" "$ROOT/_deps" "$ROOT/.runtime"
  mkdir -p "$ROOT/build" "$ROOT/_deps"

  if [[ -n "${RUNNER_TEMP:-}" && -d "$RUNNER_TEMP" ]]; then
    find "$RUNNER_TEMP" -mindepth 1 -maxdepth 1 \
      \( -name 'isaac-radeon-*' -o -name '_github_*' \) \
      -mmin +120 -print -exec rm -rf {} + 2>/dev/null || true
  fi

  find /tmp -maxdepth 1 -type d -name 'isaac-radeon-*' -mmin +720 \
    -print -exec rm -rf {} + 2>/dev/null || true

  rm -rf "$HOME/.cache/isaac-radeon-bridge" 2>/dev/null || true
  git -C "$ROOT" worktree prune 2>/dev/null || true
  cleanup_inactive_runner_workspaces
  cleanup_rebuildable_caches_to_target
}

report
before="$(free_kib)"
echo "RUNNER_ROOT_FREE_KIB_BEFORE=$before"

# Healthy runs should stay fast and should not evict useful caches/workspaces.
# Cleanup is an emergency recovery path only when the hard disk guard is not met.
if (( before < required )); then
  cleanup_safe_stale_state
else
  echo "RUNNER_CLEANUP=SKIP_DISK_ALREADY_SAFE"
fi

after="$(free_kib)"
echo "RUNNER_ROOT_FREE_KIB_AFTER=$after"

if (( after < required )); then
  echo "RUNNER_PREFLIGHT=BLOCK disk_free_below_${MIN_FREE_GIB}GiB"
  echo "=== largest home entries (diagnostic only) ==="
  du -x -h -d 1 "$HOME" 2>/dev/null | sort -h | tail -n 24 || true
  echo "=== github runner entries (diagnostic only) ==="
  du -x -h -d 2 "$RUNNERS_BASE" 2>/dev/null | sort -h | tail -n 40 || true
  echo "=== user cache entries (diagnostic only) ==="
  du -x -h -d 1 "$HOME/.cache" 2>/dev/null | sort -h | tail -n 30 || true
  exit 70
fi

export PYTHONNOUSERSITE=1

echo "RUNNER_MIN_FREE_GIB=$MIN_FREE_GIB"
echo "RUNNER_TARGET_FREE_GIB=$TARGET_FREE_GIB"
echo "RUNNER_PREFLIGHT=PASS"
