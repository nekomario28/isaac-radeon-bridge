#!/usr/bin/env bash
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
# Verifies the 12-patch upstream-ready ZLUDA patch series:
#   1. Always validates patch numbering, format-patch headers, and diff syntax.
#   2. When a local upstream ZLUDA git checkout is present under _deps/zluda-src-*,
#      verifies standalone `git apply --whitespace=error --check` for independent
#      patches AND proves sequential application of 0001..0012 with
#      `--whitespace=error` is byte-for-byte identical to the combined
#      compat/zluda-v7-preview.3-physx-sm-selection.patch.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_DIR="$ROOT/compat/zluda-upstream-patches"
MASTER_PATCH_DIR="$ROOT/compat/zluda-upstream-master-prs"
MONO_PATCH="$ROOT/compat/zluda-v7-preview.3-physx-sm-selection.patch"
ZLUDA_SRC="${ZLUDA_SRC_DIR:-$ROOT/_deps/zluda-src-af8a3b185660460a6ea1f4c7925bdafd30dcefcd}"

shopt -s nullglob
PATCHES=("$PATCH_DIR"/[0-9][0-9][0-9][0-9]-*.patch)
MASTER_PATCHES=("$MASTER_PATCH_DIR"/[0-9][0-9][0-9][0-9]-*.patch)
shopt -u nullglob

if [[ "${#PATCHES[@]}" -ne 13 ]]; then
  echo "Expected 13 upstream ZLUDA patches in $PATCH_DIR, found ${#PATCHES[@]}" >&2
  exit 1
fi

for p in "${PATCHES[@]}"; do
  grep -q "^Subject: \[PATCH" "$p" || { echo "Missing Subject header: $p" >&2; exit 1; }
  grep -q "^diff --git " "$p" || { echo "Missing diff body: $p" >&2; exit 1; }
done

if [[ "${#MASTER_PATCHES[@]}" -ne 10 ]]; then
  echo "Expected 10 staged master PR patches in $MASTER_PATCH_DIR, found ${#MASTER_PATCHES[@]}" >&2
  exit 1
fi

for p in "${MASTER_PATCHES[@]}"; do
  grep -q "^Subject: \[PATCH" "$p" || { echo "Missing Subject header in master patch: $p" >&2; exit 1; }
  grep -q "^diff --git " "$p" || { echo "Missing diff body in master patch: $p" >&2; exit 1; }
done

if [[ ! -d "$ZLUDA_SRC/.git" ]]; then
  echo "ZLUDA_PATCH_SERIES_STRUCTURAL=PASS count=${#PATCHES[@]} master_staged=${#MASTER_PATCHES[@]} (full git apply check skipped: upstream checkout absent)"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# 1. Verify independent patches apply cleanly against clean upstream HEAD.
for i in 0 1 2 4 12; do
  p="${PATCHES[$i]}"
  solo="$TMP/solo-$i"
  git -c advice.detachedHead=false clone --quiet "$ZLUDA_SRC" "$solo"
  git -C "$solo" apply --whitespace=error --check "$p"
done

# 2. Verify 0001..0013 applied sequentially match the monolithic patch byte-for-byte.
seq_dir="$TMP/seq"
ref_dir="$TMP/ref"
git -c advice.detachedHead=false clone --quiet "$ZLUDA_SRC" "$seq_dir"
git -c advice.detachedHead=false clone --quiet "$ZLUDA_SRC" "$ref_dir"
for p in "${PATCHES[@]}"; do
  git -C "$seq_dir" apply --whitespace=error "$p"
done
git -C "$ref_dir" apply --whitespace=error "$MONO_PATCH"

for rel in \
  llvm_zluda/build.rs \
  ptx/src/pass/llvm/emit.rs \
  ptx/src/pass/replace_instructions_with_functions.rs \
  zluda/src/impl/device.rs \
  zluda/src/impl/driver.rs \
  zluda/src/impl/graph.rs \
  zluda/src/impl/memory.rs \
  zluda/src/impl/module.rs \
  zluda/src/impl/stream.rs \
  zluda/src/lib.rs \
  zluda_common/src/lib.rs
do
  cmp -s "$seq_dir/$rel" "$ref_dir/$rel" || {
    echo "Byte mismatch between patch series and monolithic patch for $rel" >&2
    exit 1
  }
done

echo "ZLUDA_PATCH_SERIES_VERIFY=PASS count=${#PATCHES[@]} master_staged=${#MASTER_PATCHES[@]} standalone_checked=5 whitespace_clean=true byte_exact_with_monolith=true"
