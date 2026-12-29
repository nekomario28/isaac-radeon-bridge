#!/usr/bin/env python3
# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-source-of-truth receipt synchronizer (`benchmarks/receipts.json` -> docs).

Markers in Markdown files use HTML comments (zero visual footprint):
  Inline:  <!-- RECEIPT:key -->value<!-- /RECEIPT -->
  Block:
    <!-- RECEIPT:key -->
    ...
    <!-- /RECEIPT -->

Usage:
  ./scripts/dev.sh sync-docs --check   # CI drift guard (non-zero exit if any span differs)
  ./scripts/dev.sh sync-docs --apply   # Rewrite drifted spans in-place from receipts.json
  ./scripts/dev.sh sync-docs --summary # Print compact key/value summary table
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPTS_PATH = REPO_ROOT / "benchmarks" / "receipts.json"

DEFAULT_SCAN_FILES = [
    "README.md",
    "docs/ISAACLAB_ON_RADEON.md",
    "docs/CURRENT_STATUS.md",
    "docs/BENCHMARKS_AND_METHODOLOGY.md",
]

_TAG_RE = re.compile(
    r"(<!--\s*RECEIPT:([a-zA-Z0-9_.-]+)\s*-->)(.*?)(<!--\s*/RECEIPT\s*-->)",
    re.DOTALL,
)


def load_receipts(path: Path = RECEIPTS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_key(data: dict[str, Any], key: str) -> str:
    rendered = data.get("rendered_blocks", {})
    if key in rendered:
        return str(rendered[key])
    # Dot-path lookup inside receipts (e.g. "franka_smolvla_demo.value")
    cur: Any = data.get("receipts", {})
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"Unknown receipt key: {key!r}")
    if isinstance(cur, dict) and "value" in cur:
        return str(cur["value"])
    return str(cur)


def sync_file(path: Path, data: dict[str, Any], *, apply: bool = False) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    drifts: list[dict[str, str]] = []
    matched = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal matched
        matched += 1
        open_tag, key, body, close_tag = m.group(1), m.group(2), m.group(3), m.group(4)
        expected = resolve_key(data, key)
        is_multiline = "\n" in body
        target = f"\n{expected}\n" if is_multiline else expected
        if body != target:
            drifts.append({"key": key, "actual": body.strip(), "expected": expected.strip()})
        return f"{open_tag}{target}{close_tag}"

    updated = _TAG_RE.sub(_repl, text)
    if apply and drifts:
        path.write_text(updated, encoding="utf-8")
    return {"file": str(path), "matched": matched, "drifts": drifts}


def run_sync(
    root: Path = REPO_ROOT,
    *,
    receipts_path: Path | None = None,
    files: list[str] | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    data = load_receipts(receipts_path or (root / "benchmarks" / "receipts.json"))
    rel_files = files if files else DEFAULT_SCAN_FILES
    results = []
    total_matched = 0
    total_drifts = 0
    for rel in rel_files:
        p = root / rel
        if not p.is_file():
            continue
        r = sync_file(p, data, apply=apply)
        r["file"] = rel
        results.append(r)
        total_matched += r["matched"]
        total_drifts += len(r["drifts"])
    return {
        "updated": data.get("updated"),
        "applied": apply,
        "files_scanned": len(results),
        "spans_matched": total_matched,
        "drift_count": total_drifts,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Exit 1 if any doc span drifts from benchmarks/receipts.json")
    mode.add_argument("--apply", action="store_true", help="Rewrite drifted doc spans from benchmarks/receipts.json")
    mode.add_argument("--summary", action="store_true", help="Print compact summary of all canonical receipts")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("files", nargs="*", help="Optional repo-relative files to scan")
    args = ap.parse_args(argv)

    if args.summary:
        data = load_receipts()
        if args.json:
            print(json.dumps(data, indent=2, sort_keys=True))
        else:
            print(f"=== Canonical Receipts ({data.get('updated')} | {data.get('hardware')}) ===")
            for k, v in data.get("receipts", {}).items():
                hf = f"  [{v['hf_url']}]" if isinstance(v, dict) and "hf_url" in v else ""
                val = v.get("value", "") if isinstance(v, dict) else v
                print(f"  {k:28s}: {val}{hf}")
        return 0

    rep = run_sync(REPO_ROOT, files=args.files or None, apply=args.apply)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        status = "APPLIED" if args.apply else ("PASS" if rep["drift_count"] == 0 else "DRIFT")
        print(
            f"RECEIPT_SYNC={status} scanned={rep['files_scanned']} "
            f"spans={rep['spans_matched']} drifts={rep['drift_count']}"
        )
        for r in rep["results"]:
            for d in r["drifts"]:
                print(f"  [{r['file']}] {d['key']}: {d['actual']!r} -> {d['expected']!r}")
    if args.check and rep["drift_count"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
