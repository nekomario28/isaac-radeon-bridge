#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <workflow-file> <ref> <expected-sha>" >&2
  exit 2
fi

workflow="$1"
ref="$2"
expected_sha="$3"
repo="${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
: "${GH_TOKEN:?GH_TOKEN is required}"

api="repos/${repo}/actions/workflows/${workflow}/dispatches"
gh api --method POST "$api" -f ref="$ref" >/dev/null

echo "DISPATCHED workflow=${workflow} ref=${ref} expected_sha=${expected_sha}"

run_id=""
for _ in $(seq 1 40); do
  run_id="$(
    gh api --method GET "repos/${repo}/actions/workflows/${workflow}/runs" \
      -f event=workflow_dispatch \
      -f branch="$ref" \
      -f per_page=20 \
      --jq ".workflow_runs[] | select(.head_sha == \"${expected_sha}\") | .id" \
      | head -n 1
  )"
  if [[ -n "$run_id" ]]; then
    break
  fi
  sleep 3
done

test -n "$run_id"
echo "RUN_ID=${run_id}"

for _ in $(seq 1 360); do
  state="$(gh api --method GET "repos/${repo}/actions/runs/${run_id}" --jq '[.status, (.conclusion // "")] | @tsv')"
  status="${state%%$'\t'*}"
  conclusion="${state#*$'\t'}"
  echo "workflow=${workflow} run_id=${run_id} status=${status} conclusion=${conclusion}"
  if [[ "$status" = "completed" ]]; then
    test "$conclusion" = "success"
    printf '%s\n' "$run_id"
    exit 0
  fi
  sleep 15
done

echo "workflow ${workflow} run ${run_id} did not complete within polling budget" >&2
exit 124
