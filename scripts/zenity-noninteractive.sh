#!/usr/bin/env bash
set -euo pipefail
# P11_NONINTERACTIVE_ZENITY
# Isaac/Kit may invoke zenity for a compatibility warning when CUDA/NVML are
# absent. P11 intentionally validates Radeon Storm without CUDA, so a modal UI
# must not block an automated rendering gate. This shim only acknowledges the
# UI dialog; it does not provide or emulate any CUDA API.
printf 'P11_ZENITY_NONINTERACTIVE_ACK args=%q\n' "$*" >&2
exit 0
