#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: classify-contact-probe.py <contact-probe.log>")

text = Path(sys.argv[1]).read_text(errors="replace")
marker = None
for match in re.finditer(r"^CPU_PROVIDER_CONTACT_PROBE=(\{.*\})\s*$", text, re.M):
    try:
        marker = json.loads(match.group(1))
    except json.JSONDecodeError:
        marker = {"parse_error": match.group(1)}

runner_exit = None
matches = re.findall(r"^RUNNER_EXIT_CODE=([0-9]+)\s*$", text, re.M)
if matches:
    runner_exit = int(matches[-1])

if marker is None:
    classification = "BLOCK_CONTACT_PROBE_MARKER_MISSING"
    next_action = "inspect Kit startup/probe timeout before judging contact-report ABI"
elif marker.get("parse_error"):
    classification = "BLOCK_CONTACT_PROBE_MARKER_PARSE"
    next_action = "fix structured ContactSensor probe output"
elif marker.get("official_contact_static_ready") and runner_exit == 0:
    classification = "PASS_CPU_PROVIDER_OFFICIAL_CONTACT_STATIC"
    next_action = "preserve P4-P7 as regressions and advance to articulation/joint-state support"
elif marker.get("create_sensor") is False:
    classification = "BLOCK_CONTACT_CREATE_SENSOR"
    next_action = "inspect contact-report API authoring and ContactSensor stage initialization"
elif marker.get("max_raw_contacts", 0) == 0:
    classification = "BLOCK_CONTACT_REPORT_EMPTY"
    next_action = "inspect PhysxContactReportAPI authoring and IPhysxSimulation::getFullContactReport ABI/runtime data"
elif marker.get("max_impulse_norm", 0.0) <= 0.0:
    classification = "BLOCK_CONTACT_IMPULSE_ZERO"
    next_action = "inspect copied ContactData impulse fields and physics-step timing"
elif marker.get("unique_pair_count") not in (None, 1):
    classification = "BLOCK_CONTACT_PAIR_NOT_UNIQUE"
    next_action = "inspect scene collisions/filtering; P7 minimal gate requires exactly one observed actor pair"
elif marker.get("in_contact_readings", 0) == 0:
    classification = "BLOCK_CONTACT_OFFICIAL_READING_EMPTY"
    next_action = "raw contact reached provider but Official ContactSensor did not convert it into an in-contact reading"
else:
    classification = "BLOCK_CONTACT_PROBE"
    next_action = "inspect structured marker fields to isolate provider, raw-report, or Official ContactSensor conversion"

print(json.dumps({
    "classification": classification,
    "runner_exit_code": runner_exit,
    "marker": marker,
    "next_action": next_action,
}, indent=2, ensure_ascii=False))
