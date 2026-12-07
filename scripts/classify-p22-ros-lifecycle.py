#!/usr/bin/env python3
"""Classify P22 ROS transport logs without inventing unobserved transitions."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Optional

State = Optional[bool]
Version = tuple[int, int, int]


def _state(text: str, positive: tuple[str, ...], negative: tuple[str, ...] = ()) -> State:
    if any(token in text for token in positive):
        return True
    if any(token in text for token in negative):
        return False
    return None


def _last_int(text: str, *keys: str) -> Optional[int]:
    for key in keys:
        matches = re.findall(rf"(?:^|[\s\"']){re.escape(key)}=(-?\d+)", text, re.MULTILINE)
        if matches:
            return int(matches[-1])
    return None


def _last_value(text: str, *keys: str) -> Optional[str]:
    for key in keys:
        matches = re.findall(rf"(?:^|[\s\"']){re.escape(key)}=([^\r\n]+)", text, re.MULTILINE)
        if matches:
            return matches[-1].strip()
    return None


def _rmw_fastrtps_cpp_version(text: str) -> Optional[Version]:
    """Extract upstream semver from either the receipt marker or Debian package line."""
    marker = _last_value(text, "P22_RMW_FASTRTPS_UPSTREAM_VERSION")
    candidates = [marker] if marker else []
    candidates.extend(
        re.findall(
            r"(?:^|\s)ros-rolling-rmw-fastrtps-cpp=((?:\d+:)?\d+\.\d+\.\d+[^\r\n\s]*)",
            text,
            re.MULTILINE,
        )
    )
    for raw in reversed(candidates):
        match = re.search(r"(?:^|:)(\d+)\.(\d+)\.(\d+)", raw)
        if match:
            return tuple(int(part) for part in match.groups())
    return None


def classify_text(text: str) -> dict[str, object]:
    graph_visible = _state(
        text,
        ("P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1", "P22_GRAPH_BOTH_VISIBLE=1"),
        ("P22_ENDPOINT_GRAPH_BOTH_VISIBLE=0", "P22_GRAPH_BOTH_VISIBLE=0"),
    )
    reader_matched = _state(
        text,
        (
            "P22_ROS_PUBLISH_MATCHED=1",
            "P22_HEAP_ROS_PUBLISH_MATCHED=1",
            "publisher_reader_matched=1",
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=1",
        ),
        ("P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0", "publisher_reader_matched=0"),
    )
    graph_topic_type_equal = _state(
        text,
        ("P22_ENDPOINT_GRAPH_TOPIC_TYPE_EQUAL=1", "P22_GRAPH_TOPIC_TYPE_EQUAL=1"),
        ("P22_ENDPOINT_GRAPH_TOPIC_TYPE_EQUAL=0", "P22_GRAPH_TOPIC_TYPE_EQUAL=0"),
    )
    graph_type_hash_equal = _state(
        text,
        ("P22_ENDPOINT_GRAPH_TYPE_HASH_EQUAL=1", "P22_GRAPH_TYPE_HASH_EQUAL=1"),
        ("P22_ENDPOINT_GRAPH_TYPE_HASH_EQUAL=0", "P22_GRAPH_TYPE_HASH_EQUAL=0"),
    )
    graph_type_hash_both_valid = _state(
        text,
        ("P22_GRAPH_TYPE_HASH_BOTH_VALID=1",),
        ("P22_GRAPH_TYPE_HASH_BOTH_VALID=0",),
    )
    graph_qos_compatibility = _last_value(
        text,
        "P22_ENDPOINT_GRAPH_QOS_COMPATIBILITY",
        "P22_GRAPH_QOS_COMPATIBILITY",
    )
    if graph_qos_compatibility is not None:
        graph_qos_compatibility = graph_qos_compatibility.upper()
    graph_qos_reason = _last_value(
        text,
        "P22_ENDPOINT_GRAPH_QOS_COMPATIBILITY_REASON",
        "P22_GRAPH_QOS_COMPATIBILITY_REASON",
    )
    any_filter_match = _state(
        text,
        ("P22_ENDPOINT_ANY_FILTER_BASE_MATCH=1",),
        ("P22_ENDPOINT_ANY_FILTER_BASE_MATCH=0",),
    )
    exact_filter_match = _state(
        text,
        ("P22_ENDPOINT_EXACT_FILTER_BASE_MATCH=1",),
        ("P22_ENDPOINT_EXACT_FILTER_BASE_MATCH=0",),
    )
    filter_class = _last_value(text, "P22_ENDPOINT_FILTER_CLASS")

    rmw_version = _rmw_fastrtps_cpp_version(text)
    post_880_release: State = _state(
        text,
        (
            "P22_RMW_FASTRTPS_880_RELEASE_CLASS=POST_880_RELEASE",
            "P22_RMW_FASTRTPS_880_INCLUDED_BY_RELEASE_ANCESTRY=1",
        ),
    )
    if post_880_release is None and rmw_version is not None and rmw_version >= (9, 5, 0):
        # Exact upstream ancestry proves 9.5.0 descends from #880. Versions below
        # this threshold remain UNKNOWN because downstream backports are possible.
        post_880_release = True

    known_regressions: list[str] = []
    cleared_regressions: list[str] = []
    bufbe_880_suspect = _state(
        text,
        ("P22_GRAPH_BUFBE_880_REGRESSION_SUSPECT=1",),
        ("P22_GRAPH_BUFBE_880_REGRESSION_SUSPECT=0",),
    )
    invalid_type_hash = graph_type_hash_both_valid is False
    if post_880_release is True:
        cleared_regressions.append("RMW_FASTRTPS_880_BUFBE_TYPE_HASH")
    elif bufbe_880_suspect is True or invalid_type_hash:
        known_regressions.append("RMW_FASTRTPS_880_BUFBE_TYPE_HASH")

    lifecycle: dict[str, State] = {
        "environment_ready": _state(
            text,
            ('"app_ready": true', '"app_ready":true'),
            ('"app_ready": false', '"app_ready":false'),
        ),
        "participant_ready": _state(
            text,
            ("P22_ROS_SUB_READY=1", "P22_HEAP_ROS_SUB_READY=1", "publisher_started=1", "subscriber_started=1"),
            ("publisher_started=0", "subscriber_started=0"),
        ),
        "graph_peer_visible": graph_visible,
        "reader_matched": reader_matched,
        "descriptor_ready": _state(text, ("P22_VB_DESCRIPTOR=READY", "descriptor_ready=1"), ("descriptor_ready=0",)),
        "write_enter": _state(text, ("P22_FASTDDS_WRITE=ENTER", "write_enter=1"), ("write_enter=0",)),
        "write_exit": _state(text, ("P22_FASTDDS_WRITE=RETURN", "write_return=1"), ("write_return=0",)),
        "publish_sent": _state(
            text,
            ("P22_ROS_PUBLISH_SENT=1", "P22_HEAP_ROS_PUBLISH_SENT=1", "publish_sent=1"),
            ("P22_ENDPOINT_HEAP_PUBLISHER_SENT=0", "publish_sent=0"),
        ),
        "broker_request": _state(text, ("broker_request=1", "P22_BROKER_REQUEST=1"), ("broker_request=0",)),
        "broker_transfer": _state(
            text,
            ("broker_descriptor_sent=1", "P22_BROKER_DESCRIPTOR_SENT=1", "P22_SCM_RIGHTS_TRANSFER=1"),
            ("broker_descriptor_sent=0",),
        ),
        "receiver_import": _state(
            text,
            ("broker_import=1", "P22_ROS_SUB_BACKEND=vulkan-radeon"),
            ("broker_import=0",),
        ),
        "consumer_complete": _state(
            text,
            ("P22_ROS_SUB_SUCCESSFUL_CONSUMES=1", '"remote_complete_proven": true', '"remote_complete_proven":true'),
            ('"remote_complete_proven": false', '"remote_complete_proven":false'),
        ),
        "producer_reacquire": _state(
            text,
            ('"final_retirement_empty": true', '"final_retirement_empty":true'),
            ('"final_retirement_empty": false', '"final_retirement_empty":false'),
        ),
    }

    explicit = _last_value(text, "P22_ENDPOINT_MATCH_CLASS")
    endpoint_diagnosis = explicit
    if filter_class == "EXACT_BACKEND_FILTER_SPECIFIC_DDS_UNMATCHED":
        endpoint_diagnosis = filter_class
    elif filter_class == "ACCELERATED_BUFFER_AWARE_DDS_UNMATCHED":
        endpoint_diagnosis = filter_class
    elif invalid_type_hash and post_880_release is True:
        endpoint_diagnosis = "POST_880_OR_LOCAL_TYPE_HASH_INVALID"
    elif invalid_type_hash:
        endpoint_diagnosis = "GRAPH_TYPE_HASH_INVALID"
    elif graph_topic_type_equal is False or graph_type_hash_equal is False:
        endpoint_diagnosis = "GRAPH_TYPE_INCOMPATIBLE"
    elif graph_qos_compatibility == "ERROR":
        endpoint_diagnosis = "GRAPH_QOS_INCOMPATIBLE"
    elif graph_visible is True and reader_matched is False and graph_qos_compatibility == "OK":
        endpoint_diagnosis = "GRAPH_COMPATIBLE_DDS_UNMATCHED"

    if graph_visible is False:
        first_failure = "GRAPH_DISCOVERY_MISSING"
    elif invalid_type_hash:
        first_failure = "GRAPH_TYPE_HASH_INVALID"
    elif graph_topic_type_equal is False or graph_type_hash_equal is False:
        first_failure = "GRAPH_TYPE_INCOMPATIBLE"
    elif graph_qos_compatibility == "ERROR":
        first_failure = "GRAPH_QOS_INCOMPATIBLE"
    elif reader_matched is False and graph_visible is True:
        first_failure = "GRAPH_VISIBLE_DDS_UNMATCHED"
    elif explicit in ("GRAPH_DISCOVERY_MISSING", "CPU_ONLY_BASE_OK_GRAPH_DISCOVERY_MISSING"):
        first_failure = "GRAPH_DISCOVERY_MISSING"
    elif explicit in (
        "GRAPH_VISIBLE_DDS_UNMATCHED",
        "CPU_ONLY_BASE_OK_ACCEL_GRAPH_COMPATIBLE_DDS_UNMATCHED",
        "CPU_ONLY_BASE_OK_ACCEL_GRAPH_QOS_UNKNOWN_DDS_UNMATCHED",
    ):
        first_failure = "GRAPH_VISIBLE_DDS_UNMATCHED"
    elif explicit == "CPU_ONLY_BASE_OK_ACCEL_GRAPH_TYPE_INCOMPATIBLE":
        first_failure = "GRAPH_TYPE_INCOMPATIBLE"
    elif explicit == "CPU_ONLY_BASE_OK_ACCEL_GRAPH_QOS_INCOMPATIBLE":
        first_failure = "GRAPH_QOS_INCOMPATIBLE"
    elif reader_matched is False:
        first_failure = "READER_MATCH_UNREACHED"
    elif reader_matched is True and lifecycle["descriptor_ready"] is False:
        first_failure = "DESCRIPTOR_NOT_READY"
    elif lifecycle["descriptor_ready"] is True and lifecycle["write_enter"] is False:
        first_failure = "BEFORE_FASTDDS_WRITE"
    elif lifecycle["write_enter"] is True and lifecycle["write_exit"] is False:
        first_failure = "FASTDDS_WRITE_STALLED"
    elif lifecycle["write_exit"] is True and lifecycle["publish_sent"] is False:
        first_failure = "POST_WRITE_PUBLISH_UNCONFIRMED"
    elif lifecycle["publish_sent"] is True and lifecycle["broker_request"] is False:
        first_failure = "BROKER_REQUEST_UNREACHED"
    elif lifecycle["broker_request"] is True and lifecycle["broker_transfer"] is False:
        first_failure = "BROKER_TRANSFER_UNREACHED"
    elif lifecycle["broker_transfer"] is True and lifecycle["receiver_import"] is False:
        first_failure = "RECEIVER_IMPORT_UNREACHED"
    elif lifecycle["receiver_import"] is True and lifecycle["consumer_complete"] is False:
        first_failure = "CONSUMER_COMPLETE_UNREACHED"
    elif lifecycle["consumer_complete"] is True and lifecycle["producer_reacquire"] is False:
        first_failure = "PRODUCER_REACQUIRE_UNREACHED"
    elif all(
        lifecycle[name] is True
        for name in (
            "reader_matched",
            "descriptor_ready",
            "write_enter",
            "write_exit",
            "publish_sent",
            "broker_request",
            "broker_transfer",
            "receiver_import",
            "consumer_complete",
            "producer_reacquire",
        )
    ):
        first_failure = "CLOSED"
    else:
        first_failure = "UNKNOWN_INSUFFICIENT_EVIDENCE"

    contradictions: list[str] = []
    if reader_matched is False and lifecycle["write_enter"] is True:
        contradictions.append("write_enter=true while reader_matched=false")
    if lifecycle["write_enter"] is False and lifecycle["write_exit"] is True:
        contradictions.append("write_exit=true while write_enter=false")
    if lifecycle["broker_transfer"] is False and lifecycle["receiver_import"] is True:
        contradictions.append("receiver_import=true while broker_transfer=false")
    if lifecycle["consumer_complete"] is False and lifecycle["producer_reacquire"] is True:
        contradictions.append("producer_reacquire=true while consumer_complete=false")
    if any_filter_match is False and exact_filter_match is True:
        contradictions.append("exact_filter_match=true while any_filter_match=false")

    return {
        "classification": "P22_ROS_LIFECYCLE",
        "first_failure": first_failure,
        "explicit_endpoint_class": explicit,
        "endpoint_diagnosis": endpoint_diagnosis,
        "lifecycle": lifecycle,
        "graph": {
            "publishers_max": _last_int(text, "P22_ENDPOINT_GRAPH_PUBLISHERS_MAX", "P22_GRAPH_PUBLISHERS_MAX"),
            "subscriptions_max": _last_int(text, "P22_ENDPOINT_GRAPH_SUBSCRIPTIONS_MAX", "P22_GRAPH_SUBSCRIPTIONS_MAX"),
            "topic_type_equal": graph_topic_type_equal,
            "type_hash_equal": graph_type_hash_equal,
            "type_hash_both_valid": graph_type_hash_both_valid,
            "qos_compatibility": graph_qos_compatibility,
            "qos_reason": graph_qos_reason,
        },
        "filters": {
            "any_base_match": any_filter_match,
            "exact_base_match": exact_filter_match,
            "classification": filter_class,
        },
        "provenance": {
            "rmw_fastrtps_cpp_version": ".".join(str(part) for part in rmw_version) if rmw_version else None,
            "post_880_release": post_880_release,
            "post_880_min_release": "9.5.0",
        },
        "known_regressions": known_regressions,
        "cleared_regressions": cleared_regressions,
        "contradictions": contradictions,
        "evidence_complete": first_failure == "CLOSED" and not contradictions,
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: classify-p22-ros-lifecycle.py <log>")
    text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    out = classify_text(text)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["evidence_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
