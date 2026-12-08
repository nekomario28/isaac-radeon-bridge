# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect and seamlessly route standard NVIDIA Isaac Sim USD scenes on AMD Radeon.

Standard published Isaac Sim scenes (e.g. TurtleBot3, Nova Carter, warehouse demos)
often embed OmniGraph nodes that depend on NVIDIA's closed `omni.hydra.rtx` pipeline
(`ROS2RtxLidarHelper`, `ROS2CameraHelper`, `IsaacCreateRenderProduct`,
`IsaacCreateRTXLidarScanBuffer`) alongside native C++ `isaacsim.ros2.bridge` nodes
(`ROS2PublishClock`, `ROS2PublishTransformTree`, `ROS2SubscribeTwist`,
`ROS2PublishOdometry`, `ROS2PublishJointState`, `ROS2SubscribeJointState`).

This module:
  1. Classifies every OmniGraph node and sensor prim in a USD stage into
     `native_compatible` vs `rtx_routed`.
  2. Extracts exact ROS 2 topic names, frame IDs, and robot base/sensor prim paths.
  3. Generates a ready-to-use `isaac.radeon.ros2.cpu` YAML config so external
     Nav2 / MoveIt 2 / RViz2 stacks receive the exact topics they expect over
     hardware Vulkan Ray-Query + Hydra Storm with zero ROS 2 launch-file edits.
  4. Non-destructively deactivates only the RTX-only OmniGraph sensor nodes on the
     live stage (or in an overlay `.usda` layer) while preserving every native
     physics, articulation, and ROS 2 OmniGraph node intact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any


# OmniGraph node:type suffixes / names that depend on NVIDIA omni.hydra.rtx / Replicator.
RTX_OG_NODE_PATTERNS: tuple[str, ...] = (
    "ROS2RtxLidarHelper",
    "ROS2CameraHelper",
    "ROS2CameraInfoHelper",
    "IsaacCreateRenderProduct",
    "IsaacCreateRTXLidarScanBuffer",
    "IsaacReadRTXLidarData",
    "IsaacComputeRTXLidarFlatScan",
    "IsaacComputeRTXLidarPointCloud",
    "RtxSensorCpuIsaac",
)

# Native C++ ROS 2 OmniGraph nodes that already work directly on AMD Radeon.
NATIVE_ROS2_OG_NODE_PATTERNS: tuple[str, ...] = (
    "ROS2Context",
    "ROS2PublishClock",
    "ROS2PublishTransformTree",
    "ROS2PublishRawTransformTree",
    "ROS2PublishOdometry",
    "ROS2SubscribeTwist",
    "ROS2PublishJointState",
    "ROS2SubscribeJointState",
    "ROS2PublishImu",
    "ROS2PublishBbox",
    "ROS2QoSProfile",
    "ROS2Service",
    "OgnIsaacReadSimulationTime",
    "OgnIsaacComputeOdometry",
    "OgnIsaacArticulationController",
    "OgnIsaacDifferentialController",
    "OgnIsaacReadIMU",
    "OgnIsaacReadContactSensor",
)

SHADOW_LIGHT_TYPES: frozenset[str] = frozenset(
    {"DistantLight", "SphereLight", "RectLight", "DiskLight", "CylinderLight"}
)


@dataclass
class RoutedNodeInfo:
    prim_path: str
    node_type: str
    category: str  # "rtx_lidar" | "rtx_camera" | "rtx_render_product" | "rtx_other"
    topic_name: str = ""
    frame_id: str = ""
    helper_type: str = ""
    sensor_prim: str = ""
    routed_to: str = ""


@dataclass
class NativeNodeInfo:
    prim_path: str
    node_type: str


@dataclass
class UsdCompatReport:
    source_path: str
    total_prims: int = 0
    articulation_roots: list[str] = field(default_factory=list)
    joints: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    lights: list[dict[str, Any]] = field(default_factory=list)
    native_ros2_nodes: list[NativeNodeInfo] = field(default_factory=list)
    rtx_nodes: list[RoutedNodeInfo] = field(default_factory=list)
    recommended_base_prim: str = ""
    recommended_lidar_prim: str = ""
    recommended_topics: dict[str, str] = field(default_factory=dict)
    recommended_frames: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "total_prims": self.total_prims,
            "articulation_roots": list(self.articulation_roots),
            "joint_count": len(self.joints),
            "joints": list(self.joints),
            "cameras": list(self.cameras),
            "lights": list(self.lights),
            "native_ros2_nodes": [asdict(n) for n in self.native_ros2_nodes],
            "rtx_nodes": [asdict(n) for n in self.rtx_nodes],
            "needs_rtx_routing": len(self.rtx_nodes) > 0,
            "recommended_base_prim": self.recommended_base_prim,
            "recommended_lidar_prim": self.recommended_lidar_prim,
            "recommended_topics": dict(self.recommended_topics),
            "recommended_frames": dict(self.recommended_frames),
        }


def classify_og_node_type(node_type: str) -> tuple[str, str]:
    """Return (kind, category): kind in {'rtx', 'native_ros2', 'other'}."""
    nt = str(node_type or "")
    for pat in RTX_OG_NODE_PATTERNS:
        if pat in nt:
            low = nt.lower()
            if "lidar" in low:
                return "rtx", "rtx_lidar"
            if "camera" in low:
                return "rtx", "rtx_camera"
            if "renderproduct" in low:
                return "rtx", "rtx_render_product"
            return "rtx", "rtx_other"
    for pat in NATIVE_ROS2_OG_NODE_PATTERNS:
        if pat in nt:
            return "native_ros2", "native"
    return "other", "other"


def _get_attr_str(prim: Any, attr_name: str) -> str:
    try:
        if prim.HasAttribute(attr_name):
            val = prim.GetAttribute(attr_name).Get()
            if val is not None:
                return str(val).strip()
    except Exception:
        pass
    return ""


def _get_rel_target_str(prim: Any, rel_name: str) -> str:
    try:
        if prim.HasRelationship(rel_name):
            targets = prim.GetRelationship(rel_name).GetTargets()
            if targets:
                return str(targets[0])
    except Exception:
        pass
    return ""


def _has_applied_schema(prim: Any, token: str) -> bool:
    try:
        schemas = prim.GetAppliedSchemas()
        return any(token in str(s) for s in schemas)
    except Exception:
        return False


def _normalize_topic(topic: str) -> str:
    t = topic.strip()
    if not t:
        return ""
    return t if t.startswith("/") else f"/{t}"


def inspect_stage(stage: Any, source_path: str = "<in-memory>") -> UsdCompatReport:
    """Inspect a USD stage (live or offline) for RTX sensor nodes and robot metadata."""
    report = UsdCompatReport(source_path=str(source_path))
    if stage is None:
        return report

    for prim in stage.Traverse():
        if not prim.IsActive():
            continue
        report.total_prims += 1
        path = str(prim.GetPath())
        ptype = str(prim.GetTypeName() or "")

        if _has_applied_schema(prim, "ArticulationRootAPI"):
            report.articulation_roots.append(path)
        if ptype.startswith("Physics") and ptype.endswith("Joint"):
            report.joints.append(path)
        if ptype == "Camera":
            report.cameras.append(path)
        if ptype in SHADOW_LIGHT_TYPES or ptype == "DomeLight":
            shadow_en = None
            if prim.HasAttribute("inputs:shadow:enable"):
                try:
                    shadow_en = bool(prim.GetAttribute("inputs:shadow:enable").Get())
                except Exception:
                    shadow_en = None
            report.lights.append({"prim_path": path, "type": ptype, "shadow_enable": shadow_en})

        node_type = _get_attr_str(prim, "node:type")
        if not node_type:
            # Also detect OmniLidar / RTX lidar prims by type name
            if "Lidar" in ptype and "RTX" in ptype.upper():
                report.rtx_nodes.append(
                    RoutedNodeInfo(
                        prim_path=path,
                        node_type=ptype,
                        category="rtx_lidar",
                        sensor_prim=path,
                        routed_to="isaac.radeon.ros2.cpu (vulkan-ray-query-p17)",
                    )
                )
            continue

        kind, cat = classify_og_node_type(node_type)
        if kind == "native_ros2":
            report.native_ros2_nodes.append(NativeNodeInfo(prim_path=path, node_type=node_type))
            continue
        if kind != "rtx":
            continue

        topic = _normalize_topic(_get_attr_str(prim, "inputs:topicName"))
        frame_id = _get_attr_str(prim, "inputs:frameId")
        helper_type = _get_attr_str(prim, "inputs:type").lower()
        sensor_prim = (
            _get_rel_target_str(prim, "inputs:cameraPrim")
            or _get_rel_target_str(prim, "inputs:lidarPrim")
            or _get_attr_str(prim, "inputs:renderProductPath")
        )

        routed_to = "disabled-rtx-dependency"
        if cat == "rtx_lidar":
            routed_to = "isaac.radeon.ros2.cpu (vulkan-ray-query-p17)"
            if helper_type in ("point_cloud", "pointcloud", "pointcloud2"):
                if topic or "points" not in report.recommended_topics:
                    report.recommended_topics["points"] = topic or "/points"
            else:
                if topic or "scan" not in report.recommended_topics:
                    report.recommended_topics["scan"] = topic or "/scan"
            if frame_id and "lidar_frame" not in report.recommended_frames:
                report.recommended_frames["lidar_frame"] = frame_id
            if sensor_prim and not report.recommended_lidar_prim:
                report.recommended_lidar_prim = sensor_prim
        elif cat == "rtx_camera":
            routed_to = "isaac.radeon.ros2.cpu (hydra-storm+vulkan-rayquery-p17)"
            if helper_type == "depth":
                if topic or "depth" not in report.recommended_topics:
                    report.recommended_topics["depth"] = topic or "/camera/depth/image_raw"
            elif helper_type == "camera_info":
                if topic or "camera_info" not in report.recommended_topics:
                    report.recommended_topics["camera_info"] = topic or "/camera/camera_info"
            else:
                if topic or "camera_rgb" not in report.recommended_topics:
                    report.recommended_topics["camera_rgb"] = topic or "/camera/image_raw"
        elif cat == "rtx_render_product":
            routed_to = "superseded-by-hydra-storm-viewport"

        report.rtx_nodes.append(
            RoutedNodeInfo(
                prim_path=path,
                node_type=node_type,
                category=cat,
                topic_name=topic,
                frame_id=frame_id,
                helper_type=helper_type,
                sensor_prim=sensor_prim,
                routed_to=routed_to,
            )
        )

    if report.articulation_roots:
        report.recommended_base_prim = report.articulation_roots[0]
    if not report.recommended_lidar_prim:
        # Look for common LiDAR link names in stage prims
        for prim in stage.Traverse():
            if not prim.IsActive():
                continue
            name = prim.GetName().lower()
            if any(tok in name for tok in ("base_scan", "lidar", "laser", "velodyne", "ouster", "hokuyo")):
                report.recommended_lidar_prim = str(prim.GetPath())
                break

    return report


def build_bridge_config_yaml(report: UsdCompatReport) -> str:
    """Emit a YAML configuration file consumable by `isaac.radeon.ros2.cpu` (`ISAAC_RADEON_ROS2_CONFIG`)."""
    lines = [
        "# Auto-generated by isaac-radeon-bridge USD RTX Router",
        f"# Source: {report.source_path}",
        "frames:",
        f"  world_frame: odom",
        f"  base_frame: base_link",
        f"  lidar_frame: {report.recommended_frames.get('lidar_frame', 'base_scan')}",
        "prims:",
        f"  base_prim: \"{report.recommended_base_prim}\"",
        f"  lidar_prim: \"{report.recommended_lidar_prim}\"",
        "topics:",
    ]
    merged_topics = {
        "scan": "/scan",
        "points": "/points",
        "camera_rgb": "/camera/image_raw",
        "camera_info": "/camera/camera_info",
        "depth": "/camera/depth/image_raw",
    }
    merged_topics.update(report.recommended_topics)
    for k, v in merged_topics.items():
        lines.append(f"  {k}: \"{v}\"")
    lines.append("")
    return "\n".join(lines)


def route_stage_in_place(
    stage: Any,
    *,
    disable_rtx_nodes: bool = True,
    enable_shadows: bool = True,
    use_session_layer: bool = True,
    max_auto_shadow_lights: int = 2,
    source_path: str = "<live-stage>",
) -> dict[str, Any]:
    """Non-destructively route an open USD stage for AMD Radeon execution.

    Deactivates only NVIDIA RTX-dependent OmniGraph nodes (leaving native ROS 2
    and PhysX nodes intact) and optionally enables UsdLux.ShadowAPI on up to
    `max_auto_shadow_lights` DistantLights when the stage has no shadow-casting
    light enabled yet. Writes overrides into the stage Session Layer by default
    so read-only official S3/local USD assets are never mutated or dirtied.
    """
    from contextlib import nullcontext

    report = inspect_stage(stage, source_path=source_path)
    disabled_paths: list[str] = []
    shadow_enabled_lights: list[str] = []

    edit_ctx: Any = nullcontext()
    if use_session_layer and hasattr(stage, "GetSessionLayer"):
        try:
            from pxr import Usd  # type: ignore

            sess = stage.GetSessionLayer()
            if sess is not None:
                edit_ctx = Usd.EditContext(stage, sess)
        except Exception:
            edit_ctx = nullcontext()

    with edit_ctx:
        if disable_rtx_nodes:
            for node in report.rtx_nodes:
                prim = stage.GetPrimAtPath(node.prim_path)
                if prim and prim.IsValid() and prim.IsActive():
                    prim.SetActive(False)
                    disabled_paths.append(node.prim_path)

        if enable_shadows:
            has_existing_shadow = any(light.get("shadow_enable") is True for light in report.lights)
            if not has_existing_shadow:
                try:
                    from pxr import UsdLux  # type: ignore

                    candidates = [l for l in report.lights if l["type"] == "DistantLight"]
                    for light in candidates[:max_auto_shadow_lights]:
                        prim = stage.GetPrimAtPath(light["prim_path"])
                        if prim and prim.IsValid():
                            sapi = UsdLux.ShadowAPI.Apply(prim)
                            sapi.CreateShadowEnableAttr(True)
                            shadow_enabled_lights.append(light["prim_path"])
                except Exception:
                    pass

    return {
        "report": report.to_dict(),
        "disabled_rtx_nodes": disabled_paths,
        "shadow_enabled_lights": shadow_enabled_lights,
        "bridge_config_yaml": build_bridge_config_yaml(report),
    }


def create_routed_overlay_usd(
    input_usd: str | Path,
    output_usd: str | Path,
    *,
    disable_rtx_nodes: bool = True,
    enable_shadows: bool = True,
) -> dict[str, Any]:
    """Create a non-destructive sublayered `.usda` overlay routing an external USD for Radeon."""
    from pxr import Sdf, Usd  # type: ignore

    in_path = Path(input_usd).resolve()
    out_path = Path(output_usd).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a new overlay stage whose sublayer references the original USD untouched.
    root_layer = Sdf.Layer.CreateNew(str(out_path))
    rel_or_abs = os.path.relpath(in_path, out_path.parent)
    root_layer.subLayerPaths.append(rel_or_abs)

    stage = Usd.Stage.Open(root_layer)
    result = route_stage_in_place(
        stage,
        disable_rtx_nodes=disable_rtx_nodes,
        enable_shadows=enable_shadows,
        source_path=str(in_path),
    )
    root_layer.Save()
    result["overlay_usd"] = str(out_path)
    return result
