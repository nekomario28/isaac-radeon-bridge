import asyncio
from array import array
import os
import sys
import ctypes
import math
import struct
import time
import zlib
from pathlib import Path

import carb
import carb.eventdispatcher
import omni.ext
import omni.kit.app
import omni.usd

from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager


class Extension(omni.ext.IExt):
    def on_startup(self, ext_id: str) -> None:
        self._callback_id = None
        self._context = None
        self._executor = None
        self._node = None
        self._publisher = None
        self._joint_publisher = None
        self._joint_command_subscription = None
        self._compressed_image_publisher = None
        self._compressed_image_type = None
        self._image_publisher = None
        self._image_type = None
        self._camera_info_publisher = None
        self._camera_info_type = None
        self._depth_image_publisher = None
        self._depth_camera_info_publisher = None
        self._depth_backend = None
        self._depth_stage = None
        self._depth_ready_logged = False
        try:
            self._depth_width = max(1, int(os.environ.get("ISAAC_RADEON_ROS2_DEPTH_WIDTH", "160")))
            self._depth_height = max(1, int(os.environ.get("ISAAC_RADEON_ROS2_DEPTH_HEIGHT", "90")))
        except ValueError:
            self._depth_width, self._depth_height = 160, 90
        try:
            self._depth_max_distance_m = float(os.environ.get("ISAAC_RADEON_ROS2_DEPTH_MAX_M", "100"))
        except ValueError:
            self._depth_max_distance_m = 100.0
        if not math.isfinite(self._depth_max_distance_m) or self._depth_max_distance_m <= 0.0:
            self._depth_max_distance_m = 100.0
        self._camera_update_subscription = None
        self._camera_capture_task = None
        camera_rate = float(os.environ.get("ISAAC_RADEON_ROS2_CAMERA_HZ", "5"))
        self._camera_interval_s = 1.0 / max(0.1, camera_rate) if math.isfinite(camera_rate) else 0.2
        self._camera_last_capture = 0.0
        self._camera_ready_logged = False
        self._joint_sensor = None
        self._joint_root = None
        self._joint_controller = None
        self._pending_joint_command = None
        self._active_joint_effort = None
        self._joint_compat = None
        self._joint_scan_step = -60
        self._joint_ready_logged = False
        self._joint_command_ready_logged = False
        self._stage_open_observer = None
        self._stage_close_observer = None

        bundle = os.environ.get("ISAAC_RADEON_ROS2_BUNDLE")
        if not bundle:
            raise RuntimeError("ISAAC_RADEON_ROS2_BUNDLE is not set; launch with scripts/run-isaac-radeon.sh --with-ros2")

        rclpy_path = os.path.join(bundle, "rclpy")
        if rclpy_path not in sys.path:
            sys.path.insert(0, rclpy_path)
        repo_root = str(Path(__file__).resolve().parents[3])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState

        self._rclpy = rclpy
        self._clock_type = Clock
        self._joint_state_type = JointState
        self._compressed_image_type = CompressedImage
        self._image_type = Image
        self._camera_info_type = CameraInfo
        self._context = Context()
        rclpy.init(args=None, context=self._context)
        self._node = rclpy.create_node("isaac_radeon_clock", context=self._context)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._publisher = self._node.create_publisher(Clock, "/clock", 10)
        self._compressed_image_publisher = self._node.create_publisher(
            CompressedImage,
            "/camera/image/compressed",
            2,
        )
        self._image_publisher = self._node.create_publisher(Image, "/camera/image_raw", 2)
        self._camera_info_publisher = self._node.create_publisher(CameraInfo, "/camera/camera_info", 2)
        self._depth_image_publisher = self._node.create_publisher(Image, "/camera/depth/image_raw", 2)
        self._depth_camera_info_publisher = self._node.create_publisher(
            CameraInfo,
            "/camera/depth/camera_info",
            2,
        )
        if os.environ.get("ISAAC_RADEON_CPU_PROVIDER") == "1":
            self._joint_publisher = self._node.create_publisher(JointState, "/joint_states", 10)
            self._joint_command_subscription = self._node.create_subscription(
                JointState,
                "joint_command",
                self._on_joint_command,
                10,
            )
            provider_plugin = (
                Path(__file__).resolve().parents[2]
                / "isaac.radeon.primdata.cpu/bin/libisaac.radeon.primdata.cpu.plugin.so"
            )
            if provider_plugin.is_file():
                self._joint_compat = _JointStateBindingCompat(provider_plugin)
        dispatcher = carb.eventdispatcher.get_eventdispatcher()
        usd_context = omni.usd.get_context()
        self._stage_open_observer = dispatcher.observe_event(
            order=100,
            event_name=usd_context.stage_event_name(omni.usd.StageEventType.OPENED),
            on_event=self._on_stage_opened,
            observer_name="isaac.radeon.ros2.cpu.stage_opened",
        )
        self._stage_close_observer = dispatcher.observe_event(
            order=100,
            event_name=usd_context.stage_event_name(omni.usd.StageEventType.CLOSED),
            on_event=self._on_stage_closed,
            observer_name="isaac.radeon.ros2.cpu.stage_closed",
        )
        self._register_physics_callback()
        self._camera_update_subscription = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self._on_app_update)
        )
        carb.log_info("ISAAC_RADEON_ROS2_CPU=READY topic=/clock")

    def _on_app_update(self, event) -> None:
        if self._compressed_image_publisher is None:
            return
        publishers = (
            self._compressed_image_publisher,
            self._image_publisher,
            self._camera_info_publisher,
            self._depth_image_publisher,
            self._depth_camera_info_publisher,
        )
        if not any(publisher is not None and publisher.get_subscription_count() > 0 for publisher in publishers):
            return
        if self._camera_capture_task is not None and not self._camera_capture_task.done():
            return
        now = time.monotonic()
        if now - self._camera_last_capture < self._camera_interval_s:
            return
        self._camera_last_capture = now
        self._camera_capture_task = asyncio.ensure_future(self._capture_and_publish_camera())

    async def _capture_and_publish_camera(self) -> None:
        try:
            from omni.kit.viewport.utility import (
                capture_viewport_to_buffer,
                get_active_viewport,
            )
            import omni.kit.renderer_capture

            viewport = get_active_viewport()
            if viewport is None:
                return
            rgb_publishers = (
                self._compressed_image_publisher,
                self._image_publisher,
                self._camera_info_publisher,
            )
            depth_publishers = (self._depth_image_publisher, self._depth_camera_info_publisher)
            rgb_requested = any(
                publisher is not None and publisher.get_subscription_count() > 0
                for publisher in rgb_publishers
            )
            depth_requested = any(
                publisher is not None and publisher.get_subscription_count() > 0
                for publisher in depth_publishers
            )
            frame_id = str(getattr(viewport, "camera_path", "") or "viewport")
            simulation_ns = max(0, int(round(SimulationManager.get_simulation_time() * 1_000_000_000)))
            if rgb_requested:
                captured = {}

                def on_capture(buffer, buffer_size, width, height, byte_format) -> None:
                    try:
                        rgba = bytes(
                            omni.kit.renderer_capture.convert_raw_bytes_to_list(
                                buffer,
                                buffer_size,
                                width,
                                height,
                                byte_format,
                            )
                        )
                        expected = int(width) * int(height) * 4
                        if len(rgba) != expected:
                            raise RuntimeError(
                                f"Storm LdrColor returned {len(rgba)} RGBA bytes, expected {expected}"
                            )
                        captured["frame"] = (rgba, int(width), int(height))
                    except BaseException as exc:
                        captured["error"] = exc

                capture = capture_viewport_to_buffer(viewport, on_capture, is_hdr=False)
                completed = await asyncio.wait_for(capture.wait_for_result(), timeout=5.0)
                if "error" in captured:
                    raise captured["error"]
                if "LdrColor" not in completed or "frame" not in captured:
                    raise RuntimeError(f"Storm viewport LdrColor capture incomplete: {completed!r}")
                image_data, width, height = captured["frame"]
                image_encoding = "rgba8"
                image_step = width * 4
                camera_info = _read_camera_info(frame_id, width, height)

                stamp_sec = simulation_ns // 1_000_000_000
                stamp_nanosec = simulation_ns % 1_000_000_000
                compressed_bytes = 0
                if self._compressed_image_publisher.get_subscription_count() > 0:
                    payload = _encode_rgba_png(image_data, width, height)
                    msg = self._compressed_image_type()
                    msg.header.stamp.sec = stamp_sec
                    msg.header.stamp.nanosec = stamp_nanosec
                    msg.header.frame_id = frame_id
                    msg.format = "png"
                    msg.data = payload
                    self._compressed_image_publisher.publish(msg)
                    compressed_bytes = len(payload)

                raw = self._image_type()
                raw.header.stamp.sec = stamp_sec
                raw.header.stamp.nanosec = stamp_nanosec
                raw.header.frame_id = frame_id
                raw.height = height
                raw.width = width
                raw.encoding = image_encoding
                raw.is_bigendian = 0
                raw.step = image_step
                raw.data = image_data
                self._image_publisher.publish(raw)

                info = self._camera_info_type()
                info.header.stamp.sec = stamp_sec
                info.header.stamp.nanosec = stamp_nanosec
                info.header.frame_id = frame_id
                info.height = height
                info.width = width
                info.distortion_model = camera_info["distortion_model"]
                info.d = camera_info["d"]
                info.k[:] = camera_info["k"]
                info.r[:] = camera_info["r"]
                info.p[:] = camera_info["p"]
                self._camera_info_publisher.publish(info)
                if not self._camera_ready_logged:
                    carb.log_info(
                        "ISAAC_RADEON_ROS2_CAMERA=READY "
                        "topics=/camera/image/compressed,/camera/image_raw,/camera/camera_info "
                        f"frame={frame_id} size={width}x{height} encoding={image_encoding} "
                        f"raw_bytes={len(image_data)} compressed_bytes={compressed_bytes} capture=buffer"
                    )
                    self._camera_ready_logged = True

            if depth_requested:
                self._publish_depth(frame_id, simulation_ns)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            carb.log_warn(f"Radeon ROS 2 Storm camera capture failed: {exc}")

    def _reset_depth_backend(self) -> None:
        if self._depth_backend is not None:
            try:
                self._depth_backend.close()
            except Exception as exc:
                carb.log_warn(f"Failed to close Radeon depth backend: {exc}")
        self._depth_backend = None
        self._depth_stage = None
        self._depth_ready_logged = False

    def _ensure_depth_backend(self):
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("depth camera requires an open USD stage")
        if self._depth_backend is not None and self._depth_stage is stage:
            return self._depth_backend
        self._reset_depth_backend()
        from experiments.sensory_lite.vulkan_scene_cache_p17_filters import (
            VulkanSceneBackendP17Filtered,
        )

        self._depth_backend = VulkanSceneBackendP17Filtered(
            stage,
            observe=True,
            include_visual_geometry=True,
        )
        self._depth_stage = stage
        return self._depth_backend

    def _publish_depth(self, camera_path: str, simulation_ns: int) -> None:
        backend = self._ensure_depth_backend()
        stage = self._depth_stage
        depth_data = _camera_depth_payload(
            stage,
            camera_path,
            self._depth_width,
            self._depth_height,
            self._depth_max_distance_m,
            backend,
        )
        camera_info = _read_camera_info(camera_path, self._depth_width, self._depth_height)

        msg = self._image_type()
        msg.header.stamp.sec = simulation_ns // 1_000_000_000
        msg.header.stamp.nanosec = simulation_ns % 1_000_000_000
        msg.header.frame_id = camera_path
        msg.height = self._depth_height
        msg.width = self._depth_width
        msg.encoding = "32FC1"
        msg.is_bigendian = 1 if sys.byteorder == "big" else 0
        msg.step = self._depth_width * 4
        msg.data = depth_data
        self._depth_image_publisher.publish(msg)

        info = self._camera_info_type()
        info.header.stamp.sec = msg.header.stamp.sec
        info.header.stamp.nanosec = msg.header.stamp.nanosec
        info.header.frame_id = camera_path
        info.height = self._depth_height
        info.width = self._depth_width
        info.distortion_model = camera_info["distortion_model"]
        info.d = camera_info["d"]
        info.k[:] = camera_info["k"]
        info.r[:] = camera_info["r"]
        info.p[:] = camera_info["p"]
        self._depth_camera_info_publisher.publish(info)

        if not self._depth_ready_logged:
            carb.log_info(
                "ISAAC_RADEON_ROS2_DEPTH=READY "
                "topics=/camera/depth/image_raw,/camera/depth/camera_info "
                f"frame={camera_path} size={self._depth_width}x{self._depth_height} "
                "encoding=32FC1 backend=vulkan-ray-query-p17 geometry=visual"
            )
            self._depth_ready_logged = True

    def _register_physics_callback(self) -> None:
        if self._callback_id is not None:
            return
        self._callback_id = SimulationManager.register_callback(
            self._on_physics_post_step,
            event=SimulationEvent.PHYSICS_POST_STEP,
        )

    def _on_stage_opened(self, event) -> None:
        # SimulationManager clears all registered callbacks at order 0 when a
        # stage opens. Re-register afterwards so /clock survives normal editor use.
        self._callback_id = None
        self._reset_joint_sensor()
        self._reset_depth_backend()
        self._register_physics_callback()

    def _on_stage_closed(self, event) -> None:
        self._callback_id = None
        self._reset_joint_sensor()
        self._reset_depth_backend()

    def _on_physics_post_step(self, step_dt: float, context) -> None:
        if self._joint_command_subscription is not None:
            self._executor.spin_once(timeout_sec=0.0)
            self._apply_joint_command()
            self._apply_active_joint_effort()
        simulation_ns = max(0, int(round(SimulationManager.get_simulation_time() * 1_000_000_000)))
        msg = self._clock_type()
        msg.clock.sec = simulation_ns // 1_000_000_000
        msg.clock.nanosec = simulation_ns % 1_000_000_000
        self._publisher.publish(msg)
        self._publish_joint_state(simulation_ns)

    def _reset_joint_sensor(self) -> None:
        if self._joint_sensor is not None:
            try:
                self._joint_sensor.reset()
            except Exception as exc:
                carb.log_warn(f"Failed to reset Radeon ROS 2 JointState sensor: {exc}")
        self._joint_sensor = None
        self._joint_root = None
        self._joint_controller = None
        self._pending_joint_command = None
        self._active_joint_effort = None
        self._joint_scan_step = -60
        self._joint_ready_logged = False
        self._joint_command_ready_logged = False

    def _on_joint_command(self, msg) -> None:
        names = list(msg.name)
        fields = {
            "position": [float(value) for value in msg.position],
            "velocity": [float(value) for value in msg.velocity],
            "effort": [float(value) for value in msg.effort],
        }

        # Effort control is level-triggered: stop reapplying the previous torque
        # as soon as a new JointState command arrives unless that message carries
        # a new finite effort command.
        self._active_joint_effort = None

        populated_lengths = [len(values) for values in fields.values() if values]
        if names:
            if any(length != len(names) for length in populated_lengths):
                carb.log_warn(
                    "Ignoring joint_command because populated JointState arrays must match name length "
                    f"({len(names)}): position={len(fields['position'])} velocity={len(fields['velocity'])} "
                    f"effort={len(fields['effort'])}"
                )
                return
        elif len(set(populated_lengths)) > 1:
            carb.log_warn(
                "Ignoring unnamed joint_command because populated JointState arrays have different lengths: "
                f"position={len(fields['position'])} velocity={len(fields['velocity'])} "
                f"effort={len(fields['effort'])}"
            )
            return

        finite_fields = {}
        for field, values in fields.items():
            if names:
                finite_fields[field] = [
                    (name, value) for name, value in zip(names, values) if math.isfinite(value)
                ]
            else:
                finite_fields[field] = [
                    (index, value) for index, value in enumerate(values) if math.isfinite(value)
                ]

        if not any(finite_fields.values()):
            return
        self._pending_joint_command = {
            "named": bool(names),
            "input_length": populated_lengths[0] if populated_lengths else 0,
            "fields": finite_fields,
        }

    def _apply_joint_command(self) -> None:
        command = self._pending_joint_command
        if command is None:
            return

        self._ensure_joint_sensor()
        if self._joint_root is None:
            return

        try:
            if self._joint_controller is None:
                from isaacsim.core.experimental.prims import Articulation

                self._joint_controller = Articulation(self._joint_root)

            if not command["named"] and command["input_length"] != self._joint_controller.num_dofs:
                raise ValueError(
                    "unnamed joint_command must provide one entry per articulation DOF "
                    f"({command['input_length']} != {self._joint_controller.num_dofs})"
                )

            resolved = {}
            for field, entries in command["fields"].items():
                if not entries:
                    continue
                if command["named"]:
                    field_names = [name for name, _ in entries]
                    dof_indices = self._joint_controller.get_dof_indices(field_names)
                else:
                    raw_length = max(index for index, _ in entries) + 1
                    if raw_length > self._joint_controller.num_dofs:
                        raise ValueError(
                            f"unnamed {field} command addresses DOF {raw_length - 1}, "
                            f"but articulation has {self._joint_controller.num_dofs} DOFs"
                        )
                    dof_indices = [index for index, _ in entries]
                resolved[field] = (dof_indices, [value for _, value in entries])

            if "position" in resolved:
                dof_indices, values = resolved["position"]
                self._joint_controller.set_dof_position_targets(values, dof_indices=dof_indices)
            if "velocity" in resolved:
                dof_indices, values = resolved["velocity"]
                self._joint_controller.set_dof_velocity_targets(values, dof_indices=dof_indices)
            if "effort" in resolved:
                self._active_joint_effort = resolved["effort"]
        except (AssertionError, RuntimeError, ValueError) as exc:
            carb.log_warn(f"Failed to apply Radeon ROS 2 joint_command: {exc}")
            self._pending_joint_command = None
            self._active_joint_effort = None
            return

        self._pending_joint_command = None
        if not self._joint_command_ready_logged:
            carb.log_info(
                f"ISAAC_RADEON_ROS2_JOINT_COMMAND=READY root={self._joint_root} "
                f"modes={sorted(resolved)}"
            )
            self._joint_command_ready_logged = True

    def _apply_active_joint_effort(self) -> None:
        if self._active_joint_effort is None or self._joint_controller is None:
            return
        dof_indices, values = self._active_joint_effort
        try:
            self._joint_controller.set_dof_efforts(values, dof_indices=dof_indices)
        except (AssertionError, RuntimeError, ValueError) as exc:
            carb.log_warn(f"Failed to apply Radeon ROS 2 joint_command effort: {exc}")
            self._active_joint_effort = None

    def _find_joint_root(self) -> str | None:
        from pxr import UsdPhysics

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None

        configured = os.environ.get("ISAAC_RADEON_ROS2_ARTICULATION_ROOT")
        if configured:
            prim = stage.GetPrimAtPath(configured)
            if prim and prim.IsValid() and prim.HasAPI(UsdPhysics.ArticulationRootAPI) and not prim.IsA(UsdPhysics.Joint):
                return configured
            return None

        roots = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and not prim.IsA(UsdPhysics.Joint)
        ]
        return roots[0] if len(roots) == 1 else None

    def _ensure_joint_sensor(self) -> None:
        if self._joint_publisher is None:
            return
        step = int(SimulationManager.get_num_physics_steps())
        if self._joint_sensor is not None or step - self._joint_scan_step < 60:
            return
        self._joint_scan_step = step
        root = self._find_joint_root()
        if root is None:
            return

        from isaacsim.sensors.experimental.physics import JointStateSensor

        self._joint_root = root
        self._joint_sensor = JointStateSensor(root)

    def _publish_joint_state(self, simulation_ns: int) -> None:
        if self._joint_publisher is None:
            return
        self._ensure_joint_sensor()
        if self._joint_sensor is None:
            return

        reading = self._joint_sensor.get_sensor_reading()
        if not reading.is_valid:
            return
        snapshot = _joint_values(reading)
        if self._joint_compat is not None and self._joint_root is not None:
            snapshot = self._joint_compat.snapshot(reading, self._joint_root)

        count = snapshot["dof_count"]
        if not (
            count > 0
            and len(snapshot["dof_names"]) == count
            and len(snapshot["positions"]) == count
            and len(snapshot["velocities"]) == count
            and len(snapshot["efforts"]) == count
        ):
            return

        msg = self._joint_state_type()
        msg.header.stamp.sec = simulation_ns // 1_000_000_000
        msg.header.stamp.nanosec = simulation_ns % 1_000_000_000
        msg.name = snapshot["dof_names"]
        msg.position = snapshot["positions"]
        msg.velocity = snapshot["velocities"]
        msg.effort = snapshot["efforts"]
        self._joint_publisher.publish(msg)
        if not self._joint_ready_logged:
            carb.log_info(f"ISAAC_RADEON_ROS2_JOINT_STATE=READY root={self._joint_root} dofs={count}")
            self._joint_ready_logged = True

    def on_shutdown(self) -> None:
        self._stage_open_observer = None
        self._stage_close_observer = None
        self._camera_update_subscription = None
        if self._camera_capture_task is not None and not self._camera_capture_task.done():
            self._camera_capture_task.cancel()
        self._camera_capture_task = None
        self._reset_joint_sensor()
        self._reset_depth_backend()

        if self._callback_id is not None:
            try:
                SimulationManager.deregister_callback(self._callback_id)
            except Exception as exc:
                carb.log_warn(f"Failed to deregister Radeon ROS 2 callback: {exc}")
            self._callback_id = None

        if self._executor is not None:
            try:
                self._executor.shutdown()
            except Exception as exc:
                carb.log_warn(f"Failed to shut down Radeon ROS 2 executor: {exc}")
            self._executor = None

        if self._node is not None:
            self._node.destroy_node()
            self._node = None

        self._compressed_image_publisher = None
        self._compressed_image_type = None
        self._image_publisher = None
        self._image_type = None
        self._camera_info_publisher = None
        self._camera_info_type = None
        self._depth_image_publisher = None
        self._depth_camera_info_publisher = None

        if self._context is not None:
            try:
                self._context.shutdown()
            except Exception as exc:
                carb.log_warn(f"Failed to shut down Radeon ROS 2 context: {exc}")
            self._context = None


def _encode_rgba_png(pixels: bytes, width: int, height: int) -> bytes:
    row_bytes = width * 4
    if width < 1 or height < 1 or len(pixels) != row_bytes * height:
        raise ValueError("invalid RGBA8 image dimensions or payload length")

    scanlines = bytearray((row_bytes + 1) * height)
    for row in range(height):
        dst = row * (row_bytes + 1)
        src = row * row_bytes
        scanlines[dst] = 0
        scanlines[dst + 1:dst + 1 + row_bytes] = pixels[src:src + row_bytes]

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(scanlines), level=1))
        + chunk(b"IEND", b"")
    )


def _camera_depth_payload(stage, camera_path: str, width: int, height: int,
                          max_distance_m: float, backend) -> bytes:
    from pxr import Gf, Usd, UsdGeom

    prim = stage.GetPrimAtPath(camera_path)
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"depth camera requires a UsdGeom.Camera at {camera_path!r}")
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0.0:
        raise RuntimeError(f"depth camera requires positive metersPerUnit, got {meters_per_unit}")

    camera = UsdGeom.Camera(prim).GetCamera(Usd.TimeCode.Default())
    frustum = camera.frustum
    window = frustum.GetWindow()
    low = window.GetMin()
    high = window.GetMax()
    center = Gf.Vec2d((low[0] + high[0]) * 0.5, (low[1] + high[1]) * 0.5)
    optical_axis = frustum.ComputePickRay(center).direction
    axis_norm = math.sqrt(sum(float(optical_axis[i]) ** 2 for i in range(3)))
    if axis_norm <= 1.0e-12:
        raise RuntimeError("depth camera produced an invalid optical axis")
    optical_axis = tuple(float(optical_axis[i]) / axis_norm for i in range(3))

    world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    origin_gf = world.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
    origin = tuple(float(origin_gf[i]) for i in range(3))
    origins = []
    directions = []
    axial_cosines = []
    for row in range(height):
        wy = high[1] - ((row + 0.5) / height) * (high[1] - low[1])
        for col in range(width):
            wx = low[0] + ((col + 0.5) / width) * (high[0] - low[0])
            local = frustum.ComputePickRay(Gf.Vec2d(wx, wy)).direction
            local_values = tuple(float(local[i]) for i in range(3))
            local_norm = math.sqrt(sum(value * value for value in local_values))
            if local_norm <= 1.0e-12:
                raise RuntimeError("depth camera produced an invalid ray direction")
            local_values = tuple(value / local_norm for value in local_values)
            axial_cosines.append(max(0.0, sum(a * b for a, b in zip(local_values, optical_axis))))
            origins.append(origin)
            directions.append(local_values)

    hits = backend.cast_batch(
        origins,
        directions,
        max_distance=max_distance_m / meters_per_unit,
        sync_scene=True,
    )
    depths = array("f")
    for hit, axial_cosine in zip(hits, axial_cosines):
        if not hit.get("hit"):
            depths.append(float("nan"))
            continue
        distance = float(hit.get("distance", float("nan")))
        depth_m = distance * meters_per_unit * axial_cosine
        depths.append(depth_m if math.isfinite(depth_m) and depth_m >= 0.0 else float("nan"))
    return depths.tobytes()


def _read_camera_info(camera_path: str, width: int, height: int) -> dict:
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("CameraInfo requires an open USD stage")
    prim = stage.GetPrimAtPath(camera_path)
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"CameraInfo requires a UsdGeom.Camera at {camera_path!r}")

    lens_attr = prim.GetAttribute("omni:lensdistortion:model")
    lens_model = lens_attr.Get() if lens_attr and lens_attr.IsValid() else None
    if lens_model in (None, ""):
        focal_length = float(prim.GetAttribute("focalLength").Get())
        horizontal_aperture = float(prim.GetAttribute("horizontalAperture").Get())
        vertical_aperture = float(prim.GetAttribute("verticalAperture").Get())
        if not all(math.isfinite(value) and value > 0.0 for value in (focal_length, horizontal_aperture, vertical_aperture)):
            raise RuntimeError("CameraInfo requires finite positive USD focal length and apertures")
        fx = width * focal_length / horizontal_aperture
        fy = height * focal_length / vertical_aperture
        cx = width * 0.5
        cy = height * 0.5
        distortion_model = "plumb_bob"
        distortion = [0.0] * 5
    elif lens_model == "opencvPinhole":
        values = _read_opencv_lens(prim, "opencvPinhole", width, height, 12)
        fx, fy, cx, cy, distortion = values
        if distortion[5:8] == [0.0] * 3:
            distortion_model = "plumb_bob"
            distortion = distortion[:5]
        else:
            distortion_model = "rational_polynomial"
    elif lens_model == "opencvFisheye":
        fx, fy, cx, cy, distortion = _read_opencv_lens(prim, "opencvFisheye", width, height, 4)
        distortion_model = "equidistant"
    else:
        raise RuntimeError(f"unsupported USD lens distortion model for CameraInfo: {lens_model!r}")

    if not all(math.isfinite(value) for value in (fx, fy, cx, cy)) or fx <= 0.0 or fy <= 0.0:
        raise RuntimeError("CameraInfo intrinsics are not finite positive values")
    if not math.isclose(fy, fx, rel_tol=1.0e-9, abs_tol=1.0e-9):
        carb.log_warn(f"Forcing CameraInfo fy to fx ({fy} != {fx}) because the renderer assumes square pixels.")
        fy = fx

    return {
        "distortion_model": distortion_model,
        "d": [float(value) for value in distortion],
        "k": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
    }


def _read_opencv_lens(prim, model: str, width: int, height: int, coefficient_count: int):
    prefix = f"omni:lensdistortion:{model}"
    image_size = prim.GetAttribute(f"{prefix}:imageSize").Get()
    if not image_size or len(image_size) != 2:
        raise RuntimeError(f"{model} CameraInfo requires an authored imageSize")
    usd_width, usd_height = int(image_size[0]), int(image_size[1])
    if usd_width <= 0 or usd_height <= 0:
        raise RuntimeError(f"{model} CameraInfo has invalid imageSize {image_size}")
    fx = float(prim.GetAttribute(f"{prefix}:fx").Get())
    fy = float(prim.GetAttribute(f"{prefix}:fy").Get())
    cx = float(prim.GetAttribute(f"{prefix}:cx").Get())
    cy = float(prim.GetAttribute(f"{prefix}:cy").Get())
    names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")
    if model == "opencvFisheye":
        names = ("k1", "k2", "k3", "k4")
    distortion = [float(prim.GetAttribute(f"{prefix}:{name}").Get()) for name in names[:coefficient_count]]
    if (width, height) != (usd_width, usd_height):
        sx = width / usd_width
        sy = height / usd_height
        fx *= sx
        cx *= sx
        fy *= sy
        cy *= sy
    return fx, fy, cx, cy, distortion


def _joint_values(reading) -> dict:
    dof_names = list(reading.dof_names)
    return {
        "dof_count": len(dof_names),
        "dof_names": dof_names,
        "positions": [float(value) for value in reading.positions],
        "velocities": [float(value) for value in reading.velocities],
        "efforts": [float(value) for value in reading.efforts],
    }


def _spread(values: list[float]) -> float:
    return max(values) - min(values) if values else 0.0


class _JointStateBindingCompat:
    _EPS = 1.0e-6

    def __init__(self, provider_plugin: Path) -> None:
        self._lib = ctypes.CDLL(str(provider_plugin))
        self._read = self._lib.isaacRadeonAuditJointState
        self._read.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
        ]
        self._read.restype = ctypes.c_int

    def snapshot(self, reading, articulation_root_path: str) -> dict:
        py = _joint_values(reading)
        count = py["dof_count"]
        if count <= 1:
            return py
        if not (
            len(py["positions"]) == count
            and len(py["velocities"]) == count
            and len(py["efforts"]) == count
            and _spread(py["positions"]) <= self._EPS
            and _spread(py["velocities"]) <= self._EPS
            and _spread(py["efforts"]) <= self._EPS
        ):
            return py

        capacity = max(16, count)
        positions = (ctypes.c_float * capacity)()
        velocities = (ctypes.c_float * capacity)()
        efforts = (ctypes.c_float * capacity)()
        dof_types = (ctypes.c_uint8 * capacity)()
        cpp_count = int(
            self._read(
                articulation_root_path.encode("utf-8"),
                positions,
                velocities,
                efforts,
                dof_types,
                capacity,
            )
        )
        if cpp_count != count:
            return py
        cpp_positions = [float(positions[i]) for i in range(count)]
        cpp_velocities = [float(velocities[i]) for i in range(count)]
        cpp_efforts = [float(efforts[i]) for i in range(count)]
        if not (
            _spread(cpp_positions) > self._EPS
            or _spread(cpp_velocities) > self._EPS
            or _spread(cpp_efforts) > self._EPS
        ):
            return py
        return {
            **py,
            "positions": cpp_positions,
            "velocities": cpp_velocities,
            "efforts": cpp_efforts,
        }
