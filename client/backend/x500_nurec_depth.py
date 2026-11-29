"""Publish the native Kit 107 NuRec compositor depth without resampling.

The verified DLSS mode produces a half-resolution DepthLinearized host buffer.
An independent double-size render product supplies the requested image size;
the C++ ROS writer consumes its pointer directly and stamps simulation time.
"""

import asyncio
import json
from pathlib import Path
import time
import uuid


_active_publisher = None
_CONTEXT_TIMEOUT_SECONDS = 30.0
# Cold NuRec GPU-view creation can consume one ~29s Kit update; the host
# pointer only appears on a subsequent render update. Give render setup its
# own budget, independently of waiting for the lazy ROS2 Context.
_BUFFER_TIMEOUT_SECONDS = 60.0


class NativeDepthPublisher:
    """Own one render product/SDK writer; asynchronous failures latch in error."""

    def __init__(self, camera_path, width, height, topic_name, frame_id,
                 context_attribute_path, frame_skip_count=0, state_file=None):
        for name, value, minimum in (("width", width, 1), ("height", height, 1),
                                     ("frame_skip_count", frame_skip_count, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name, value in (("camera_path", camera_path), ("topic_name", topic_name),
                            ("frame_id", frame_id),
                            ("context_attribute_path", context_attribute_path)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        if not context_attribute_path.endswith(".outputs:context"):
            raise ValueError("context_attribute_path must identify a ROS2Context output")
        self.camera_path = camera_path
        self.width, self.height = width, height
        self.topic_name, self.frame_id = topic_name, frame_id
        self.context_attribute_path = context_attribute_path
        self.frame_skip_count = frame_skip_count
        self.state_file = Path(state_file) if state_file else None
        self.ready = False
        self.error = None
        self.stopped = False
        self.metadata = {}
        self.context = 0
        self.render_product = None
        self.writer = None
        self._annotator = None
        self._rep = None
        token = uuid.uuid4().hex
        self._annotator_name = f"X500NuRecDepthHost_{token}"
        self._writer_name = f"X500NuRecDepthROS2_{token}"
        self._product_name = f"X500NuRecDepth_{token}"
        self._annotator_registered = False
        self._writer_registered = False
        self._write_state()
        self._task = asyncio.ensure_future(self._run())

    def _write_state(self):
        if self.state_file is None:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ready": self.ready, "error": self.error, "stopped": self.stopped,
                   "camera_path": self.camera_path, "topic_name": self.topic_name,
                   "frame_id": self.frame_id, "width": self.width, "height": self.height,
                   "context": self.context, "metadata": self.metadata,
                   "timestamp_source": "IsaacReadSimulationTime"}
        temporary = self.state_file.with_name(self.state_file.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.state_file)

    def _check_metadata(self, synthetic_data):
        fields = ("dataPtr", "width", "height", "bufferSize", "format", "cudaDeviceIndex")
        attributes = synthetic_data.get_node_attributes(
            self._annotator_name, [f"outputs:{name}" for name in fields],
            str(self.render_product.path))
        values = {name: int(attributes[f"outputs:{name}"]) for name in fields}
        if not values["dataPtr"]:
            return False
        expected = {"width": self.width, "height": self.height,
                    "bufferSize": self.width * self.height * 4,
                    "format": 33, "cudaDeviceIndex": -1}
        if any(values[name] != value for name, value in expected.items()):
            raise RuntimeError(f"Native NuRec depth metadata mismatch: {values}; expected {expected}")
        self.metadata = values
        return True

    async def _run(self):
        try:
            import omni.graph.core as og
            import omni.kit.app
            import omni.replicator.core as rep
            import omni.syntheticdata as sd
            import omni.usd
            import omni.timeline
            from omni.syntheticdata import sensors
            from pxr import UsdGeom
            from isaacsim.core.nodes.scripts.utils import (
                register_annotator_from_node_with_telemetry,
                register_node_writer_with_telemetry,
            )

            self._rep = rep
            app = omni.kit.app.get_app()
            stage = omni.usd.get_context().get_stage()
            camera = stage.GetPrimAtPath(self.camera_path)
            if not camera.IsValid() or not camera.IsA(UsdGeom.Camera):
                raise RuntimeError(f"Depth camera does not exist: {self.camera_path}")
            if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
                raise RuntimeError("Native depth transport requires the validated meter-unit stage")
            # The graph cannot create its lazy ROS context before Play. Stage2
            # collision cooking can keep initialization stopped for >30s.
            # Start the existing context budget at its first executable update.
            deadline = None
            context_prim_path = self.context_attribute_path.rsplit(".", 1)[0]
            while not self.context:
                if omni.usd.get_context().get_stage() != stage:
                    raise RuntimeError("Stage was replaced while waiting for ROS2Context")
                if deadline is None and omni.timeline.get_timeline_interface().is_playing():
                    deadline = time.monotonic() + _CONTEXT_TIMEOUT_SECONDS
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"ROS2Context did not become nonzero: {self.context_attribute_path}")
                if stage.GetPrimAtPath(context_prim_path).IsValid():
                    attribute = og.Controller.attribute(self.context_attribute_path)
                    if attribute.is_valid():
                        self.context = int(og.Controller.get(attribute) or 0)
                        if self.context < 0:
                            raise RuntimeError("ROS2Context returned an invalid negative handle")
                if not self.context:
                    await app.next_update_async()

            deadline = time.monotonic() + _BUFFER_TIMEOUT_SECONDS
            register_annotator_from_node_with_telemetry(
                name=self._annotator_name,
                input_rendervars=[
                    sd.SyntheticData.NodeConnectionTemplate("DepthLinearizedhostPtr"),
                    sd.SyntheticData.NodeConnectionTemplate("DepthLinearizedhostIsaacSimulationGate"),
                ], node_type_id="isaacsim.core.nodes.IsaacPassthroughImagePtr")
            self._annotator_registered = True
            self.render_product = rep.create.render_product(
                self.camera_path, (2 * self.width, 2 * self.height),
                force_new=True, name=self._product_name)
            self._annotator = rep.AnnotatorRegistry.get_annotator(self._annotator_name, device="cpu")
            self._annotator.attach([self.render_product])
            synthetic_data = sensors.get_synthetic_data()
            synthetic_data.set_node_attributes(
                "DepthLinearizedhostIsaacSimulationGate",
                {"inputs:step": self.frame_skip_count + 1}, str(self.render_product.path))
            while True:
                await app.next_update_async()
                if self._check_metadata(synthetic_data):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Native NuRec depth host buffer was not produced")

            register_node_writer_with_telemetry(
                name=self._writer_name, node_type_id="isaacsim.ros2.bridge.ROS2PublishImage",
                annotators=[self._annotator_name, sd.SyntheticData.NodeConnectionTemplate(
                    "IsaacReadSimulationTime",
                    attributes_mapping={"outputs:simulationTime": "inputs:timeStamp"})],
                encoding="32FC1", category="isaacsim.ros2.bridge")
            self._writer_registered = True
            self.writer = rep.writers.get(self._writer_name)
            self.writer.initialize(frameId=self.frame_id, nodeNamespace="", queueSize=10,
                                   topicName=self.topic_name, context=self.context)
            self.writer.attach([self.render_product])
            await app.next_update_async()
            if not self._check_metadata(synthetic_data):
                raise RuntimeError("Native depth pointer became null after publisher attachment")
            self.ready = True
            self._write_state()
            while True:
                await app.next_update_async()
                if omni.usd.get_context().get_stage() != stage:
                    raise RuntimeError("Native depth publisher's stage was replaced")
                if int(og.Controller.get(og.Controller.attribute(self.context_attribute_path)) or 0) != self.context:
                    raise RuntimeError("Native depth publisher's ROS2Context changed")
                if not self._check_metadata(synthetic_data):
                    raise RuntimeError("Native depth publisher lost its host pointer")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.ready = False
            cleanup_errors = self._cleanup()
            if cleanup_errors:
                self.error += "; cleanup: " + "; ".join(cleanup_errors)
            print(f"[X500NuRecDepth] {self.error}", flush=True)
            self._write_state()

    def _cleanup(self):
        errors = []
        for attribute, action in (("writer", "detach"), ("_annotator", "detach"),
                                  ("render_product", "destroy")):
            resource = getattr(self, attribute)
            if resource is not None:
                try:
                    getattr(resource, action)()
                    setattr(self, attribute, None)
                except Exception as exc:
                    errors.append(f"{action}: {exc}")
        if self._rep is not None:
            for registry, registered_attribute, name, unregister, defaults in (
                (self._rep.WriterRegistry, "_writer_registered", self._writer_name,
                 "unregister", "_default_writers"),
                (self._rep.AnnotatorRegistry, "_annotator_registered", self._annotator_name,
                 "unregister_annotator", "_default_annotators"),
            ):
                if getattr(self, registered_attribute):
                    try:
                        getattr(registry, unregister)(name)
                        names = getattr(registry, defaults)
                        if name in names:
                            names.remove(name)
                        setattr(self, registered_attribute, False)
                    except Exception as exc:
                        errors.append(f"unregister {name}: {exc}")
        return errors

    def close(self):
        """Remove only this publisher's resources; cleanup failures are explicit."""
        if self.stopped and not any((self.writer, self._annotator, self.render_product,
                                     self._writer_registered, self._annotator_registered)):
            return
        self.stopped = True
        self.ready = False
        self._task.cancel()
        errors = self._cleanup()
        if errors:
            self.error = (self.error + "; " if self.error else "") + "; ".join(errors)
        self._write_state()
        if errors:
            raise RuntimeError(self.error)


def start_native_depth_publisher(camera_path, width, height, topic_name, frame_id,
                                 context_attribute_path, frame_skip_count=0, state_file=None):
    """Start asynchronously, replacing only the previous instance owned here.

    ``ready`` means a validated native buffer and an attached SDK writer; actual
    ROS image reception remains the task readiness gate. ``error`` latches setup
    or runtime failures. Call ``close()`` when disposing the owning stage.
    """
    global _active_publisher
    if _active_publisher is not None:
        _active_publisher.close()
    _active_publisher = NativeDepthPublisher(
        camera_path, width, height, topic_name, frame_id, context_attribute_path,
        frame_skip_count, state_file)
    return _active_publisher
