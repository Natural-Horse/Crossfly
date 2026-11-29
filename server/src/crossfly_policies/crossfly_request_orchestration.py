"""Framework-independent client request preparation for CrossFly policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from PIL import Image

from crossfly_policies.crossfly_rgb_orchestration import RgbFrameOrchestrator


def normalize_keys(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {
        key.decode("utf-8", errors="ignore") if isinstance(key, bytes) else str(key): item
        for key, item in value.items()
    }


@dataclass(frozen=True)
class PreparedRequest:
    request_id: Any
    images: list[Image.Image]
    history_count: int
    prompt: str
    task: dict[str, Any]
    observation: dict[str, Any]
    input_subtask: str
    catch_target: str
    place_target: str


class CrossFlyRequestOrchestrator:
    def __init__(self, rgb: RgbFrameOrchestrator, protocol: str,
                 legacy_prompt_builder: Callable[[dict[str, Any]], tuple[str, str, str, str]]) -> None:
        self.rgb = rgb
        self.protocol = protocol
        self.legacy_prompt_builder = legacy_prompt_builder

    def prepare(self, request: dict[str, Any]) -> PreparedRequest:
        request = normalize_keys(request)
        if request.get("protocol") not in (None, self.protocol):
            raise ValueError(f"Expected protocol {self.protocol!r}, got {request.get('protocol')!r}")
        obs = normalize_keys(request.get("obs", request.get("observation", {})))
        task = normalize_keys(request.get("task", {}))
        images, history_count = self.rgb.images(obs)

        prompt = next((container[key] for container in (request, obs, task)
                       for key in ("prompt", "lang") if container.get(key) is not None), None)
        if prompt is None:
            prompt, input_subtask, catch_target, place_target = self.legacy_prompt_builder(task)
        else:
            if not isinstance(prompt, str):
                raise ValueError("prompt/lang must be a string")
            input_subtask = str(task.get("subtask", task.get("subtask_text", "")))
            catch_target = str(task.get("catch_target", task.get("grasp_target_name", "")))
            place_target = str(task.get("place_target", task.get("place_target_name", "")))

        return PreparedRequest(
            request_id=request.get("request_id"), images=images, history_count=history_count,
            prompt=prompt, task=task, observation=obs, input_subtask=input_subtask,
            catch_target=catch_target, place_target=place_target,
        )
