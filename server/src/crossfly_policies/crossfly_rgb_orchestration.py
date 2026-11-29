"""Framework-independent CrossFly RGB request contract and image ordering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def observation_data_cfg(cfg: Any) -> Any:
    datasets = cfg_get(cfg, "datasets")
    section = cfg_get(cfg_get(cfg, "inference"), "dataset_section")
    if section is not None:
        data_cfg = cfg_get(datasets, str(section))
    else:
        data_cfg = cfg_get(datasets, "router_data", cfg_get(datasets, "vla_data"))
    if data_cfg is None:
        raise ValueError("Expected datasets.router_data or datasets.vla_data")
    return data_cfg


@dataclass(frozen=True)
class RgbFrameContract:
    identities: tuple[str, ...]

    @property
    def num_frames(self) -> int:
        return len(self.identities)

    def metadata(self) -> dict[str, Any]:
        return {"num_frames": self.num_frames,
                "rgb_frame_identity": list(self.identities),
                "request_field": "obs.rgb_frames"}


def resolve_rgb_frame_contract(cfg: Any) -> RgbFrameContract:
    router_cfg = observation_data_cfg(cfg)
    mode = str(cfg_get(router_cfg, "image_mode", "keyframe"))
    if mode == "segment_start_history":
        order = str(cfg_get(router_cfg, "segment_image_order", "initial_history_current"))
        if order == "initial_history_current":
            training = ("init_frame", "history_frame", "current_frame")
        elif order == "current_initial_history":
            training = ("current_frame", "init_frame", "history_frame")
        else:
            raise ValueError(f"Unknown training segment_image_order: {order}")
    elif mode == "segment_start":
        training = ("init_frame",)
    elif mode == "keyframe":
        history_count = int(cfg_get(router_cfg, "max_history_keyframes", 0))
        if history_count < 0:
            raise ValueError("max_history_keyframes must be nonnegative")
        history = tuple(f"history_keyframe_{i + 1}" for i in range(history_count))
        training = history + ("current_frame",) if cfg_get(router_cfg, "history_images_first", False) else ("current_frame",) + history
    else:
        training = None

    declared = cfg_get(router_cfg, "rgb_frame_identity")
    if declared is not None:
        training_ids = tuple(str(item).strip() for item in declared)
        if training is not None and training_ids != training:
            raise ValueError(f"Training rgb_frame_identity must match image_mode={mode} order {list(training)}")
    elif training is not None:
        training_ids = training
    else:
        raise ValueError(f"image_mode={mode} requires datasets.router_data.rgb_frame_identity")

    infer_cfg = cfg_get(cfg, "inference")
    identities = tuple(str(item).strip() for item in cfg_get(infer_cfg, "rgb_frame_identity", training_ids))
    count = int(cfg_get(infer_cfg, "num_frames", len(identities)))
    if count < 1 or count != len(identities):
        raise ValueError("inference.num_frames must equal the positive length of inference.rgb_frame_identity")
    if any(not name for name in identities) or len(set(identities)) != count:
        raise ValueError("rgb_frame_identity entries must be nonempty and unique")
    if identities != training_ids:
        raise ValueError("Inference rgb_frame_identity must match training rgb_frame_identity in model input order")
    return RgbFrameContract(identities)


def ordered_rgb_frames(obs: dict[str, Any], contract: RgbFrameContract) -> list[Any]:
    frames = obs["rgb_frames"]
    if isinstance(frames, dict):
        by_identity = {
            key.decode("utf-8", errors="ignore") if isinstance(key, bytes) else str(key): value
            for key, value in frames.items()
        }
        if set(by_identity) != set(contract.identities):
            raise ValueError(f"obs.rgb_frames identities must be {list(contract.identities)}")
        return [by_identity[name] for name in contract.identities]
    if not isinstance(frames, (list, tuple, np.ndarray, torch.Tensor)):
        raise ValueError("obs.rgb_frames must be a sequence of images or an identity-to-image mapping")
    if len(frames) != contract.num_frames:
        raise ValueError(f"obs.rgb_frames has {len(frames)} images; expected {contract.num_frames}")
    supplied_ids = obs.get("rgb_frame_identity")
    if supplied_ids is not None and tuple(supplied_ids) != contract.identities:
        raise ValueError("obs.rgb_frame_identity differs from the server's configured order")
    return list(frames)


def coerce_rgb(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim > 3:
        array = np.squeeze(array)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected an HWC/CHW RGB image, got shape={array.shape}")
    if np.issubdtype(array.dtype, np.floating):
        if array.size and float(np.nanmax(array)) <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.shape[-1] == 4:
        array = array[..., :3]
    return Image.fromarray(array, mode="RGB")


class RgbFrameOrchestrator:
    """Turn a wire observation into model-ready images in training order."""

    def __init__(self, cfg: Any, image_size: tuple[int, int]) -> None:
        self.router_cfg = observation_data_cfg(cfg)
        self.image_mode = str(cfg_get(self.router_cfg, "image_mode", "keyframe"))
        self.contract = resolve_rgb_frame_contract(cfg)
        self.image_size = image_size
        self.max_history_frames = int(cfg_get(self.router_cfg, "max_history_keyframes", 0))

    def images(self, obs: dict[str, Any]) -> tuple[list[Image.Image], int]:
        if "rgb_frames" in obs:
            values = ordered_rgb_frames(obs, self.contract)
            images = [coerce_rgb(value).resize(self.image_size, Image.Resampling.BILINEAR) for value in values]
            history_count = sum("history" in name for name in self.contract.identities)
            return images, history_count

        if self.image_mode == "segment_start":
            start_value = obs.get("segment_start_image")
            if start_value is None:
                raise ValueError("segment_start requires obs.segment_start_image or obs.rgb_frames")
            return [coerce_rgb(start_value).resize(self.image_size, Image.Resampling.BILINEAR)], 0

        if self.image_mode not in {"segment_start_history", "keyframe"}:
            raise ValueError(f"image_mode={self.image_mode} requires obs.rgb_frames")

        current_value = obs.get("image", obs.get("rgb", obs.get("front_rgb")))
        if current_value is None:
            raise ValueError("Request is missing obs.image")
        current = coerce_rgb(current_value).resize(self.image_size, Image.Resampling.BILINEAR)
        if self.image_mode == "segment_start_history":
            start_value = obs.get("segment_start_image")
            history_value = obs.get("history_image", obs.get("history_20_image"))
            if start_value is None or history_value is None:
                raise ValueError("segment_start_history requires obs.segment_start_image and obs.history_image")
            start = coerce_rgb(start_value).resize(self.image_size, Image.Resampling.BILINEAR)
            history = coerce_rgb(history_value).resize(self.image_size, Image.Resampling.BILINEAR)
            order = str(cfg_get(self.router_cfg, "segment_image_order", "initial_history_current"))
            return ([current, start, history] if order == "current_initial_history" else [start, history, current]), 1

        history_raw = obs.get("history")
        if history_raw is None:
            history_raw = []
        if isinstance(history_raw, dict):
            def history_index(key: Any) -> tuple[int, str]:
                name = key.decode("utf-8", errors="ignore") if isinstance(key, bytes) else str(key)
                match = re.search(r"(\d+)$", name)
                return (int(match.group(1)) if match else 0, name)

            history_raw = [history_raw[key] for key in sorted(history_raw, key=history_index)]
        history_raw = list(history_raw)[-self.max_history_frames:]
        history = [coerce_rgb(item).resize(self.image_size, Image.Resampling.BILINEAR) for item in history_raw]
        first = bool(cfg_get(self.router_cfg, "history_images_first", False))
        return (history + [current] if first else [current] + history), len(history)
