#!/usr/bin/env python3
"""CrossFly QwenPI and QwenGR00T adapters for the shared request orchestrator."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from crossfly_policies.crossfly_request_orchestration import CrossFlyRequestOrchestrator
from crossfly_policies.crossfly_rgb_orchestration import RgbFrameOrchestrator, cfg_get, observation_data_cfg, resolve_rgb_frame_contract
from crossfly_policies.serve_crossfly_qwenfast import QwenFastWebSocketServer
from crossfly_policies.serve_crossfly_qwenoft import QwenOFTPolicy, load_norm_stats
from crossfly_policies.router_server import ensure_accelerate_state, unnormalize_actions
from starVLA.model.framework import build_framework


LOGGER = logging.getLogger("crossfly_qwen_action_server")


def load_action_server_config(path: Path) -> tuple[Any, Any, Path, Path]:
    server_cfg = OmegaConf.load(path)
    model_config = Path(str(server_cfg.model_config)).expanduser()
    checkpoint = Path(str(server_cfg.checkpoint)).expanduser()
    norm_stats = Path(str(server_cfg.norm_stats)).expanduser()
    base_vlm = Path(str(server_cfg.base_vlm)).expanduser()
    for required in (model_config, checkpoint, norm_stats):
        if not required.is_file():
            raise FileNotFoundError(required)
    if not base_vlm.is_dir():
        raise FileNotFoundError(base_vlm)
    if checkpoint.name.endswith(".incomplete"):
        raise ValueError(f"Checkpoint download is incomplete: {checkpoint}")

    cfg = OmegaConf.load(model_config)
    framework = str(cfg.framework.name)
    if framework not in {"QwenPI", "QwenGR00T"}:
        raise ValueError(f"Expected QwenPI or QwenGR00T, got {framework}")
    if framework == "QwenPI":
        router_cfg = cfg_get(cfg.datasets, "router_data")
        if router_cfg is None or str(cfg_get(router_cfg, "action_route_format")) != "route_subtask":
            raise ValueError("QwenPI adapter requires router_data with route_subtask")
        expected_horizon = 1 + int(cfg.framework.action_model.future_action_window_size)
        if int(router_cfg.action_horizon) != expected_horizon:
            raise ValueError("QwenPI router action_horizon differs from action head horizon")

    cfg.inference = OmegaConf.create({
        "dataset_section": str(cfg_get(server_cfg.inference, "dataset_section", "router_data" if framework == "QwenPI" else "vla_data")),
        "num_frames": server_cfg.inference.num_frames,
        "rgb_frame_identity": server_cfg.inference.rgb_frame_identity,
    })
    data_cfg = observation_data_cfg(cfg)
    if cfg_get(data_cfg, "image_mode") is None:
        data_cfg.image_mode = "explicit"
    data_cfg.rgb_frame_identity = server_cfg.inference.rgb_frame_identity
    if cfg_get(data_cfg, "image_size") is None:
        data_cfg.image_size = server_cfg.inference.image_size
    if cfg_get(server_cfg.inference, "history_steps") is not None:
        training_steps = cfg_get(data_cfg, "history_steps")
        if training_steps is not None and int(training_steps) != int(server_cfg.inference.history_steps):
            raise ValueError("Inference history_steps differs from training config")
    resolve_rgb_frame_contract(cfg)
    cfg.framework.qwenvl.base_vlm = str(base_vlm)
    if cfg_get(server_cfg, "attn_implementation") is not None:
        cfg.framework.qwenvl.attn_implementation = str(server_cfg.attn_implementation)
    image_size = [int(value) for value in data_cfg.image_size]
    if len(image_size) != 2:
        raise ValueError("image_size must contain width and height")
    OmegaConf.update(cfg, "datasets.vla_data", {"image_size": image_size}, merge=True)
    return server_cfg, cfg, checkpoint, norm_stats


class QwenPIPolicy(QwenOFTPolicy):
    protocol = "crossfly_qwenpi_router_v1"
    model_name = "CrossFly-QwenPI"

    def _predict_action(self, images: list[Any], prompt: str, route_prefix: str,
                        observation: dict[str, Any]) -> dict[str, Any]:
        example = {"image": images, "lang": prompt}
        if observation.get("state") is not None:
            example["state"] = observation["state"]
        return self.model.predict_action_with_route_token(
            examples=[example], route_token=route_prefix
        )


class QwenGR00TPolicy:
    protocol = "crossfly_qwengr00t_action_v1"

    def __init__(self, model: torch.nn.Module, cfg: Any,
                 action_stats: dict[str, np.ndarray]) -> None:
        self.model = model
        self.cfg = cfg
        self.action_stats = action_stats
        self.data_cfg = observation_data_cfg(cfg)
        self.action_horizon = 1 + int(cfg.framework.action_model.future_action_window_size)
        self.action_dim = int(cfg.framework.action_model.action_dim)
        self.image_size = tuple(int(value) for value in self.data_cfg.image_size)
        self.rgb_orchestrator = RgbFrameOrchestrator(cfg, self.image_size)
        self.request_orchestrator = CrossFlyRequestOrchestrator(
            self.rgb_orchestrator, self.protocol, self._legacy_prompt
        )

    @staticmethod
    def _legacy_prompt(task: dict[str, Any]) -> tuple[str, str, str, str]:
        instruction = str(task.get("instruction", ""))
        if not instruction:
            raise ValueError("Request needs prompt/lang or task.instruction")
        return instruction, "", "", ""

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "model": "CrossFly-QwenGR00T",
            "checkpoint": getattr(self, "checkpoint_path", None),
            "rgb_frames": self.rgb_orchestrator.contract.metadata(),
            "action": {"horizon": self.action_horizon, "dim": self.action_dim,
                       "frame": "ego" if cfg_get(self.data_cfg, "action_in_ego", True) else "world",
                       "normalized": False},
            "image_size": list(self.image_size),
        }

    @torch.inference_mode()
    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        prepared = self.request_orchestrator.prepare(request)
        example = {"image": prepared.images, "lang": prepared.prompt}
        if prepared.observation.get("state") is not None:
            example["state"] = prepared.observation["state"]
        output = self.model.predict_action(examples=[example])
        normalized = np.asarray(output["normalized_actions"][0], dtype=np.float32)
        if normalized.shape != (self.action_horizon, self.action_dim):
            raise ValueError(f"GR00T returned {normalized.shape}, expected {(self.action_horizon, self.action_dim)}")
        actions = unnormalize_actions(normalized, self.action_stats)
        return {
            "protocol": self.protocol,
            "request_id": prepared.request_id,
            "route": {"route": "action", "route_confidence": 1.0},
            "action": {"frame": self.metadata["action"]["frame"], "horizon": actions,
                       "first": actions[0], "normalized": False},
            "action_skipped": False,
            "source": {"image_count": len(prepared.images),
                       "history_count": prepared.history_count,
                       "image_size": list(self.image_size)},
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server_yaml", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8113)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--route_max_new_tokens", type=int, default=96)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    _, cfg, checkpoint, norm_stats_path = load_action_server_config(args.server_yaml)
    action_dim = int(cfg.framework.action_model.action_dim)
    stats = load_norm_stats(norm_stats_path, action_dim)
    framework = str(cfg.framework.name)
    if args.preflight:
        print(json.dumps({
            "framework": framework, "checkpoint": str(checkpoint),
            "rgb_frame_identity": list(resolve_rgb_frame_contract(cfg).identities),
            "action_shape": [1 + int(cfg.framework.action_model.future_action_window_size), action_dim],
        }))
        return

    ensure_accelerate_state()
    model = build_framework(cfg=cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(args.device).eval()
    if framework == "QwenPI":
        policy = QwenPIPolicy(model, cfg, stats, args.device, args.route_max_new_tokens)
    else:
        policy = QwenGR00TPolicy(model, cfg, stats)
    policy.checkpoint_path = str(checkpoint)
    LOGGER.info("Loaded %s checkpoint=%s RGB=%s", framework, checkpoint,
                policy.metadata["rgb_frames"]["rgb_frame_identity"])
    QwenFastWebSocketServer(policy, args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
