#!/usr/bin/env python3
"""Serve a CrossFly QwenOFT router with configurable ordered RGB frames."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from crossfly_policies.serve_crossfly_qwenfast import (
    QwenFastPolicy,
    QwenFastWebSocketServer,
    parse_task,
)
from crossfly_policies.crossfly_rgb_orchestration import resolve_rgb_frame_contract
from crossfly_policies.router_server import ensure_accelerate_state, unnormalize_actions
from starVLA.model.framework import build_framework


PROTOCOL = "crossfly_qwenoft_router_v1"
LOGGER = logging.getLogger("crossfly_qwenoft_server")


def load_server_config(path: Path) -> tuple[Any, Any, Path, Path]:
    server_cfg = OmegaConf.load(path)
    model_config = Path(str(server_cfg.model_config)).expanduser()
    checkpoint = Path(str(server_cfg.checkpoint)).expanduser()
    norm_stats = Path(str(server_cfg.norm_stats)).expanduser()
    for required in (model_config, checkpoint, norm_stats):
        if not required.is_file():
            raise FileNotFoundError(required)
    if checkpoint.name.endswith(".incomplete"):
        raise ValueError(f"Checkpoint download is incomplete: {checkpoint}")

    cfg = OmegaConf.load(model_config)
    if str(cfg.framework.name) != "QwenOFT":
        raise ValueError(f"Expected QwenOFT checkpoint config, got {cfg.framework.name}")
    if str(cfg.datasets.router_data.action_supervision) != "direct_l1":
        raise ValueError("QwenOFT server requires direct_l1 action supervision")
    if str(cfg.datasets.router_data.action_route_format) != "route_subtask":
        raise ValueError("QwenOFT server requires route_subtask")
    if int(cfg.datasets.router_data.history_steps) != int(server_cfg.inference.history_steps):
        raise ValueError("Inference history_steps differs from checkpoint training config")
    cfg.datasets.router_data.segment_image_order = "initial_history_current"
    cfg.datasets.router_data.rgb_frame_identity = server_cfg.inference.rgb_frame_identity
    cfg.inference = OmegaConf.create({
        "num_frames": server_cfg.inference.num_frames,
        "rgb_frame_identity": server_cfg.inference.rgb_frame_identity,
    })
    resolve_rgb_frame_contract(cfg)
    cfg.framework.qwenvl.base_vlm = str(server_cfg.base_vlm)
    cfg.framework.qwenvl.attn_implementation = str(server_cfg.attn_implementation)
    image_size = [int(v) for v in cfg.datasets.router_data.image_size]
    OmegaConf.update(cfg, "datasets.vla_data", {"image_size": image_size}, merge=True)
    return server_cfg, cfg, checkpoint, norm_stats


def load_norm_stats(path: Path, action_dim: int) -> dict[str, np.ndarray]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    stats = payload["norm_stats"]["action"]
    arrays = {key: np.asarray(stats[key], dtype=np.float32).reshape(-1) for key in ("q01", "q99")}
    if any(value.shape != (action_dim,) for value in arrays.values()):
        raise ValueError(f"Action norm_stats must have {action_dim} entries per quantile")
    return arrays


class QwenOFTPolicy(QwenFastPolicy):
    protocol = PROTOCOL
    model_name = "CrossFly-QwenOFT-Qwen2.5-VL-3B"

    def __init__(self, model: torch.nn.Module, cfg: Any, action_stats: dict[str, np.ndarray],
                 device: str, route_max_new_tokens: int) -> None:
        super().__init__(model, cfg, action_stats=action_stats, action_decoder=None, device=device,
                         route_max_new_tokens=route_max_new_tokens,
                         max_history_frames=int(cfg.datasets.router_data.get("max_history_keyframes", 0)))

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "model": self.model_name,
            "checkpoint": getattr(self, "checkpoint_path", None),
            "rgb_frames": {
                "num_frames": self.rgb_frame_contract.num_frames,
                "rgb_frame_identity": list(self.rgb_frame_contract.identities),
                "request_field": "obs.rgb_frames",
                "history_steps": self.history_steps,
                "step_unit": "retained_lerobot_row",
                "history_boundary": "clamp_to_segment_start",
            },
            "action": {"horizon": self.action_horizon, "dim": self.action_dim,
                       "frame": "ego", "normalized": False, "use_delta_action": False},
            "image_size": list(self.image_size),
        }

    def _prompt(self, task: dict[str, Any]) -> tuple[str, str, str, str]:
        full_instruction = str(task.get("instruction", "")).strip()
        instruction, parsed_catch, parsed_place = parse_task(full_instruction)
        catch_target = str(task.get("catch_target") or task.get("grasp_target_name") or parsed_catch).strip()
        place_target = str(task.get("place_target") or task.get("place_target_name") or parsed_place).strip()
        operation = str(task.get("operation", "grasp")).strip().lower()
        gripper_state = str(task.get("x500_state", "")).strip().lower()
        if not gripper_state:
            gripper_state = "true" if operation in {"put", "place", "placing"} else "false"
        template_key = "router_prompt_template_put" if gripper_state == "true" else "router_prompt_template_grasp"
        template = str(self.router_cfg[template_key])
        subtask = str(task.get("subtask", task.get("subtask_text", ""))).strip()
        prompt = template.format(
            instruction=instruction or full_instruction,
            subtask=subtask,
            gripper_state=gripper_state,
            catch_target=catch_target or "target object",
            place_target=place_target or "target location",
            manipulation_token=self.manipulation_token,
            pred_action_token=self.pred_action_token,
            subtask_start_token=self.subtask_start_token,
            subtask_end_token=self.subtask_end_token,
        )
        return prompt, subtask, catch_target, place_target

    def _predict_action(self, images: list[Any], prompt: str, route_prefix: str,
                        observation: dict[str, Any]) -> dict[str, Any]:
        return self.model.predict_action(examples=[{"image": images, "lang": prompt}])

    @torch.inference_mode()
    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        prepared = self.request_orchestrator.prepare(request)
        task = prepared.task
        images, history_count = prepared.images, prepared.history_count
        prompt = prepared.prompt
        input_subtask, catch_target, place_target = (
            prepared.input_subtask, prepared.catch_target, prepared.place_target
        )
        inputs = self.model.qwen_vl_interface.build_qwenvl_inputs(images=[images], instructions=[prompt])
        route, route_probs = self._classify_route(inputs)
        route_info: dict[str, Any] = {
            "route": route,
            "route_token": self.pred_action_token if route == "action" else self.manipulation_token,
            "route_confidence": route_probs[route],
            "route_action_prob": route_probs["action"],
            "route_manipulation_prob": route_probs["manipulation"],
            "input_subtask_text": input_subtask,
        }
        response: dict[str, Any] = {
            "protocol": self.protocol,
            "request_id": prepared.request_id,
            "route": route_info,
            "action": None,
            "source": {"history_count": history_count, "image_count": len(images),
                       "image_size": list(self.image_size), "catch_target": catch_target,
                       "place_target": place_target, "operation": str(task.get("operation", "grasp"))},
        }
        if route == "manipulation":
            response["action_skipped"] = True
            response["action_skip_reason"] = "router_predicted_manipulation"
            return response

        subtask = self._generate_subtask(inputs)
        route_info["subtask_text"] = subtask
        route_info["action_route_solution"] = (
            f"{self.pred_action_token}{self.subtask_start_token}{subtask}{self.subtask_end_token}"
        )
        output = self._predict_action(images, prompt, route_info["action_route_solution"], prepared.observation)
        normalized = np.asarray(output["normalized_actions"][0], dtype=np.float32)
        if normalized.shape != (self.action_horizon, self.action_dim):
            raise ValueError(f"OFT returned {normalized.shape}, expected {(self.action_horizon, self.action_dim)}")
        actions = unnormalize_actions(normalized, self.action_stats)
        response["action"] = {
            "frame": "ego", "horizon": actions, "first": actions[0],
            "normalized": False, "use_delta_action": False,
        }
        response["action_skipped"] = False
        return response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server_yaml", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--route_max_new_tokens", type=int, default=96)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    server_cfg, cfg, checkpoint, norm_stats_path = load_server_config(args.server_yaml)
    action_dim = int(cfg.framework.action_model.action_dim)
    stats = load_norm_stats(norm_stats_path, action_dim)
    base_vlm = Path(str(cfg.framework.qwenvl.base_vlm))
    if not base_vlm.is_dir():
        raise FileNotFoundError(base_vlm)
    if args.preflight:
        print(json.dumps({"checkpoint": str(checkpoint), "base_vlm": str(base_vlm),
                          "norm_stats": str(norm_stats_path),
                          "attn_implementation": str(cfg.framework.qwenvl.attn_implementation),
                          "rgb_frame_identity": list(resolve_rgb_frame_contract(cfg).identities),
                          "history_steps": int(cfg.datasets.router_data.history_steps),
                          "action_shape": [int(cfg.datasets.router_data.action_horizon), action_dim]}))
        return

    ensure_accelerate_state()
    model = build_framework(cfg=cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(args.device).eval()
    policy = QwenOFTPolicy(model, cfg, stats, args.device, args.route_max_new_tokens)
    policy.checkpoint_path = str(checkpoint)
    LOGGER.info("Loaded QwenOFT checkpoint=%s RGB=%s", checkpoint, policy.rgb_frame_contract.identities)
    QwenFastWebSocketServer(policy, args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
