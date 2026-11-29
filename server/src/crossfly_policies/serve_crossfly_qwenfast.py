#!/usr/bin/env python3
"""Dedicated WebSocket server for the CrossFly QwenFast deal router."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import StoppingCriteria, StoppingCriteriaList

import websockets
import websockets.frames

try:
    import websockets.asyncio.server as websocket_server
except ImportError:  # websockets < 13
    websocket_server = None

try:
    import msgpack
    import msgpack_numpy

    msgpack_numpy.patch()
except ImportError as exc:  # pragma: no cover - checked at server startup.
    raise RuntimeError("msgpack and msgpack_numpy are required") from exc

from crossfly_policies.crossfly_rgb_orchestration import RgbFrameOrchestrator, cfg_get, resolve_rgb_frame_contract
from crossfly_policies.crossfly_request_orchestration import CrossFlyRequestOrchestrator, normalize_keys
from crossfly_policies.router_server import (
    FastActionDecoder,
    ensure_accelerate_state,
    load_action_norm_stats,
    load_model,
    resolve_checkpoint_path,
    unnormalize_actions,
)


PROTOCOL = "qwenfast_deal_router_v1"
LOGGER = logging.getLogger("crossfly_qwenfast_server")
TASK_PATTERN = re.compile(r"(.*?)\s*Catch:\s*(.*?)\.\s*(?:Place|Put):\s*(.*)$", re.IGNORECASE)


def parse_task(instruction: str) -> tuple[str, str, str]:
    match = TASK_PATTERN.search(instruction)
    if match:
        return match.group(1).strip(), match.group(2).strip(), match.group(3).strip()
    return instruction.strip(), "", ""


class SubtaskEndStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_ids: list[int]) -> None:
        self.stop_ids = [int(item) for item in stop_ids]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if not self.stop_ids:
            return False
        for row in input_ids:
            row_ids = row.detach().cpu().tolist()
            if len(row_ids) < len(self.stop_ids) or row_ids[-len(self.stop_ids) :] != self.stop_ids:
                return False
        return True


class QwenFastPolicy:
    protocol = PROTOCOL

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: Any,
        *,
        action_stats: dict[str, np.ndarray] | None,
        action_decoder: FastActionDecoder,
        device: str,
        route_max_new_tokens: int,
        max_history_frames: int,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.router_cfg = cfg.datasets.router_data
        self.action_decoder = action_decoder
        self.action_stats = action_stats
        self.device = device
        self.route_max_new_tokens = int(route_max_new_tokens)
        self.max_history_frames = int(max_history_frames)
        self.image_mode = str(cfg.datasets.router_data.get("image_mode", "keyframe"))
        self.rgb_frame_contract = resolve_rgb_frame_contract(cfg)
        self.history_steps = int(cfg.datasets.router_data.get("history_steps", 20))
        self.action_horizon = int(cfg.datasets.router_data.action_horizon)
        self.action_dim = int(cfg.framework.action_model.action_dim)
        self.image_size = tuple(int(item) for item in cfg.datasets.router_data.image_size)
        self.rgb_orchestrator = RgbFrameOrchestrator(cfg, self.image_size)
        self.pred_action_token = str(cfg.datasets.router_data.pred_action_token)
        self.manipulation_token = str(cfg.datasets.router_data.manipulation_token)
        self.subtask_start_token = str(cfg.datasets.router_data.subtask_start_token)
        self.subtask_end_token = str(cfg.datasets.router_data.subtask_end_token)
        self.action_route_format = str(cfg.datasets.router_data.action_route_format)
        if self.action_route_format != "route_subtask":
            raise ValueError(f"Expected route_subtask training config, got {self.action_route_format!r}")
        if self.action_horizon != 36 or self.action_dim != 6:
            LOGGER.warning("Configured QwenFast action shape is [%d,%d]", self.action_horizon, self.action_dim)

        tokenizer = model.qwen_vl_interface.processor.tokenizer
        self.route_token_ids = {}
        for route, token in (("action", self.pred_action_token), ("manipulation", self.manipulation_token)):
            ids = tokenizer(token, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError(f"Router token {token!r} must be one token, got {ids}")
            self.route_token_ids[route] = int(ids[0])
        self.subtask_end_ids = tokenizer(self.subtask_end_token, add_special_tokens=False).input_ids
        if not self.subtask_end_ids:
            raise ValueError(f"Could not tokenize subtask end token {self.subtask_end_token!r}")

        template = cfg_get(
            self.router_cfg,
            "router_prompt_template_fast_token_ce_grasp",
            cfg_get(self.router_cfg, "router_prompt_template_grasp"),
        )
        if template is None:
            raise ValueError("Missing router prompt template")
        self.prompt_template = str(template)
        self.request_orchestrator = CrossFlyRequestOrchestrator(
            self.rgb_orchestrator, self.protocol, self._prompt
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "model": str(self.cfg.framework.qwenvl.base_vlm),
            "rgb_frames": {"num_frames":self.rgb_frame_contract.num_frames,
                "rgb_frame_identity":list(self.rgb_frame_contract.identities),
                "history_steps":self.history_steps},
            "checkpoint": getattr(self, "checkpoint_path", None),
            "router": {
                "action_route_format": self.action_route_format,
                "action_token": self.pred_action_token,
                "manipulation_token": self.manipulation_token,
                "subtask_start_token": self.subtask_start_token,
                "subtask_end_token": self.subtask_end_token,
            },
            "action": {
                "horizon": self.action_horizon,
                "dim": self.action_dim,
                "frame": "ego_delta",
                "normalized": False,
                "use_delta_action": False,
            },
            "history": {
                "max_history_frames": self.max_history_frames,
                "max_total_images": self.rgb_frame_contract.num_frames,
                "order": list(self.rgb_frame_contract.identities),
                "image_mode": self.image_mode,
                "history_steps": self.history_steps if self.image_mode == "segment_start_history" else None,
            },
            "rgb_frames": self.rgb_frame_contract.metadata(),
            "image_size": list(self.image_size),
            "fast_action": self.action_decoder.metadata(),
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
        subtask = str(task.get("subtask", task.get("subtask_text", ""))).strip()
        template_key = (
            "router_prompt_template_fast_token_ce_put"
            if gripper_state == "true" else "router_prompt_template_fast_token_ce_grasp"
        )
        template = str(cfg_get(self.router_cfg, template_key, self.prompt_template))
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

    def _images(self, obs: dict[str, Any]) -> tuple[list[Any], int]:
        return self.rgb_orchestrator.images(obs)

    @staticmethod
    def _append_tokens(inputs: dict[str, torch.Tensor], token_ids: list[int]) -> dict[str, torch.Tensor]:
        forced = {key: value for key, value in inputs.items() if key != "labels"}
        ids = forced["input_ids"]
        suffix = torch.as_tensor(token_ids, device=ids.device, dtype=ids.dtype)[None, :]
        forced["input_ids"] = torch.cat((ids, suffix.expand(ids.shape[0], -1)), dim=1)
        if "attention_mask" in forced:
            mask = forced["attention_mask"]
            forced["attention_mask"] = torch.cat((mask, torch.ones_like(suffix).expand(mask.shape[0], -1)), dim=1)
        return forced

    @torch.inference_mode()
    def _classify_route(self, inputs: dict[str, torch.Tensor]) -> tuple[str, dict[str, float]]:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            output = self.model.qwen_vl_interface(
                **inputs,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        logits = output.logits[:, -1, :]
        route_ids = torch.as_tensor(
            [self.route_token_ids["action"], self.route_token_ids["manipulation"]],
            device=logits.device,
            dtype=torch.long,
        )
        probs = torch.softmax(logits.index_select(-1, route_ids).float(), dim=-1)[0]
        action_prob = float(probs[0].item())
        manipulation_prob = float(probs[1].item())
        route = "action" if action_prob >= manipulation_prob else "manipulation"
        return route, {"action": action_prob, "manipulation": manipulation_prob}

    @torch.inference_mode()
    def _generate_subtask(self, inputs: dict[str, torch.Tensor]) -> str:
        forced = self._append_tokens(inputs, [self.route_token_ids["action"]])
        generated = self.model.qwen_vl_interface.generate(
            **forced,
            max_new_tokens=self.route_max_new_tokens,
            do_sample=False,
            stopping_criteria=StoppingCriteriaList([SubtaskEndStoppingCriteria(self.subtask_end_ids)]),
        )
        sequences = generated.sequences if hasattr(generated, "sequences") else generated
        prompt_len = int(inputs["input_ids"].shape[1])
        text = self.model.qwen_vl_interface.processor.batch_decode(
            sequences[:, prompt_len:],
            skip_special_tokens=False,
        )[0]
        start = text.find(self.subtask_start_token)
        end = text.find(self.subtask_end_token, start + len(self.subtask_start_token)) if start >= 0 else -1
        if start < 0 or end < 0:
            raise RuntimeError(f"QwenFast action route did not produce a complete subtask: {text!r}")
        subtask = text[start + len(self.subtask_start_token) : end].strip()
        if not subtask:
            raise RuntimeError(f"QwenFast action route produced an empty subtask: {text!r}")
        return subtask

    @torch.inference_mode()
    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        prepared = self.request_orchestrator.prepare(request)
        request_id = prepared.request_id
        task = prepared.task
        images, history_count = prepared.images, prepared.history_count
        prompt = prepared.prompt
        input_subtask, catch_target, place_target = (
            prepared.input_subtask, prepared.catch_target, prepared.place_target
        )
        qwen = self.model.qwen_vl_interface
        inputs = qwen.build_qwenvl_inputs(images=[images], instructions=[prompt])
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
            "request_id": request_id,
            "route": route_info,
            "action": None,
            "source": {
                "history_count": history_count,
                "image_count": len(images),
                "image_size": list(self.image_size),
                "catch_target": catch_target,
                "place_target": place_target,
                "operation": str(task.get("operation", "grasp")),
            },
        }
        if route == "manipulation":
            response["action_skipped"] = True
            response["action_skip_reason"] = "router_predicted_manipulation"
            return response

        subtask = self._generate_subtask(inputs)
        route_prefix = (
            f"{self.pred_action_token}{self.subtask_start_token}"
            f"{subtask}{self.subtask_end_token}"
        )
        route_info["subtask_text"] = subtask
        route_info["action_route_solution"] = route_prefix
        action_output = self.action_decoder.predict(
            examples=[{"image": images, "lang": prompt}],
            route_prefix=route_prefix,
            debug_context={"request_id": request_id, "route": route_info},
        )
        normalized = np.asarray(action_output["normalized_actions"][0], dtype=np.float32)
        if normalized.shape != (self.action_horizon, self.action_dim):
            raise ValueError(
                f"FAST decoder returned {normalized.shape}, expected {(self.action_horizon, self.action_dim)}"
            )
        actions = normalized
        unnormalized = False
        if self.action_stats is not None:
            actions = unnormalize_actions(normalized, self.action_stats)
            unnormalized = True
        response["action"] = {
            "frame": "ego_delta",
            "horizon": actions.astype(np.float32),
            "first": actions[0].astype(np.float32),
            "normalized": not unnormalized,
            "use_delta_action": False,
            "fast_token_ids": np.asarray(action_output["fast_token_ids"][0], dtype=np.int32),
            "fast_decode_attempt": int(action_output.get("attempt", 1)),
        }
        response["action_skipped"] = False
        return response


class QwenFastWebSocketServer:
    def __init__(self, policy: QwenFastPolicy, host: str, port: int) -> None:
        self.policy = policy
        self.host = host
        self.port = int(port)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        kwargs = {"compression": None, "max_size": None, "ping_interval": None, "ping_timeout": None}
        if websocket_server is not None:
            async with websocket_server.serve(self.handler, self.host, self.port, **kwargs) as server:
                LOGGER.info("QwenFast server listening on ws://%s:%d", self.host, self.port)
                await server.serve_forever()
        else:
            async with websockets.serve(self.handler, self.host, self.port, **kwargs):
                LOGGER.info("QwenFast server listening on ws://%s:%d", self.host, self.port)
                await asyncio.Future()

    async def handler(self, websocket: Any, path: str | None = None) -> None:
        await websocket.send(msgpack.packb(self.policy.metadata, use_bin_type=True))
        while True:
            request = None
            try:
                request = msgpack.unpackb(await websocket.recv(), raw=False)
                if not isinstance(request, dict):
                    raise ValueError(f"Request must be a dictionary, got {type(request).__name__}")
                started = time.perf_counter()
                response = self.policy.infer(normalize_keys(request))
                response["server_timing"] = {"infer_ms": (time.perf_counter() - started) * 1000.0}
                await websocket.send(msgpack.packb(response, use_bin_type=True))
            except websockets.ConnectionClosed:
                return
            except Exception as exc:
                LOGGER.exception("QwenFast inference request failed")
                await websocket.send(
                    msgpack.packb(
                        {
                            "protocol": self.policy.metadata["protocol"],
                            "request_id": request.get("request_id") if isinstance(request, dict) else None,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        },
                        use_bin_type=True,
                    )
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the CrossFly QwenFast deal router over WebSocket.")
    parser.add_argument("--config_yaml", required=True)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint file or run/checkpoints directory")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8110)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--route_max_new_tokens", type=int, default=96)
    parser.add_argument("--fast_max_new_tokens", type=int, default=512)
    parser.add_argument("--fast_decode_attempts", type=int, default=2)
    parser.add_argument("--fast_debug_dir", default=None)
    parser.add_argument("--log_level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    parser.add_argument("--preflight", action="store_true", help="Validate config and checkpoint without loading the model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = OmegaConf.load(args.config_yaml)
    router_cfg = cfg.datasets.router_data
    image_mode = str(router_cfg.get("image_mode", "keyframe"))
    max_history = int(router_cfg.get("max_history_keyframes", 0))
    if image_mode == "segment_start_history":
        if int(router_cfg.history_steps) < 1:
            raise ValueError("history_steps must be positive")
    elif image_mode == "keyframe":
        if max_history and not bool(router_cfg.include_history_keyframes):
            raise ValueError("Keyframe history images are configured but disabled")
    elif image_mode == "segment_start":
        pass
    else:
        if router_cfg.get("rgb_frame_identity") is None:
            raise ValueError(f"Unsupported QwenFast image_mode without rgb_frame_identity: {image_mode}")
    resolve_rgb_frame_contract(cfg)

    checkpoint = resolve_checkpoint_path(args.checkpoint)
    if args.preflight:
        stats = load_action_norm_stats(router_cfg)
        print(json.dumps({
            "checkpoint": str(checkpoint),
            "framework": str(cfg.framework.name),
            "rgb_frame_identity": list(resolve_rgb_frame_contract(cfg).identities),
            "history_steps": int(router_cfg.get("history_steps", 0)),
            "action_shape": [int(router_cfg.action_horizon), int(cfg.framework.action_model.action_dim)],
            "action_stats_available": stats is not None,
        }))
        return
    ensure_accelerate_state()
    model = load_model(cfg, checkpoint, args.device, checkpoint_modules="qwen_vl_interface")
    action_stats = load_action_norm_stats(router_cfg)
    action_decoder = FastActionDecoder(
        model,
        cfg,
        pred_action_token=str(router_cfg.pred_action_token),
        tokenizer_path=str(cfg.framework.action_tokenizer.path),
        token_prefix=str(cfg.framework.action_tokenizer.token_prefix),
        token_count=int(cfg.framework.action_tokenizer.token_count),
        action_horizon=int(router_cfg.action_horizon),
        action_dim=int(cfg.framework.action_model.action_dim),
        max_new_tokens=args.fast_max_new_tokens,
        decode_attempts=args.fast_decode_attempts,
        retry_do_sample=True,
        retry_temperature=0.7,
        retry_top_p=0.95,
        debug_dir=args.fast_debug_dir,
    )
    policy = QwenFastPolicy(
        model,
        cfg,
        action_stats=action_stats,
        action_decoder=action_decoder,
        device=args.device,
        route_max_new_tokens=args.route_max_new_tokens,
        max_history_frames=max_history,
    )
    policy.checkpoint_path = str(checkpoint)
    LOGGER.info(
        "Loaded QwenFast checkpoint=%s action_shape=[%d,%d] max_history=%d image_size=%s",
        checkpoint,
        policy.action_horizon,
        policy.action_dim,
        policy.max_history_frames,
        policy.image_size,
    )
    QwenFastWebSocketServer(policy, args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
