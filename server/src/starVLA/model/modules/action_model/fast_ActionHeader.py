# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""Fast Action Tokenizer Adapter
"this file is adapted from https://huggingface.co/physical-intelligence/fast"

Overview:
    This module encapsulates a lightweight "action → language model-readable sequence" converter (Fast_Action_Tokenizer).
    Its core objective is to convert continuous/discrete raw robot actions (raw_actions) into
    pseudo-natural language token strings like <robot_action_12><robot_action_3><robot_action_87> ...
    This facilitates direct integration into multimodal large models (VLM/LLM) dialogue templates,
    leveraging their language modeling capabilities for action prediction.
"""

import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch.nn as nn
from transformers import AutoProcessor, PreTrainedTokenizerFast


def _format_action_token(prefix: str, token_id: int) -> str:
    if prefix.endswith("{i}"):
        return prefix.format(i=int(token_id))
    return f"{prefix}{int(token_id)}>"


def _load_local_fast_processor(path: str):
    path_obj = Path(path)
    processor_py = path_obj / "processing_action_tokenizer.py"
    tokenizer_json = path_obj / "tokenizer.json"
    if not tokenizer_json.exists():
        tokenizer_json = path_obj / "bpe_tokenizer" / "tokenizer.json"
    processor_config = path_obj / "processor_config.json"
    if not processor_py.exists() or not tokenizer_json.exists():
        raise FileNotFoundError(
            f"Local FAST tokenizer path `{path}` must contain processing_action_tokenizer.py and tokenizer.json"
        )

    spec = importlib.util.spec_from_file_location("starvla_local_fast_processor", processor_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import local FAST processor from `{processor_py}`")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        clean_up_tokenization_spaces=False,
    )

    config: dict[str, Any] = {}
    if processor_config.exists():
        with open(processor_config, "r", encoding="utf-8") as f:
            config = json.load(f)

    return module.UniversalActionProcessor(
        tokenizer,
        scale=config.get("scale", 10),
        vocab_size=config.get("vocab_size", 2048),
        min_token=config.get("min_token", 0),
        action_dim=config.get("action_dim", None),
        time_horizon=config.get("time_horizon", None),
    )


def load_fast_action_processor(tokenizer_path: str):
    if os.path.isdir(tokenizer_path):
        return _load_local_fast_processor(tokenizer_path)
    try:
        return AutoProcessor.from_pretrained(tokenizer_path, trust_remote_code=True)
    except Exception:
        raise


class FastActionTokenFormatter:
    """Format FAST processor ids as Qwen action special-token strings."""

    def __init__(
        self,
        tokenizer_path: str = "physical-intelligence/fast",
        *,
        token_prefix: str = "<robot_action_",
        token_count: int = 2048,
    ) -> None:
        self.processor = load_fast_action_processor(tokenizer_path)
        self.token_prefix = str(token_prefix)
        self.token_count = int(token_count)









class Fast_Action_Tokenizer(nn.Module):
    """One MLP ResNet block with a residual connection."""
    def __init__(self, fast_tokenizer_name="playground/Pretrained_models/fast"):
        super().__init__()
        self.fast_tokenizer = load_fast_action_processor(fast_tokenizer_name)



    
    def decoder_action(self, generated_ids):
        # api https://huggingface.co/physical-intelligence/fast
        # return: (batch_size, chunck, dim)
        pred_actions = self.fast_tokenizer.decode([generated_ids - self._ACTION_TOKEN_MIN])
        return pred_actions
    




def get_action_model(config=None):
    """
    Factory: build ActionModel from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).
    Returns:
        ActionModel: Initialized diffusion action head.
    """
    tokenizer_path = "physical-intelligence/fast"
    if config is not None:
        tokenizer_cfg = getattr(config.framework, "action_tokenizer", None)
        if tokenizer_cfg is not None:
            tokenizer_path = str(tokenizer_cfg.get("path", tokenizer_path))
    action_model = Fast_Action_Tokenizer(fast_tokenizer_name=tokenizer_path)

    return action_model







