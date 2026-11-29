"""Pure helpers for the native OpenPI U2Bench WebSocket contract."""

from __future__ import annotations

import json
from typing import Any

import msgpack
import numpy as np

try:
    from msgpack import _cmsgpack as _native_msgpack
except ImportError:  # pragma: no cover - sceneusd uses the C extension.
    _native_msgpack = None


def _pack_numpy(value: Any) -> Any:
    """Encode NumPy values exactly like openpi_client.msgpack_numpy."""
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def _unpack_numpy(value: dict[Any, Any]) -> Any:
    """Decode the NumPy extension objects used by the OpenPI client."""
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=value[b"shape"],
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def pack_openpi_message(value: Any) -> bytes:
    """Serialize an OpenPI WebSocket message with native NumPy support."""
    # centroid_policy_client imports msgpack_numpy, which globally replaces
    # msgpack.packb with a different ndarray schema.  Bypass that monkey patch
    # so the wire bytes match openpi_client.msgpack_numpy exactly.
    if _native_msgpack is not None:
        return _native_msgpack.Packer(default=_pack_numpy).pack(value)
    return msgpack.Packer(default=_pack_numpy).pack(value)


def unpack_openpi_message(value: bytes | bytearray) -> Any:
    """Deserialize an OpenPI WebSocket message with native NumPy support."""
    if _native_msgpack is not None:
        return _native_msgpack.unpackb(value, object_hook=_unpack_numpy)
    return msgpack.unpackb(value, object_hook=_unpack_numpy)


def build_openpi_observation(
    *,
    initial_image: np.ndarray,
    current_image: np.ndarray,
    state: np.ndarray,
    instruction: str,
    x500_state: bool,
) -> dict[str, Any]:
    return {
        "image_initial": np.asarray(initial_image, dtype=np.uint8),
        "image_current": np.asarray(current_image, dtype=np.uint8),
        "state": np.asarray(state, dtype=np.float32).reshape(-1)[:6],
        "prompt": json.dumps(
            {
                "instruction": str(instruction),
                "x500_state": bool(x500_state),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }


def parse_openpi_action_chunk(
    response: dict[str, Any], gate_threshold: float
) -> tuple[np.ndarray, float, int | None]:
    """Parse one OpenPI chunk and locate its first manipulation-gate frame."""
    actions = np.asarray(response.get("actions"), dtype=np.float32)
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] < 7:
        raise ValueError(f"OpenPI actions must have shape [horizon, >=7], got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise ValueError("OpenPI actions contain non-finite values")
    gate = float(np.max(actions[:, 6]))
    gate_indices = np.flatnonzero(actions[:, 6] >= gate_threshold)
    first_gate_index = int(gate_indices[0]) if gate_indices.size else None
    return actions[:, :6], gate, first_gate_index


def parse_openpi_actions(response: dict[str, Any], gate_threshold: float) -> tuple[np.ndarray, float, bool]:
    """Backward-compatible parser returning whether a chunk contains a gate."""
    horizon, gate, first_gate_index = parse_openpi_action_chunk(response, gate_threshold)
    return horizon, gate, first_gate_index is not None
