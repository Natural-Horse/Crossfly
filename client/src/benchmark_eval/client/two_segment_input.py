"""Helpers matching the two-segment QwenOFT training-data contract."""

from __future__ import annotations

import json
import re


PICK_RE = re.compile(r"\b(?:pick|pickup|grasp|grab)\b", re.IGNORECASE)


def split_two_segment_instruction(instruction: str) -> tuple[str, str]:
    """Split an instruction exactly like the QwenOFT sidecar generator."""
    pieces = [
        piece.strip()
        for piece in re.findall(r"[^.!?]+[.!?]?", str(instruction))
        if piece.strip()
    ]
    pick_index = next(
        (index for index, piece in enumerate(pieces) if PICK_RE.search(piece)),
        None,
    )
    if pick_index is None or pick_index + 1 >= len(pieces):
        raise ValueError(
            f"Cannot split instruction after pickup clause: {instruction!r}"
        )
    before = " ".join(pieces[: pick_index + 1]).strip()
    after = " ".join(pieces[pick_index + 1 :]).strip()
    after = re.sub(r"^then\s+", "", after, flags=re.IGNORECASE)
    if after:
        after = after[0].upper() + after[1:]
    return before, after


def build_two_segment_language(instruction: str, x500_state: bool) -> str:
    """Build the compact JSON language string used during QwenOFT training."""
    return json.dumps(
        {
            "instruction": str(instruction),
            "x500_state": bool(x500_state),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
