"""Client-side RGB frame selection for a model's ordered wire contract."""

from __future__ import annotations

from typing import Any


def parse_rgb_frame_plan(raw: Any) -> dict[str, Any]:
    """Validate and normalize an ordered, YAML-configured RGB frame plan."""
    if not isinstance(raw, dict):
        raise ValueError("qwenfast_image_input.orchestration must be a mapping")
    identities = raw.get("rgb_frame_identity")
    if not isinstance(identities, list) or not identities or any(
        not isinstance(identity, str) or not identity.strip() for identity in identities
    ):
        raise ValueError("orchestration.rgb_frame_identity must be a nonempty list of names")
    num_frames = raw.get("num_frames")
    if (
        isinstance(num_frames, bool) or not isinstance(num_frames, int)
        or num_frames != len(identities) or len(set(identities)) != len(identities)
    ):
        raise ValueError("orchestration.num_frames must match unique rgb_frame_identity entries")
    sources = raw.get("frames")
    if not isinstance(sources, dict) or set(sources) != set(identities):
        raise ValueError("orchestration.frames must define exactly one source for each identity")

    frames: dict[str, dict[str, Any]] = {}
    max_steps_ago = 0
    max_task_steps_ago = 0
    max_keyframe_rank = 0
    for identity in identities:
        spec = sources[identity]
        if not isinstance(spec, dict):
            raise ValueError(f"Frame source for {identity!r} must be a mapping")
        source = spec.get("source")
        if not isinstance(source, str):
            raise ValueError(f"Frame source for {identity!r} must be a string")
        if source in {"current", "segment_start", "task_start"}:
            allowed = {"source"}
        elif source == "steps_ago":
            allowed = {"source", "steps", "scope"} if "scope" in spec else {"source", "steps"}
            steps = spec.get("steps")
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                raise ValueError(f"{identity}.steps must be a positive action step count")
            scope = spec.get("scope", "segment")
            if scope == "segment":
                max_steps_ago = max(max_steps_ago, steps)
            elif scope == "task":
                max_task_steps_ago = max(max_task_steps_ago, steps)
            else:
                raise ValueError(f"{identity}.scope must be segment or task")
        elif source == "keyframe":
            allowed = {"source", "rank"}
            rank = spec.get("rank")
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
                raise ValueError(f"{identity}.rank must be positive, oldest to newest")
            max_keyframe_rank = max(max_keyframe_rank, rank)
        else:
            raise ValueError(f"Unsupported RGB frame source for {identity!r}: {source!r}")
        if set(spec) != allowed:
            raise ValueError(f"Unexpected or missing frame source keys for {identity!r}: {spec!r}")
        frames[identity] = dict(spec)
    return {
        "num_frames": len(identities),
        "rgb_frame_identity": identities[:],
        "frames": frames,
        "max_steps_ago": max_steps_ago,
        "max_task_steps_ago": max_task_steps_ago,
        "max_keyframe_rank": max_keyframe_rank,
    }


def select_rgb_frames(
    plan: dict[str, Any], current: Any, segment_start: Any,
    step_frames: list[Any], keyframes: list[Any],
    task_start: Any, task_step_frames: list[Any],
) -> list[Any]:
    """Return independent image copies in the declared wire order."""
    count = plan["max_keyframe_rank"]
    selected_keyframes = keyframes[-count:] if count else []
    if count and len(selected_keyframes) < count:
        fallback = selected_keyframes[0] if selected_keyframes else current
        selected_keyframes = [fallback] * (count - len(selected_keyframes)) + selected_keyframes
    result = []
    for identity in plan["rgb_frame_identity"]:
        spec = plan["frames"][identity]
        source = spec["source"]
        if source == "current":
            frame = current
        elif source == "segment_start":
            frame = segment_start
        elif source == "task_start":
            frame = task_start
        elif source == "steps_ago":
            steps = spec["steps"]
            if spec.get("scope", "segment") == "task":
                frame = task_step_frames[-steps - 1] if len(task_step_frames) > steps else task_start
            else:
                frame = step_frames[-steps - 1] if len(step_frames) > steps else segment_start
        else:
            frame = selected_keyframes[spec["rank"] - 1]
        result.append(frame.copy())
    return result
