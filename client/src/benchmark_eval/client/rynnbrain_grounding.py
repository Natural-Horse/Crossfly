"""RynnBrain 3D box parsing and camera-optical to world conversion."""
import base64
import io
import json
import math
import re
import urllib.request

import numpy as np
from PIL import Image


def parse_box(text):
    matches = re.findall(r"<3D Grounding>\s*(.*?)\s*</3D Grounding>", text, re.DOTALL)
    if len(matches) != 1:
        raise ValueError("grounding must return exactly one 3D box")
    values = [float(value.strip()) for value in matches[0].split(",")]
    if len(values) != 9 or not all(math.isfinite(v) for v in values):
        raise ValueError("grounding box must contain nine finite numbers")
    if values[2] <= 0 or any(v <= 0 for v in values[3:6]):
        raise ValueError("grounding box must be in front of camera with positive dimensions")
    return values


def optical_to_world(point, translation, quaternion):
    p = np.asarray(point, dtype=float)
    t = np.asarray(translation, dtype=float)
    q = np.asarray(quaternion, dtype=float)
    if p.shape != (3,) or t.shape != (3,) or q.shape != (4,) or not all(np.isfinite(x).all() for x in (p, t, q)):
        raise ValueError("invalid camera transform")
    norm = np.linalg.norm(q)
    if abs(norm - 1) > 1e-3:
        raise ValueError("camera quaternion must be normalized")
    x, y, z, w = q / norm
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return (r @ p + t).tolist()


def infer(url, image, intrinsics, target, timeout):
    image_file = io.BytesIO()
    Image.fromarray(image).save(image_file, format="PNG")
    request = {"image_png_base64": base64.b64encode(image_file.getvalue()).decode("ascii"),
               "intrinsics": list(intrinsics), "target": target}
    body = json.dumps(request, allow_nan=False).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    return result["text"], parse_box(result["text"])
