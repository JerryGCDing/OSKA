"""Stage 1: resolve a scene down to the instances the loop will work, one at a time.

Runs once, before the loop, and hands over a handle per creature. The handle is deliberately
thin -- an id, a box, and enough words to tell this creature from whatever else shares its
box. It carries no species name: the loop is meant to reason from the visible body, and a
category name is what a pose template gets retrieved by.

Stance is *not* here either. Reading the pose belongs to stage 2, inside the loop, where the
layout is decided from it.

Ordering, the cap and the bounds are enforced here rather than trusted to the model. The
prompt asks for largest-first and at most N, but a rule that decides which creatures get
worked on should not depend on the model having followed an instruction.
"""

from dataclasses import dataclass
from pathlib import Path
from string import Template

import yaml

from .backends import Conversation
from .frames import FrameRegistry
from .tools import DETECT_SPEC, PROMPTS

#: A bound on damage, not a selection rule: it stops a crowded photograph launching a run per
#: body.
MAX_INSTANCES = 5


@dataclass(frozen=True)
class Instance:
    """What the loop is given before it starts."""

    instance_id: str
    bbox: tuple                 # (x0, y0, x1, y1) in original-image pixels
    description: str            # tells this creature from others inside the same box

    def as_dict(self):
        return {"instance_id": self.instance_id, "bbox": list(self.bbox),
                "description": self.description}


def load_detect_spec(path=None):
    return yaml.safe_load(Path(path or PROMPTS / DETECT_SPEC).read_text())


def instances_from(payload, image_size, stem, max_instances=MAX_INSTANCES):
    """Turn a `report_instances` payload into handles: clamped, ordered, capped, identified."""
    width, height = image_size
    raw = (payload or {}).get("instances") or []

    boxed = []
    for item in raw:
        box = item.get("bbox") or {}
        try:
            x0, y0, x1, y1 = (float(box[k]) for k in ("x0", "y0", "x1", "y1"))
        except (KeyError, TypeError, ValueError):
            continue
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        # A detection box is an estimate of a region, so clamping it to the frame loses
        # nothing -- unlike a keypoint, where being outside the image is a real error. The
        # unclamped values stay in the log.
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(width), x1), min(float(height), y1)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        boxed.append(((x0, y0, x1, y1), (item.get("description") or "").strip()))

    boxed.sort(key=lambda b: (b[0][2] - b[0][0]) * (b[0][3] - b[0][1]), reverse=True)
    return [Instance(f"{stem}#{i}", bbox, desc)
            for i, (bbox, desc) in enumerate(boxed[:max_instances])]


def detect_instances(backend, image_path, max_instances=MAX_INSTANCES, log=None, spec=None):
    """One call. Returns the handles, largest first.

    Returning an empty list is a real answer -- an image with no qualifying creature -- and is
    left for the caller to deal with rather than raised as an error here.
    """
    spec = spec or load_detect_spec()
    image_path = Path(image_path)
    # A registry of one: the image has to arrive announced as `f0`, because that is the frame
    # the model names coordinates in, and the loop will build its own registry per instance.
    reg = FrameRegistry.from_path(image_path, log=log)
    size = (reg.root().frame.width, reg.root().frame.height)

    user = Template(spec["user"]).safe_substitute(
        width=size[0], height=size[1], max_instances=max_instances)
    if "${" in user:
        raise ValueError("unfilled placeholder in the detection prompt")

    conv = Conversation(backend, system=spec["system"])
    conv.add_user(user, views=[reg.root()])

    reply = backend.send(conv, spec)
    if log is not None:
        log.append("model_turn", stage="detect", usage=reply.usage, text=reply.text,
                   reasoning=reply.reasoning, context=conv.take_unsent(),
                   tool_calls=[{"name": c.name, "args": c.args} for c in reply.tool_calls])

    call = next((c for c in reply.tool_calls if c.name == "report_instances"), None)
    if call is None:
        raise ValueError(f"detection returned no report_instances call: {reply.text[:200]!r}")

    instances = instances_from(call.args, size, image_path.stem, max_instances)
    if log is not None:
        log.tool_call("report_instances", call.args)
        log.append("model_turn", stage="detect_resolved",
                   instances=[i.as_dict() for i in instances], usage={}, text="",
                   tool_calls=[])
    return instances
