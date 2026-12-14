"""The animal frame: anterior, dorsal, left in world coordinates, and everything said in it.

No bpy, no model. Two sources, each supplying what the other cannot:

* **Axes from the reconstruction.** SAM 3D's native object frame is canonical -- length along
  Y, height along Z, width along X -- so the native axes rotated by the predicted pose are
  the animal's length, height and width directions in world, with no model involved.
* **Signs from the plan.** Which end of the length axis is the head, and which way along the
  height axis is dorsal, are exactly what the native frame does not fix (canonical training
  sets are inconsistent about facing), and exactly what the stance states. `plan_skeleton`
  gives three enums about the photograph -- the side the camera sees, where the body points
  in the image (the column, pelvis to skull), where the back points -- and the photograph's
  camera is the world's -Y, so
  each maps to a world direction and fixes a sign.

The curve skeleton's trunk direction is a check on the length axis, not a source: when it
disagrees by more than TRUNK_TOLERANCE the text frame is used alone and the disagreement is
recorded, so a reconstruction whose native frame is not canonical (a coiled snake) degrades to
the coarse frame rather than to a mirrored one.

Everything the model says about direction is said in this frame: a `side` is one of the six
axis directions, a frame carries a side label, and a camera direction is reported as a side
plus an elevation. World XYZ never reaches the model.
"""

import numpy as np

SIDES = ("dorsal", "ventral", "left", "right", "anterior", "posterior")
OPPOSITE = {"dorsal": "ventral", "ventral": "dorsal", "left": "right", "right": "left",
            "anterior": "posterior", "posterior": "anterior"}

#: Where a thing points in the photograph, as world directions. The photograph's camera is on
#: -Y looking +Y with +Z up and +X to the image's right (frame.py).
IMAGE_DIRECTIONS = {"image_left": (-1.0, 0.0, 0.0), "image_right": (1.0, 0.0, 0.0),
                    "image_up": (0.0, 0.0, 1.0), "image_down": (0.0, 0.0, -1.0),
                    "camera": (0.0, -1.0, 0.0), "away": (0.0, 1.0, 0.0)}
#: The world direction of the photograph's camera from the animal.
PHOTO_DIRECTION = np.array([0.0, -1.0, 0.0])

TRUNK_TOLERANCE = 25.0    # degrees


class BodyFrame:
    """anterior, dorsal, left as unit vectors in world, plus the words for directions."""

    def __init__(self, anterior, dorsal, source, note=""):
        a = np.asarray(anterior, float); a /= np.linalg.norm(a)
        d = np.asarray(dorsal, float); d -= a * (d @ a); d /= np.linalg.norm(d)
        self.anterior, self.dorsal = a, d
        # A body facing +Y with +Z up has its left at -X: left = dorsal x anterior, and
        # (anterior, left, dorsal) is the right-handed triad. The other order is the right.
        self.left = np.cross(d, a)
        self.source = source                    # "native+plan" or "plan"
        self.note = note

    # -- directions <-> words ---------------------------------------------------------------

    def axis(self, side):
        """The unit vector pointing out of the body toward `side`."""
        return {"anterior": self.anterior, "posterior": -self.anterior,
                "dorsal": self.dorsal, "ventral": -self.dorsal,
                "left": self.left, "right": -self.left}[side]

    def describe(self, direction):
        """A camera direction in words: nearest side, elevation toward dorsal, and the
        residual toward the nearest of the other two axes. Returns (side, text)."""
        v = np.asarray(direction, float); v = v / np.linalg.norm(v)
        dots = {s: float(v @ self.axis(s)) for s in SIDES}
        side = max(dots, key=dots.get)
        off = np.degrees(np.arccos(np.clip(dots[side], -1, 1)))
        text = f"{side} side" if off < 3 else None
        if text is None:
            # the two components off the main axis, named
            rest = {s: d for s, d in dots.items() if s not in (side, OPPOSITE[side])}
            parts = []
            for s in sorted(rest, key=lambda k: -rest[k])[:2]:
                ang = np.degrees(np.arcsin(np.clip(rest[s], -1, 1)))
                if ang > 3:
                    parts.append(f"{ang:.0f}° toward {s}")
            text = f"{side} side" + (", " + ", ".join(parts) if parts else "")
        return side, text

    def side_of(self, direction):
        return self.describe(direction)[0]

    def photo_label(self):
        """The photograph's side label and description, from its known camera direction."""
        return self.describe(PHOTO_DIRECTION)

    def as_dict(self):
        return {"anterior": self.anterior.tolist(), "dorsal": self.dorsal.tolist(),
                "left": self.left.tolist(), "source": self.source, "note": self.note}


def body_toward(frame_fields):
    """The plan's `body_toward`, the column's direction from the pelvis toward the skull in
    the picture."""
    return frame_fields.get("body_toward")


def from_plan(frame_fields):
    """The coarse frame from the plan's three enums alone: body_toward -> anterior,
    dorsal_toward -> dorsal. `camera_side` is checked against the two, not used as a source,
    because it is implied by them -- and refused when it contradicts them: a frame built from
    a misread `body_toward` rotates the six faces a quarter turn and leaves the mirror no
    girdle pair to work on."""
    a = np.array(IMAGE_DIRECTIONS[body_toward(frame_fields)], float)
    d = np.array(IMAGE_DIRECTIONS[frame_fields["dorsal_toward"]], float)
    if abs(a @ d) > 0.99:
        raise ValueError("body_toward and dorsal_toward name the same axis of the photograph; "
                         "the head and the back cannot both point that way")
    frame = BodyFrame(a, d, source="plan")
    implied = frame.photo_label()[0]
    said = frame_fields.get("camera_side")
    if said is not None and said != implied:
        raise ValueError(
            f"camera_side is {said!r}, but with the body toward {body_toward(frame_fields)} and "
            f"the back toward {frame_fields['dorsal_toward']} the camera sees the animal's "
            f"{implied} side. One of the three is wrong. body_toward is the column's direction, "
            f"pelvis to skull, not where the face looks: a seated animal looking at the camera "
            f"still has its body image_up.")
    return frame


def from_reconstruction(R, frame_fields, trunk_direction=None):
    """The frame from SAM 3D's native axes rotated by the pose `R` (frame.Reconstruction.R,
    applied as `V @ R`), with the signs from the plan's enums.

    Native length is Y, height is Z (see the module docstring). Each native axis
    maps to world by the same rotation the vertices get; the sign of each is chosen to agree
    with the plan's coarse direction. If `trunk_direction` (the curve skeleton's trunk axis,
    world) is given and disagrees with the native length axis by more than TRUNK_TOLERANCE,
    the plan's frame is returned instead, with the disagreement in `note`.
    """
    from .frame import T
    coarse = from_plan(frame_fields)
    to_world = lambda v: np.asarray(v, float) @ R @ T.T
    length = to_world([0, 1, 0]); length /= np.linalg.norm(length)
    height = to_world([0, 0, 1]); height /= np.linalg.norm(height)
    anterior = length * np.sign(length @ coarse.anterior or 1.0)
    dorsal = height * np.sign(height @ coarse.dorsal or 1.0)
    note = ""
    if trunk_direction is not None:
        t = np.asarray(trunk_direction, float); t /= np.linalg.norm(t)
        off = np.degrees(np.arccos(min(1.0, abs(float(t @ length)))))
        note = f"native length axis vs skeleton trunk: {off:.1f}°"
        if off > TRUNK_TOLERANCE:
            coarse.note = note + f" (> {TRUNK_TOLERANCE}°; plan frame used)"
            return coarse
    # the plan's coarse axes must agree with the native ones in sign AND roughly in direction
    # -- a body_toward of image_up on an animal lying along the image is a plan error worth naming
    for name, fine, rough in (("body_toward", anterior, coarse.anterior),
                              ("dorsal_toward", dorsal, coarse.dorsal)):
        ang = np.degrees(np.arccos(np.clip(fine @ rough, -1, 1)))
        if ang > 60:
            note += f"; {name} is {ang:.0f}° from the reconstruction's axis"
    native = BodyFrame(anterior, dorsal, source="native+plan", note=note.strip("; "))
    # The side the photograph looks at must be the one the plan read off the whole picture. A
    # native frame can pass the trunk check and still label the photograph from another side,
    # and girdle pairs, so the mirror, exist only when that label is left or right. The plan's
    # answer is the model's reading of the whole photograph, checked by the plan critic; the
    # native height axis is the mesh's second principal axis, which a curled or compact body
    # does not define.
    side = native.side_of(PHOTO_DIRECTION)
    plan_side = (frame_fields or {}).get("camera_side")
    if plan_side and side != plan_side:
        coarse.note = (note + f"; the native frame reads the photograph as the {side} side and the plan "
                       f"says {plan_side} (plan frame used)").strip("; ")
        return coarse
    return native
