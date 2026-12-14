"""The 2D ablation arm's stand-in for `scene.Scene` (`--no-3d`): describe, pick and place on
the photograph alone, and the findings that need no reconstruction.

The arm is the full system with the 3D components removed: no mask, no reconstruction, no
faces, no rays, depth or mirror. Everything the loop asks of a scene is here with the same
calling convention, so `loop.py` runs it unchanged: a keypoint holds one photograph pick,
`place` commits its pixel, and a placed point carries no `xyz`. What this module shares with
`scene.py` is copied rather than imported, and says so.
"""

import math

from .actions import _basis, _siblings
from .state import BASES, children_of, descendants_of
from .tools import MAX_EDGE, crop, zoom

#: As `scene.SURFACE_PAD`: the instance box padded by this fraction of its longer side.
SURFACE_PAD = 0.25


class PhotoScene:
    """The registry, the state and the log, with the photograph as the only pick surface."""

    #: The tools the model reaches the scene through; `bind` serves exactly these.
    TOOLS = ("describe_target", "pick", "place")

    def __init__(self, reg, state, log):
        self.reg, self.state, self.log = reg, state, log
        self.faces = {}            # none: the loop reads it to say whether markers are drawn on faces
        self.photo_side = self.photo_text = None    # the 3D body frame's; no template here reads them
        self.descriptions = {}     # keypoint id -> {frame id -> {appearance, where}}
        self.records = {}          # keypoint id -> the open photograph pick

    def face_views(self, reg):
        return []

    def face_text(self):
        return ""

    def pick_surface(self, reg, part):
        """`Scene.pick_surface`, copied: the instance box, padded, cropped and enlarged."""
        W, H = self.state.image_size
        x0, y0, x1, y1 = self.state.regions.get("instance", (0, 0, W, H))
        pad = SURFACE_PAD * max(x1 - x0, y1 - y0, 60)
        box = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
        return zoom(reg, crop(reg, reg.ROOT_ID, box).frame_id, MAX_EDGE)

    def describe_target(self, reg, keypoint_id, frame_id, appearance, where):
        """`Scene.describe_target`, copied."""
        kp = self.state.resolve(keypoint_id)
        reg.get(frame_id)
        self.descriptions.setdefault(kp.id, {})[frame_id] = {"appearance": appearance, "where": where}
        return f"noted for {kp.id} {kp.name}; you may now `pick` it in frame {frame_id}."

    def pick(self, reg, keypoint_id, frame_id, u, v):
        kp = self.state.resolve(keypoint_id)
        if self.state.part_of(kp.id) is None:
            raise ValueError(f"{kp.id} {kp.name} belongs to no declared part")
        if not self.descriptions.get(kp.id, {}).get(frame_id):
            raise ValueError(f"describe {kp.id} {kp.name} in frame {frame_id} first (`describe_target`), "
                             f"in the image you are about to pick from")
        f = reg.get(frame_id).frame
        if not f.contains(float(u), float(v)):
            raise ValueError(f"({u:.0f}, {v:.0f}) is outside {frame_id}, which is {f.width}x{f.height}; "
                             f"a pixel names a place in the image it was read from")
        x, y = reg.to_original(frame_id, float(u), float(v))
        revised = kp.id in self.records
        self.records[kp.id] = {"frame_id": frame_id, "u": float(u), "v": float(v), "x": float(x), "y": float(y)}
        return (f"{kp.id} {kp.name} holds: photograph at ({u:.0f}, {v:.0f}) in {frame_id}."
                + ("\n  the photograph pick is revised." if revised else "")
                + "\n  `place` records this pixel as the answer.")

    def place(self, reg, keypoint_id, status, why, basis=None):
        kp = self.state.resolve(keypoint_id)
        rec = self.records.get(kp.id)
        if not rec:
            raise ValueError(f"nothing is picked for {kp.id} {kp.name}; `describe_target` then `pick` first")
        if status not in ("observed", "inferred"):
            raise ValueError("status must be observed or inferred")
        basis = _basis(basis, status)
        if status == "inferred" and basis is None:
            raise ValueError(f"an inferred point needs a basis, one of {BASES}: the kind of evidence "
                             f"in the photograph it was deduced from")
        fields = dict(status=status, basis=basis, note=why,
                      picks=(("photograph", rec["frame_id"], rec["u"], rec["v"]),))
        # the state first -- it can still refuse -- so a refusal leaves the pick standing
        if kp.status == "planned":
            point = self.state.place(kp.id, rec["x"], rec["y"], rec["frame_id"], **fields)
            verb = "placed"
        else:
            point = self.state.revise(kp.id, why, x=rec["x"], y=rec["y"], frame_id=rec["frame_id"], **fields)
            verb = "moved"
        self.records.pop(kp.id, None)
        if self.log is not None:
            self.log.append("placement_fact", id=point.id, name=point.name, kind="photograph",
                            part=self.state.part_of(point.id), verb=verb, x=round(float(point.x), 2),
                            y=round(float(point.y), 2), status=point.status, basis=basis)
        return (f"{point.id} {point.name} {verb}, {point.status}" + (f" from {basis}" if basis else "")
                + f": a photograph pick. It falls at ({point.x:.0f}, {point.y:.0f}) in the photograph."
                + _siblings(self.state, point))

    def remove_marker(self, kp_id):
        """Forget an open pick when a keypoint is pruned."""
        self.records.pop(kp_id, None)

    def findings(self, part=None):
        """The two of `Scene.findings`' checks that read the photograph alone, copied with their
        text: the segments along each limb in image pixels, and a joint pruned above a placed
        child. Left out with the 3D components: the misfit and the rays' disagreement, the
        mirror and the mirror over a visible limb, and the paired segments, whose far and near
        sides come from the reconstruction's body frame."""
        st = self.state
        lines = []
        paired = {part for part in st.parts
                  if {"left", "right"} <= {_name_side(st[r].name) for r in st.roots_of(part)}}
        kids = children_of(st)
        stem = lambda n: n.split("_", 1)[1] if _name_side(n) and "_" in n else n
        for part_name in st.parts:
            if part is not None and part_name != part or part_name not in paired:
                continue
            for r in st.roots_of(part_name):
                chain = [r]
                while True:
                    nxt = [i for i in kids.get(chain[-1], []) if st.part_of(i) == part_name]
                    if len(nxt) != 1:
                        break
                    chain.append(nxt[0])
                segs = [f"{stem(st[a].name)}–{stem(st[b].name)} {math.hypot(st[a].x - st[b].x, st[a].y - st[b].y):.0f}"
                        for a, b in zip(chain, chain[1:]) if st[a].placed and st[b].placed]
                if len(segs) >= (1 if part is None else 2):
                    lines.append(f"  - segments along {part_name} from {r} {st[r].name}, image lengths: " + ", ".join(segs)
                                 + " px. Foreshortening shortens a segment that runs toward or away from the camera; "
                                 "the photograph decides.")
        for p in st:
            if p.status == "pruned" and p.reason != "off_frame" and (part is None or p.id in st.parts.get(part, [])):
                below = [i for i in descendants_of(st, p.id) if st[i].placed]
                if below:
                    names = ", ".join(f"{i} {st[i].name}" for i in below)
                    lines.append(f"  - pruned above a placed child: {p.id} {p.name} is pruned while {names} below it "
                                 f"{'is' if len(below) == 1 else 'are'} placed; a placed descendant constrains the "
                                 f"joint above it (basis `child`).")
        return lines

    def bind(self):
        return {name: getattr(self, name) for name in self.TOOLS}


def _name_side(name):
    """`scene._name_side`, copied."""
    for side in ("left", "right"):
        if name.startswith(side + "_"):
            return side
    return None
