"""The 3D harness: what the model's tool calls do to the session, the registry, the state and
the log.

`Scene` is the analog of `actions.py` for the reconstruction. Every method takes `(reg,
**args)` like a bound action, so the loop dispatches all of them the same way; what a method
returns says what goes back to the model -- a string, a `View`, or `(text, view_or_views)`.

What is structural here, rather than asked for in text:

* **Six frames, rendered once.** The faces of the animal's bounding box, each a frame with an
  origin (its face), a side label and a caption; every look at the mesh is a crop of one of
  them. There is no view tool.
* **The photograph is the answer; a face ray gives it depth.** A keypoint holds a record of
  one or two picks. A photograph pick's pixel is the answer, and one ray picked in a face may
  stand beside it, fixing the joint's depth at the two rays' closest approach. Two rays in
  faces that are not opposite, with no photograph pick, are evidence: their closest approach
  is reported, projected into the photograph, and `place` refuses them. A third face ray
  beside two held ones must name the side it replaces.
* **No number about the animal.** No depth is estimated; the pair's only rule is structural
  (not opposite); the rays' gap and a projection outside the mask are reported and carried
  as findings, never gated.
* **The mesh's curve skeleton stays inside the harness.** It serves only the body frame's trunk
  check, and the mirror's plane passes through the torso's surface.
"""

import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import body
from .actions import _basis, _siblings
from .curve_skeleton import (ENCLOSED_MIN, closed_surface, enclosed_share, for_reconstruction,
                             outer_surface, solid_voxels)
from .frame import Reconstruction
from .frames import Frame
from .pipeline import (SEEDS, mask_beside, reconstruct, segment, silhouette_overlay)
from .state import BASES, children_of, descendants_of
from .tools import MAX_EDGE, _font, crop, label_anchor, zoom

#: Clicks the model may spend finding a mask before it must choose from what it has.
MAX_CLICKS = 2
#: Mask coverage below which the reply notes the reconstruction as unusually low. Not a gate:
#: it is a line in the reply, and the model decides on the overlay.
FLOOR_COVERED = 0.60
#: A face ray within this many degrees of the photograph's line of sight, either way, gives a
#: photograph pick little depth: the two rays' closest approach slides along them with any error in
#: either pick. The pick reply warns; it does not refuse. A plan frame always has a face pair
#: exactly along the photograph's axis; at least four faces always cross the photograph by 45 deg
#: or more.
MIN_DEPTH_ANGLE = 15
#: The photograph pick surface: the instance box, padded by this fraction of its longer side,
#: then enlarged to the edge cap.
SURFACE_PAD = 0.25
#: The one size the six frames exist at: memory and pick surface alike, its long edge.
FRAME_EDGE = 768

#: The caption of each face: its up direction, its image-right direction, and what
#: that means for a reader.
CAPTIONS = {
    "left": ("dorsal", "posterior", "the head is to the left"),
    "right": ("dorsal", "anterior", "the head is to the right"),
    "anterior": ("dorsal", "the animal's left", "as facing a person, its left is on your right"),
    "posterior": ("dorsal", "the animal's right", "seen from behind"),
    "dorsal": ("anterior", "the animal's right", "a map of the back, head up"),
    "ventral": ("anterior", "the animal's left", "the underside, head up"),
}

#: Frame ops that are never pick surfaces: the mask sheet. Inherited through derivation, since
#: a crop of the mask sheet is still the mask sheet.
NOT_PICK_SURFACES = ("mask_candidates",)

MARK_OBSERVED = (255, 255, 255)
MARK_RING = (20, 20, 20)
MARK_LABEL = (255, 230, 0)


class MaskGate:
    """The query point and the choice among SAM 3's candidates -- before any session exists.

    `query_point` runs SAM 3 and hands back the three candidates over the photograph;
    `choose_mask` fixes one and builds a reconstruction; `accept_reconstruction` or
    `retry_reconstruction` settles whether to keep it. Both choices are the model's because no
    number makes them: SAM 3's scores do not say which mask is the whole subject, and a
    silhouette overlap does not say whether a mesh is in the wrong place or completing a hidden
    limb -- an occluded subject can cover nearly all of its mask and still overlap it poorly.
    The harness computes and shows; the model reads the picture and decides.
    """

    def __init__(self, image_path, out_dir, log=None):
        self.image_path = str(image_path)
        self.out = Path(out_dir)
        self.log = log
        self.rounds = []            # one `Candidates` per click
        self.chosen = None          # (round index, candidate index)
        self.npz = None             # set only when the model accepts a reconstruction
        self.mask = None
        self.candidate = None       # the reconstruction awaiting judgment
        self.attempts = []          # every seed built for the chosen mask
        self.seeds_left = []
        self.why_mask = None
        self.fit = None

    @property
    def clicks_left(self):
        return MAX_CLICKS - len(self.rounds)

    def query_point(self, reg, frame_id, u, v, why):
        if self.clicks_left <= 0:
            raise ValueError(f"no clicks left ({MAX_CLICKS} used); choose a candidate with "
                             f"`choose_mask`")
        frame = reg.get(frame_id).frame
        while frame.parent_id is not None:
            frame = reg.get(frame.parent_id).frame
        if frame.frame_id != reg.ROOT_ID:
            raise ValueError(f"{frame_id} is not the photograph or a crop of it; the click "
                             f"must be on the photograph (frame f0 or a frame cut from it)")
        ox, oy = reg.to_original(frame_id, u, v)
        w, h = reg.root().frame.width, reg.root().frame.height
        if not (0 <= ox < w and 0 <= oy < h):
            raise ValueError(f"({u:.0f}, {v:.0f}) in {frame_id} is ({ox:.0f}, {oy:.0f}) in the "
                             f"photograph, outside its {w}x{h}")
        n = len(self.rounds) + 1
        cands = segment(self.image_path, (ox, oy), self.out / f"segment{n}")
        self.rounds.append(cands)
        sheet = Image.open(cands.sheet).convert("RGB")
        fid = reg.new_id()
        view = reg.register(Frame(fid, 0, 0, 1, 1, sheet.width, sheet.height, None,
                                  "mask_candidates"), sheet)
        if max(sheet.size) > MAX_EDGE:
            view = zoom(reg, fid, MAX_EDGE)
        lines = [f"click {n} at ({ox:.0f}, {oy:.0f}) in the photograph gave three candidate "
                 f"masks, shown left to right in frame {view.frame_id} with the click starred; "
                 f"outside each mask the photograph is dimmed."]
        for k, (s, a) in enumerate(zip(cands.scores, cands.areas)):
            lines.append(f"  candidate {k}: SAM 3's own score {s:.3f}, covers {a:.1%} of the image")
        lines.append("The score does not decide it -- look at which mask is the whole animal "
                     "and nothing else. `choose_mask` with its index, or, if none is right, "
                     + (f"click again ({self.clicks_left} click(s) left)." if self.clicks_left
                        else "choose the least wrong one; there are no clicks left."))
        return "\n".join(lines), view

    def choose_mask(self, reg, index, why):
        """Fix the mask and build the first reconstruction, for the model to judge."""
        if not self.rounds:
            raise ValueError("nothing to choose from yet; `query_point` first")
        r = len(self.rounds) - 1
        cands = self.rounds[r]
        mask = cands.mask(int(index))          # raises on a bad index
        self.chosen = (r, int(index))
        self.mask = mask
        self.why_mask = why
        self.seeds_left = list(SEEDS)
        self.attempts = []
        return self._reconstruct_one(reg)

    def _reconstruct_one(self, reg):
        """Build the next seed and hand back the overlay to judge it by."""
        seed = self.seeds_left.pop(0)
        npz, sec, load = reconstruct(self.image_path, self.mask, seed=seed)
        mask_copy = mask_beside(npz)
        if not os.path.exists(mask_copy):
            shutil.copyfile(self.mask, mask_copy)
        image, fit = silhouette_overlay(npz, self.mask, self.image_path)
        # The curve skeleton is built and cached here for the body frame's trunk check; a mesh
        # it cannot be built from is accepted like any other, its closed solid then taken from
        # the voxel fill.
        try:
            sk = for_reconstruction(npz)
            structure, why_not, fill = sk.summary(), None, sk.rec.get("fill")
        except Exception as exc:
            structure, why_not, fill = None, f"{type(exc).__name__}: {exc}", None
        self.candidate = {"seed": seed, "npz": npz, "seconds": sec, "load": load,
                          "skeleton": structure, "skeleton_error": why_not, "fill": fill, **fit}
        self.attempts.append(self.candidate)
        fid = reg.new_id()
        view = reg.register(Frame(fid, 0, 0, 1, 1, image.width, image.height, None,
                                  "reconstruction_overlay"), image)
        if max(image.size) > MAX_EDGE:
            view = zoom(reg, fid, MAX_EDGE)
        n = len(self.attempts)
        lines = [
            f"reconstruction {n} (seed {seed}) is "
            + ("ready (cached)" if sec == 0 else f"built ({sec:.0f}s)")
            + f"; frame {view.frame_id} is its silhouette over the photograph.",
            "  blue: the mesh and the mask agree.",
            "  red: the photograph's mask, where the mesh does not reach -- the reconstruction "
            "does not explain what the picture shows there.",
            "  yellow: mesh beyond the mask, which is right wherever something hides the "
            "subject: SAM 3D completes what the photograph does not show.",
            f"  it covers {fit['covered']:.1%} of the mask; its silhouette overlaps the mask "
            f"{fit['iou']:.1%}; the two centers are {fit['center_offset_px']:.0f} px apart and "
            f"its back sits {fit['dorsal_offset_px']:+.0f} px from the photograph's.",
        ]
        if fill == "parity":
            lines.append("  this mesh is a skin open where the photograph saw nothing; the harness closed it "
                         "for its own measurements, and the faces will show the opening.")
        if fit["covered"] < FLOOR_COVERED:
            lines.append(f"  the harness notes this is below {FLOOR_COVERED:.0%} coverage, which "
                         f"a sound reconstruction does not fall below.")
        lines.append(
            "Numbers do not decide it -- they cannot tell a mesh in the wrong place from one "
            "completing a hidden limb. Read the picture: is this the subject, sitting where the "
            "photograph puts it? `accept_reconstruction` to keep it, or "
            + (f"`retry_reconstruction` for another seed ({len(self.seeds_left)} left)."
               if self.seeds_left else "there are no seeds left, so keep it."))
        return "\n".join(lines), view

    def retry_reconstruction(self, reg, why):
        if self.candidate is None:
            raise ValueError("nothing to retry; `choose_mask` first")
        if not self.seeds_left:
            raise ValueError(f"no seeds left ({len(SEEDS)} used); keep the best one you have "
                             f"with `accept_reconstruction`")
        return self._reconstruct_one(reg)

    def accept_reconstruction(self, reg, why):
        if self.candidate is None:
            raise ValueError("nothing to accept; `choose_mask` first")
        c = self.candidate
        self.npz = c["npz"]
        self.fit = {"attempts": self.attempts, "kept_seed": c["seed"],
                    "covered": c["covered"], "iou": c["iou"],
                    "center_offset_px": c["center_offset_px"]}
        r, index = self.chosen
        if self.log is not None:
            self.log.append("reconstruction", image=self.image_path,
                            clicks=[c2.as_dict() for c2 in self.rounds],
                            chosen={"click": r + 1, "candidate": index, "mask": self.mask,
                                    "why": self.why_mask},
                            npz=str(self.npz), cached=c["seconds"] == 0.0,
                            seconds=sum(a["seconds"] for a in self.attempts),
                            load=c["load"], fit=self.fit, accepted_why=why)
        return (f"reconstruction {len(self.attempts)} (seed {c['seed']}) kept; the session opens "
                f"on it.")

    def bind(self):
        return {"query_point": self.query_point, "choose_mask": self.choose_mask,
                "retry_reconstruction": self.retry_reconstruction,
                "accept_reconstruction": self.accept_reconstruction}


class Scene:
    """The session, the registry, the state and the log, bound together for one instance."""

    def __init__(self, client, reg, state, log, out_dir, npz, mask=None):
        self.b, self.reg, self.state, self.log = client, reg, state, log
        self.out = Path(out_dir) / "renders"
        self.out.mkdir(parents=True, exist_ok=True)
        self.W, self.H = client.info["image_size"]
        self.extent = float(client.info["extent"])
        self.recon = Reconstruction(npz)
        try:
            self.skeleton = for_reconstruction(npz)
            fill = self.skeleton.rec.get("fill")
        except Exception:
            self.skeleton, fill = None, None
        import trimesh
        # The surface every inside-or-outside question, chord and segment is asked of. When the
        # reconstruction's outer surface is an open skin -- a thin closed skin over the visible
        # surface with the underside never seen -- the skin encloses only its own thickness and
        # every point in the body reads as outside it, so the closed solid the skeleton is
        # thinned from stands in for it.
        outer = outer_surface(self.recon)
        if fill == "parity" or (self.skeleton is None and not outer.is_watertight):
            try:
                self.outer, fill = closed_surface(self.recon)
            except ValueError:
                self.outer = outer
        else:
            self.outer = outer
            # Watertight is not enough: SAM 3D's outer surface is often a closed skin, two walls
            # around an empty cavity, and the body's interior then reads as outside it
            # (`ENCLOSED_MIN`).
            try:
                voxels = solid_voxels(self.recon, outer=outer)
            except ValueError:
                voxels = None
            if voxels is not None and enclosed_share(outer, *voxels[1:3]) < ENCLOSED_MIN:
                self.outer, _ = closed_surface(self.recon, voxels=voxels)
                fill = "shell"
        self.fill = fill
        self._proximity = trimesh.proximity.ProximityQuery(self.outer)
        # the animal frame: axes from the reconstruction, signs from the plan
        self.body = body.from_reconstruction(self.recon.R, state.frame,
                                             trunk_direction=(self.skeleton.trunk_direction()
                                                              if self.skeleton is not None else None))
        client.set_body(self.body.anterior, self.body.dorsal)
        self.photo_side, self.photo_text = self.body.photo_label()
        # the SAM 3 mask the reconstruction was built from: the photograph's silhouette of
        # the animal, which every projection is checked against
        self.mask, self._mask_dist = None, None
        path = mask or mask_beside(str(npz))
        if path and os.path.exists(path):
            m = np.array(Image.open(path)) > 0
            if m.ndim == 3:
                m = m[..., -1]
            from scipy import ndimage
            self.mask = m
            self._mask_dist = ndimage.distance_transform_edt(~m)
        self._n = 0
        self.faces = {}            # side -> {"frame_id", "cam", "path"}
        self.face_of = {}          # root frame id -> side
        self.at_mirror = {}        # far root id -> it took the mirror when placed (`symmetry`, within FOLLOW_PX)
        self.descriptions = {}     # keypoint id -> {frame id -> {appearance, where}}
        self.records = {}          # keypoint id -> [pick records], the open record
        if log is not None:
            log.append("body_frame", **self.body.as_dict(), photograph=self.photo_text,
                       skeleton=self.skeleton.summary() if self.skeleton is not None else None,
                       mask=path if self.mask is not None else None)

    # -- frames: origin, label, pick surface ----------------------------------------------

    def _root(self, frame_id):
        f = self.reg.get(frame_id).frame
        while f.parent_id is not None:
            f = self.reg.get(f.parent_id).frame
        return f.frame_id

    def _ancestor_ops(self, frame_id):
        f = self.reg.get(frame_id).frame
        ops = [f.op]
        while f.parent_id is not None:
            f = self.reg.get(f.parent_id).frame
            ops.append(f.op)
        return ops

    def origin(self, frame_id):
        """`photograph`, the face a frame was cut from, or None for a frame of neither."""
        root = self._root(frame_id)
        if root == self.reg.ROOT_ID:
            return "photograph"
        return self.face_of.get(root)

    def pickable(self, frame_id):
        return self.origin(frame_id) is not None and not any(
            op in NOT_PICK_SURFACES for op in self._ancestor_ops(frame_id))

    def caption(self, side):
        up, right, so = CAPTIONS[side]
        return f"the animal's {side} face: up is {up}, image-right is {right}; {so}"

    def frame_size(self):
        """The six frames' size: `FRAME_EDGE` on the long edge, the photograph's aspect."""
        if self.W >= self.H:
            return FRAME_EDGE, max(1, round(FRAME_EDGE * self.H / self.W))
        return max(1, round(FRAME_EDGE * self.W / self.H)), FRAME_EDGE

    # -- the six faces ---------------------------------------------------------------------

    def render_faces(self, reg):
        """Render the six faces once, register each as a frame with no parent, and log the
        camera each was made with. Returns the six views in `body.SIDES` order."""
        if self.faces:
            return [reg.get(self.faces[s]["frame_id"]) for s in body.SIDES]
        w, h = self.frame_size()
        out = []
        for side in body.SIDES:
            self._n += 1
            path = self.out / f"{self._n:03d}_{side}.png"
            cam = self.b.render_side(side, str(path), w, h)
            img = Image.open(path).convert("RGB")
            fid = reg.new_id()
            view = reg.register(Frame(fid, 0, 0, 1, 1, img.width, img.height, None, "face"), img)
            self.faces[side] = {"frame_id": fid, "cam": cam, "path": str(path)}
            self.face_of[fid] = side
            if self.log is not None:
                self.log.append("view", frame_id=fid, kind="face", side=side, path=str(path),
                                caption=self.caption(side), **{k: cam[k] for k in
                                ("right", "up", "back", "center", "distance", "ortho", "width", "height")})
            out.append(view)
        return out

    def face_views(self, reg):
        """The six frames as a context carries them: with every placed marker drawn, as
        derived frames of identity geometry (op `markers`), or the originals when nothing is
        placed yet. Drawn in 2D by projection; no frame is re-rendered."""
        placed = [p for p in self.state.placed() if p.xyz]
        out = []
        for side in body.SIDES:
            face = self.faces[side]
            view = reg.get(face["frame_id"])
            if not placed:
                out.append(view)
                continue
            img = self._draw_markers(view.image, face["cam"], placed)
            out.append(self._annotated(reg, img, face["frame_id"], "markers"))
        return out

    def face_text(self):
        lines = []
        for side in body.SIDES:
            f = self.faces[side]
            lines.append(f"  frame {f['frame_id']}: {self.caption(side)}")
        # Said with the faces, before any pick: a plan frame always holds a pair exactly along
        # the photograph's axis (`MIN_DEPTH_ANGLE`).
        axis = self.recon.ray_through_pixel(self.W / 2, self.H / 2)[1]
        along = [s for s in body.SIDES if s not in self._depth_faces(axis)]
        if along:
            lines.append(f"  The {' and '.join(along)} face{'s look' if len(along) > 1 else ' looks'} along the "
                         f"photograph's line of sight: a ray there gives a photograph pick little depth.")
        if self.fill == "parity":
            # Said once, in the listing every 3D stage and both critics receive: on a skin open
            # where the photograph saw nothing, the faces that look into the opening show the
            # interior.
            lines.append("  This reconstruction is a skin, open where the photograph saw nothing; a face that looks "
                         "into the opening shows the interior of the skin, not a surface of the animal. The harness "
                         "measures inside and outside, chords and segments against a closed solid of the same "
                         "outline, filled where the skin is open.")
        return "\n".join(lines)

    def _draw_markers(self, image, cam, points):
        im = image.copy()
        canvas = ImageDraw.Draw(im)
        ref = max(im.size)
        r = max(3, round(ref * 0.007))
        font = _font(max(11, round(ref * 0.016)))
        for p in points:
            u, v = self._project_face(p.xyz, cam)
            if not (0 <= u <= im.width and 0 <= v <= im.height):
                continue
            canvas.ellipse([u - r, v - r, u + r, v + r],
                           fill=MARK_OBSERVED if p.status == "observed" else None,
                           outline=MARK_RING, width=2)
            if p.status == "inferred":
                canvas.ellipse([u - r + 2, v - r + 2, u + r - 2, v + r - 2],
                               outline=MARK_OBSERVED, width=2)
            canvas.text(label_anchor(canvas, u, v, r, p.id, font, im.width), p.id,
                        font=font, fill=MARK_LABEL, stroke_width=2, stroke_fill=(0, 0, 0))
        return im

    def _annotated(self, reg, img, parent_id, op):
        """Register an annotated copy of a frame as its child with identity geometry, so a
        pixel on it means the same as on its parent; `op` says what was drawn."""
        fid = reg.new_id()
        pf = reg.get(parent_id).frame
        return reg.register(Frame(fid, pf.offset_x, pf.offset_y, pf.scale_x, pf.scale_y,
                                  img.width, img.height, parent_id, op), img)

    # -- geometry: rays and projections ----------------------------------------------------

    def _face_ray(self, x, y, cam):
        """The ray through pixel (x, y) of a face frame, from its orthographic camera."""
        right, up, back = (np.asarray(cam[k], float) for k in ("right", "up", "back"))
        cam_pos = np.asarray(cam["center"], float) + back * cam["distance"]
        px = cam["ortho"] / cam["width"]
        origin = cam_pos + right * ((x - cam["width"] / 2) * px) + up * ((cam["height"] / 2 - y) * px)
        return origin, -back

    def _project_face(self, p, cam):
        """World point -> pixel of a face frame, the inverse of `_face_ray`."""
        right, up, back = (np.asarray(cam[k], float) for k in ("right", "up", "back"))
        cam_pos = np.asarray(cam["center"], float) + back * cam["distance"]
        px = cam["ortho"] / cam["width"]
        d = np.asarray(p, float) - cam_pos
        return (cam["width"] / 2 + (d @ right) / px, cam["height"] / 2 - (d @ up) / px)

    def project_into(self, p, frame_id):
        """World point -> pixels of any frame: through the photograph's camera or a face's."""
        root = self._root(frame_id)
        if root == self.reg.ROOT_ID:
            q = self.recon.project_to_image(p)
            if q is None:
                return None
        else:
            q = self._project_face(p, self.faces[self.face_of[root]]["cam"])
        return self.reg.get(frame_id).frame.from_original(*q)

    def _ray_through(self, reg, frame_id, u, v):
        """The ray through a pixel of a pick surface: (origin, unit direction, x, y), the
        last two the pixel in the root frame's coordinates."""
        x, y = reg.to_original(frame_id, float(u), float(v))
        origin = self.origin(frame_id)
        if origin == "photograph":
            o, d = self.recon.ray_through_pixel(x, y)
            return np.asarray(o, float), np.asarray(d, float), x, y
        o, d = self._face_ray(x, y, self.faces[origin]["cam"])
        return o, d, x, y

    def depth_fraction(self, point):
        """Where a marker with a depth of its own sits along the photograph's line of sight
        through its pixel, as a share of the body's thickness there: 0 at the near surface, 1 at
        the far one, outside that range when the marker is outside the body. None for a
        photograph pick, whose marker is a chord midpoint, or a ray that misses the body. A
        mirror carries the near root's depth to the far root, so it is said where the mirror
        is."""
        if not point.xyz or self.marker_kind(point) != "pixel+ray":
            return None
        o, d = self.recon.ray_through_pixel(point.x, point.y)
        ch = self._chords(o, d)
        if not ch:
            return None
        t0, t1 = ch[0][0], ch[-1][1]
        if t1 - t0 <= 1e-9:
            return None
        d = np.asarray(d, float) / np.linalg.norm(d)
        return float((np.asarray(point.xyz, float) - np.asarray(o, float)) @ d - t0) / (t1 - t0)

    def _depth_words(self, point):
        f = self.depth_fraction(point)
        if f is None:
            return ""
        return (f", {f:.0%} of the way through the body along the photograph's line of sight, "
                f"from its near surface (0%) to its far one (100%)")

    def _chords(self, origin, direction):
        """Where the ray is inside the body: (entry, exit) distances along it, nearest first.
        Empty means the ray misses the outer surface."""
        origin = np.asarray(origin, np.float64)
        direction = np.asarray(direction, np.float64)
        direction = direction / np.linalg.norm(direction)
        loc, _, _ = self.outer.ray.intersects_location([origin], [direction], multiple_hits=True)
        if len(loc) == 0:
            return []
        t = np.sort((loc - origin) @ direction)
        t = t[t > 1e-9]
        if len(t) % 2:                 # a grazing hit; drop it rather than mispair the rest
            t = t[:-1]
        return [(float(t[i]), float(t[i + 1])) for i in range(0, len(t), 2)]

    def _nearest_on_ray(self, o, d):
        """The ray's closest approach to the outer surface: (t, distance) for a ray that
        misses the mesh."""
        ts = np.linspace(0.0, 4.0 * self.extent, 400)
        pts = o[None, :] + d[None, :] * ts[:, None]
        _, dist, _ = self._proximity.on_surface(pts)
        k = int(np.argmin(dist))
        lo, hi = ts[max(k - 1, 0)], ts[min(k + 1, len(ts) - 1)]
        ts2 = np.linspace(lo, hi, 50)
        pts2 = o[None, :] + d[None, :] * ts2[:, None]
        _, dist2, _ = self._proximity.on_surface(pts2)
        j = int(np.argmin(dist2))
        return float(ts2[j]), float(dist2[j])

    def signed_distance(self, xyz):
        """Depth of a point inside the outer surface (positive) or its distance outside."""
        pts = np.atleast_2d(np.asarray(xyz, float))
        closest, dist, tri = self._proximity.on_surface(pts)
        inside = ((closest - pts) * self.outer.face_normals[tri]).sum(1) > 0
        sd = np.where(inside, dist, -dist)
        return float(sd[0]) if np.ndim(xyz) == 1 else sd

    def mask_distance(self, x, y):
        """How far a photograph pixel lies outside the mask, in pixels; 0 inside; None when
        no mask is known."""
        if self._mask_dist is None:
            return None
        xi, yi = int(round(x)), int(round(y))
        xi = min(max(xi, 0), self.W - 1); yi = min(max(yi, 0), self.H - 1)
        return float(self._mask_dist[yi, xi])

    def _mask_words(self, x, y):
        d = self.mask_distance(x, y)
        if d is None:
            return "no mask is known for this reconstruction"
        return "inside the mask" if d <= 0 else f"{d:.0f} px outside the mask"

    # -- a part's pick surface ---------------------------------------------------------------

    def pick_surface(self, reg, part):
        """The pick surface every part opens on: the instance box, padded, cropped and enlarged
        to the edge cap; the model crops to its part itself."""
        W, H = self.state.image_size
        x0, y0, x1, y1 = self.state.regions.get("instance", (0, 0, W, H))
        pad = SURFACE_PAD * max(x1 - x0, y1 - y0, 60)
        box = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
        return zoom(reg, crop(reg, reg.ROOT_ID, box).frame_id, MAX_EDGE)

    # -- describe, pick, place --------------------------------------------------------------

    def describe_target(self, reg, keypoint_id, frame_id, appearance, where):
        kp = self.state.resolve(keypoint_id)
        reg.get(frame_id)
        self.descriptions.setdefault(kp.id, {})[frame_id] = {"appearance": appearance, "where": where}
        return f"noted for {kp.id} {kp.name}; you may now `pick` it in frame {frame_id}."

    def _record_text(self, kp, recs):
        if not recs:
            return f"{kp.id} {kp.name}: no pick held."
        parts = []
        for r in recs:
            what = "photograph" if r["side"] == "photograph" else f"ray in {r['side']}"
            parts.append(f"{what} at ({r['u']:.0f}, {r['v']:.0f}) in {r['frame_id']}")
        return f"{kp.id} {kp.name} holds: " + "; ".join(parts) + "."

    def _qualifying(self, side):
        return [s for s in body.SIDES if s != side and s != body.OPPOSITE[side]]

    def _depth_faces(self, sight):
        """The faces whose line of sight crosses `sight`, a photograph ray's, by `MIN_DEPTH_ANGLE`
        or more: the ones whose ray can give a photograph pick its depth."""
        return [s for s in body.SIDES
                if _line_angle(-np.asarray(self.faces[s]["cam"]["back"], float), sight) >= MIN_DEPTH_ANGLE]

    def _along_sight(self, side, angle, sight):
        return (f"the {side} face looks along the photograph's line of sight ({angle:.0f} deg from it, "
                f"either way), so its ray and the photograph's meet almost anywhere along them and the "
                f"depth they give is unreliable; a ray in {', '.join(self._depth_faces(sight))} gives a "
                f"sound one")

    def pick(self, reg, keypoint_id, frame_id, u, v, replaces=None):
        kp = self.state.resolve(keypoint_id)
        if self.state.part_of(kp.id) is None:
            raise ValueError(f"{kp.id} {kp.name} belongs to no declared part")
        d = self.descriptions.get(kp.id, {}).get(frame_id)
        if not d:
            raise ValueError(f"describe {kp.id} {kp.name} in frame {frame_id} first (`describe_target`), "
                             f"in the image you are about to pick from")
        f = reg.get(frame_id).frame
        if not self.pickable(frame_id):
            raise ValueError(f"{frame_id} is not a pick surface: it is the mask sheet, which is for "
                             f"choosing. Pick in the photograph, "
                             f"its crops, or one of the six faces and their crops")
        if not f.contains(float(u), float(v)):
            raise ValueError(f"({u:.0f}, {v:.0f}) is outside {frame_id}, which is {f.width}x{f.height}; "
                             f"a pixel names a place in the image it was read from")
        origin = self.origin(frame_id)
        o, dvec, x, y = self._ray_through(reg, frame_id, u, v)
        chords = self._chords(o, dvec)
        if origin != "photograph" and not chords:
            raise ValueError(f"the ray through ({u:.0f}, {v:.0f}) in {frame_id} ({origin} face) misses "
                             f"the body; pick on the body")
        rec = {"side": "photograph" if origin == "photograph" else origin, "frame_id": frame_id,
               "u": float(u), "v": float(v), "x": float(x), "y": float(y),
               "origin": o, "direction": dvec, "chords": chords}
        notes = []
        recs = list(self.records.get(kp.id, []))
        photo = [r for r in recs if r["side"] == "photograph"]
        held = {r["side"]: r for r in recs if r["side"] != "photograph"}
        if origin == "photograph":
            # The pixel is the answer; one ray may stand beside it and give the joint its depth.
            if len(held) > 1:
                gone = list(held)[:-1]
                notes.append(f"the ray{'s' if len(gone) > 1 else ''} in {', '.join(gone)} "
                             f"{'are' if len(gone) > 1 else 'is'} cleared: a photograph pick keeps one ray "
                             f"beside it, the last picked")
                held = {k: held[k] for k in list(held)[-1:]}
            for side, r in held.items():
                angle = _line_angle(r["direction"], dvec)
                if angle < MIN_DEPTH_ANGLE:
                    notes.append(f"the ray in {side} is kept, but " + self._along_sight(side, angle, dvec))
            if photo:
                notes.append("the photograph pick is revised")
            recs = [rec] + list(held.values())
        else:
            # Two face rays do not fix an answer. `replaces` swaps one of two held rays for a
            # third face, and the reply says when it did nothing.
            if photo:
                # beside a photograph pick a single ray is kept: it fixes the depth, not the pixel
                angle = _line_angle(photo[0]["direction"], dvec)
                if angle < MIN_DEPTH_ANGLE:
                    notes.append(self._along_sight(origin, angle, photo[0]["direction"]))
                if origin in held:
                    notes.append(f"the ray in {origin} is revised")
                elif held:
                    old = next(iter(held))
                    del held[old]
                    notes.append(f"the ray in {old} is replaced: a photograph pick keeps one ray beside it")
                held[origin] = rec
                recs = photo + list(held.values())
                self.records[kp.id] = recs
                return self._pick_reply(kp, rec, recs, notes)
            swapped = False
            if origin in held:
                held[origin] = rec
                notes.append(f"the ray in {origin} is revised")
            elif len(held) < 2:
                held[origin] = rec
            else:
                if replaces not in held:
                    raise ValueError(f"{kp.id} {kp.name} holds rays in {' and '.join(held)}; a third face "
                                     f"needs `replaces` naming which of those this ray takes the place of")
                del held[replaces]
                held[origin] = rec
                notes.append(f"the ray in {replaces} is dropped")
                swapped = True
            if replaces and not swapped:
                notes.append(f"`replaces` named {replaces} with nothing to swap: it applies only to a "
                             f"third face when two rays are held")
            sides = list(held)
            if len(sides) == 2 and body.OPPOSITE[sides[0]] == sides[1]:
                other = sides[0] if sides[1] == origin else sides[1]
                raise ValueError(f"{origin} is the face opposite {other}, and two opposite rays fix no depth. "
                                 f"With the ray in {other} kept, the second goes in "
                                 f"{', '.join(self._qualifying(other))}; to swap {other} for {origin} instead, "
                                 f"pick with `replaces` = \"{other}\"")
            recs = list(held.values())
        self.records[kp.id] = recs
        return self._pick_reply(kp, rec, recs, notes)

    def _chord_words(self, chords):
        if not chords:
            return "the ray misses the body"
        return ("the ray crosses the body " + ("once" if len(chords) == 1 else f"{len(chords)} times")
                + ": " + "; ".join(f"chord {i} {(b - a) / self.extent:.2f} of the extent long"
                                   for i, (a, b) in enumerate(chords)))

    def _pick_reply(self, kp, rec, recs, notes):
        lines = [self._record_text(kp, recs)]
        lines.extend("  " + n + "." for n in notes)
        o, dvec, chords = rec["origin"], rec["direction"], rec["chords"]
        photo = [r for r in recs if r["side"] == "photograph"]
        rays = [r for r in recs if r["side"] != "photograph"]
        if rec["side"] == "photograph":
            if chords:
                lines.append(f"  This pick: {self._chord_words(chords)}. It is {self._mask_words(rec['x'], rec['y'])}.")
            else:
                t, dist = self._nearest_on_ray(o, dvec)
                near = o + dvec * t
                lines.append(f"  This pick: the ray misses the reconstruction by about "
                             f"{self._px_at(dist, near):.0f} px in the photograph; the mesh is off the photograph there. "
                             f"The pixel stands: it is {self._mask_words(rec['x'], rec['y'])}.")
            if rays:
                lines.append("  " + self._pixel_ray_words(rec, rays[0]))
            lines.append("  `place` records this pixel as the answer" + (", with the depth above." if rays else "."))
            return "\n".join(lines)
        if photo:
            lines.append(f"  This ray ({rec['side']} face): {self._chord_words(chords)}.")
            lines.append("  " + self._pixel_ray_words(photo[0], rec))
            lines.append("  `place` records the photograph pixel as the answer and this depth as the joint's.")
            return "\n".join(lines)
        lines.append(f"  This ray ({rec['side']} face): {self._chord_words(chords)}.")
        if len(rays) == 1:
            lines.append("  A face ray gives depth to a photograph pick: pick this joint on the photograph, "
                         "where it shows or where your deduction puts it, and the ray stays beside it.")
            return "\n".join(lines)
        a, b = rays
        xyz, gap = _closest_approach(a["origin"], a["direction"], b["origin"], b["direction"])
        lines.append("  " + self._pair_words(a, b, xyz, gap))
        lines.append("  That is evidence, not an answer: pick the joint on the photograph -- at that pixel if "
                     "your deduction agrees -- and the last ray stays beside it for its depth.")
        return "\n".join(lines)

    def _pair_words(self, a, b, xyz, gap):
        im = self.recon.project_to_image(xyz)
        where = ("behind the photograph's camera" if im is None else
                 f"({im[0]:.0f}, {im[1]:.0f}) in the photograph, {self._mask_words(*im)}")
        gaps = ", ".join(f"{gap / self._face_px(r['side']):.0f} px in {r['side']}" for r in (a, b))
        sd = self.signed_distance(xyz)
        inside = "inside the body" if sd > 0 else f"outside the body by {self._px_at(-sd, xyz):.0f} px"
        return (f"The two rays ({a['side']} and {b['side']}) pass {gaps} apart; their closest approach "
                f"is {inside} and projects to {where}.")

    def _face_px(self, side):
        cam = self.faces[side]["cam"]
        return cam["ortho"] / cam["width"]

    def _px_at(self, length, xyz):
        """A world length as photograph pixels at the depth of `xyz`."""
        from .frame import T
        cam = T.T @ np.asarray(xyz, float) + self.recon.t
        z = max(float(cam[2]), 1e-6)
        return float(length) * self.recon.fx / z

    def place(self, reg, keypoint_id, status, why, basis=None):
        kp = self.state.resolve(keypoint_id)
        recs = self.records.get(kp.id) or []
        if not recs:
            raise ValueError(f"nothing is picked for {kp.id} {kp.name}; `describe_target` then `pick` first")
        if status not in ("observed", "inferred"):
            raise ValueError("status must be observed or inferred")
        photo = [r for r in recs if r["side"] == "photograph"]
        rays = [r for r in recs if r["side"] != "photograph"]
        if photo and rays:
            # The pixel is the photograph's and the depth is the model's own second pick:
            # the joint's position in 3D, with the model's status.
            p, r = photo[0], rays[0]
            x, y = p["x"], p["y"]
            xyz, _ = _closest_approach(p["origin"], p["direction"], r["origin"], r["direction"])
            kind = f"a photograph pick with a ray in {r['side']}; the marker is their closest approach, the joint's own depth"
            basis = _basis(basis, status)
            if status == "inferred" and basis is None:
                raise ValueError(f"an inferred point needs a basis, one of {BASES}: the kind of evidence "
                                 f"in the photograph it was deduced from")
        elif photo:
            p = photo[0]
            if p["chords"]:
                a0, b0 = p["chords"][0]
                xyz = p["origin"] + p["direction"] * (0.5 * (a0 + b0))
                kind = "a photograph pick; the marker is its ray's first-chord midpoint, for the checks only"
            else:
                t, _ = self._nearest_on_ray(p["origin"], p["direction"])
                xyz = p["origin"] + p["direction"] * t
                kind = ("a photograph pick whose ray misses the mesh; the marker is the ray's nearest point "
                        "to it, for the checks only")
            x, y = p["x"], p["y"]
            basis = _basis(basis, status)
            if status == "inferred" and basis is None:
                raise ValueError(f"an inferred point needs a basis, one of {BASES}: the kind of evidence "
                                 f"in the photograph it was deduced from")
        elif len(recs) == 1:
            r = recs[0]
            raise ValueError(f"{kp.id} {kp.name} holds one ray, in {r['side']}, and no photograph pick. The "
                             f"answer is a pixel picked on the photograph: pick the joint there, where it "
                             f"shows or where your deduction puts it, and the ray stays beside the pick for "
                             f"its depth")
        else:
            # Two face rays alone do not fix an answer. The answer is a pixel picked on the
            # photograph; the reconstruction gives depth and evidence, and a pair's projection is
            # reported as evidence only, since an imperfect mesh must not make an answer worse than
            # judgment would.
            a, b = recs
            xyz, _ = _closest_approach(a["origin"], a["direction"], b["origin"], b["direction"])
            im = self.recon.project_to_image(xyz)
            where = ("behind the photograph's camera" if im is None
                     else f"({im[0]:.0f}, {im[1]:.0f}) in the photograph")
            raise ValueError(f"{kp.id} {kp.name} holds two face rays and no photograph pick. The answer is a "
                             f"pixel picked on the photograph, never a projection from the reconstruction: "
                             f"the two rays meet at a point that projects to {where}. Pick the joint on the "
                             f"photograph where your deduction puts it -- there, if the faces agree with "
                             f"it -- and `place` it `inferred`; the last ray stays beside the pick for its "
                             f"depth")
        picks = tuple((r["side"], r["frame_id"], r["u"], r["v"]) for r in recs)
        fields = dict(status=status, basis=basis, note=why, xyz=tuple(np.asarray(xyz, float).tolist()),
                      picks=picks)
        # the state first -- it can still refuse -- so a refusal leaves the record standing
        if kp.status == "planned":
            point = self.state.place(kp.id, x, y, recs[0]["frame_id"], **fields)
            verb = "placed"
        else:
            point = self.state.revise(kp.id, why, x=x, y=y, frame_id=recs[0]["frame_id"], **fields)
            verb = "moved"
        self.records.pop(kp.id, None)
        head = (f"{point.id} {point.name} {verb}, {point.status}" + (f" from {basis}" if basis else "")
                + f": {kind}. It falls at ({point.x:.0f}, {point.y:.0f}) in the photograph, "
                + self._mask_words(point.x, point.y) + ".")
        followed, refollowed = self._follow(point, why)
        fact = {}
        body = self.report(point, fact, followed=followed)
        offset = (fact.get("mirror") or {}).get("offset_px")
        if offset is not None or basis != "symmetry":
            self.at_mirror[point.id] = bool(basis == "symmetry" and offset is not None and offset <= self.FOLLOW_PX)
        for far, (d, near) in refollowed.items():
            body += (f"\n  {far} {self.state[far].name}, placed by symmetry, moved {d:.0f} px to where the "
                     f"mirror of {near} {self.state[near].name} now falls: the plane it is reflected "
                     f"through changed with this placement.")
            fact.setdefault("refollowed", {})[far] = round(d, 1)
        if self.log is not None:
            d = self.mask_distance(point.x, point.y)
            fact.update(verb=verb, x=round(float(point.x), 2), y=round(float(point.y), 2),
                        status=point.status, basis=basis,
                        in_mask=None if d is None else bool(d <= 0),
                        mask_px=None if d is None else round(float(d), 1))
            self.log.append("placement_fact", **fact)
        return head + body + _siblings(self.state, point)

    # -- the placement report and the findings ---------------------------------------------

    #: A far root placed by `symmetry` this close to its mirror, in photograph pixels, is taken
    #: to have accepted it and follows it from then on; the reply's mirror pixel is an integer,
    #: so a pick made on it lands within a pixel.
    FOLLOW_PX = 2.0

    def _follow(self, point, why):
        """A far root whose basis is `symmetry` follows its mirror: after any `place`, every far
        root resting on symmetry that no longer sits at its near root's mirror is moved there --
        the whole 3D point, so its record is the mirror itself and its marker kind `mirror`. Two
        things move a mirror: its near root being placed again, and the plane it is reflected
        through changing, which happens when a hub is placed again or when a second girdle
        appears. Returns `(own, others)`: `own` is {far id: px moved} for the placed point's own
        pair, said in the report's mirror line; `others` is {far id: (px moved, near id)} for
        the other pairs, said in a line of their own. A far root placed on any other basis, or
        one the model moved off its mirror on purpose, stays: only `symmetry` follows, and only
        one that took the mirror when it was placed (within `FOLLOW_PX` of it in the photograph,
        `at_mirror`): a far root the model put elsewhere on that basis is the model's, the
        symmetry finding reports its distance, and the placement itself never moves the point it
        places. What hangs below a far root does not move with it."""
        own, others = {}, {}
        st = self.state
        for _, near, far in self.girdle_pairs():
            if point.id == far or not st[near].placed or not st[far].placed:
                continue
            if st[far].basis != "symmetry" or not self.at_mirror.get(far):
                continue
            mm = self.mirror(near)
            if mm is None:
                continue
            m = mm[0]
            im = self.recon.project_to_image(m)
            if im is None or not (0 <= im[0] <= self.W and 0 <= im[1] <= self.H):
                continue
            fp = st[far]
            d = float(np.hypot(im[0] - fp.x, im[1] - fp.y))
            if d < 0.5:
                continue
            if point.id == near:
                reason = f"followed {near} {point.name}'s mirror: {why}"
            else:
                reason = (f"followed {near} {st[near].name}'s mirror after {point.id} {point.name} was "
                          f"placed: the plane it is reflected through changed")
            st.revise(far, reason, x=float(im[0]), y=float(im[1]),
                      xyz=tuple(np.asarray(m, float).tolist()), picks=None)
            if point.id == near:
                own[far] = d
            else:
                others[far] = (d, near)
        return own, others

    def marker_kind(self, point):
        """Which marker a placed point carries: `pixel+ray`, a photograph pick's ray met by one
        face ray, the joint's own depth; `mirror`, a far root that followed its near root's
        mirror, the reflected point itself; or `photograph`, a photograph pick's chord midpoint,
        for the checks only."""
        sides = [p[0] for p in (point.picks or ())]
        if any(s != "photograph" for s in sides):
            return "pixel+ray"
        if not sides and point.basis == "symmetry" and point.xyz:
            return "mirror"
        return "photograph"

    def _gap_px(self, gap, rays, xyz):
        """A rays' gap as pixels of each ray's own image."""
        return [(gap / self._face_px(r["side"]) if r["side"] != "photograph" else self._px_at(gap, xyz), r["side"])
                for r in rays]

    def _pixel_ray_words(self, p, r):
        xyz, gap = _closest_approach(p["origin"], p["direction"], r["origin"], r["direction"])
        px = ", ".join(f"{g:.0f} px in {'the photograph' if s == 'photograph' else s}" for g, s in self._gap_px(gap, [p, r], xyz))
        sd = self.signed_distance(xyz)
        inside = "inside the body" if sd > 0 else f"outside the body by {self._px_at(-sd, xyz):.0f} px"
        return (f"The photograph's ray and the ray in {r['side']} pass {px} apart; their closest approach "
                f"is {inside}: the joint's depth, with the pixel untouched.")

    # -- the mirror through the column -----------------------------------------------------

    def girdle_pairs(self):
        """`(part, near root, far root)` for every paired part whose roots come in a left/right
        pair; near is the photograph's side. Empty when the photograph looks along the body."""
        st = self.state
        if self.photo_side not in ("left", "right"):
            return []
        out = []
        for part in st.parts:
            if part == st.axial_part:
                continue
            stems = {}
            for r in st.roots_of(part):
                side = _name_side(st[r].name)
                if side:
                    stems.setdefault(st[r].name.split("_", 1)[1], {})[side] = r
            for stem, by_side in stems.items():
                if "left" in by_side and "right" in by_side:
                    out.append((part, by_side[self.photo_side], by_side[body.OPPOSITE[self.photo_side]]))
        return out

    def girdle_positions(self):
        """One point on the column per paired limb part, `(part, xyz, source)`, posterior
        first: the placed hub the part's declared roots hang from."""
        st = self.state
        out = []
        for part, near, _ in self.girdle_pairs():
            h = st.parent_of(near)
            if h is not None and st[h].placed and st[h].xyz:
                out.append((part, np.asarray(st[h].xyz, float), f"{h} {st[h].name}"))
        out.sort(key=lambda r: float(r[1] @ self.body.anterior))
        return out

    def torso_hubs(self):
        """Two or more column points that bound the torso along the body, posterior first: the
        girdle hubs once two are placed, else the axial part's placed pelvis and neck base,
        which the axial part places before any limb part is worked -- so the symmetry fit and
        the mirror's anchor exist from the first limb part on."""
        rows = self.girdle_positions()
        if len(rows) >= 2:
            return rows
        st = self.state
        col = [st.by_name(n) for n in ("pelvis", "neck_base")]
        if all(k is not None and k.placed and k.xyz for k in col):
            rows = [(k.name, np.asarray(k.xyz, float), f"column {k.id}") for k in col]
            rows.sort(key=lambda r: float(r[1] @ self.body.anterior))
            return rows
        return []

    #: Surface samples the mirror's anchor averages, area-weighted, drawn once.
    ANCHOR_POINTS = 24000

    def torso_center(self):
        """The plane's anchor: the area-weighted center of the outer surface between the torso
        hubs, `(xyz, words)`, or of the whole surface while fewer than two hubs are placed."""
        import trimesh
        if getattr(self, "_anchor_samples", None) is None:
            self._anchor_samples, _ = trimesh.sample.sample_surface(self.outer, self.ANCHOR_POINTS, seed=0)
        pts = np.asarray(self._anchor_samples, float)
        hubs = self.torso_hubs()
        if len(hubs) >= 2:
            a = np.asarray(self.body.anterior, float)
            lo, hi = float(hubs[0][1] @ a), float(hubs[-1][1] @ a)
            s_ = pts @ a
            keep = pts[(s_ >= min(lo, hi)) & (s_ <= max(lo, hi))]
            if len(keep) >= 50:
                return keep.mean(0), "the center of the torso's surface between " + " and ".join(
                    src for _, _, src in (hubs[0], hubs[-1]))
        return pts.mean(0), "the center of the body's surface"

    #: Surface points the symmetry fit reflects; the cost is linear in this.
    SYMMETRY_POINTS = 6000

    def symmetry_plane(self):
        """The torso's own sagittal plane, fitted to the mesh with no model: `(normal, center,
        yaw, roll, score)` or None while fewer than two torso hubs are placed (`torso_hubs`).

        When the body frame is the plan's coarse fallback, its left axis is a world axis that
        carries no roll or yaw of the torso and can lie along the viewing direction. So the
        normal is fitted to the mesh: the outer surface between the
        two hubs along the model's column, reflected through a candidate plane and scored by the
        mean distance from each reflected point to the surface, over yaw about the dorsal axis
        and roll about the column, then refined to the degree. The slab keeps the legs and the
        head out of the fit. Cached on the hubs' positions, so a correction that moves a hub refits."""
        girdles = self.torso_hubs()
        if len(girdles) < 2:
            return None
        key = tuple((part, src, tuple(round(float(v), 5) for v in xyz)) for part, xyz, src in girdles)
        cached = getattr(self, "_symmetry", None)
        if cached and cached[0] == key:
            return cached[1]
        from scipy.spatial import cKDTree
        t0 = time.time()
        P = [xyz for _, xyz, _ in girdles]
        a = P[-1] - P[0]
        a *= np.sign(a @ self.body.anterior) or 1.0
        a /= np.linalg.norm(a)
        V = np.asarray(self.outer.vertices, float)
        s = V @ a
        lo, hi = min(p @ a for p in P), max(p @ a for p in P)
        slab = V[(s >= lo) & (s <= hi)]
        if len(slab) > self.SYMMETRY_POINTS:
            slab = slab[np.random.default_rng(0).choice(len(slab), self.SYMMETRY_POINTS, replace=False)]
        if len(slab) < 100:
            return None
        tree = cKDTree(slab)
        c0 = slab.mean(0)
        d = self.body.dorsal - a * (self.body.dorsal @ a)
        d /= np.linalg.norm(d)
        n0 = np.cross(d, a)
        n0 *= np.sign(n0 @ self.body.left) or 1.0
        offsets = np.linspace(-0.05, 0.05, 7) * self.extent
        evaluate = lambda yaw, roll: _reflection_score(
            slab, tree, _rotation(a, roll) @ _rotation(d, yaw) @ n0, c0, offsets)
        best, (yaw, roll) = evaluate(0, 0), (0, 0)
        for y in range(-45, 46, 5):
            for r in range(-30, 31, 5):
                e = evaluate(y, r)
                if e[0] < best[0]:
                    best, (yaw, roll) = e, (y, r)
        cy, cr = yaw, roll
        for y in range(cy - 4, cy + 5):
            for r in range(cr - 4, cr + 5):
                e = evaluate(y, r)
                if e[0] < best[0]:
                    best, (yaw, roll) = e, (y, r)
        score, n, c = best
        result = (n, c, yaw, roll, score / self.extent)
        self._symmetry = (key, result)
        if self.log is not None:
            self.log.append("symmetry_plane", hubs=[f"{part}: {src}" for part, _, src in girdles],
                            points=int(len(slab)), yaw=yaw, roll=roll,
                            score=round(score / self.extent, 5), normal=[round(float(v), 5) for v in n],
                            center=[round(float(v), 5) for v in c], seconds=round(time.time() - t0, 1))
        return result

    def mirror(self, near_id):
        """The near girdle joint reflected through the column's sagittal plane -- the plane
        through the **body's axis**, normal to the animal's left axis. Not through the column
        node the joint hangs from: that node is only what pairs the two roots, and anchoring
        the plane on its marker would import the marker's own error. Returns `(xyz, note)` or
        None. The depth of the near joint is its own when its record holds a
        ray, and its ray's entry into the outer wall when its pick is the photograph's alone;
        the note says which, and which marker the column node rests on."""
        st = self.state
        p = st[near_id]
        hub = st.parent_of(near_id)
        if hub is None or not p.placed or not st[hub].placed or not st[hub].xyz:
            return None
        n, normal_from = self.body.left, "the body frame"
        # The normal is the frame's left axis while the frame came from the reconstruction's
        # native axes, which passed the trunk check. When it is the plan's coarse fallback it is
        # a world axis with no roll or yaw of the body in it, so the normal is fitted to the
        # torso's own symmetry instead (`symmetry_plane`). Not applied over a native frame, whose
        # left axis is the more accurate normal of the two.
        if self.body.source == "plan":
            fitted = self.symmetry_plane()
            if fitted is not None:
                n = fitted[0]
                normal_from = (f"the torso's own symmetry, yaw {fitted[2]:+d} and roll {fitted[3]:+d} "
                               f"deg from the plan's frame")
        # The plane passes through the body's own middle (`torso_center`), not through the
        # column node's marker, whose chord midpoint sits off the midline on an oblique view.
        c, through = self.torso_center()
        if self.marker_kind(p) == "pixel+ray" and p.xyz:
            q = np.asarray(p.xyz, float)
            note = f"{p.id}'s own depth" + self._depth_words(p)
        else:
            o, d = self.recon.ray_through_pixel(p.x, p.y)
            ch = self._chords(o, d)
            if not ch:
                return None
            q = o + d * ch[0][0]
            note = f"{p.id}'s depth taken at the near surface, since its record holds no ray"
        note += f"; the plane through {through}, its normal from {normal_from}"
        m = q - 2.0 * float(np.dot(q - c, n)) * n
        # How much of the reflection the picture sees. On a body seen from its side the
        # reflection runs along the viewing direction and moves the pixel almost not at all,
        # which is why the placement stage's precedence puts what shows before the mirror. Said
        # here, per view, so the model and the critics read that premise as a number.
        total = self._px_at(float(np.linalg.norm(m - q)), (m + q) / 2)
        pq, pm = self.recon.project_to_image(q), self.recon.project_to_image(m)
        across = (f"{np.hypot(pm[0] - pq[0], pm[1] - pq[1]):.0f}" if pq is not None and pm is not None
                  else "an unknown number")
        note += f"; the reflection moves the joint {total:.0f} px, {across} of them across the picture"
        return m, note

    def _mirror_words(self, m):
        """Whether a mirrored point falls inside the body, and what it means when it does not:
        the near root's own depth, not symmetry, is what put it there."""
        sd = self.signed_distance(m)
        if sd > 0:
            return f"and is inside the body by {self._px_at(sd, m):.0f} px."
        return (f"and lies {self._px_at(-sd, m):.0f} px outside the body -- which says the near root was "
                f"placed too shallow, since a point just under the near surface mirrors to just beyond "
                f"the far one; pick the near root deeper and this follows it, rather than abandoning it.")

    def _chain(self, root):
        """The keypoints below a root while each has one child: a limb's chain."""
        kids = children_of(self.state)
        out = [root]
        while len(kids.get(out[-1], [])) == 1:
            out.append(kids[out[-1]][0])
        return out

    def _rays_of(self, point):
        """The rays of a placed point's record, recomputed from the frames it named."""
        out = []
        for side, frame_id, u, v in (point.picks or ()):
            try:
                o, d, x, y = self._ray_through(self.reg, frame_id, u, v)
            except KeyError:
                continue
            out.append({"side": side, "frame_id": frame_id, "origin": o, "direction": d, "x": x, "y": y})
        return out

    def report(self, point, fact=None, followed=None):
        """The placement report: the marker's kind, the mask, the rays' gap, the mirror, and
        whether the marker is inside the body.

        When `fact` is a dict it is filled with the same numbers this prose is built from, so
        the record and what the model read come from one computation and cannot drift. The
        reply itself is not logged anywhere -- `tool_call` keeps only args and status -- so
        without this the mirror and the rays' gap are computed, shown once and lost.
        """
        followed = followed or {}
        part = self.state.part_of(point.id)
        if fact is not None:
            fact.update(id=point.id, name=point.name, kind=self.marker_kind(point), part=part)
        line = ""
        if self.marker_kind(point) == "pixel+ray":
            rays = self._rays_of(point)
            if len(rays) == 2:
                _, gap = _closest_approach(rays[0]["origin"], rays[0]["direction"],
                                           rays[1]["origin"], rays[1]["direction"])
                per_face = self._gap_px(gap, rays, point.xyz)
                gaps = ", ".join(f"{g:.0f} px in {'the photograph' if s == 'photograph' else s}"
                                 for g, s in per_face)
                line += f"\n  Its two rays passed {gaps} apart."
                if fact is not None:
                    fact["rays_gap_px"] = [[round(float(g), 1), sd_] for g, sd_ in per_face]
        if fact is not None:
            frac = self.depth_fraction(point)
            if frac is not None:
                fact["depth_fraction"] = round(frac, 3)
        # The mirror is printed whenever either root of a girdle pair is placed: a correction
        # to a far root already placed needs the mirror in front of it.
        for _, near, far in self.girdle_pairs():
            if point.id not in (near, far):
                continue
            mm = self.mirror(near)
            if mm is None:
                continue
            m, note = mm
            im = self.recon.project_to_image(m)
            hub = self.state.parent_of(near)
            far_side = body.OPPOSITE[self.photo_side]
            if im is not None and far_side in self.faces:
                # On a plain side view the far side's face looks back along the photograph's line
                # of sight and its ray would give the far root little depth (`MIN_DEPTH_ANGLE`): the
                # mirror is given in the face that crosses it most.
                sight = self.recon.ray_through_pixel(*im)[1]
                crossing = self._depth_faces(sight)
                if far_side not in crossing:
                    far_side = max(crossing, key=lambda s: _line_angle(
                        -np.asarray(self.faces[s]["cam"]["back"], float), sight))
            uv = self.project_into(m, self.faces[far_side]["frame_id"]) if far_side in self.faces else None
            where = "behind the photograph's camera" if im is None else f"({im[0]:.0f}, {im[1]:.0f}) in the photograph"
            if uv is not None:
                where += f" and ({uv[0]:.0f}, {uv[1]:.0f}) in {self.faces[far_side]['frame_id']}, the {far_side} face"
            head_ = (f"\n  Its mirror across the body's axis, for the far root {far} "
                     f"{self.state[far].name} that hangs from {hub} {self.state[hub].name}: it would sit "
                     f"at {where} ({note}), ")
            if fact is not None:
                fact["mirror"] = {
                    "near": near, "far": far, "hub": hub, "face_side": far_side, "note": note,
                    "xyz": [round(float(v), 5) for v in m],
                    "image": None if im is None else [round(float(im[0]), 1),
                                                      round(float(im[1]), 1)],
                    "face": None if uv is None else [round(float(uv[0]), 1),
                                                     round(float(uv[1]), 1)],
                    "offset_px": (round(float(np.hypot(im[0] - point.x, im[1] - point.y)), 1)
                                  if point.id == far and im is not None else None)}
            if point.id == near and self.state[far].placed and im is not None:
                # Unless it followed the mirror (`_follow`), the far root stays where it was
                # when the near root moves, and the reply says how far it now sits from the
                # new mirror.
                fp = self.state[far]
                gap_far = float(np.hypot(im[0] - fp.x, im[1] - fp.y))
                if far in followed:
                    head_ += (f"{far} {fp.name}, placed by symmetry, moved with this root to its new mirror, "
                              f"{followed[far]:.0f} px from where it stood, ")
                else:
                    head_ += (f"{far} {fp.name}, placed {'by ' + fp.basis if fp.basis else fp.status}, now "
                              f"sits {gap_far:.0f} px from it and did not move with this root, ")
                if fact is not None:
                    fact["mirror"]["far_from_mirror_px"] = round(gap_far, 1)
                    if far in followed:
                        fact["mirror"]["far_followed_px"] = round(followed[far], 1)
            if point.id == far and im is not None:
                gap = float(np.hypot(im[0] - point.x, im[1] - point.y))
                head_ = (f"\n  The mirror of {near} {self.state[near].name} across the body's axis "
                         f"falls at {where} ({note}), {gap:.0f} px from where you have "
                         f"just put this point, ")
            line += head_ + f"{self._mirror_words(m)} A fact to read against the photograph, not a placement."
        sd = self.signed_distance(point.xyz)
        body_words = "inside the body" if sd > 0 else f"outside the body by {self._px_at(-sd, point.xyz):.0f} px"
        if fact is not None:
            fact["inside_body"] = bool(sd > 0)
            fact["outside_body_px"] = (0.0 if sd > 0
                                       else round(float(self._px_at(-sd, point.xyz)), 1))
        line += f"\n  The marker is {body_words}."
        return line

    #: How a marker's position was arrived at, in the words every reader of a position gets.
    #: One source, because the findings and the critic's listing must say the same thing, and a
    #: position whose depth was never measured must say so.
    MARKER_WORDS = {"pixel+ray": "a photograph pick with a ray, the joint's own depth",
                    "photograph": "a photograph pick's chord midpoint, not the joint",
                    "mirror": "its near root's mirror through the body's axis, followed"}

    def marker_words(self, point):
        """What kind of marker a position rests on, for any reader of that position."""
        return self.MARKER_WORDS[self.marker_kind(point)]

    def findings(self, part=None):
        """Computed checks of the placements against the mask, the rays and the mirror, as text
        lines for the closing turn and the critics -- information, never verdicts. `part`
        scopes them to that part's keypoints. Every line that reads a marker's position says
        which kind of marker it rests on."""
        st = self.state
        lines = []
        placed = [p for p in st.placed() if p.xyz and (part is None or p.id in st.parts.get(part, []))]
        rests = lambda p: f" (marker: {self.marker_words(p)})"
        # the parts with a left and a right root: the limbs the segment lines are for
        paired = {part for part in st.parts
                  if {"left", "right"} <= {_name_side(st[r].name) for r in st.roots_of(part)}}
        for p in placed:
            # misfit: the photograph decides; the mask is its silhouette. A photograph pick
            # outside the mask is not reported: the mask can leave out an extremity.
            dist = self.mask_distance(p.x, p.y)
            if dist is not None and dist > 0 and self.marker_kind(p) == "mirror":
                lines.append(f"  - misfit: {p.id} {p.name}'s projection lies {dist:.0f} px outside the mask -- "
                             f"the reconstruction and the photograph disagree there, and the photograph "
                             f"decides; the placement rests on mesh where the photograph shows no animal.")
            # disagreement: the two rays' gap, a number and never a threshold
            if self.marker_kind(p) == "pixel+ray":
                rays = self._rays_of(p)
                if len(rays) == 2:
                    _, gap = _closest_approach(rays[0]["origin"], rays[0]["direction"],
                                               rays[1]["origin"], rays[1]["direction"])
                    gp = self._gap_px(gap, rays, p.xyz)
                    px = [g for g, _ in gp]
                    if max(px) >= 0.5:      # rays that meet to the pixel disagree about nothing
                        gaps = ", ".join(f"{g:.0f} px in {'the photograph' if s == 'photograph' else s}" for g, s in gp)
                        lines.append(f"  - disagreement: {p.id} {p.name}'s two rays passed {gaps} apart; the "
                                     f"marker is between them.")
        # symmetry, in numbers: a far girdle joint against the mirror of its near counterpart
        # through the column; and each far segment's length over its near pair's
        in_scope = lambda i: part is None or i in st.parts.get(part, [])
        for pn, near, far in self.girdle_pairs():
            if in_scope(far) and st[near].placed and st[far].placed:
                mm = self.mirror(near)
                if mm is not None:
                    m, note = mm
                    im = self.recon.project_to_image(m)
                    if im is not None:
                        dist = float(np.hypot(im[0] - st[far].x, im[1] - st[far].y))
                        hub = st.parent_of(near)
                        claim = f"basis {st[far].basis}" if st[far].basis else st[far].status
                        lines.append(f"  - symmetry: {far} {st[far].name} ({claim}) sits {dist:.0f} px from the mirror "
                                     f"of {near} {st[near].name} across the body's axis, the pair hanging from "
                                     f"{hub} {st[hub].name}, which "
                                     f"falls at ({im[0]:.0f}, {im[1]:.0f}) in the photograph ({note}), "
                                     f"{self._mirror_words(m)}{rests(st[far])}")
            # a mirror used where the photograph shows the limb: the placement stage's
            # precedence puts what shows before the mirror, and the harness can see which
            # points the model recorded as seen. Only the next joint counts: what shows
            # overrides the mirror when it reaches the root in one step.
            if in_scope(far) and st[far].placed and st[far].basis == "symmetry":
                seen = [i for i in children_of(st).get(far, []) if st[i].status == "observed"]
                if seen:
                    names = ", ".join(f"{i} {st[i].name}" for i in seen)
                    lines.append(f"  - mirror over a visible limb: {far} {st[far].name} rests on symmetry while "
                                 f"{names}, the next joint along, {'is' if len(seen) == 1 else 'are'} observed "
                                 f"in the photograph; what shows fixes the pixel, and the mirror is a check on "
                                 f"the depth.{rests(st[far])}")
            if in_scope(far) or in_scope(near):
                nc, fc = self._chain(near), self._chain(far)
                # image lengths only: the answer is the photograph pixel, not the 3D position
                segs = []
                for k in range(min(len(nc), len(fc)) - 1):
                    a, b, c, d = nc[k], nc[k + 1], fc[k], fc[k + 1]
                    if not all(st[i].placed for i in (a, b, c, d)):
                        continue
                    ln = float(np.hypot(st[a].x - st[b].x, st[a].y - st[b].y))
                    lf = float(np.hypot(st[c].x - st[d].x, st[c].y - st[d].y))
                    stem = lambda i: st[i].name.split("_", 1)[-1]
                    if ln > 1e-6:
                        segs.append(f"{stem(a)}\u2013{stem(b)} {lf / ln:.2f}")
                if segs:
                    far_side, near_side = body.OPPOSITE[self.photo_side], self.photo_side
                    lines.append(f"  - paired segments, {far_side} over {near_side}, image lengths: " + ", ".join(segs)
                                 + ". Foreshortening can shorten one side; the photograph decides.")
        # segments along one limb chain, in image pixels: the proportions along a limb, which
        # the paired line cannot carry when the other side is pruned. Image lengths only: a
        # marker from a photograph pick carries no depth, so a 3D length with such an end means
        # nothing. Limbs only: a limb's segments are bones with
        # proportions the reader knows, while the column's and the tail's intervals are the
        # model's own declaration spacing and carry no expectation. A limb is a part whose roots
        # come in a left and a right pair, as the side checks have it; the chain is followed
        # from the root through the part's own keypoints while each has one; a segment with an
        # unplaced end is not listed. A part critic sees a chain only with two or more segments,
        # since one says nothing about proportion within the limb; the skeleton critic, which
        # sees every limb at once, gets one-segment chains too, so it can read the limbs against
        # each other and against the animal's build.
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
                segs = [f"{stem(st[a].name)}\u2013{stem(st[b].name)} {float(np.hypot(st[a].x - st[b].x, st[a].y - st[b].y)):.0f}"
                        for a, b in zip(chain, chain[1:]) if st[a].placed and st[b].placed]
                if len(segs) >= (1 if part is None else 2):
                    lines.append(f"  - segments along {part_name} from {r} {st[r].name}, image lengths: " + ", ".join(segs)
                                 + " px. Foreshortening shortens a segment that runs toward or away from the camera; "
                                 "the photograph decides.")
        # a joint pruned above a placed child: the prune refusal sees only what was already
        # placed. Not for a joint pruned as off-frame, where the child that re-enters the
        # picture constrains nothing and the gap is the picture's own.
        for p in st:
            if p.status == "pruned" and p.reason != "off_frame" and (part is None or p.id in st.parts.get(part, [])):
                below = [i for i in descendants_of(st, p.id) if st[i].placed]
                if below:
                    names = ", ".join(f"{i} {st[i].name}" for i in below)
                    lines.append(f"  - pruned above a placed child: {p.id} {p.name} is pruned while {names} below it "
                                 f"{'is' if len(below) == 1 else 'are'} placed; a placed descendant constrains the "
                                 f"joint above it (basis `child`).")
        return lines

    def remove_marker(self, kp_id):
        """Forget an open record when a keypoint is pruned. Markers are drawn from the state,
        so there is nothing else to remove."""
        self.records.pop(kp_id, None)

    #: The tools the model reaches the scene through; `bind` serves exactly these.
    TOOLS = ("describe_target", "pick", "place")

    def bind(self):
        return {name: getattr(self, name) for name in self.TOOLS}


def _rotation(axis, deg):
    """Rodrigues: the matrix rotating by `deg` about the unit vector `axis`."""
    t = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def _reflection_score(slab, tree, n, c0, offsets):
    """How well the plane with normal `n` mirrors `slab` onto itself, at the best of the
    `offsets` along `n` from `c0`: `(mean nearest distance, n, center)`. `tree` indexes `slab`."""
    best = None
    for t in offsets:
        c = c0 + n * t
        refl = slab - 2.0 * ((slab - c) @ n)[:, None] * n
        sc = float(tree.query(refl, k=1, workers=4)[0].mean())
        if best is None or sc < best[0]:
            best = (sc, n, c)
    return best


def _name_side(name):
    """The side a keypoint's name says, by its `left_` or `right_` prefix; None for a name
    that says none."""
    for side in ("left", "right"):
        if name.startswith(side + "_"):
            return side
    return None


def _line_angle(d1, d2):
    """Degrees between two lines of sight, whichever way along them: a face looking back at the
    camera is as parallel to the photograph's ray as one looking with it."""
    c = abs(float(np.dot(d1, d2))) / float(np.linalg.norm(d1) * np.linalg.norm(d2))
    return math.degrees(math.acos(min(1.0, c)))


def _closest_approach(o1, d1, o2, d2):
    """The midpoint of the shortest segment between two rays, and its length."""
    d1 = d1 / np.linalg.norm(d1); d2 = d2 / np.linalg.norm(d2)
    w = o1 - o2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        t1, t2 = 0.0, e / c
    else:
        t1 = (b * e - c * d) / den
        t2 = (a * e - b * d) / den
    p1, p2 = o1 + d1 * t1, o2 + d2 * t2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))
