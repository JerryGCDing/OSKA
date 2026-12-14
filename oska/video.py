"""Render a 3D trajectory log as a video: what the agent looked at, in which image, and why.

    python -m oska.video RUN_DIR [--out OUT.mp4] [--still SECONDS]

The camera is a **(root, rect)** pair: it *moves* within a root and *cuts* between roots. An
orthographic view of the reconstruction is registered as a root of its own (no parent, offset
(0, 0), scale 1), so a rect alone cannot say which image it lies in: read against the
photograph, an orthographic view would be its top-left corner.

Three panels and a strip. Reasoning and actions stream into the top left; under them a strip
of the seven images -- the photograph and the six orthographic views -- with the one on stage
lit, which answers "what else is there" without splitting the stage; the bottom left is the
camera; the right is a live legend of the plan.

Nothing is stored to make this work. Frame geometry comes from the `frame` events, the
orthographic-view cameras from the `view` events, and `SkeletonState.from_log(upto=…)` gives the
state as it stood at any event. A marker's place in an orthographic view is *computed*, by the
same orthographic projection `scene._project_face` uses, from the camera the `view` event
recorded -- so drawing markers needs neither Blender nor the mesh nor the .npz.

Tool calls the framework rejects are deliberately not shown.
"""

import collections
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from .frames import FrameRegistry
from .state import SkeletonState
from .tools import _font
from .trajectory import TrajectoryLog, replay_geometry

# ------------------------------------------------------------------------------- appearance

CANVAS = (1280, 720)
LEGEND_W = 320
TEXT_H = 220
STRIP_H = 88
LEFT_W = CANVAS[0] - LEGEND_W
STRIP_Y = TEXT_H
IMAGE_BOX = (0, TEXT_H + STRIP_H, LEFT_W, CANVAS[1])     # left, top, right, bottom

#: The largest a context cell is drawn. Cells shrink below this only when the context has
#: grown too wide to hold them all, so for most of a run they are a fixed size and a cell does
#: not move under the outline as the next image arrives.
THUMB = (120, 80)
THUMB_PITCH = 136
STRIP_PAD = 10
#: A card slides into its slot, or out of it, in this long, and the cells to its right close
#: up over the same span. Decelerating: it leaves fast and settles slowly, so the eye is
#: carried to where the card ends rather than to the moment it started moving.
SLIDE_SECS = 0.42

BG = (14, 14, 17)
PANEL = (22, 22, 27)
RULE = (48, 48, 56)
TEXT = (226, 226, 232)
DIM = (126, 126, 138)
ACCENT = (255, 208, 64)
SUBTASK = (232, 72, 72)                              # the branch outline
CRITIC = (240, 168, 48)                              # judging, not doing
OBSERVED = (255, 255, 255)
BONE = (120, 190, 255)
PRUNED = (150, 150, 158)
#: The framework speaking rather than the model: its measurements of a placement.
HARNESS = (120, 200, 235)
#: Where a joint's mirror through the column falls. A fact to read against the photograph and
#: never a placement, so it is drawn as an open cross and never as a mark.
MIRROR = (255, 120, 200)
MARK_ALPHA_DURING, MARK_ALPHA_FINAL = 130, 255

FPS = 24
#: A fast reveal, not a performance. A passage still being typed is harder to read, so at
#: 160 cps a 225-character passage is whole in 1.4 s and is then simply held.
TYPE_CPS = 160
READ_CPS = 18
MAX_DWELL = 4.0
#: What fraction of comfortable reading time (`READ_CPS`) a passage is given: **skim pace**.
#: A viewer who wants to read a passage pauses. Set it to 1.0 for a film readable at playback
#: speed.
SKIM = 0.6
#: A short passage still needs long enough to land.
MIN_TYPED_SECS = 2.5
REASON_ROWS = 7
MOVE_SECS = 0.8
#: A cut is not a move: a flight between two images would falsely imply they are adjacent.
#: A cut is in two movements, because the agent works in one image at a time and the question
#: a cut has to answer is *which* image it has moved to. First the outline travels across the
#: context to the image being opened; then that image grows out of its own preview, zooming
#: and translating until it fills the stage in the working layout. A hard cut would show the
#: new image with no account of where in the context it came from.
CUT_OUTLINE_SECS = 0.34
CUT_ZOOM_SECS = 0.62
CUT_SECS = CUT_OUTLINE_SECS + CUT_ZOOM_SECS
ACTION_GAP = 0.3
VIEW_PAD = 1.22
TONE_SECS = 0.5

#: The segmentation, made visible: one ripple traveling out from the pixel the model clicked,
#: lighting the silhouette as its wavefront crosses it. A single expanding band: the mask grew
#: from *that* click, so it has an origin and it passes once.
RIPPLE_SECS = 1.1
#: Half-width of the band, in photograph pixels.
RIPPLE_SIGMA = 44.0
#: What the swept interior keeps once the wavefront has passed, so the mask is still legible
#: behind the ripple rather than going dark again.
RIPPLE_TRAIL = 0.30
RIPPLE_PEAK = 0.9
#: How the wavefront's radius is eased, as the exponent of a decelerating curve. A gentle
#: decelerate keeps the wave moving for most of the beat, which is what makes it read as
#: traveling at all.
RIPPLE_EASE = 1.4
#: The click itself lands as a blob: a filled dot that overshoots its size and settles, with
#: the crosshair's arms extending after it. Without it the marker would be present from the
#: first frame, and the ripple would appear to travel out of a crosshair that had always been
#: there rather than out of a click that had just happened.
CLICK_POP_SECS = 0.34
CLICK_R = 7.0
#: The asset, rendered through the photograph's own camera at the photograph's own size, so it
#: lands registered on the animal and the dissolve reads as the photograph becoming the
#: reconstruction. It is shown on the stage and never enters the context: the model is not
#: handed it as an image to work in.
FADE_SECS = 1.5

#: Tools whose effect is logged as its own event, which the film renders instead of the raw
#: call. `place` is here; without it every placement would be rendered twice.
#: `declare_keypoints` writes a `plan_amend`, `prune_keypoint` a `keypoint_revise`.
SPEAKS_FOR_ITSELF = frozenset({"plan_skeleton", "place", "declare_keypoints",
                               "prune_keypoint", "refine_region", "choose_mask"})

#: The six orthographic views, in the order the strip shows them, after the photograph.
SIDES = ("dorsal", "ventral", "left", "right", "anterior", "posterior")


@dataclass
class Beat:
    """One thing that happens, and how long the film spends on it."""

    t0: float
    dur: float
    kind: str
    line: str = ""
    cps: float = TYPE_CPS
    style: str = "action"                            # action | reason | stage | critic | harness
    subtask: str | None = None
    #: (root frame id, world rect within that root).
    shot: tuple | None = None
    highlight: tuple | None = None                   # a region to outline without moving to it
    final: bool = False
    tag: str | None = None
    ctx: int = 0
    dropped: int = 0
    kept: int = 0
    tone: tuple | None = None
    upto: int = 0
    typed: bool = False
    #: (landmark id, previous {x, y, xyz}, new {x, y, xyz}) for a revision that moved a point.
    #: Both are carried because a 3D revision may move the marker in an orthographic view
    #: while leaving the photograph's pixel exactly where it was -- a revised ray changes the
    #: depth and nothing else -- and that asymmetry is the content of the revision.
    moved: tuple | None = None
    #: (root, (u, v)) of the pixel a `pick` named, drawn while its beat runs.
    pick: tuple | None = None
    #: (root, rect) the camera was showing when this cut was issued. The stage holds it for
    #: the first movement, while the outline travels, and it is the backdrop the opening image
    #: grows over in the second.
    from_shot: tuple | None = None
    #: The `placement_fact` for this placement, when the run recorded one. Carries the mirror,
    #: which is a position and so can be drawn rather than only said.
    fact: dict | None = None
    #: `(root, (u, v))` -- the pixel the model clicked, landing as a blob on this beat and
    #: standing still on the beats after it. The click is its own beat because the ripple runs
    #: *out of* it: a blob popping while the wave is already traveling reads as one event
    #: happening twice, rather than as a cause and its effect.
    click: tuple | None = None
    #: `(root, (u, v), mask key)` -- run a segmentation ripple from that pixel of that image,
    #: clipped to the mask. The wavefront's radius is driven by the beat's own progress.
    ripple: tuple | None = None
    #: `(root, rect)` the stage was showing before a dissolve; see FADE_SECS.
    fade_from: tuple | None = None
    #: This beat's framing is the film's own, chosen to make something legible, and not a view
    #: the agent was ever given. The field-of-view outline is suppressed on it: that outline
    #: means "the boundary of what the model can see", and over an invented rectangle it is a
    #: claim about the run that is not true.
    staged: bool = False


@dataclass
class Film:
    beats: list = field(default_factory=list)
    duration: float = 0.0
    registry: object = None
    events: list = field(default_factory=list)
    instance_id: str = ""
    #: root frame id -> the image it is. `f0` is the photograph; the rest are renders of the
    #: orthographic views.
    images: dict = field(default_factory=dict)
    #: root frame id -> the `view` event, which carries the orthographic camera and caption.
    cams: dict = field(default_factory=dict)
    #: root frame id -> the side it shows, for the strip and for captions.
    side_of: dict = field(default_factory=dict)
    #: What the model is holding, as transitions rather than a set: `(t, "add"|"drop", root,
    #: label)` in film seconds. Images arrive *and leave* -- a run opens with the photograph
    #: alone, gains SAM 3's candidate masks when it clicks and loses the ones it did not
    #: choose, gains the six orthographic views when the reconstruction is rendered -- so the
    #: panel is the context at that moment, not a catalog of everything the run ever saw.
    #:
    #: In seconds and not in log sequence numbers, because several beats can share a sequence.
    context_t: list = field(default_factory=list)
    #: mask key -> an L image the size of the image it belongs to, 255 inside the silhouette.
    masks: dict = field(default_factory=dict)
    #: mask key -> the distance-from-click field, built once; see `_ripple_alpha`.
    ripple_cache: dict = field(default_factory=dict)
    #: `(root, w, h)` -> (lit thumbnail, dimmed thumbnail). Filled on demand by `_thumb` and
    #: keyed by size, because the cells shrink when the context outgrows the strip.
    #: The strip never changes but for which cell is lit, so there is nothing to recompute.
    thumbs: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------- geometry

def _world_rect(frame):
    """The region of its own root that a frame shows."""
    return (frame.offset_x, frame.offset_y,
            frame.offset_x + frame.width / frame.scale_x,
            frame.offset_y + frame.height / frame.scale_y)


def _roots(geometry):
    """`{frame_id: root frame id}`. An orthographic view is its own root; so is the photograph."""
    out = {}

    def resolve(fid, seen=()):
        if fid in out:
            return out[fid]
        f = geometry.get(fid)
        if f is None or f.parent_id is None or f.parent_id in seen:
            out[fid] = fid
            return fid
        out[fid] = resolve(f.parent_id, seen + (fid,))
        return out[fid]

    for fid in geometry:
        resolve(fid)
    return out


def _project(p, cam):
    """World point -> pixel of an orthographic view; `scene._project_face`."""
    right, up, back = (np.asarray(cam[k], float) for k in ("right", "up", "back"))
    pos = np.asarray(cam["center"], float) + back * cam["distance"]
    px = cam["ortho"] / cam["width"]
    d = np.asarray(p, float) - pos
    return cam["width"] / 2 + float(d @ right) / px, cam["height"] / 2 - float(d @ up) / px


def _apply_pick(recs, side, frame_id, u, v, replaces):
    """The record after this pick, and the ray it now pairs with -- `scene.pick`'s own rules.

    Mirrored rather than imported, because `scene` needs the Blender session and the mesh.
    Only two things here matter to the film: which picks survive, and whether the result is a
    pair of rays. `replaces` is consulted **only when two rays are already held**: the model
    may pass `replaces` on the second pick too, and applying it unconditionally would drop the
    first ray of the pair. Conversely, a ray arriving beside a photograph pick *replaces* the
    held ray rather than pairing with it, because the pixel stays the answer and the ray is
    only its depth, so captioning that "completes the pair" would mislabel the distinction
    the method rests on.

    Returns `(records, partner)`, where `partner` is the other ray of a pair this pick just
    formed or revised, and None when the record is anything else.
    """
    rec = (side, frame_id, u, v)
    photo = [r for r in recs if r[0] == "photograph"]
    held = {r[0]: r for r in recs if r[0] != "photograph"}
    if side == "photograph":
        # a photograph pick keeps one ray beside it, the last picked
        if len(held) > 1:
            held = {k: held[k] for k in list(held)[-1:]}
        return [rec] + list(held.values()), None
    if photo:
        if side not in held and held:
            del held[next(iter(held))]
        held[side] = rec
        return photo + list(held.values()), None
    revising = side in held
    if revising or len(held) < 2:
        held[side] = rec
    elif replaces in held:
        del held[replaces]
        held[side] = rec
    else:
        # the framework refuses this; the call would not be logged `ok`, so it cannot arrive
        held[side] = rec
    out = list(held.values())
    partner = next((r for r in out if r[0] != side), None) if len(out) == 2 else None
    return out, partner


def _close_record(record, e):
    """Forget a landmark's open record: it has been committed, or the landmark is pruned.

    `scene` pops the record on the place path *and* the revise path (one `pop` after both),
    and again when a landmark is pruned.

    Keyed by every spelling the model may have used, since `pick` takes "a keypoint by id
    (`k4`) or name" and the record is keyed by whichever arrived.
    """
    for key in (e.get("id"), e.get("name"), (e.get("now") or {}).get("name"),
                (e.get("previous") or {}).get("name")):
        if key:
            record.pop(key, None)


# ------------------------------------------------------------------------------- timeline

def _typing(text):
    """(duration, characters per second) for a passage: revealed fast, then held at skim pace.

    Duration is a function of reading time alone, not of how long the reveal takes -- which is
    what keeps the two decisions separate.
    """
    n = max(1, len(text))
    return max(MIN_TYPED_SECS, SKIM * n / READ_CPS), TYPE_CPS


def _route(picks):
    """What a placement was made of, in words.

    Two records reach `place`: a pixel on the photograph, and that pixel with a ray beside it
    giving the joint its own depth. `scene.place` refuses a record without a photograph pick.
    """
    if not picks:
        return ""
    sides = [p[0] for p in picks]
    if len(picks) == 1:
        return "the photograph's pixel"
    ray = next(s for s in sides if s != "photograph")
    return f"the photograph's pixel · depth from a ray in {ray}"


def build_film(run_dir):
    """`run_dir` is one run's directory; `trajectory.jsonl` and `renders/` are required."""
    run_dir = Path(run_dir)
    log_path = run_dir / "trajectory.jsonl" if run_dir.is_dir() else run_dir
    base = log_path.parent
    events = TrajectoryLog.read(log_path)
    header = events[0]
    reg = FrameRegistry.from_path(header["image"])
    iid = next((e["instance_id"] for e in events if e.get("instance_id")), "instance")
    geometry = replay_geometry(events)
    roots = _roots(geometry)
    tones = _tone_lineage(events, geometry)

    images = {reg.ROOT_ID: reg.root().image}
    cams, side_of = {}, {reg.ROOT_ID: "photograph"}
    #: Built from the log's own grants and discards, each recorded at the second the film
    #: reaches it.
    context = [(0.0, "add", reg.ROOT_ID, "photograph")]
    for e in events:
        if e["event"] != "view" or e.get("kind") != "face":
            continue
        images[e["frame_id"]] = _face_image(e, base)
        cams[e["frame_id"]] = e
        side_of[e["frame_id"]] = e["side"]

    #: The mask stage, if the run ran one. It is written at `choose_mask`, but it carries every
    #: round, so the clicks that came before can be drawn where they happened.
    recon = next((e for e in events if e["event"] == "reconstruction"), None)
    masks, cand_of = {}, {}
    if recon:
        rounds = recon.get("clicks") or []
        ch = recon.get("chosen") or {}
        for r, rd in enumerate(rounds):
            best = (ch.get("candidate") if r == len(rounds) - 1
                    else int(np.argmax(rd.get("scores") or [0])))
            for i, mpath in enumerate(rd.get("masks") or []):
                if Path(mpath).exists():
                    key = f"cand{r}.{i}"
                    images[key] = _candidate_image(reg.root().image, mpath)
                    side_of[key] = f"cand {i}"
                    cand_of.setdefault(r, []).append(key)
            #: the ripple runs under the mask the round was answered with -- the chosen one for
            #: the round chosen from, the best-scoring otherwise, which is a stand-in
            pick = (rd.get("masks") or [None] * 3)[best] if best is not None else None
            if pick and Path(pick).exists():
                masks[f"seg{r}"] = Image.open(pick).convert("L").resize(reg.root().image.size)

    #: landmark id -> the `placement_fact` the framework logged beside each placement, in order.
    #: A revision writes another, so they are taken in turn rather than by lookup.
    facts = collections.defaultdict(list)
    for e in events:
        if e["event"] == "placement_fact":
            facts[e.get("id")].append(e)

    beats, t = [], 0.0
    tone = (False, 1.0, 1.0)
    subtask = None
    opened = collections.Counter()
    label = None
    batch = {"n": 0, "i": 0}
    #: Where the camera actually is, as `(root, rect)` and not a frame id: the camera is also
    #: moved to rectangles no frame describes -- the instance box a critic judges. Every beat
    #: that carries a shot updates this, so the two cannot drift.
    cam_root, cam_rect = reg.ROOT_ID, _world_rect(reg.root().frame)
    subject_rect = None
    ctx = 0
    #: landmark id -> [(side, frame_id, u, v)] as the picks arrive, so that the pick which
    #: completes a pair can be recognized while it happens rather than after `place`.
    record = collections.defaultdict(list)

    def shot_of(fid):
        return roots.get(fid, reg.ROOT_ID), _world_rect(geometry[fid])

    def look_at(fid):
        nonlocal tone
        tone = tones.get(fid, (False, 1.0, 1.0))

    def context_at(op, root, label):
        """An image enters or leaves the model's hands, at the second the film is at."""
        context.append((t, op, root, label))

    def add(kind, dur, **kw):
        nonlocal t, cam_root, cam_rect
        kw.setdefault("ctx", 0 if kind in ("enter", "fold", "open") else ctx)
        if label is not None:
            kw.setdefault("tag", label)
        if kw.get("shot"):
            cam_root, cam_rect = kw["shot"]
        beats.append(Beat(t0=t, dur=dur, kind=kind, subtask=subtask, **kw))
        t += dur

    def go(fid, pace=1.0, caption=False, **kw):
        """Point the camera at `fid`: a move inside the image it is in, a cut between images.

        `caption` names the image arrived in, and only when the image actually changes.
        """
        here, was = cam_root, cam_rect
        there, rect = shot_of(fid)
        same = (here == there)
        moved = not same or was != rect
        look_at(fid)
        if caption and not same:
            kw.setdefault("line", _caption(side_of, roots, fid))
            kw.setdefault("style", "stage")
        if not moved and not kw.get("line"):
            return None
        kind = "move" if same else "cut"
        dur = (MOVE_SECS if same else CUT_SECS) * pace
        kw.setdefault("tone", tone)
        if kind == "cut" and was is not None:
            kw.setdefault("from_shot", (here, was))
        add(kind, dur, shot=(there, rect), **kw)
        return kind

    def fold_out(closing, dropped, seq, dur):
        # A cut is the animation for changing *image*. Coming out of a fold that started in the
        # photograph is a move within it; a cut there would play the indicator travel and the
        # grow-from-preview for a journey between two views of one picture.
        here, was = cam_root, cam_rect
        look_at(reg.ROOT_ID)
        whole = (reg.ROOT_ID, _world_rect(reg.root().frame))
        if here == reg.ROOT_ID:
            add("move", MOVE_SECS, shot=whole, tone=tone, upto=seq)
        else:
            add("cut", CUT_SECS, shot=whole, tone=tone, upto=seq, from_shot=(here, was))
        add("fold", dur, line=f"fold · {closing.split('#')[0]} context dropped", style="stage",
            dropped=dropped, upto=seq)

    add("stage", 2.0, line=f"{Path(header['image']).name}  ·  {header['model']}",
        style="stage", shot=(reg.ROOT_ID, _world_rect(reg.root().frame)), upto=0)

    for e in events:
        seq, kind = e["seq"], e["event"]
        if e.get("subtask_id") and e["subtask_id"] != label:
            if subtask is not None:
                closing, subtask = subtask, None
                label = None
                fold_out(closing, ctx_before, seq, 1.3)
                ctx = 0
            add("open", 1.2, line=f"open · {e['subtask_id']}", style="stage", upto=seq)
            opened[e["subtask_id"]] += 1
            label = e["subtask_id"]
            subtask = f"{label}#{opened[label]}"
            add("enter", 1.2, line=f"── {label} ── fresh context", style="stage", upto=seq)

        ctx_before = ctx
        if kind == "model_turn":
            ctx = (e.get("usage") or {}).get("input") or ctx
        if kind == "model_turn" and e.get("tool_calls"):
            batch = {"n": len(e["tool_calls"]), "i": 0}

        if kind == "tool_call" and e.get("tool") == "query_point" \
                and e.get("status") == "ok" and recon:
            # The click lands, then the segmentation ripples out of it, then the round's three
            # candidates slot into the context. A second click replaces the first round's.
            rounds = recon.get("clicks") or []
            r = sum(1 for x in events[:events.index(e)]
                    if x["event"] == "tool_call" and x.get("tool") == "query_point"
                    and x.get("status") == "ok")
            if r < len(rounds):
                pt = tuple(rounds[r]["point"])
                add("stage", 1.4, line=f"query_point · ({pt[0]:.0f}, {pt[1]:.0f}) on the "
                    f"photograph", style="stage", upto=seq, click=(reg.ROOT_ID, pt))
                if f"seg{r}" in masks:
                    add("hold", RIPPLE_SECS, upto=seq, ripple=(reg.ROOT_ID, pt, f"seg{r}"))
                for prev in cand_of.get(r - 1, []):
                    context_at("drop", prev, side_of[prev])
                for key in cand_of.get(r, []):
                    context_at("add", key, side_of[key])
                scores = rounds[r].get("scores") or []
                areas = rounds[r].get("areas") or []
                add("stage", 1.6, line="SAM 3 · three candidate masks of one click",
                    style="stage", upto=seq)
                why = (e.get("args") or {}).get("why")
                if why:
                    dur, cps = _typing(why)
                    add("reason", dur, line=why, style="reason", typed=True, cps=cps, upto=seq)
                # Each candidate on the stage in turn. The model is handed one sheet with all
                # three side by side; the film shows them one at a time because at the panel's
                # width a three-up gives each about 320 px, and the spec's own warning is that
                # two candidates can tie and differ by a whole limb. The masks are the real
                # ones the framework wrote; only their arrangement is the film's.
                for i, key in enumerate(cand_of.get(r, [])):
                    im = images[key]
                    whole = (0, 0, float(im.width), float(im.height))
                    add("cut", CUT_SECS, shot=(key, whole), from_shot=(cam_root, cam_rect),
                        upto=seq, line=f"candidate {i}", style="stage", staged=True)
                    bits = []
                    if i < len(scores):
                        bits.append(f"SAM 3 scores it {scores[i]:.3f}")
                    if i < len(areas):
                        bits.append(f"covers {areas[i]:.0%} of the image")
                    add("hold", 1.8, line=" · ".join(bits) or f"candidate {i}", style="stage",
                        upto=seq, staged=True)

        elif kind == "tool_call" and e.get("tool") == "choose_mask" \
                and e.get("status") == "ok" and recon:
            ch = recon.get("chosen") or {}
            r, taken = (ch.get("click") or 1) - 1, ch.get("candidate")
            keep = f"cand{r}.{taken}"
            # back to the one it takes, before the other two go
            if keep in images and cam_root != keep:
                im = images[keep]
                add("cut", CUT_SECS, shot=(keep, (0, 0, float(im.width), float(im.height))),
                    from_shot=(cam_root, cam_rect), upto=seq, staged=True)
            add("stage", 1.8, line=f"choose_mask · candidate {taken}", style="stage", upto=seq)
            for key in cand_of.get(r, []):
                if key != keep:
                    context_at("drop", key, side_of[key])
            why = (e.get("args") or {}).get("why")
            if why:
                dur, cps = _typing(why)
                add("reason", dur, line=why, style="reason", typed=True, cps=cps, upto=seq)

        elif kind == "reconstruction":
            # The asset arrives registered on the photograph, so it dissolves in rather than
            # growing out of a cell: it is shown, and never handed to the model as an image.
            fit = (e.get("fit") or {}).get("iou")
            add("stage", 1.4, line="SAM 3D · the reconstruction"
                + (f" · silhouette IoU {fit:.2f} with the mask" if fit else ""),
                style="stage", upto=seq)
            pov = None
            if e.get("npz") and Path(e["npz"]).exists():
                try:
                    pov = _pov_image(e["npz"], reg.root().image.size)
                except Exception:
                    pov = None                      # a film is not worth failing over a mesh
            if pov is not None:
                images["pov"] = pov
                side_of["pov"] = "the asset, from the image camera"
                add("fade", FADE_SECS, shot=("pov", (0, 0, pov.width, pov.height)),
                    fade_from=(reg.ROOT_ID, _world_rect(reg.root().frame)), upto=seq)
                add("hold", 1.8, line="rendered through the image camera · registered on the "
                    "photograph", style="stage", upto=seq)
            ch = recon.get("chosen") or {}
            keep = f"cand{(ch.get('click') or 1) - 1}.{ch.get('candidate')}"
            if keep in side_of:
                context_at("drop", keep, side_of[keep])

        elif kind == "view" and e.get("kind") == "face":
            # The six orthographic views arrive together, as one render of the reconstruction.
            # Saying so once is enough -- the strip carries which exist from here on, and cutting
            # to each in turn would spend six seconds on images the run has not yet used.
            if e["side"] == SIDES[0]:
                add("stage", 1.6, line="reconstruction · six faces rendered", style="stage",
                    upto=seq)
            context_at("add", e["frame_id"], e["side"])

        elif kind == "body_frame":
            # Every left/right judgment in the run rests on this.
            add("stage", 1.5, line=f"body frame · {e['source']}", style="stage", upto=seq)
            line = f"the photograph shows the {e['photograph']}"
            dur, cps = _typing(line)
            add("reason", dur, line=line, style="reason", typed=True, cps=cps, upto=seq)
            for key in ("note", "skeleton"):
                if e.get(key):
                    add("stage", 1.3, line=f"{key} · {e[key]}", style="stage", upto=seq)

        elif kind == "tool_call" and e.get("status") == "ok":
            if e["tool"] in SPEAKS_FOR_ITSELF:
                continue
            batch["i"] += 1
            together = batch["n"] > 1
            mark = f"   [{batch['i']} of {batch['n']} issued together]" if together else ""
            pace = 0.55 if together else 1.0
            args = e.get("args") or {}

            if e["tool"] == "describe_target":
                # The model's own account of the place it is about to pick, which is the
                # reasoning the film exists to show.
                src = args.get("frame_id")
                if src in geometry:
                    go(src, pace, caption=True, upto=seq)
                add("describe", 0.8 * pace,
                    line=f"describe · {args.get('keypoint_id','')}" + mark, upto=seq, tone=tone)
                said = " ".join(x for x in (args.get("appearance"), args.get("where")) if x)
                if said:
                    dur, cps = _typing(said)
                    add("reason", dur, line=said, style="reason", typed=True, cps=cps,
                        upto=seq, tone=tone)

            elif e["tool"] == "pick":
                src = args.get("frame_id")
                if src not in geometry:
                    continue
                kp = args.get("keypoint_id", "")
                root = roots.get(src, reg.ROOT_ID)
                side = side_of.get(root, "photograph")
                go(src, pace, caption=True, upto=seq)
                # the pick's pixel, in the root's own coordinates
                u, v = geometry[src].to_original(float(args["u"]), float(args["v"]))
                before = record[kp]
                again = any(p[0] == side for p in before)
                record[kp], partner = _apply_pick(before, side, src, u, v,
                                                  args.get("replaces"))
                # No line for the ray already held. `pick` replies with text alone -- the
                # orthographic views the model has are the `markers` frames, which carry *placed*
                # points, and a pick it has not committed is not one -- so when it picks the
                # second ray it cannot see where the first went. Drawing that line would put a
                # guide on the screen the model never had, and a viewer would reasonably read
                # it as something the model was aiming along.
                where = "the photograph" if side == "photograph" else f"a ray in {side}"
                note = (" · the pair, revised" if again else " · completes the pair") \
                    if partner else ""
                add("pick", (1.0 + ACTION_GAP) * pace,
                    line=f"pick · {kp} · {where}{note}" + mark,
                    pick=(root, (u, v)), upto=seq, tone=tone)

            # A frame in an image the film does not hold -- the mask-candidates sheet, which the
            # film shows as one candidate at a time -- is a call line and no camera move, since
            # there is no root with pixels to move to.
            elif e.get("frame_id") and e["frame_id"] in geometry \
                    and roots.get(e["frame_id"]) in images:
                frame = geometry[e["frame_id"]]
                tone = tones.get(e["frame_id"], (False, 1.0, 1.0))
                if e["tool"] == "adjust":
                    src = args.get("frame_id", e["frame_id"])
                    go(src, pace, upto=seq)
                    look_at(e["frame_id"])
                    add("tone", TONE_SECS, line=_call_line(e, side_of, roots) + mark,
                        tone=tone, shot=shot_of(e["frame_id"]), upto=seq)
                elif e["tool"] == "zoom":
                    go(e["frame_id"], pace, line=_call_line(e, side_of, roots) + mark,
                       upto=seq)
                elif e["tool"] == "crop":
                    src = args.get("frame_id")
                    if src in geometry:
                        go(src, pace, upto=seq)
                    # A crop narrows the field of view without magnifying, so the camera stays
                    # where it is and the region is outlined.
                    add("select", MOVE_SECS * pace, line=_call_line(e, side_of, roots) + mark,
                        highlight=_world_rect(frame), tone=tone, upto=seq)
                else:
                    add("hold", MOVE_SECS * pace, line=_call_line(e, side_of, roots) + mark,
                        tone=tone, upto=seq)
                add("hold", 0.55 * pace, upto=seq, tone=tone)
            else:
                add("hold", 0.9 * pace, line=_call_line(e, side_of, roots) + mark, upto=seq,
                    tone=tone)

        elif kind == "keypoint_place":
            read_in = e.get("frame_id")
            picks = e.get("picks") or []
            if read_in in geometry:
                go(read_in, upto=seq - 1)        # the state before it
            route = _route(picks)
            add("place", 0.7 + ACTION_GAP,
                line=f"{e['id']}  {e['name']}  ·  {e['status']}"
                     + (f"  ·  {e['basis']}" if e.get("basis") else ""),
                upto=seq, tone=tone)
            if route:
                add("place", 1.1, line=f"placed from {route}", style="stage", upto=seq,
                    tone=tone)
            _add_fact(add, facts, e["id"], _state_at_events(events, iid, seq), seq, tone)
            if e.get("note"):
                dur, cps = _typing(e["note"])
                add("reason", dur, line=e["note"], style="reason", typed=True, cps=cps,
                    upto=seq, tone=tone)
            _close_record(record, e)

        elif kind == "keypoint_revise":
            now, prev = e.get("now", {}), e.get("previous", {})
            read_in = now.get("frame_id")
            if read_in in geometry:
                go(read_in, upto=seq - 1)
            verb = "pruned" if now.get("status") == "pruned" else "revised"
            travel = None
            if verb != "pruned" and (prev.get("x") is not None or prev.get("xyz")):
                travel = (e["id"], prev, now)
            line = f"{e['id']}  {now.get('name','')}  ·  {verb}"
            if verb != "pruned":
                # A 3D revision is one of two different acts and the log distinguishes them:
                # the pixel may move, or only the depth may.
                same_xy = (prev.get("x"), prev.get("y")) == (now.get("x"), now.get("y"))
                route = _route(now.get("picks"))
                line += "  ·  depth only" if same_xy else "  ·  moved"
                if route:
                    line += f"  ·  now {route}"
            add("place", 2.4 if verb == "pruned" else 1.4 + ACTION_GAP, line=line, upto=seq,
                tone=tone, moved=travel)
            if verb != "pruned":
                _add_fact(add, facts, e["id"], _state_at_events(events, iid, seq), seq, tone)
            _close_record(record, e)
            why = e.get("why", "")
            if why:
                dur, cps = _typing(why)
                add("reason", dur, line=why, style="reason", typed=True, cps=cps, upto=seq,
                    tone=tone)

        elif kind == "region":
            box = tuple(e["bbox"])
            add("move", MOVE_SECS, shot=(reg.ROOT_ID, box), tone=tone, upto=seq)
            add("stage", 1.4, line=f"region · {e['scope']} → "
                f"{[round(v) for v in e['bbox']]}", style="stage", highlight=box, upto=seq)
            if e.get("why"):
                dur, cps = _typing(e["why"])
                add("reason", dur, line=e["why"], style="reason", typed=True, cps=cps,
                    upto=seq, tone=tone)

        elif e.get("stage") == "detect_resolved" and e.get("instances"):
            inst = e["instances"][0]
            subject_rect = (reg.ROOT_ID, tuple(inst["bbox"]))
            add("stage", 1.4, line=f"instance {inst['instance_id']}  "
                f"bbox {[round(v) for v in inst['bbox']]}", style="stage", upto=seq)
            if (inst.get("description") or "").strip():
                dur, cps = _typing(inst["description"])
                add("reason", dur, line=inst["description"], style="reason", typed=True,
                    cps=cps, upto=seq)

        elif kind == "plan_amend" and e.get("change") == "parts":
            n = sum(len(p.get("keypoints") or []) for p in e["parts"])
            if n == 0:
                axial = [p["name"] for p in e["parts"] if p.get("kind") == "axial"]
                branches = [p["name"] for p in e["parts"] if p.get("kind") != "axial"]
                line = "plan · axial part: " + ", ".join(axial)
                if branches:
                    line += " · branches: " + ", ".join(branches)
                add("stage", 1.6, line=line, style="stage", upto=seq)
                extents = "; ".join(
                    f"{p['name']}: {(p.get('extent') or '').strip().rstrip('.')}"
                    for p in e["parts"] if p.get("extent"))
                if extents:
                    dur, cps = _typing(f"extent · {extents}")
                    add("reason", dur, line=f"extent · {extents}", style="reason", typed=True,
                        cps=cps, upto=seq)
                if e.get("stance"):
                    dur, cps = _typing(f"stance · {e['stance']}")
                    add("reason", dur, line=f"stance · {e['stance']}", style="reason",
                        typed=True, cps=cps, upto=seq)
                if e.get("why"):
                    dur, cps = _typing(e["why"])
                    add("reason", dur, line=e["why"], style="reason", typed=True, cps=cps,
                        upto=seq)
            else:
                # A part naming its own landmarks from inside its subtask (`declare_keypoints`).
                # The event names every part, so the declaring one is found by `_declaring_part`.
                declared = _declaring_part(e, beats)
                by = {p.id: p.name for p in _state_at_events(events, iid, seq)}
                ids = [k for p in e["parts"] if p["name"] == declared
                       for k in (p.get("keypoints") or []) if k in by]
                if ids:
                    add("stage", 1.4, line=f"declare · {declared} · {len(ids)} keypoint"
                        + ("s" if len(ids) != 1 else ""), style="stage", upto=seq)
                    add("stage", 2.4, line=", ".join(by[k] for k in ids), style="stage",
                        upto=seq)
                chain = [(a, b) for a, b in (e.get("edges") or []) if a in ids or b in ids]
                if chain:
                    add("stage", 1.4, line="chain · " + " → ".join(
                        _chain_names(chain, by)), style="stage", upto=seq)

        elif e.get("stage") == "correction" and e.get("part"):
            # The part is reopened with the shape test's findings in hand and given a chance to
            # answer them.
            changed = "changed something" if e.get("changed") else "changed nothing"
            line = f"correction · {e['part']} · {changed}"
            if e.get("unresolved"):
                line += f" · {len(e['unresolved'])} finding" \
                        + ("s" if len(e["unresolved"]) != 1 else "") + " unresolved"
            add("stage", 1.6, line=line, style="stage", upto=seq)

        elif e.get("stage") in ("plan_critic", "part_critic", "skeleton_critic") \
                and e.get("verdict"):
            what = e.get("part") or ("skeleton" if e["stage"] == "skeleton_critic" else "plan")
            if label != f"critic:{what}":
                if subtask is not None:
                    closing, subtask = subtask, None
                    label = None
                    fold_out(closing, ctx_before, seq, 1.2)
                add("open", 1.1, line=f"open · critic:{what}", style="stage", upto=seq)
                opened[f"critic:{what}"] += 1
                label = f"critic:{what}"
                subtask = f"{label}#{opened[label]}"
            if subject_rect:
                # The subject is a rect of the photograph and takes the photograph's tone, not
                # that of an adjusted crop the critic made before it.
                look_at(reg.ROOT_ID)
                if cam_root == reg.ROOT_ID:
                    add("move", MOVE_SECS, shot=subject_rect, tone=tone, upto=seq)
                else:
                    add("cut", CUT_SECS, shot=subject_rect, tone=tone, upto=seq,
                        from_shot=(cam_root, cam_rect))
            # Every view it was handed. A part critic is given the photograph *and* all six
            # orthographic views with the markers projected into them, so this is where the views
            # it never picked in are actually looked at.
            for extra in (e.get("views") or [])[1:]:
                if extra in geometry:
                    go(extra, 0.7, upto=seq)
            st = _state_at_events(events, iid, seq)
            if what == "plan":
                judged = (f"{len(st)} keypoints in {len(st.parts)} parts" if len(st)
                          else f"{len(st.parts)} parts, no keypoints yet")
            elif what == "skeleton":
                judged = f"the whole animal · {len(st.placed())} of {len(st)} placed"
            else:
                pids = st.parts.get(what, [])
                judged = f"{sum(1 for i in pids if st[i].placed)} of {len(pids)} placed"
            add("hold", 1.4, line=f"judging {what} · {judged}", upto=seq)
            line = f"critic · {what}: {' '.join(e['verdict'].split())}"
            dur, cps = _typing(line)
            add("critic", dur, line=line, style="critic", typed=True, cps=cps,
                tag=f"critic · {what}", upto=seq)
            closing, subtask = subtask, None
            label = None
            fold_out(closing, ctx, seq, 1.1)
            ctx = 0

    if subtask is not None:
        closing, subtask = subtask, None
        label = None
        fold_out(closing, ctx, events[-1]["seq"], 1.3)
        ctx = 0

    add("stage", 1.0, line="── complete ──", style="stage",
        shot=(reg.ROOT_ID, _world_rect(reg.root().frame)), upto=events[-1]["seq"],
        tone=(False, 1.0, 1.0))
    add("hold", 5.0, upto=events[-1]["seq"], final=True, tone=(False, 1.0, 1.0))

    for i, b in enumerate(beats):
        if b.kind == "enter":
            # This branch's own count, up to its fold -- whose camera move can be the only beat
            # carrying it -- and never the next branch's, which a branch with no turns of its
            # own would otherwise take.
            b.ctx = 0
            for x in beats[i + 1:]:
                if x.kind == "open":
                    break
                if x.ctx:
                    b.ctx = x.ctx
                    break
    for b in beats:
        if b.dropped:
            b.kept = len(_state_at_events(events, iid, b.upto).placed())
    for b in beats:
        if b.kind == "open" and not b.line.startswith("open · critic:"):
            part = b.line.split("· ", 1)[-1]
            st = _state_at_events(events, iid, b.upto)
            slots = st.parts.get(part)
            meta = getattr(st, "part_info", {}).get(part, {})
            if slots:
                b.line = f"{b.line} · {len(slots)} keypoint" + ("s" if len(slots) != 1 else "")
            elif part in st.parts:
                b.line = f"{b.line} · declares its keypoints"
            if meta.get("kind") and meta["kind"] != part:
                b.line = f"{b.line} · {meta['kind']} part"
    thumbs = {}
    film = Film(beats=beats, duration=t, registry=reg, events=events, instance_id=iid,
                images=images, cams=cams, side_of=side_of, thumbs=thumbs,
                context_t=context, masks=masks)
    return film


# ----------------------------------------------------------------------------- findings

def _fact_lines(fact, state):
    """What the framework measured about a placement, as lines. Read from the `placement_fact`
    event, since the reply that carries this prose to the model is not logged."""
    out, bits = [], []
    if fact.get("inside_body") is not None:
        bits.append("inside the body" if fact["inside_body"]
                    else f"outside the body by {fact['outside_body_px']:.0f} px")
    if fact.get("in_mask") is not None:
        bits.append("inside the mask" if fact["in_mask"]
                    else f"{fact['mask_px']:.0f} px outside the mask")
    if fact.get("rays_gap_px"):
        bits.append("rays passed " + ", ".join(f"{g:.0f} px in {sd}"
                                               for g, sd in fact["rays_gap_px"]) + " apart")
    if bits:
        out.append("the marker sits " + " · ".join(bits))
    m = fact.get("mirror")
    if m:
        known = {q.id for q in state}
        name = lambda i: f"{i} {state[i].name}" if i in known else i
        line = f"mirror of {name(m['near'])} through {name(m['hub'])}"
        if m.get("image"):
            line += f" falls at ({m['image'][0]:.0f}, {m['image'][1]:.0f})"
        else:
            line += " falls behind the photograph's camera"
        if m.get("face"):
            line += (f", and at ({m['face'][0]:.0f}, {m['face'][1]:.0f}) in the "
                     f"{m['face_side']} face")
        if m.get("offset_px") is not None:
            line += f" · {m['offset_px']:.0f} px from where this point was put"
        out.append(line)
    return out


def _add_fact(add, facts, kp_id, state, seq, tone):
    """Emit the framework's measurement of a placement, if the run recorded one.

    Taken in turn rather than looked up: a revision writes another `placement_fact` for the
    same landmark, and the film wants the one belonging to the placement it is drawing.
    """
    queued = facts.get(kp_id)
    if not queued:
        return
    fact = queued.pop(0)
    for line in _fact_lines(fact, state):
        add("finding", min(MAX_DWELL, max(1.8, SKIM * len(line) / READ_CPS)), line=line,
            style="harness", upto=seq, tone=tone, fact=fact)


# ------------------------------------------------------------------------------- helpers

def _candidate_image(photo, mask_path):
    """A candidate mask over the photograph: lit inside, dimmed outside.

    The framework hands the model one *sheet* with all three side by side, and the film shows
    them one at a time instead. That is a deliberate divergence from what the model held: at
    the panel's width a three-up gives each candidate about 320 px, and the tool spec's own
    warning is that two candidates can tie and differ by a whole limb -- too small to judge
    exactly where judging is the point. The individual masks are in the record, so each is
    rebuilt as its own image.
    """
    mask = Image.open(mask_path).convert("L").resize(photo.size)
    tint = Image.new("RGB", photo.size, (70, 200, 255))
    return Image.composite(Image.blend(photo, tint, 0.4),
                           ImageEnhance.Brightness(photo).enhance(0.35), mask)


#: `npz path -> (Reconstruction, {size: rendered image})`. Keyed by path, so runs that share
#: one reconstruction share one render.
_RECON_CACHE = {}


def _reconstruction(npz_path):
    if npz_path not in _RECON_CACHE:
        from .frame import Reconstruction
        _RECON_CACHE[npz_path] = (Reconstruction(npz_path), {})
    return _RECON_CACHE[npz_path][0]


def _pov_image(npz_path, size):
    """The reconstruction through the photograph's own camera, at the photograph's size.

    The intrinsics are in the .npz, so vertices go to pixels and the faces are painted back
    to front. No Blender -- the session
    builds orthographic-view cameras only, and this camera is the reconstruction's. The film
    renders it rather than the framework logging it, because everything it needs is already in
    the record: the event carries the npz's path.
    """
    from .frame import T
    r = _reconstruction(npz_path)
    cache = _RECON_CACHE[npz_path][1]
    if size in cache:
        return cache[size]
    cam = r.world @ T + r.t
    z = np.maximum(cam[:, 2], 1e-6)
    u = r.fx * (-cam[:, 0]) / z + r.cx
    v = r.fy * (-cam[:, 1]) / z + r.cy
    col = (np.clip(r.C[:, :3], 0, 1) * 255).astype(np.uint8)
    im = Image.new("RGB", (r.W, r.H), (16, 16, 19))
    d = ImageDraw.Draw(im)
    for f in r.F[np.argsort(-z[r.F].mean(1))]:
        d.polygon([(float(u[i]), float(v[i])) for i in f],
                  fill=tuple(int(x) for x in col[f].mean(0)))
    cache[size] = im if im.size == size else im.resize(size, Image.LANCZOS)
    return cache[size]


def _face_image(view, base):
    """The render behind a `view` event.

    `path` is recorded relative to the repository root, which is right for the run and wrong
    for anyone rendering from elsewhere, so the run's own `renders/` is tried second.
    """
    for candidate in (Path(view["path"]), base / "renders" / Path(view["path"]).name):
        if candidate.exists():
            return Image.open(candidate).convert("RGB")
    # An orthographic view whose render is gone still has a camera, so markers can be
    # projected into it; a flat ground is closer to the truth than refusing to render the film.
    return Image.new("RGB", (view["width"], view["height"]), (94, 97, 102))


def _caption(side_of, roots, fid):
    """What to say on a cut into `fid`: which image the viewer has landed in."""
    side = side_of.get(roots.get(fid))
    if side in (None, "photograph"):
        return "the photograph"
    return f"the animal's {side} face"


def _chain_names(edges, by):
    """`[(parent, child)]` -> the names along it, in order, for a part's declared chain."""
    nxt = dict(edges)
    starts = [a for a, _ in edges if a not in {b for _, b in edges}]
    if not starts:
        return [by.get(a, a) for a, _ in edges]
    out, node = [], starts[0]
    while node is not None and len(out) <= len(edges) + 1:
        out.append(by.get(node, node))
        node = nxt.get(node)
    return out


def _declaring_part(e, beats):
    """Which part this `plan_amend` is the declaration of.

    The event names every part, filled or empty, so the part being declared is the one whose
    subtask is open -- which the beats already know.
    """
    open_label = next((b.tag for b in reversed(beats) if b.tag), None)
    if open_label:
        name = open_label.split(":")[0]
        if any(p["name"] == name for p in e["parts"]):
            return name
    filled = [p["name"] for p in e["parts"] if p.get("keypoints")]
    return filled[-1] if filled else e["parts"][0]["name"]


def _tone_lineage(events, geometry):
    """`{frame_id: (autocontrast, brightness, contrast)}`, inherited down the parent chain."""
    args_for = {e["frame_id"]: e.get("args") or {}
                for e in events
                if e["event"] == "tool_call" and e.get("tool") == "adjust" and e.get("frame_id")}
    tones = {}
    for fid, frame in geometry.items():
        parent = tones.get(frame.parent_id, (False, 1.0, 1.0))
        if frame.op == "adjust":
            a = args_for.get(fid, {})
            tones[fid] = (parent[0] or bool(a.get("autocontrast")),
                          parent[1] * float(a.get("brightness", 1.0)),
                          parent[2] * float(a.get("contrast", 1.0)))
        else:
            tones[fid] = parent
    return tones


def _state_at_events(events, iid, upto):
    return SkeletonState.from_log(events, iid, upto=upto)


def _call_line(e, side_of, roots):
    a = e.get("args") or {}
    tool = e["tool"]
    where = side_of.get(roots.get(a.get("frame_id")), "")
    where = f" in {where}" if where and where != "photograph" else ""
    if tool == "crop":
        box = [round(v) for v in a.get("bbox", [])]
        return f"crop {a.get('frame_id','')} {box}{where} → {e.get('frame_id','')}"
    if tool == "zoom":
        return f"zoom {a.get('frame_id','')}{where} → {e.get('frame_id','')}  {e.get('size','')}"
    if tool == "adjust":
        bits = [k for k in ("autocontrast", "brightness", "contrast")
                if a.get(k) not in (None, 1.0, False)]
        return f"adjust {a.get('frame_id','')}{where}  {'+'.join(bits) or 'tone'}"
    if tool == "report_instances":
        return f"detect → {len(a.get('instances', []))} instance(s)"
    if tool == "overlay_state":
        return "overlay_state · the placements so far, redrawn"
    if tool == "query_point":
        return f"query_point {a.get('frame_id','')} ({a.get('u')}, {a.get('v')})"
    return f"{tool} {a.get('frame_id', '')}".strip()


# ------------------------------------------------------------------------------- rendering

def _ease(u):
    return u * u * (3 - 2 * u)


def _ease_out_back(u, s=1.70158):
    """Overshoots its target and settles back -- the squash of something landing."""
    u = min(1.0, max(0.0, u)) - 1.0
    return 1.0 + (s + 1.0) * u ** 3 + s * u ** 2


def _ease_out(u):
    """Fast away, slow into place. Cubic, so the last tenth of the travel takes a third of the
    time and the card appears to settle into its slot rather than stop at it."""
    return 1 - (1 - u) ** 3


def _lerp_rect(a, b, u):
    return tuple(x + (y - x) * u for x, y in zip(a, b))


_STATE_CACHE = {}


def _state_at(film, seq):
    """Memoized: consecutive frames share a sequence number."""
    key = (id(film), seq)
    if key not in _STATE_CACHE:
        _STATE_CACHE[key] = SkeletonState.from_log(film.events, film.instance_id, upto=seq)
    return _STATE_CACHE[key]


def _camera_at(film, t):
    """`(root, world rect within it, tone)`.

    A `move` interpolates, and only ever within one image: a beat whose root differs from the one on screen is a cut and lands
    whole, however it was labeled. Interpolating across a cut would tween between two
    unrelated coordinate systems and produce a flight across a picture that does not exist.
    """
    root, rect, tone, target = film.registry.ROOT_ID, None, (False, 1.0, 1.0), None
    for b in film.beats:
        if b.t0 > t:
            break
        if b.tone:
            tone = b.tone
        if b.shot:
            nroot, nrect = b.shot
            if b.kind == "move" and nroot == root and rect is not None and t < b.t0 + b.dur:  # noqa: E501
                target = _lerp_rect(rect, nrect, _ease((t - b.t0) / b.dur))
            else:
                rect, target = nrect, nrect
            root = nroot
    if rect is None:
        rect = target = (0, 0, film.images[root].width, film.images[root].height)
    return root, target or rect, tone


def _to_aspect(rect, aspect, bounds):
    """Grow a world rect to the viewport's aspect, so the panel fills instead of letterboxing."""
    cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    rw = max(1.0, rect[2] - rect[0]) * VIEW_PAD
    rh = max(1.0, rect[3] - rect[1]) * VIEW_PAD
    if rw / rh < aspect:
        rw = rh * aspect
    else:
        rh = rw / aspect
    bw, bh = bounds
    rw, rh = min(rw, bw), min(rh, bh)
    cx = min(max(cx, rw / 2), bw - rw / 2)
    cy = min(max(cy, rh / 2), bh - rh / 2)
    return (cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2)


def _marks_in(film, root, state):
    """`{landmark id: (x, y)}` in `root`'s own pixels.

    On the photograph that is the placement as recorded: every placed point has a pixel there,
    because the pixel is what a placement *is*.

    In an orthographic view, only the points actually fixed in three dimensions. A
    photograph-only pick has an `xyz`, but `scene.marker_kind` says plainly what it is -- "a
    photograph pick's chord midpoint, for the checks only" -- a point on the ray through the
    pixel, kept so the shape tests have something to measure, and not a position anyone
    claimed. Projecting those would draw them into the orthographic views as though the model
    had located them on the mesh, scattered wherever the chord happened to fall. Only a
    photograph pick whose ray gave it a depth is a position in the reconstruction.
    """
    if root == film.registry.ROOT_ID:
        return {p.id: (p.x, p.y) for p in state.placed() if p.x is not None}
    cam = film.cams.get(root)
    if cam is None:
        return {}
    return {p.id: _project(p.xyz, cam) for p in state.placed()
            if p.xyz and p.picks and len(p.picks) == 2}


def _mark_of(film, root, point):
    """One landmark's place in `root`, from a logged `{x, y, xyz}` snapshot."""
    if root == film.registry.ROOT_ID:
        return (point.get("x"), point.get("y")) if point.get("x") is not None else None
    cam = film.cams.get(root)
    return _project(point["xyz"], cam) if cam and point.get("xyz") else None


def compose(film, t):
    canvas = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(canvas)
    active = [b for b in film.beats if b.t0 <= t]
    now = active[-1] if active else film.beats[0]
    state = _state_at(film, now.upto)

    root, opening = _draw_image_panel(canvas, film, t, state, now, active)
    _draw_text_panel(draw, t, active, now)
    _draw_strip(canvas, film, root, now, t)
    _draw_legend(draw, film, state)
    # The opening image goes on last, over the strip it grows out of.
    if opening is not None:
        _draw_opening(canvas, film, now, root, opening, state, t)
    return canvas


def _draw_image_panel(canvas, film, t, state, now, active):
    x0, y0, x1, y1 = IMAGE_BOX
    box_w, box_h = x1 - x0, y1 - y0
    target, view_rect, tone = _camera_at(film, t)
    # Through a cut the stage keeps showing the image being left -- with its marks, since
    # nothing is being decided during a cut -- while the outline travels; then the image being
    # opened grows out of its own preview in the context and lands as the working view.
    phase, opening = _cut_phase(now, t), None
    root = target
    if phase is not None:
        root, view_rect = now.from_shot
        if phase[1] > 0.0:
            opening = phase[1]
    # A dissolve holds the image it is leaving underneath for the whole of its length.
    dissolve = _fade_phase(now, t)
    if dissolve is not None:
        root, view_rect = now.fade_from
    src = film.images[root]
    rect = _to_aspect(view_rect, box_w / box_h, (src.width, src.height))

    crop = src.crop((max(0, int(rect[0])), max(0, int(rect[1])),
                     min(src.width, int(rect[2])), min(src.height, int(rect[3]))))
    auto, bright, contrast = tone
    if auto:
        crop = ImageOps.autocontrast(crop, cutoff=1)
    if bright != 1.0:
        crop = ImageEnhance.Brightness(crop).enhance(bright)
    if contrast != 1.0:
        crop = ImageEnhance.Contrast(crop).enhance(contrast)

    rw, rh = max(1.0, rect[2] - rect[0]), max(1.0, rect[3] - rect[1])
    k = min(box_w / rw, box_h / rh)
    ox, oy = (box_w - rw * k) / 2, (box_h - rh * k) / 2
    w, h = max(1, int(crop.width * k)), max(1, int(crop.height * k))
    canvas.paste(crop.resize((w, h), Image.LANCZOS), (int(x0 + ox), int(y0 + oy)))

    if now.click and now.click[0] == root:
        _draw_click(canvas, now.click[1], rect, (int(x0 + ox), int(y0 + oy)), k,
                    min(1.0, max(0.0, (t - now.t0) / CLICK_POP_SECS)))
    if now.ripple and now.ripple[0] == root:
        _draw_ripple(canvas, film, now, t, rect, (int(x0 + ox), int(y0 + oy)), k)
    if dissolve is not None:
        _draw_fade(canvas, film, now, target, dissolve)

    to_screen = lambda p: (x0 + ox + (p[0] - rect[0]) * k, y0 + oy + (p[1] - rect[1]) * k)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    marks = ImageDraw.Draw(layer)
    alpha = MARK_ALPHA_FINAL if now.final else MARK_ALPHA_DURING

    for b in active[-6:]:
        if b.highlight and t < b.t0 + b.dur * 2.2:
            u = 1 - (t - b.t0) / (b.dur * 2.2)
            a, c = to_screen(b.highlight[:2]), to_screen(b.highlight[2:])
            marks.rectangle([a[0], a[1], c[0], c[1]], outline=ACCENT + (int(230 * u),), width=2)

    va, vc = to_screen(view_rect[:2]), to_screen(view_rect[2:])
    last_move = max((b.t0 + b.dur for b in active if b.shot and b.kind == "move"), default=None)
    narrow = (vc[0] - va[0]) < box_w - 40 or (vc[1] - va[1]) < box_h - 40
    if last_move is not None and narrow and not now.staged:
        settling = max(0.0, 1 - max(0.0, t - last_move) / 1.8)
        marks.rectangle([va[0], va[1], vc[0], vc[1]],
                        outline=(255, 255, 255, int(70 + 80 * settling)), width=1)

    r = max(3, int(6 * min(1.6, k * 2)))
    font = _font(max(11, int(13 * min(1.5, k * 2))))

    world = _marks_in(film, root, state)
    if now.moved and now.dur > 0:
        kp_id, prev, cur = now.moved
        a, b = _mark_of(film, root, prev), _mark_of(film, root, cur)
        if a and b and kp_id in world:
            u = _ease(min(1.0, max(0.0, (t - now.t0) / now.dur)))
            world[kp_id] = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)

    inside = lambda q: x0 <= q[0] <= x1 and y0 <= q[1] <= y1
    on = {i: q for i, p in world.items() if inside(q := to_screen(p))}
    _paint_marks(marks, state, on, r, font, alpha)

    # The mirror through the column, while the placement that reported it is on screen. It is
    # a *fact to read against the photograph, not a placement*, in the framework's own words, so
    # it is an open cross in its own color and never a mark. Drawn wherever the current image
    # can show it: the photograph has its projection, the far side's orthographic view its own.
    if now.fact and now.fact.get("mirror"):
        m = now.fact["mirror"]
        q = None
        if root == film.registry.ROOT_ID and m.get("image"):
            q = m["image"]
        elif film.side_of.get(root) == m.get("face_side") and m.get("face"):
            q = m["face"]
        if q is not None:
            c = to_screen(q)
            if inside(c):
                a = max(6, int(r * 1.6))
                marks.line([c[0] - a, c[1], c[0] + a, c[1]], fill=MIRROR + (235,), width=2)
                marks.line([c[0], c[1] - a, c[0], c[1] + a], fill=MIRROR + (235,), width=2)
                marks.ellipse([c[0] - a, c[1] - a, c[0] + a, c[1] + a],
                              outline=MIRROR + (150,), width=1)
                marks.text((c[0] + a + 3, c[1] - a), "mirror", font=font,
                           fill=MIRROR + (255,), stroke_width=2, stroke_fill=(0, 0, 0, 220))

    canvas.paste(Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB"), (0, 0))
    # The pick, while its beat runs: the pixel the model named, before anything is committed.
    # The same white marker the segmentation click uses -- they are one kind of event, a
    # position being named, and a color each would make two ideas out of one.
    if now.pick and now.pick[0] == root and t < now.t0 + now.dur:
        _draw_click(canvas, now.pick[1], rect, (int(x0 + ox), int(y0 + oy)), k,
                    min(1.0, (t - now.t0) / CLICK_POP_SECS))
    return target, opening


def _paint_marks(marks, state, on, r, font, alpha):
    """The declared tree and the placed marks, at the screen positions in `on`.

    One painter for the stage and for an image opening on to it. The radius is the caller's;
    the inferred ring's inset is computed here, once and symmetrically, so the ring's box cannot
    invert at small radii.

    `on` holds only the points the caller wants drawn; clipping to a panel is the caller's,
    since the stage and the opening image occupy different boxes.
    """
    inset = max(1, r - 2)
    for parent, child in getattr(state, "edges", []):
        a, b = on.get(parent), on.get(child)
        if a and b:
            marks.line([a[0], a[1], b[0], b[1]], fill=BONE + (alpha,), width=max(2, r // 2))
    for p in state.placed():
        q = on.get(p.id)
        if not q:
            continue
        marks.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r],
                      fill=OBSERVED + (alpha,) if p.status == "observed" else None,
                      outline=(20, 20, 20, alpha), width=2)
        if p.status == "inferred":
            marks.ellipse([q[0] - inset, q[1] - inset, q[0] + inset, q[1] + inset],
                          outline=OBSERVED + (alpha,), width=2)
        marks.text((q[0] + r + 3, q[1] - r), p.id, font=font, fill=ACCENT + (alpha,),
                   stroke_width=2, stroke_fill=(0, 0, 0, alpha))


def _ripple_alpha(film, key, size, center, u):
    """The ripple's alpha over the whole image, at progress `u`.

    A Gaussian band at radius `R(u)` from the click, plus a weaker fill behind the wavefront,
    everywhere multiplied by the silhouette -- so the light exists only on the animal and the
    band appears to travel along it. The distance field is the expensive part and depends only
    on the click, so it is built once and reused for every frame of the ripple.
    """
    w, h = size
    dist = film.ripple_cache.get(key)
    if dist is None:
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.hypot(xx - center[0], yy - center[1]).astype(np.float32)
        film.ripple_cache[key] = dist
    mask = film.masks.get(key)
    m = None if mask is None else (np.asarray(mask, dtype=np.float32) / 255.0)
    # How far the wave has to travel: to the furthest point *of the animal*, not of the image.
    reach = float(dist.max() if m is None else dist[m > 0].max())
    # Decelerating, not smoothstep: the wave leaves the click fast and slows as it runs out to
    # the extremities.
    e = 1.0 - (1.0 - min(1.0, max(0.0, u))) ** RIPPLE_EASE
    r = e * (reach + 1.6 * RIPPLE_SIGMA)
    band = np.exp(-(((dist - r) / RIPPLE_SIGMA) ** 2)) * RIPPLE_PEAK
    a = np.clip(band + (dist < r) * RIPPLE_TRAIL, 0.0, 1.0)
    if m is not None:
        a *= m
    # it arrives and it leaves; the candidates carry the mask from here on
    return a * min(1.0, 3.0 * (1.0 - u) if u > 0.78 else 1.0)


def _draw_ripple(canvas, film, now, t, rect, box, scale):
    """Paint the ripple into the panel, in the same crop and scale the photograph is drawn in."""
    root, center, key = now.ripple
    im = film.images.get(root)
    if im is None or now.dur <= 0:
        return
    a = _ripple_alpha(film, key, im.size, center, (t - now.t0) / now.dur)
    if a.max() <= 0.004:
        return
    layer = Image.fromarray((a * 255).astype(np.uint8), "L")
    layer = layer.crop((max(0, int(rect[0])), max(0, int(rect[1])),
                        min(im.width, int(rect[2])), min(im.height, int(rect[3]))))
    bw, bh = max(1, int(layer.width * scale)), max(1, int(layer.height * scale))
    layer = layer.resize((bw, bh), Image.BILINEAR)
    canvas.paste(Image.new("RGB", (bw, bh), (255, 255, 255)), box, layer)
    # the click stands where it landed; the ripple is what it caused
    _draw_click(canvas, center, rect, box, scale, 1.0)


def _draw_click(canvas, center, rect, box, scale, pop):
    """The clicked pixel, at `pop` through its landing.

    A filled dot that overshoots its size and settles, with the crosshair's arms extending
    behind it once the dot is nearly home -- so the mark reads as something that just
    happened. At `pop` = 1 it is simply the marker, which is how every beat after the click
    draws it.
    """
    q = (box[0] + (center[0] - rect[0]) * scale, box[1] + (center[1] - rect[1]) * scale)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    r = CLICK_R * _ease_out_back(pop)
    if r > 0.5:
        d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=(255, 255, 255, 255))
    arms = max(0.0, (pop - 0.4) / 0.6)
    if arms > 0.02:
        a, reach = int(230 * arms), CLICK_R * 2.4 * arms
        d.line([q[0] - reach, q[1], q[0] + reach, q[1]], fill=(255, 255, 255, a), width=1)
        d.line([q[0], q[1] - reach, q[0], q[1] + reach], fill=(255, 255, 255, a), width=1)
        rr = CLICK_R * 1.9
        d.ellipse([q[0] - rr, q[1] - rr, q[0] + rr, q[1] + rr],
                  outline=(255, 255, 255, int(170 * arms)), width=1)
    canvas.paste(Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB"), (0, 0))


def _fade_phase(now, t):
    """0..1 through a dissolve, or None when this beat is not one."""
    if now.kind != "fade" or now.fade_from is None or not (now.t0 <= t < now.t0 + now.dur):
        return None
    return _ease(min(1.0, max(0.0, (t - now.t0) / now.dur)))


def _draw_fade(canvas, film, now, target, u):
    """The asset's render, dissolving in over the photograph it is registered to.

    A dissolve and not a match cut, because this image is not in the context: the model was
    never handed it, and growing it out of a cell would claim a slot that does not exist. It
    is the same camera and the same size as the photograph, so it arrives already aligned and
    the animal appears to turn into the reconstruction where it stands.
    """
    x0, y0, x1, y1 = IMAGE_BOX
    im = film.images.get(target)
    if im is None:
        return
    rect = _to_aspect(now.shot[1], (x1 - x0) / (y1 - y0), (im.width, im.height))
    crop = im.crop((max(0, int(rect[0])), max(0, int(rect[1])),
                    min(im.width, int(rect[2])), min(im.height, int(rect[3]))))
    k = min((x1 - x0) / max(1e-6, rect[2] - rect[0]), (y1 - y0) / max(1e-6, rect[3] - rect[1]))
    w, h = max(1, int(crop.width * k)), max(1, int(crop.height * k))
    at = (int(x0 + ((x1 - x0) - w) / 2), int(y0 + ((y1 - y0) - h) / 2))
    canvas.paste(crop.resize((w, h), Image.LANCZOS), at,
                 Image.new("L", (w, h), int(255 * u)))


def _draw_opening(canvas, film, now, target, u, state, t):
    """The image being opened, on its way from its preview in the context to the stage.

    Two interpolations at once, which is what makes it read as the preview itself enlarging
    rather than a new picture fading in: the screen box travels from that image's cell to the
    image panel, and the region shown travels from the whole image to the working view the
    camera is arriving at.
    """
    x0, y0, x1, y1 = IMAGE_BOX
    cell = {fid: (cx, cy, cw, ch) for fid, _, cx, cy, cw, ch, _ in _strip_layout(film, t)}
    if target not in cell or target not in film.images:
        return
    cx, cy, cw, ch = cell[target]
    im = film.images[target]

    # The box's aspect must track the content's, or the image is stretched on the way -- a
    # panel-shaped region (2.33) squeezed into a cell-shaped box (1.5) distorts and relaxes as
    # it grows. So the region runs from the whole image to the working view, and the box is
    # that region scaled by a factor and centered on a point, both interpolated -- which lands
    # exactly on the cell at u = 0 and exactly on the panel at u = 1, and is the image's own
    # shape at every step between.
    whole = (0, 0, float(im.width), float(im.height))
    dest = _to_aspect(now.shot[1], (x1 - x0) / (y1 - y0), (im.width, im.height))
    world = _lerp_rect(whole, dest, u)
    # Fit on both axes, as the stage does. `_to_aspect` clamps its rect to the image, so for a
    # whole orthographic view it hands back that view's own 3:2 and not the panel's 2.33. `min` of
    # the two is exactly the stage's own `k`, so the travel ends on the frame the stage would
    # draw.
    k0 = min(cw / max(1e-6, whole[2] - whole[0]), ch / max(1e-6, whole[3] - whole[1]))
    k1 = min((x1 - x0) / max(1e-6, dest[2] - dest[0]),
             (y1 - y0) / max(1e-6, dest[3] - dest[1]))
    k = k0 + (k1 - k0) * u
    ccx = (cx + cw / 2) + ((x0 + x1) / 2 - (cx + cw / 2)) * u
    ccy = (cy + ch / 2) + ((y0 + y1) / 2 - (cy + ch / 2)) * u
    w = max(2, int((world[2] - world[0]) * k))
    h = max(2, int((world[3] - world[1]) * k))
    bx0, by0 = ccx - w / 2, ccy - h / 2
    patch = im.crop((max(0, int(world[0])), max(0, int(world[1])),
                     min(im.width, int(world[2])), min(im.height, int(world[3]))))
    canvas.paste(patch.resize((w, h), Image.LANCZOS), (int(bx0), int(by0)))

    # The marks travel with it: they are the reason the agent is opening this image at all.
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    marks = ImageDraw.Draw(layer)
    k = w / max(1e-6, world[2] - world[0])
    inside = lambda q: bx0 <= q[0] <= bx0 + w and by0 <= q[1] <= by0 + h
    on = {i: c for i, q in _marks_in(film, target, state).items()
          if inside(c := (bx0 + (q[0] - world[0]) * k, by0 + (q[1] - world[1]) * k))}
    r = max(3, int(6 * min(1.6, k * 2)))
    _paint_marks(marks, state, on, r, _font(max(9, int(13 * min(1.5, k * 2)))),
                 MARK_ALPHA_DURING)
    canvas.paste(Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB"), (0, 0))
    ImageDraw.Draw(canvas).rectangle([int(bx0), int(by0), int(bx0) + w - 1, int(by0) + h - 1],
                                     outline=ACCENT, width=2)


def _strip_layout(film, t):
    """`[(root, label, x, y, w, h, alpha)]` in canvas coordinates, at time `t`.

    The strip is a row of card slots. A card slides down into its slot when the model is given
    the image and slides back up out of it when the image is discarded, and the cards to its
    right close up over the gap. What the panel is *for* is that the context changes; a row
    that silently had one more or one fewer cell would show the change only to someone
    counting.
    """
    add_t, drop_t, labels, order = {}, {}, {}, []
    for when, op, root, label in film.context_t:
        if op == "add":
            add_t[root], labels[root] = when, label
            if root not in order:
                order.append(root)
        else:
            drop_t[root] = when
    far = float("inf")
    living = [r for r in order if add_t.get(r, far) <= t]
    prev = [r for r in living if drop_t.get(r, far) > t - SLIDE_SECS]
    nxt = [r for r in living if drop_t.get(r, far) > t]
    boxes = _cells(max(len(prev), len(nxt), 1))
    ip = {r: i for i, r in enumerate(prev)}
    inx = {r: i for i, r in enumerate(nxt)}
    gone = [d for d in drop_t.values() if t - SLIDE_SECS < d <= t]
    shift = _ease_out(min(1.0, (t - max(gone)) / SLIDE_SECS)) if gone else 1.0
    _, y0, w, h = boxes[0]
    rise = STRIP_H + 10
    out = []
    for r in prev:
        if r in inx:                                     # in the context, or arriving
            a, b = boxes[ip[r]][0], boxes[inx[r]][0]
            x, y, alpha = a + (b - a) * shift, y0, 1.0
            u = (t - add_t[r]) / SLIDE_SECS
            if u < 1.0:
                e = _ease_out(max(0.0, u))
                y, alpha = y0 - rise * (1 - e), min(1.0, max(0.0, e * 1.5))
        else:                                            # discarded, on its way out
            e = _ease_out(min(1.0, (t - drop_t[r]) / SLIDE_SECS))
            x, y, alpha = boxes[ip[r]][0], y0 - rise * e, max(0.0, 1 - e * 1.4)
        if alpha > 0.01:
            out.append((r, labels.get(r, "?"), x, y, w, h, alpha))
    return out


def _cells(n):
    """`[(x, y, w, h)]` for `n` context cells.

    Cells keep a fixed size until the context outgrows the strip, so a cell does not slide out
    from under the outline as the next image arrives -- the six orthographic views arrive
    together, and a layout that recentered on each arrival would move the image the agent is
    working in.
    """
    n = max(1, n)
    pitch = min(THUMB_PITCH, (LEFT_W - 2 * STRIP_PAD) // n)
    h = min(STRIP_H - 14, round(min(THUMB[0], pitch - 12) * THUMB[1] / THUMB[0]))
    w = round(h * THUMB[0] / THUMB[1])
    y = STRIP_Y + (STRIP_H - h) // 2
    return [(STRIP_PAD + i * pitch, y, w, h) for i in range(n)]


def _thumb(film, root, size, lit):
    """A context preview at `size`, built once and cached -- the cells shrink when the context
    grows.

    Two states: on the stage (lit), or held and not on it (dimmed).
    """
    key = (root, size, lit)
    if key not in film.thumbs:
        im = film.images[root].resize(size, Image.LANCZOS)
        film.thumbs[key] = im if lit else ImageEnhance.Brightness(im).enhance(0.45)
    return film.thumbs[key]


def _cut_phase(now, t):
    """`(outline travel 0..1, zoom 0..1)` through a cut, or None when this is not one."""
    if now.kind != "cut" or now.from_shot is None or not (now.t0 <= t < now.t0 + now.dur):
        return None
    e = t - now.t0
    span = max(1e-6, now.dur * CUT_OUTLINE_SECS / CUT_SECS)
    return (min(1.0, e / span),
            _ease(min(1.0, max(0.0, (e - span) / max(1e-6, now.dur - span)))))


def _draw_strip(canvas, film, root, now, t):
    """The working image context: a row of card slots holding every image the model has.

    Drawn into its own surface and pasted, so a card sliding out of its slot is clipped by the
    panel edge instead of crossing into the text above it. The caption is the image's name
    alone.
    """
    surface = Image.new("RGB", (LEFT_W, STRIP_H), PANEL)
    sdraw = ImageDraw.Draw(surface)
    sdraw.rectangle([2, 2, LEFT_W - 3, STRIP_H - 3], outline=RULE, width=1)
    small = _font(12)
    phase = _cut_phase(now, t)
    cells = _strip_layout(film, t)
    box = {fid: (x, y, w, h) for fid, _, x, y, w, h, _ in cells}
    #: There is one indicator, and while it is traveling it is the only one drawn. Marking
    #: the cell it started from as well would leave a second box behind it, and a cut would
    #: read as the context holding two current images until the travel finished.
    traveling = phase is not None and now.from_shot[0] in box and root in box
    #: Which card is bright. It stays the one being left until the indicator arrives, and the
    #: brightness changes hands at the moment the box does.
    lit = now.from_shot[0] if (phase is not None and phase[0] < 1.0) else root

    for fid, name, x, y, w, h, alpha in cells:
        if fid not in film.images:
            continue
        live = fid == lit
        card = _thumb(film, fid, (w, h), live)
        yy = int(y) - STRIP_Y
        if alpha >= 0.999:
            surface.paste(card, (int(x), yy))
        else:
            surface.paste(card, (int(x), yy), Image.new("L", (w, h), int(255 * alpha)))
        # Caption first, outline last. The bar is opaque, so drawing it after the outline would
        # cut the bottom edge out of the box (the traveling box is drawn after every card, so
        # it passes over the bars).
        bar = max(12, min(16, h // 4))
        sdraw.rectangle([int(x), yy + h - bar, int(x) + w, yy + h], fill=(0, 0, 0))
        sdraw.text((int(x) + 4, yy + h - bar + 1), name, font=small,
                   fill=ACCENT if live else DIM)
        marked = live and not traveling
        sdraw.rectangle([int(x), yy, int(x) + w, yy + h],
                        outline=ACCENT if marked else RULE, width=2 if marked else 1)

    if traveling:
        a, b = box[now.from_shot[0]], box[root]
        u = _ease(phase[0])
        q = [a[i] + (b[i] - a[i]) * u for i in range(4)]
        sdraw.rectangle([q[0], q[1] - STRIP_Y, q[0] + q[2], q[1] - STRIP_Y + q[3]],
                        outline=ACCENT, width=2)
    canvas.paste(surface, (0, STRIP_Y))


def _draw_text_panel(draw, t, active, now):
    draw.rectangle([0, 0, LEFT_W, TEXT_H], fill=PANEL)
    font = _font(17)
    small = _font(15)

    size = lambda n: f"{n/1000:.1f}k" if n >= 1000 else str(n)
    if now.dropped:
        note, ink = (f"context {size(now.dropped)} → 0 · {now.kept} keypoints kept", ACCENT)
    else:
        note, ink = f"context {size(now.ctx)} tokens", DIM
    w = draw.textlength(note, font=small)
    draw.text((LEFT_W - 16 - w, 11), note, font=small, fill=ink)

    outline = CRITIC if now.style == "critic" else (SUBTASK if now.subtask else None)
    if outline:
        draw.rectangle([1, 1, LEFT_W - 2, TEXT_H - 2], outline=outline, width=3)
        tag = now.tag or now.subtask or "critic"
        draw.rectangle([10, 8, 14 + draw.textlength(tag, font=small) + 10, 30], fill=outline)
        draw.text((16, 10), tag, font=small, fill=(16, 16, 18))

    here = now.subtask
    lines = [b for b in active if b.line and b.subtask == here][-8:]

    y = TEXT_H - 16
    for i, b in enumerate(reversed(lines)):
        shown = b.line
        if b is lines[-1] and b.typed:
            shown = b.line[:max(0, int((t - b.t0) * b.cps))]
        color = {"reason": TEXT, "stage": ACCENT, "critic": CRITIC,
                  "harness": HARNESS}.get(b.style, DIM)
        if i:
            color = tuple(int(c * max(0.25, 1 - i * 0.18)) for c in color)
        newest = b is lines[-1]
        if b.style in ("reason", "critic") and newest:
            f = _fit_font(draw, b.line, LEFT_W - 32, TEXT_H - 58)
        else:
            f = font if b.style in ("reason", "stage") else small
        rows = _wrap(draw, shown, f, LEFT_W - 32,
                     REASON_ROWS + 3 if b.style in ("reason", "critic")
                     else 2 if b.style in ("stage", "harness") else 1)
        for row in reversed(rows):
            y -= (f.size + 8) if b.style in ("reason", "critic") else 21
            if y < 38:
                break
            draw.text((16, y), row, font=f, fill=color)
        if y < 38:
            break


def _fit_font(draw, text, width, height):
    for size in range(17, 10, -1):
        rows = _wrap(draw, " ".join(text.split()), _font(size), width, height // (size + 8))
        if not " ".join(rows).rstrip().endswith("…"):
            return _font(size)
    return _font(11)


def _wrap(draw, text, font, width, max_rows):
    words, rows, line = text.split(), [], ""
    used = 0
    for i, word in enumerate(words):
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) <= width or not line:
            line, used = trial, i + 1
        else:
            rows.append(line)
            line, used = word, i + 1
            if len(rows) == max_rows:
                line = ""
                used = i
                break
    if line and len(rows) < max_rows:
        rows.append(line)
        used = len(words)
    if used < len(words) and rows:
        rows[-1] = _clip(draw, rows[-1] + " …", font, width)
    return rows or [""]


def _clip(draw, text, font, width):
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def _draw_legend(draw, film, state):
    x = LEFT_W
    draw.rectangle([x, 0, CANVAS[0], CANVAS[1]], fill=PANEL)
    draw.line([(x, 0), (x, CANVAS[1])], fill=RULE)
    points = list(state)
    draw.text((x + 16, 14), film.instance_id, font=_font(16), fill=TEXT)
    draw.text((x + 16, 36), f"{len(state.placed())} of {len(points)} placed",
              font=_font(14), fill=DIM)
    draw.line([(x + 16, 58), (CANVAS[0] - 16, 58)], fill=RULE)

    parts = list(state.parts.items())
    if not points and not parts:
        draw.text((x + 16, 74), "planning…", font=_font(14), fill=DIM)
        return

    in_part = {i for _, ids in parts for i in ids}
    loose = [p for p in points if p.id not in in_part]
    rows = len(points) + len(parts) + (1 if loose and parts else 0)
    row = min(24, (CANVAS[1] - 90) // max(1, rows))
    font = _font(max(10, min(14, row - 8)))

    def mark(p, y, indent):
        cx, cy = x + 24 + indent, y + row // 2 - 1
        r = max(2, row // 6)
        if p.status == "observed":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=OBSERVED)
        elif p.status == "inferred":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=OBSERVED, width=1)
        elif p.status == "pruned":
            draw.line([(cx - r, cy), (cx + r, cy)], fill=PRUNED, width=2)
        else:
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RULE, width=1)
        draw.text((x + 36 + indent, y), p.id if p.placed else "", font=font,
                  fill=ACCENT if p.placed else PANEL)
        draw.text((x + 74 + indent, y), p.name, font=font, fill=TEXT if p.placed else DIM)

    y = 72
    for name, ids in parts:
        draw.text((x + 16, y), name, font=font,
                  fill=TEXT if any(state[i].placed for i in ids) else DIM)
        y += row
        for i in ids:
            mark(state[i], y, 16)
            y += row
    if loose and parts:
        y += row
    for p in loose:
        mark(p, y, 0)
        y += row


# ------------------------------------------------------------------------------- encoding

def _encoder():
    """The ffmpeg to encode with: the one on PATH, or else the static binary `imageio_ffmpeg`
    ships, so a machine without a system ffmpeg still encodes."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("no ffmpeg on PATH and imageio_ffmpeg is not installed; "
                           "the film can still be inspected with --still")
    return imageio_ffmpeg.get_ffmpeg_exe()


def render(run_dir, out_path, fps=FPS, still=None, progress=False):
    film = build_film(run_dir)
    if still is not None:
        return compose(film, still), film

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = CANVAS
    proc = subprocess.Popen(
        [_encoder(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n = int(film.duration * fps)
    for i in range(n):
        proc.stdin.write(compose(film, i / fps).tobytes())
        if progress and i % (fps * 10) == 0:
            print(f"  {i/fps:5.0f}s / {film.duration:.0f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    return out_path, film


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path, help="a run directory, or a trajectory.jsonl")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--still", type=float, help="render one frame at this second instead")
    args = ap.parse_args()

    if args.still is not None:
        img, film = render(args.run_dir, None, still=args.still)
        dest = args.out or Path("tmp") / f"still_{args.still:.0f}s.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, quality=93)
        print(f"{film.duration:.0f}s film, {len(film.beats)} beats -> still {dest}")
    else:
        dest = args.out or (args.run_dir / "trajectory.mp4" if args.run_dir.is_dir()
                            else args.run_dir.with_suffix(".mp4"))
        out, film = render(args.run_dir, dest, progress=True)
        print(f"{film.duration:.0f}s, {len(film.beats)} beats -> {out}")
