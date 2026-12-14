"""Query point -> candidate masks -> reconstruction, from the agent's environment.

The two model stages run in their own interpreters (`paths.py`); this module is the agent-side
handle on them, standard library plus the hash of two files:

    cands = segment(image, (x, y), out_dir)       # SAM 3; three masks
    npz = reconstruct(image, cands.mask(k))        # SAM 3D Objects; cached

**The reconstruction is cached on the content of its inputs**, image bytes and mask bytes,
not on the click: two clicks that produce the same mask are the same reconstruction, and the
same click on a different image is not. The cache lives at `tmp/recon/<key>/<stem>.npz`.

Each call returns how long the stage took and the load average it ran under, because a stage's
time depends on what else the machine is running.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass

from . import paths
from .locks import card_lock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(REPO_ROOT, "tmp", "recon")
#: Longest edge handed to SAM 3D Objects. The stored intrinsics are normalized -- the
#: principal point is 0.5, 0.5 and `Reconstruction` multiplies by the stored H and W -- so the
#: camera is resolution-independent and a mesh built from a smaller copy can carry the original
#: dimensions. 1536 is `tools.MAX_EDGE` and sits inside the documented API image limits.
MAX_RECON_EDGE = 1536


class StageError(RuntimeError):
    """A model stage exited non-zero; carries the tail of its output."""


@dataclass
class Candidates:
    image: str
    point: tuple
    masks: list        # paths, by index
    scores: list
    areas: list
    sheet: str         # the three candidates over the photograph
    seconds: float
    load: float

    def mask(self, k):
        if not 0 <= k < len(self.masks):
            raise ValueError(f"candidate {k} does not exist; there are {len(self.masks)}")
        return self.masks[k]

    def as_dict(self):
        return {"image": self.image, "point": list(self.point), "masks": self.masks,
                "scores": self.scores, "areas": self.areas, "sheet": self.sheet,
                "seconds": self.seconds, "load": self.load}


def segment(image, point, out_dir):
    """Run SAM 3 on one click. Returns the three candidates; selection is the caller's."""
    x, y = int(round(point[0])), int(round(point[1]))
    t0, load = time.time(), os.getloadavg()[0]
    _run([str(paths.path("SAM3_PYTHON")), "-m", "oska.segment", str(image),
          "--point", str(x), str(y), "--out", str(out_dir)], need_mb=SAM3_NEED_MB)
    stem = os.path.splitext(os.path.basename(str(image)))[0]
    with open(os.path.join(out_dir, f"{stem}.candidates.json")) as f:
        rec = json.load(f)
    c = rec["candidates"]
    return Candidates(image=rec["image"], point=(x, y), masks=[d["mask"] for d in c],
                      scores=[d["score"] for d in c], areas=[d["area"] for d in c],
                      sheet=rec["sheet"], seconds=time.time() - t0, load=load)


def cache_key(image, mask):
    h = hashlib.sha1()
    for p in (image, mask):
        with open(p, "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    return h.hexdigest()[:12]


def seed_key(image, mask, seed=None):
    """The cache directory name for this image, mask and seed.

    The default seed carries no suffix; any other seed gets one, so two seeds of the same mask
    never share a directory.
    """
    return cache_key(image, mask) + ("" if seed in (None, SEEDS[0]) else f".s{seed}")


def cached(image, mask, cache_dir=CACHE_DIR, seed=None):
    """The npz for this image, mask and seed if it has been built, else None."""
    stem = os.path.splitext(os.path.basename(str(image)))[0]
    path = os.path.join(cache_dir, seed_key(image, mask, seed), f"{stem}.npz")
    return path if os.path.exists(path) else None


def _capped(image, mask, build, max_edge):
    """Copies of the image and mask with the longest edge at `max_edge`, or None if it fits.

    The mask is resampled nearest, which keeps it binary. Both keep the image's stem, since the
    reconstruction names its npz after it.
    """
    from PIL import Image
    with Image.open(image) as im:
        w, h = im.size
        if max(w, h) <= max_edge:
            return None
        k = max_edge / max(w, h)
        size = (max(1, round(w * k)), max(1, round(h * k)))
        os.makedirs(build, exist_ok=True)
        stem = os.path.splitext(os.path.basename(str(image)))[0]
        img_out = os.path.join(build, f"{stem}.jpg")
        im.convert("RGB").resize(size, Image.LANCZOS).save(img_out, quality=95)
    with Image.open(mask) as m:
        mask_out = os.path.join(build, f"{stem}.capped-mask.png")
        m.resize(size, Image.NEAREST).save(mask_out)
    return img_out, mask_out, (w, h), size


def reconstruct(image, mask, cache_dir=CACHE_DIR, seed=42, max_edge=MAX_RECON_EDGE):
    """Image + mask -> npz path, building it with SAM 3D Objects unless it is cached.

    A photograph longer than `max_edge` is reconstructed from a capped copy and the npz is
    then given the **original** H and W, so every projection stays in photograph pixels and
    nothing downstream -- the frames, the scene, the answer -- has to know. The
    npz records what it was actually built from in `recon_H`/`recon_W`. The cache key is still
    the original image and mask, so a directory still says what was asked for.

    Returns (path, seconds, load); seconds is 0 on a cache hit.
    """
    hit = cached(image, mask, cache_dir, seed)
    if hit:
        return hit, 0.0, os.getloadavg()[0]
    stem = os.path.splitext(os.path.basename(str(image)))[0]
    out = os.path.join(cache_dir, seed_key(image, mask, seed))
    # Built beside the target and moved in whole, so a run killed mid-write never leaves a
    # partial npz where `cached` would find it.
    build = out + ".building"
    t0, load = time.time(), os.getloadavg()[0]
    _build(image, mask, build, seed, max_edge)
    os.replace(build, out)
    return os.path.join(out, f"{stem}.npz"), time.time() - t0, load


def _build(image, mask, build, seed, max_edge):
    """SAM 3D into `build`, from a capped copy when the photograph is large, and the npz given
    the original H and W."""
    shutil.rmtree(build, ignore_errors=True)
    small = _capped(image, mask, os.path.join(build, "capped"), max_edge)
    src_image, src_mask = (small[0], small[1]) if small else (image, mask)
    _run([str(paths.path("SAM3D_PYTHON")), "-m", "oska.reconstruct", str(src_image),
          "--mask", str(src_mask), "--out", build, "--seed", str(seed)], need_mb=RECON_NEED_MB)
    stem = os.path.splitext(os.path.basename(str(image)))[0]
    npz = os.path.join(build, f"{stem}.npz")
    if small:
        _restore_size(npz, small[2])
        shutil.rmtree(os.path.join(build, "capped"), ignore_errors=True)
    return npz


def _restore_size(npz_path, original):
    """Give a mesh built from a capped copy the original photograph's H and W.

    Sound because the stored `K` is normalized: `Reconstruction` reads `fx = K[0,0] * W`, so
    the camera follows whatever dimensions the file carries.
    """
    import numpy as np
    d = dict(np.load(npz_path, allow_pickle=True))
    d["recon_H"], d["recon_W"] = d["H"], d["W"]
    d["W"], d["H"] = np.asarray(original[0]), np.asarray(original[1])
    np.savez_compressed(npz_path, **d)        # the arrays keep the narrow types they were written in


def _gpus():
    """`[(index, free MiB)]` from nvidia-smi; empty when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return []
    cards = []
    for line in out.strip().splitlines():
        try:
            i, used, total = (int(v) for v in line.split(", "))
        except ValueError:
            continue
        cards.append((i, total - used))
    return cards


#: Free memory SAM 3D needs on one card, in MiB.
RECON_NEED_MB = 18 * 1024
#: And SAM 3, for the mask, in MiB.
SAM3_NEED_MB = 4 * 1024
#: A claimed card stays locked until its job holds this share of what it needs, or exits, or
#: this many seconds pass: the window in which a second job could read the same free memory.
SETTLE_FRACTION, SETTLE_S, SETTLE_POLL_S = 0.75, 180, 2
#: How long to wait for a card with that much free before giving up, and how often to look.
#: `AGENT_GPU_WAIT_S` overrides the wait: `run_batch --gpu-wait-min` sets it, since a chunk of
#: tens queues for the cards far longer than one run ever waits.
GPU_WAIT_S, GPU_POLL_S = float(os.environ.get("AGENT_GPU_WAIT_S") or 45 * 60), 30


def wait_for_gpu(need_mb, timeout_s=GPU_WAIT_S, poll_s=GPU_POLL_S, cards=None,
                 sleep=time.sleep, clock=time.time, say=None):
    """The index of the freest card once it has `need_mb` free, waiting up to `timeout_s` for
    one: the freest card is not necessarily big enough. Returns None when nvidia-smi cannot be
    read, so the caller proceeds without waiting; raises `StageError` on timeout. A line every
    five minutes says what it is waiting for."""
    cards = cards or _gpus
    say = say or (lambda msg: print(msg, file=sys.stderr, flush=True))
    t0, last = clock(), None
    while True:
        found = cards()
        if not found:
            return None
        best = max(found, key=lambda c: c[1])
        if best[1] >= need_mb:
            return best[0]
        waited = clock() - t0
        if waited >= timeout_s:
            raise StageError(f"no GPU has {need_mb / 1024:.0f} GB free after {waited / 60:.0f} min "
                             f"of waiting; the freest has {best[1] / 1024:.1f} GB")
        if last is None or waited - last >= 300:
            say(f"  waiting for a GPU with {need_mb / 1024:.0f} GB free; the freest has "
                f"{best[1] / 1024:.1f} GB ({waited / 60:.0f} min so far)")
            last = waited
        sleep(poll_s)


def pinned_card(env=None):
    """The physical card `CUDA_VISIBLE_DEVICES` pins, when it names exactly one; else None."""
    value = (env if env is not None else os.environ).get("CUDA_VISIBLE_DEVICES", "").strip()
    return int(value) if value.isdigit() else None


def pinned_cards(env=None):
    """For `wait_for_gpu`: a reader of the pinned card alone, or None (every card) when no
    single card is pinned."""
    card = pinned_card(env)
    return None if card is None else (lambda: [c for c in _gpus() if c[0] == card])


@contextmanager
def claim_card(need_mb, pinned=None, timeout_s=GPU_WAIT_S, poll_s=GPU_POLL_S, cards=None,
               sleep=time.sleep, clock=time.time, say=None):
    """A card with `need_mb` free, its admission lock held while the caller starts its job.
    Pinned: wait for that card's lock, then for room on it. Not pinned: the freest card with
    room whose lock is free, rechecked under the lock. Yields the index, or None when nvidia-smi
    cannot be read (the caller runs without a claimed card); `StageError` on timeout."""
    cards = cards or _gpus
    say = say or (lambda msg: print(msg, file=sys.stderr, flush=True))
    if not cards():
        yield None
        return
    if pinned is not None:
        with card_lock(pinned):
            wait_for_gpu(need_mb, timeout_s=timeout_s, poll_s=poll_s,
                         cards=lambda: [c for c in cards() if c[0] == pinned],
                         sleep=sleep, clock=clock, say=say)
            yield pinned
        return
    t0, last = clock(), None
    while True:
        found = sorted(cards(), key=lambda c: -c[1])
        for index, free in found:
            if free < need_mb:
                break
            with card_lock(index, blocking=False) as held:
                if not held:
                    continue
                if dict(cards()).get(index, 0) >= need_mb:
                    yield index
                    return
        waited = clock() - t0
        if waited >= timeout_s:
            best = found[0][1] if found else 0
            raise StageError(f"no GPU has {need_mb / 1024:.0f} GB free after {waited / 60:.0f} min "
                             f"of waiting; the freest has {best / 1024:.1f} GB")
        if last is None or waited - last >= 300:
            say(f"  waiting for a GPU with {need_mb / 1024:.0f} GB free ({waited / 60:.0f} min so far)")
            last = waited
        sleep(poll_s)


def _settle(proc, card, free_before, need_mb, cards=None, sleep=time.sleep, clock=time.time):
    """Return once the job on `card` holds `SETTLE_FRACTION` of `need_mb`, or has exited, or
    `SETTLE_S` has passed -- the moment the card's lock can go to the next job."""
    cards = cards or _gpus
    t0 = clock()
    while proc.poll() is None and clock() - t0 < SETTLE_S:
        free_now = dict(cards()).get(card)
        if free_now is not None and free_before - free_now >= SETTLE_FRACTION * need_mb:
            return
        sleep(SETTLE_POLL_S)


#: A GPU stage that dies of CUDA out-of-memory is retried by the harness rather than handed to the model, which
#: cannot influence the build: on a shared node a job that settled under its need can still grow past what a
#: neighbor left free. The wait grows with each attempt.
OOM_RETRIES, OOM_BACKOFF_S = 3, 60
OOM_MARKS = ("out of memory", "outofmemoryerror", "cublas_status_alloc_failed")


def _run(cmd, need_mb):
    """`_run_once`, retried after a CUDA out-of-memory death (`OOM_RETRIES`); any other failure raises at once."""
    for attempt in range(OOM_RETRIES + 1):
        try:
            return _run_once(cmd, need_mb)
        except StageError as exc:
            if attempt == OOM_RETRIES or not any(m in str(exc).lower() for m in OOM_MARKS):
                raise
            time.sleep(OOM_BACKOFF_S * (attempt + 1))


def _run_once(cmd, need_mb):
    """Run a GPU stage in its own interpreter, on a card claimed for `need_mb` (`claim_card`),
    held until the stage holds its memory (`_settle`). An explicit `CUDA_VISIBLE_DEVICES` naming
    one card pins it -- `run_batch` pins one per slot -- and the stage still waits for room
    there; a list of cards is left to the stage. Output goes to files, not pipes, since a stage
    writing while the lock is held must not block on a full pipe."""
    env = dict(os.environ)
    pinned = pinned_card(env)
    multi = "CUDA_VISIBLE_DEVICES" in env and pinned is None
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        if not multi:
            with claim_card(need_mb, pinned=pinned) as card:
                if card is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(card)
                before = dict(_gpus()).get(card) if card is not None else None
                proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=out, stderr=err, text=True, env=env)
                if card is not None and before is not None:
                    _settle(proc, card, before, need_mb)
        else:
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=out, stderr=err, text=True, env=env)
        rc = proc.wait()
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    if rc != 0:
        tail = "\n".join((stdout + "\n" + stderr).strip().splitlines()[-25:])
        raise StageError(f"{os.path.basename(cmd[0])} {cmd[2]} exited {rc}:\n{tail}")
    return stdout


# ------------------------------------------------------------- how well the mesh fits the mask

#: Rays the fit check aims to cast, whatever the photograph's size. The grid is one ray per
#: `step` pixels, so the cost follows image area; a stride derived from this target holds every
#: photograph near the same cost (`fit_step`).
FIT_RAYS = 45_000
#: Rays per call to the intersector. See the comment where it is used.
RAY_BLOCK = 2_000


def fit_step(width, height, target=FIT_RAYS):
    """The stride for a photograph of this size: 4 up to about 0.9 megapixels, coarser above."""
    return max(4, round((width * height / target) ** 0.5))


def silhouette_iou(npz_path, mask_path, grids):
    """IoU between the reconstruction's silhouette from the photograph's camera and the SAM 3
    mask it was built from, on a pixel grid of stride `fit_step`, plus the centroid offset in
    px; the two grids go into `grids`.

    Neither the click nor the model can see this number, but the loop can: a reconstruction
    that does not fit its own mask is off the photograph everywhere, and every marker placed
    in it projects wrong however well it was placed.
    """
    import numpy as np
    from PIL import Image
    from .curve_skeleton import outer_surface
    from .frame import Reconstruction
    r = Reconstruction(npz_path)
    outer = outer_surface(r)
    mask = np.array(Image.open(mask_path)) > 0
    if mask.ndim == 3:
        mask = mask[..., -1]
    step = fit_step(r.W, r.H)
    ys, xs = np.mgrid[0:r.H:step, 0:r.W:step]
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float) + step / 2
    origins, dirs = [], []
    for u, v in pts:
        o, d = r.ray_through_pixel(u, v)
        origins.append(o); dirs.append(d)
    # In blocks, because without embree trimesh falls back to a pure-numpy intersector whose
    # working set is rays x triangles, tens of GB for a full grid against a dense mesh. Blocking
    # bounds the memory and changes no result -- the hits are the same, computed a slice at a time.
    origins, dirs = np.asarray(origins), np.asarray(dirs)
    hit = np.zeros(len(origins), dtype=bool)
    for i in range(0, len(origins), RAY_BLOCK):
        hit[i:i + RAY_BLOCK] = outer.ray.intersects_any(origins[i:i + RAY_BLOCK],
                                                        dirs[i:i + RAY_BLOCK])
    m = mask[np.minimum(ys.ravel() + step // 2, r.H - 1), np.minimum(xs.ravel() + step // 2, r.W - 1)]
    inter = float(np.logical_and(hit, m).sum()); union = float(np.logical_or(hit, m).sum())
    def centroid(sel):
        return pts[sel].mean(0) if sel.any() else np.array([np.nan, np.nan])
    off = float(np.linalg.norm(centroid(hit) - centroid(m)))
    # the dorsal overshoot: per grid column holding mask, the mesh's top row against the
    # mask's, positive when the mesh's back stands above the photograph's. IoU does not see
    # this, and a dorsal pick lands on it.
    H_, M_ = hit.reshape(ys.shape), m.reshape(ys.shape)
    tops = []
    for c in range(ys.shape[1]):
        mc, hc = np.where(M_[:, c])[0], np.where(H_[:, c])[0]
        if len(mc) and len(hc):
            tops.append((mc[0] - hc[0]) * step)
    dorsal = float(np.median(tops)) if tops else float("nan")
    # `covered` is the fraction of the **mask** the mesh accounts for, and it is what says
    # whether a reconstruction is registered to its photograph. IoU cannot: SAM 3D completes an
    # occluded subject amodally, so its silhouette legitimately exceeds a mask that covers only
    # what is visible, and IoU reads that as failure. The failure that matters -- a mesh
    # displaced from the photograph -- shows up as missing coverage.
    grids.update(hit=H_, mask=M_, step=step)
    return {"iou": inter / max(union, 1.0), "covered": inter / max(float(m.sum()), 1.0),
            "center_offset_px": off, "dorsal_offset_px": dorsal,
            "mesh_area": float(hit.mean()), "mask_area": float(m.mean())}


def mask_beside(npz_path):
    """Where the SAM 3 mask a reconstruction was built from is kept: `<stem>.mask.png` beside
    the npz, written and read by the scene."""
    return os.path.splitext(npz_path)[0] + ".mask.png"


#: Seeds tried, in order, when a reconstruction does not fit its mask; the first is the
#: upstream default. Each is cached.
SEEDS = (42, 7, 13)


#: The overlay's three colors: the mesh where it explains the mask, the mask the mesh does not
#: reach, and the mesh beyond the mask.
OVERLAY_AGREE = (80, 200, 255)
OVERLAY_MISSING = (255, 70, 70)
OVERLAY_EXTRA = (255, 210, 60)


def silhouette_overlay(npz_path, mask_path, image_path):
    """The reconstruction's silhouette over the photograph, as a picture to judge by eye.

    Three colors, because the two ways a mesh and a mask disagree mean opposite things. **Red**
    is mask the mesh does not reach: the photograph shows the subject there and the
    reconstruction does not, which is the registration failure this check exists for.
    **Yellow** is mesh beyond the mask, which
    for an occluded subject is correct, since SAM 3D completes what the photograph hides, and is
    why a scalar overlap score reads an occluded person as a failure. **Blue** is agreement.

    Reuses the grid the fit already computes, so it costs nothing beyond the drawing. One cell
    per `step` pixels, at least 4 (`fit_step`), so the edges are blocky by
    construction: this is for judging where the mesh sits, not for measuring.
    """
    import numpy as np
    from PIL import Image
    grids = {}
    fit = silhouette_iou(npz_path, mask_path, grids=grids)
    hit, mask = grids["hit"], grids["mask"]
    base = Image.open(image_path).convert("RGB")
    tint = np.zeros((*hit.shape, 4), dtype=np.uint8)
    tint[hit & mask] = (*OVERLAY_AGREE, 90)
    tint[mask & ~hit] = (*OVERLAY_MISSING, 170)
    tint[hit & ~mask] = (*OVERLAY_EXTRA, 110)
    layer = Image.fromarray(tint, "RGBA").resize(base.size, Image.NEAREST)
    out = base.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB"), fit
