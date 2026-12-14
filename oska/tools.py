"""The task-specific tools: `crop`, `zoom`, `adjust`.

Each takes the id of a frame the agent has already seen, and returns a new `View` registered
under a fresh id. Nothing here asks the model to do arithmetic: the frame that comes back
carries the mapping, so a coordinate read off the returned image is convertible by the tool
layer alone.
"""

from pathlib import Path

import yaml
from PIL import ImageEnhance, ImageFont, ImageOps

from .frames import Frame

PROMPTS = Path(__file__).resolve().parent / "prompts"

# Cap on the long side of any returned image, in pixels. Purely a cost control: image tokens
# dominate this loop's context. It bounds runaway requests without quietly rewriting deliberate
# ones -- a tall crop of a standing animal legitimately wants ~1200px, and a cap that clipped it
# would silently change the zoom the agent asked for.
#
# Note that upsampling a small crop *past* its source resolution is intentional and worth the
# tokens: the vision encoder tiles at a fixed patch size, so a 60x40 patch blown up to 600x400
# occupies far more patches and is legible where the original was not. No new detail exists in
# it; the model can simply resolve what is already there.
MAX_EDGE = 1536


def crop(reg, frame_id, bbox):
    """Cut `bbox` out of the frame `frame_id`. Coordinates are in that frame's pixels.

    An out-of-range box is clamped to the frame, which keeps the returned frame's transform
    exact.
    """
    view = reg.get(frame_id)
    x0, y0, x1, y1 = _clamp(bbox, view.frame)
    patch = view.image.crop((x0, y0, x1, y1))

    # The crop's top-left corner, expressed in the original image, becomes the new offset.
    # Scale is untouched: cutting a region out does not resample it.
    ox, oy = view.frame.to_original(x0, y0)
    frame = Frame(reg.new_id(), ox, oy, view.frame.scale_x, view.frame.scale_y,
                  patch.width, patch.height, frame_id, "crop")
    return reg.register(frame, patch)


def zoom(reg, frame_id, size):
    """Resample the frame. `size` is either a long-edge length or an explicit (width, height).

    Scale is recomputed from the dimensions actually produced, per axis, so a non-uniform
    resize stays exactly described rather than approximately.
    """
    view = reg.get(frame_id)
    out_w, out_h = _target_size(size, view.image.width, view.image.height)
    resized = view.image.resize((out_w, out_h), resample=3)  # 3 = LANCZOS

    frame = Frame(reg.new_id(), view.frame.offset_x, view.frame.offset_y,
                  view.frame.scale_x * out_w / view.image.width,
                  view.frame.scale_y * out_h / view.image.height,
                  out_w, out_h, frame_id, "zoom")
    return reg.register(frame, resized)


def adjust(reg, frame_id, brightness=1.0, contrast=1.0, autocontrast=False):
    """Lighten or stretch the tones of a frame, for a region lost in shadow.

    Geometry is untouched, so the returned frame carries its parent's transform and a
    coordinate read off it means what it did before.

    This recovers only what the sensor captured. A region crushed to black holds nothing to
    bring back, and brightening it yields noise that looks like structure -- which is worse
    than the shadow was.
    """
    if brightness == 1.0 and contrast == 1.0 and not autocontrast:
        raise ValueError("adjust was asked to change nothing")
    for name, value in (("brightness", brightness), ("contrast", contrast)):
        if not 0.2 <= value <= 4.0:
            raise ValueError(f"{name}={value} is outside 0.2..4.0; beyond that the result is "
                             f"no longer a photograph of anything")

    view = reg.get(frame_id)
    im = view.image
    if autocontrast:
        im = ImageOps.autocontrast(im, cutoff=1)
    if brightness != 1.0:
        im = ImageEnhance.Brightness(im).enhance(brightness)
    if contrast != 1.0:
        im = ImageEnhance.Contrast(im).enhance(contrast)

    f = view.frame
    frame = Frame(reg.new_id(), f.offset_x, f.offset_y, f.scale_x, f.scale_y,
                  im.width, im.height, frame_id, "adjust")
    return reg.register(frame, im)


# --------------------------------------------------------------------------- model-facing

#: Dispatch table for a tool call arriving from the model.
TOOL_FUNCTIONS = {"crop": crop, "zoom": zoom, "adjust": adjust}

#: The prompt files a run reads, (loop, tools): the system's, and the 2D ablation arm's, which
#: are the system's with the 3D components cut.
SPECS = ("loop.yaml", "tools.yaml")
NO_3D_SPECS = ("loop_no3d.yaml", "tools_no3d.yaml")
#: The detection prompt.
DETECT_SPEC = "detect.yaml"


def spec_fingerprint(names=SPECS):
    """What a run read, for its header: the system's version, a content hash of each prompt
    file in `names`, the git commit, and whether the package has uncommitted changes."""
    import hashlib
    import subprocess
    from . import VERSION
    out = {"version": VERSION,
           "prompts_sha": {name: hashlib.sha256((PROMPTS / name).read_bytes()).hexdigest()[:12]
                           for name in names}}
    root = PROMPTS.parent.parent
    try:
        out["git_head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                         capture_output=True, text=True, timeout=10).stdout.strip() or None
        out["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "--", "oska"],
                                               cwd=root, capture_output=True, text=True,
                                               timeout=10).stdout.strip())
    except Exception:
        out["git_head"], out["git_dirty"] = None, None
    return out


def load_tool_spec(path=None):
    """The model-facing tool definitions, from YAML.

    They live outside this file because they are prompt text.

    Returns the parsed spec: `id`, `frame_note` for the system prompt, and `tools` as
    provider-neutral (name, description, parameters) triples for the backend adapter to
    reshape.
    """
    return yaml.safe_load(Path(path or PROMPTS / "tools.yaml").read_text())


# --------------------------------------------------------------------------- helpers

def _clamp(bbox, frame):
    x0, y0, x1, y1 = (round(v) for v in bbox)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame.width, x1), min(frame.height, y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ValueError(f"empty crop {bbox} against {frame.width}x{frame.height} frame "
                         f"{frame.frame_id}")
    return x0, y0, x1, y1


def _target_size(size, width, height):
    """Resolve `size` to concrete output dimensions, capped at MAX_EDGE."""
    if isinstance(size, (tuple, list)):
        out_w, out_h = (max(1, round(v)) for v in size)
        if max(out_w, out_h) > MAX_EDGE:                 # shrink proportionally to the cap
            k = MAX_EDGE / max(out_w, out_h)
            out_w, out_h = max(1, round(out_w * k)), max(1, round(out_h * k))
        return out_w, out_h

    long_edge = min(max(1, round(size)), MAX_EDGE)
    k = long_edge / max(width, height)
    return max(1, round(width * k)), max(1, round(height * k))


def label_anchor(canvas, x, y, r, text, font, width):
    """Where to put a dot's label: to its right, unless that runs off the canvas.

    Labels near the right edge would otherwise be clipped, and a half-visible id is worse
    than a displaced one -- the id is the only handle joining a dot to its attributes. Labels
    are not kept clear of one another: ids are short.
    """
    tw = canvas.textlength(text, font=font)
    if x + r + 3 + tw > width - 2:
        return x - r - 3 - tw, y - r
    return x + r + 3, y - r


def _font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()
