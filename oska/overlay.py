"""Rendering keypoint state onto a frame, and the text that goes beside it.

`overlay_state` is the self-verification view: the model looks at where its points landed and
says which are wrong and in which direction. It is **not** a measuring instrument -- nothing
reads a coordinate back off it, because the harness drew the dots and already knows where
they are. Numbered markers bind reliably to their points, so the image carries short ids and
the text beside it carries everything else.

That split is what keeps the render legible as points accumulate. The image answers the one
question only an image can -- is this point in the right place -- and the text answers the
rest, including the points that have no dot at all because they were never placed.

The tool is bound to one instance's state before the model ever sees it, so there is no
instance argument to get wrong. That follows from one-instance-per-loop.
"""

from PIL import Image, ImageDraw

from .frames import Frame
from .state import PLACED
from .tools import _font, label_anchor

OBSERVED_FILL = (255, 255, 255)
INFERRED_FILL = None            # hollow: the image shows through, so the two read apart
RING = (20, 20, 20)
LABEL = (255, 230, 0)
#: The tree the plan declared, drawn under the dots. Deliberately not white: a bone is
#: context for judging the points, not another measurement competing with them.
BONE = (120, 190, 255)


def overlay_state(state, reg, frame_id):
    """Draw the instance's placed points onto the frame `frame_id`.

    Points live in original-image pixels and are mapped into this frame to be drawn; those
    that fall outside it are skipped, since a crop of the head does not contain the tail.
    Observed points are filled, inferred ones hollow.
    """
    view = reg.get(frame_id)
    im = view.image.copy()
    canvas = ImageDraw.Draw(im)

    ref = max(im.size)
    r = max(3, round(ref * 0.007))
    font = _font(max(11, round(ref * 0.016)))

    # Edges first, so the dots sit on top of them rather than being cut by them. An edge is
    # drawn only when both ends are placed and both fall inside this frame -- a limb chain
    # running out of a crop of the head would otherwise be a line to nowhere.
    at = {p.id: view.frame.from_original(p.x, p.y) for p in state.placed()}
    for parent, child in getattr(state, "edges", []):
        if parent in at and child in at:
            x0, y0 = at[parent]
            x1, y1 = at[child]
            if view.frame.contains(x0, y0) and view.frame.contains(x1, y1):
                canvas.line([x0, y0, x1, y1], fill=BONE, width=max(2, r // 2))

    for point in state.placed():
        x, y = view.frame.from_original(point.x, point.y)
        if not view.frame.contains(x, y):
            continue
        canvas.ellipse([x - r, y - r, x + r, y + r],
                       fill=OBSERVED_FILL if point.status == "observed" else INFERRED_FILL,
                       outline=RING, width=2)
        if point.status == "inferred":       # a white inner ring, so a hollow dot stays
            canvas.ellipse([x - r + 2, y - r + 2, x + r - 2, y + r - 2],
                           outline=OBSERVED_FILL, width=2)
        canvas.text(label_anchor(canvas, x, y, r, point.id, font, im.width), point.id,
                    font=font, fill=LABEL, stroke_width=2, stroke_fill=(0, 0, 0))

    f = view.frame
    frame = Frame(reg.new_id(), f.offset_x, f.offset_y, f.scale_x, f.scale_y,
                  im.width, im.height, frame_id, "overlay_state")
    return reg.register(frame, im)


def state_text(state, view=None):
    """The text block that accompanies an overlay.

    Carries what the image cannot: full anatomical names, why an inferred point sits where it
    does, and the slots with no dot at all -- planned ones still to resolve, pruned ones
    deliberately left empty. Without this the render silently looks complete when it is not.
    """
    lines = []
    for point in state:
        row = f"{point.id:>4}  {point.name:<22} {point.status}"
        if point.basis:
            row += f", from {point.basis}"
        if point.status in PLACED and view is not None:
            x, y = view.frame.from_original(point.x, point.y)
            if not view.frame.contains(x, y):
                row += "  [outside this view]"
        if point.note:
            row += f'  "{point.note}"'
        lines.append(row)

    outstanding = len(state.outstanding())
    header = (f"{len(state.placed())} placed, {outstanding} still planned, "
              f"{sum(1 for p in state if p.status == 'pruned')} pruned")
    return header + "\n" + "\n".join(lines)


PANEL_BG = (18, 18, 22)
PANEL_TEXT = (222, 222, 226)
PANEL_DIM = (120, 120, 128)
PANEL_RULE = (52, 52, 60)


def render_report(state, view, title=None):
    """The overlay beside a legend of what each id is. For reading by eye, not for the model.

    `overlay_state` deliberately puts only short ids on the image and leaves the names to the
    accompanying text, which is right for the model -- it already receives that text, and
    baking it into the image would only spend image tokens. A person looking at a saved render
    has no accompanying text, so this pairs the two into one picture.

    Returns a PIL image, not a `View`: it is not a frame the agent can address, and giving it
    an id would invite exactly that.
    """
    points = list(state)
    img = view.image
    # The plan's hierarchy, as the film's legend has it (`video.py`): each part by name, and
    # under it the keypoints that part declared. A part that declared nothing shows its name
    # and nothing beneath, which is the thing a flat list cannot say.
    parts = [(name, [i for i in ids if i in {p.id for p in points}]) for name, ids in state.parts.items()]
    rows = len(points) + len(parts)

    size = max(13, min(20, round(img.height / max(rows + 4, 12) * 0.62)))
    font = _font(size)
    head = _font(size + 2)
    row = round(size * 1.55)

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    label = lambda p: f"{p.id}  {p.name}"
    text_w = max((probe.textlength(label(p), font=font) for p in points), default=120)
    text_w = max(text_w, max((probe.textlength(n, font=head) for n, _ in parts), default=0))
    # the status column is only as wide as the statuses that actually appear, and it is
    # measured rather than guessed, so no status is clipped against the edge
    status_w = max((probe.textlength(p.status, font=font) for p in points if not p.placed),
                   default=0)
    gutter = size * 2
    indent = size if parts else 0
    panel_w = int(gutter + indent + size + text_w + (gutter + status_w if status_w else 0) + gutter)
    height = max(img.height, row * (rows + 3))

    canvas = Image.new("RGB", (img.width + panel_w, height), PANEL_BG)
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    x0 = img.width + size

    counts = state_text(state).splitlines()[0]
    draw.text((x0, round(size * 0.8)), title or state.instance_id, font=head, fill=PANEL_TEXT)
    draw.text((x0, round(size * 0.8) + row), counts, font=font, fill=PANEL_DIM)
    draw.line([(x0, row * 2 + size), (canvas.width - size, row * 2 + size)], fill=PANEL_RULE)

    r = max(3, round(size * 0.3))

    def point_row(point, y):
        cx, cy = x0 + indent + r + 1, y + size // 2
        if point.status == "observed":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=OBSERVED_FILL, outline=RING)
        elif point.status == "inferred":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=None, outline=OBSERVED_FILL,
                         width=2)
        else:                                    # pruned or still planned: no dot on the image
            draw.line([(cx - r, cy), (cx + r, cy)], fill=PANEL_DIM, width=2)
        draw.text((x0 + indent + size, y), label(point),
                  font=font, fill=PANEL_TEXT if point.placed else PANEL_DIM)
        if not point.placed:
            draw.text((x0 + indent + size + text_w + gutter, y), point.status,
                      font=font, fill=PANEL_DIM)

    y = row * 3 - size // 2
    for name, ids in parts:
        draw.text((x0, y), name, font=head,
                  fill=PANEL_TEXT if any(state[i].placed for i in ids) else PANEL_DIM)
        y += row
        for i in ids:
            point_row(state[i], y)
            y += row
    return canvas


# `bind_tools` lives in actions.py, which is the only module that sees every tool: the
# viewing ones here and in tools.py, and the state-changing ones there.
