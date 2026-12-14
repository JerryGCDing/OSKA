"""Coordinate frames for the tool layer.

Every image the agent sees other than the original is a derived view -- a crop, a zoom, an
annotated copy -- and a coordinate read off one of those is meaningless until it is mapped
back. A `Frame` is that mapping, and it is stored **against the original image**, never
against the view it was derived from: a crop of a zoom of a crop is normal here, and chaining
per-hop conversions is where an off-by-one becomes an off-by-many.

    original_x = offset_x + view_x / scale_x

`scale` is the number of view pixels per original pixel, and it is two numbers because a
resample need not preserve aspect ratio.

Frames and images travel together as a `View`, because the pair is what makes a coordinate
interpretable, and the registry hands them out by id -- the model only ever sees the id.
"""

from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class Frame:
    """An affine mapping from a derived view back to the original image."""

    frame_id: str
    offset_x: float
    offset_y: float
    scale_x: float
    scale_y: float
    width: int
    height: int
    parent_id: str | None = None
    op: str = "root"

    def to_original(self, x, y):
        """View coordinates -> original-image pixels. Stays in floats; round at output."""
        return self.offset_x + x / self.scale_x, self.offset_y + y / self.scale_y

    def from_original(self, x, y):
        """Original-image pixels -> view coordinates."""
        return (x - self.offset_x) * self.scale_x, (y - self.offset_y) * self.scale_y

    def contains(self, x, y):
        return 0 <= x <= self.width and 0 <= y <= self.height


@dataclass(frozen=True)
class View:
    """An image together with the frame that says where it sits in the original."""

    frame: Frame
    image: Image.Image

    @property
    def frame_id(self):
        return self.frame.frame_id


class FrameRegistry:
    """Holds every view produced during one instance's run, keyed by frame id.

    The registry exists because the model names frames, not objects: a tool call arrives as
    "crop f3 at this box", and f3 has to be resolvable. It also records every view in the
    trajectory log.
    """

    ROOT_ID = "f0"

    def __init__(self, image, log=None):
        """`log` records every frame as it is created.

        Recording happens here, not at the call sites, so a frame cannot exist without being
        written down and replaying the log reproduces the run's frame ids.
        """
        self.log = log
        root = Frame(self.ROOT_ID, 0.0, 0.0, 1.0, 1.0, image.width, image.height, None, "root")
        self._views = {self.ROOT_ID: View(root, image)}
        self._n = 0
        self._record(root)

    @classmethod
    def from_path(cls, path, log=None):
        with Image.open(path) as im:
            return cls(im.convert("RGB"), log=log)

    def _record(self, frame):
        if self.log is not None:
            self.log.append("frame", frame_id=frame.frame_id, parent_id=frame.parent_id,
                            op=frame.op, offset=[frame.offset_x, frame.offset_y],
                            scale=[frame.scale_x, frame.scale_y],
                            size=[frame.width, frame.height])

    def new_id(self):
        self._n += 1
        return f"f{self._n}"

    def register(self, frame, image):
        if frame.frame_id in self._views:
            raise ValueError(f"frame id {frame.frame_id} already registered")
        view = View(frame, image)
        self._views[frame.frame_id] = view
        self._record(frame)
        return view

    def get(self, frame_id):
        try:
            return self._views[frame_id]
        except KeyError:
            raise KeyError(f"unknown frame {frame_id!r}; "
                           f"known: {', '.join(sorted(self._views))}") from None

    def root(self):
        return self._views[self.ROOT_ID]

    def to_original(self, frame_id, x, y):
        return self.get(frame_id).frame.to_original(x, y)

    def to_original_box(self, frame_id, bbox):
        """A box read in `frame_id`, in original-image pixels. Corners convert independently."""
        x0, y0 = self.to_original(frame_id, bbox[0], bbox[1])
        x1, y1 = self.to_original(frame_id, bbox[2], bbox[3])
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
