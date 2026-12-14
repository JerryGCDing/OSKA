"""The append-only trajectory log.

The durable record of a run, and deliberately *not* part of the model's context -- the whole
point of folding is that the agent stops carrying what this keeps. Everything downstream
reads from here: the keypoint state is a projection of it recovered by replay, and the video
renders from it alone.

One event per line, flushed on write, so a provider failure mid-run costs the calls that had
not happened yet rather than the whole record.

**Images are not stored.** `crop`, `zoom` and `adjust` are deterministic functions of the
original image and their arguments, and each `frame` event carries the view's whole mapping to
the original, which `replay_geometry()` reads back. The header records the setting the tools
depend on (`max_edge`).

Renders from the Blender session are the exception: their pixels are a function of the
reconstruction and the camera, recorded in a `view` event, and the session replays them.
"""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .frames import Frame
from .tools import MAX_EDGE

FORMAT_VERSION = 1

#: Events with a defined shape. `subtask_id` may accompany any of them, and is what lets the
#: log be filtered down to one body part's work.
EVENTS = (
    "run_start",        # header: model, image, tool spec id, and the replay-relevant settings
    "frame",            # a view came into existence: its transform, parent and op
    "model_turn",       # one call to the backend: reply text, usage, tool calls requested;
                        # also `context`, the messages added since the previous turn with the
                        # frame ids of their images, and `reasoning`, the provider's summary of
                        # what the model thought
    "tool_call",        # one tool invocation: tool, args, and the frame it produced (or error)
    "plan_amend",       # stage 2's layout revised mid-run
    "region",           # a working region was set or refined, with what was wrong with it
    "run_end",          # a summary of everything above it, derived from it and never a source
    "keypoint_place",   # a planned slot given coordinates
    "keypoint_revise",  # an existing point moved, with its previous value
    "reconstruction",   # the query point, SAM 3's candidates and their scores, the choice, the npz
    "view",             # a face render: its side, caption and orthographic camera, from which
                        # the film projects markers into the face
    "body_frame",       # the animal frame the run used: axes, source, the photograph's label
    "placement_fact",   # the numbers `scene.report` built its prose from: the marker's kind,
                        # inside or outside the body and the mask, the face ray's gap and depth,
                        # and the mirror through the column. The prose went to the model and was not
                        # kept; these are the same values, from the same computation
    "symmetry_plane",   # the torso's sagittal plane fitted to the mesh's own symmetry, which
                        # the mirror reflects through: its yaw and roll from the body frame's
                        # normal, the fit's score, the hubs it was cut between, and its cost
)


class TrajectoryLog:
    """Append-only JSONL. Use as a context manager, or call `close()`."""

    def __init__(self, path, **header):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # "x": never append to, and never overwrite, an existing record. Two runs sharing one
        # file would replay as one incoherent trajectory.
        self._fh = self.path.open("x")
        self._seq = 0
        #: Every row written, so `close()` can summarize through the same function a reader
        #: uses.
        self._rows = []
        self.append("run_start", format_version=FORMAT_VERSION, max_edge=MAX_EDGE, **header)

    def append(self, event, subtask_id=None, **fields):
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}; known: {', '.join(EVENTS)}")
        row = {"seq": self._seq, "event": event,
               "t": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        if subtask_id is not None:
            row["subtask_id"] = subtask_id
        row.update(fields)
        self._seq += 1
        self._rows.append(row)
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()            # the record must survive whatever kills the process
        return row

    def tool_call(self, tool, args, view=None, error=None, subtask_id=None):
        """Record one tool invocation. A rejected call is logged too -- it is what the model
        saw, and a trajectory that hid it would not explain the reply that followed."""
        fields = {"tool": tool, "args": args}
        if error is not None:
            fields.update(status="error", error=str(error))
        elif view is not None:
            fields.update(status="ok", frame_id=view.frame_id,
                          size=[view.frame.width, view.frame.height])
        else:
            # succeeded but produced no image: detection reporting instances, or a placement
            # tool changing state. There is no frame to record, and the semantic events carry
            # what actually changed.
            fields.update(status="ok")
        return self.append("tool_call", subtask_id=subtask_id, **fields)

    def close(self):
        """Write the run's shape, then close.

        `run_end` is a *summary*, never a source: everything in it is recomputable from the
        events above it, and `summarize()` is the one implementation both this and any reader
        use, so the two cannot drift into disagreeing.
        """
        if not self._fh.closed:
            self.append("run_end", **summarize(self._rows))
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def read(path):
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def replay_geometry(events):
    """Every frame's transform, straight from the `frame` events. `{frame_id: Frame}`.

    This is exact and needs no re-execution, so it holds even for frames whose pixels came
    from `overlay_state` and could not be regenerated without the state that made them. It
    is what the video renderer needs -- it draws from the original image and uses these only
    to know where the camera was looking.
    """
    out = {}
    for e in events:
        if e["event"] != "frame":
            continue
        (ox, oy), (sx, sy), (w, h) = e["offset"], e["scale"], e["size"]
        out[e["frame_id"]] = Frame(e["frame_id"], ox, oy, sx, sy, w, h,
                                   e.get("parent_id"), e.get("op", "?"))
    return out


def summarize(events):
    """The shape of a run: where its turns, its tokens and its tool calls actually went.

    Every figure here is derived from the events, so this is a convenience and never a second
    record. The log calls it at `close()`, so the written summary and a reader's recomputation
    cannot disagree.

    What it answers: how much of the effort each tool accounts for. A run that spends fifty calls looking and seven committing is a different animal from
    one that spends twenty of each, and the totals alone do not show it.
    """
    # Skip any `run_end` already in the log. It carries the aggregate as its own `usage`, so
    # counting it would add the total to itself -- which is precisely the summary-becomes-a-
    # second-source failure this function exists to avoid, arriving through the back door.
    # It has to be idempotent: a reader summarizes a *finished* log, which contains one.
    events = [e for e in events if e["event"] != "run_end"]
    turns = [e for e in events if e["event"] == "model_turn" and "turn" in e]
    calls = [e for e in events if e["event"] == "tool_call"]
    usage = Counter()
    for e in events:
        for key, value in (e.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                usage[key] += value
    by_subtask = Counter(e["subtask_id"] for e in turns if e.get("subtask_id"))
    return {
        "turns": len(turns),
        "tool_calls": dict(Counter(e["tool"] for e in calls if e.get("status") == "ok")),
        "tool_errors": dict(Counter(e["tool"] for e in calls if e.get("status") == "error")),
        "usage": dict(usage),
        "turns_by_subtask": dict(by_subtask),
    }
