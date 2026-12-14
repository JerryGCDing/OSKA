"""The single-prompt variant: OSKA's w/o 3D instructions consolidated into one prompt and answered in one
call (`prompts/single_prompt.yaml`). `run_instance --single-prompt` runs it.

One model call on the photograph alone, with the run's given names and definitions; the answer comes back as one
forced `report_skeleton` call. No detection stage (the prompt names the subject and the answer carries its box), no
tools, no turns, no critics.

The answer is written into a `SkeletonState` through the same events a run emits -- the given names, the landmarks
added, the tree, each placement or prune -- so the answer file, the render, `benchmark_export` and the scorer read it
as they read any run. Nothing is repaired: a point the state refuses (off the image, an inferred point with no basis,
an unknown status) stays unplaced, an edge to an unreported or a cycle-closing parent is left out, and each of these is
logged as a problem in a `single_answer` event, so what the scorer counts is what the model returned.
"""

from pathlib import Path
from string import Template

import yaml

from .actions import _parts_record
from .backends import Conversation
from .detect import Instance
from .frames import FrameRegistry
from .loop import _named, _note
from .state import PRUNE_REASONS, SkeletonState
from .tools import PROMPTS

SPEC = "single_prompt.yaml"
#: The one part the answer is recorded under; the single prompt divides nothing.
PART = "skeleton"


def load_spec(path=None):
    return yaml.safe_load(Path(path or PROMPTS / SPEC).read_text())


def run(backend, image_path, log=None, spec=None, given=None):
    """One call. Returns `(instance, state)`; `state.aborted` is set when no answer came back."""
    spec = spec or load_spec()
    reg = FrameRegistry.from_path(image_path, log=log)
    W, H = reg.root().frame.width, reg.root().frame.height
    iid = f"{Path(image_path).stem}#0"
    state = SkeletonState(iid, image_size=(W, H), log=log)
    state.aborted = None
    if given:
        state.set_given(list(given), subtask_id="single", definitions=given if isinstance(given, dict) else None)
    given_text = (Template(spec["given_text"]).safe_substitute(names=_named(state, state.given))
                  if state.given else "")
    conv = Conversation(backend, system=spec["system"])
    conv.add_user(Template(spec["user"]).safe_substitute(width=W, height=H, given=given_text), [reg.root()])
    name = spec["tool"]["name"]
    reply = backend.send(conv, {"tools": [spec["tool"]]}, force=name)
    if log is not None:
        log.append("model_turn", subtask_id="single", turn=0, usage=reply.usage, text=reply.text,
                   reasoning=reply.reasoning, context=conv.take_unsent(),
                   tool_calls=[{"name": c.name, "args": c.args} for c in reply.tool_calls])
    call = next((c for c in reply.tool_calls if c.name == name), None)
    if call is None or "__unparsed__" in (call.args or {}):
        state.aborted = "no answer"
        _note(log, "single_answer", problems=["no parsable report_skeleton call"])
        return Instance(iid, (0.0, 0.0, float(W), float(H)), ""), state
    problems = record(state, call.args)
    instance = Instance(iid, _box(call.args.get("subject_bbox"), W, H, problems), "")
    _note(log, "single_answer", problems=problems, subject_bbox=list(instance.bbox))
    return instance, state


def record(state, args):
    """Write the answer into the state as reported; return the problems found, one line each."""
    problems, kps, seen = [], [], set()
    for k in args.get("keypoints") or []:
        name = str(k.get("name") or "").strip()
        if not name:
            problems.append("a keypoint with no name, dropped")
        elif name in seen:
            problems.append(f"{name} reported twice; the first kept")
        else:
            seen.add(name)
            kps.append({**k, "name": name})
    state.stance, state.body_plan, state.rationale, state.frame = (
        str(args.get("stance") or ""), str(args.get("body_plan") or ""), "", {})
    state.parts = {PART: []}
    state.part_info = {PART: {"kind": "axial", "covers": "the whole skeleton, reported in one answer", "extent": ""}}
    added = state.add([k["name"] for k in kps], subtask_id="single", why="reported") if kps else []
    ids = {p.name: p.id for p in added}
    state.parts[PART] = [p.id for p in added]
    parent = {}
    for k in kps:
        above = str(k.get("parent") or "").strip()
        if not above:
            continue
        if above not in ids or above == k["name"]:
            problems.append(f"{k['name']} hangs from {above!r}, which is not another reported keypoint; no edge")
            continue
        node = above
        while node in parent and node != k["name"]:
            node = parent[node]
        if node == k["name"]:
            problems.append(f"{k['name']} hanging from {above} would close a cycle; no edge")
            continue
        parent[k["name"]] = above
    state.edges = [(ids[p], ids[c]) for c, p in parent.items()]
    roots = [k["name"] for k in kps if k["name"] not in parent]
    if len(roots) != 1:
        problems.append(f"{len(roots)} roots, not one: {', '.join(roots[:8])}")
    state._emit("plan_amend", "single", change="parts", parts=_parts_record(state), why="", stance=state.stance,
                body_plan=state.body_plan, edges=state.edges, frame={})
    missing = [n for n in getattr(state, "given", []) if n not in ids]
    if missing:
        problems.append(f"given names not reported: {', '.join(missing)}")
    for k in kps:
        kid, status, why = ids[k["name"]], k.get("status"), str(k.get("why") or "")
        try:
            if status in ("observed", "inferred"):
                x, y = k.get("x"), k.get("y")
                if x is None or y is None:
                    raise ValueError(f"{status} with no coordinates")
                basis = k.get("basis") if status == "inferred" else None
                state.place(kid, float(x), float(y), "f0", status=status, basis=basis, note=why, subtask_id="single",
                            picks=(("photograph", "f0", float(x), float(y)),))
            elif status == "pruned":
                if k.get("reason") not in PRUNE_REASONS:
                    raise ValueError(f"pruned with reason {k.get('reason')!r}, not one of {PRUNE_REASONS}")
                state.prune(kid, why, subtask_id="single", reason=k["reason"])
            else:
                raise ValueError(f"status {status!r}")
        except (ValueError, TypeError) as exc:
            problems.append(f"{k['name']}: {exc}; left unplaced")
    return problems


def _box(bbox, W, H, problems):
    """The subject's box, clamped to the photograph; the whole photograph when none usable came back."""
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox)
        x0, x1 = sorted((max(0.0, min(W, x0)), max(0.0, min(W, x1))))
        y0, y1 = sorted((max(0.0, min(H, y0)), max(0.0, min(H, y1))))
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            return (x0, y0, x1, y1)
    except (TypeError, ValueError):
        pass
    problems.append(f"subject_bbox {bbox!r} unusable; the whole photograph stands in")
    return (0.0, 0.0, float(W), float(H))
