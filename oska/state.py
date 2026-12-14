"""Landmark state for one instance (each landmark a `Keypoint`). A point placed through the 3D
session carries two fields beside its pixel position: `xyz`, its marker in the reconstruction's
world frame, and `picks`, the record of pixels it was fixed from.

The plan names parts only; each part declares its own landmarks once it has looked, so a
record exists with no coordinates from the moment a part declares and the state has a lifecycle:

    planned -> observed | inferred | pruned

`planned` is a slot a part declared. `observed` was seen. `inferred` was reasoned to from a
prior, and says which one. `pruned` is a slot deliberately left without coordinates, with its
reason (`PRUNE_REASONS`): not locatable (`hidden`, `off_frame`) or inapplicable to this animal
(`absent`) -- which is a correct outcome, not a failure, and is recorded as such so a reader can
tell the two apart.

Two invariants the rest of the system leans on:

- **Coordinates are always original-image pixels.** The frame a point was read in is kept as
  provenance, never as the space the stored value lives in. A point fixed through the session
  also carries `xyz`; `x, y` are still the photograph pick itself, never a projection from the
  reconstruction (`scene.place` refuses an answer without a photograph pick).
- **Ids are stable and opaque.** Parts declare mid-run, so a positional id would change
  meaning underneath a subtask that was about to revise it. Indices appear only in the
  benchmark's prediction format (`benchmark_export`).

The attachment of a branch part is the declared edge: `edges` holds it like any other edge,
and nothing computes it from geometry.

The state is a projection of the trajectory log: `from_log()` rebuilds it from the events.
"""

import re
from dataclasses import dataclass, replace

#: Why an `inferred` point sits where it does -- these five, and only those. `surface`: a bony
#: landmark or a change of contour on the visible surface fixes it. `between`: a hidden joint
#: bracketed by two placed neighbors along the same chain. None of them is the
#: reconstruction: the mesh is a reference for where a photograph-supported inference is put,
#: never what fixes it, so a pair of rays names one of these five, each a kind of evidence a
#: deduction rests on, and a joint no evidence in the photograph reaches is pruned, whatever
#: the mesh draws.
BASES = ("child", "symmetry", "stance", "surface", "between")

#: Why a point was pruned. `hidden`: inside the picture, nothing visible fixes it, and a
#: placed descendant refuses the prune since it constrains the joint. `off_frame`: beyond the
#: picture's edge, which no evidence inside the frame reaches and which a descendant that
#: re-enters the picture does not fix.
PRUNE_REASONS = ("hidden", "off_frame", "absent")
#: A given name that is a numbered sample along a chain (`spine_2`, `tail_3`, `left_trunk_1`) is
#: dropped from a run's given list: the reference scores sampled chains as curves, never by
#: name, so their count stays the agent's.
SAMPLE_NAME = re.compile(r"^(?:left_|right_)?[a-z]+(?:_[a-z]+)*_\d+$")

PLACED = ("observed", "inferred")

#: What a part is, in the plan: the one chain everything else hangs from, or a branch off it.
PART_KINDS = ("axial", "branch")


@dataclass(frozen=True)
class Keypoint:
    id: str
    name: str
    status: str = "planned"
    x: float | None = None
    y: float | None = None
    frame_id: str | None = None          # provenance: the frame of the first pick
    xyz: tuple | None = None             # the marker in the reconstruction's world frame
    picks: tuple | None = None           # the record: ((side, frame_id, u, v), ...), 1 or 2
    basis: str | None = None             # `inferred` only
    note: str | None = None
    reason: str | None = None            # `pruned` only: one of PRUNE_REASONS

    @property
    def placed(self):
        return self.status in PLACED

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


class SkeletonState:
    """The landmarks of one instance, and the events that changed them."""

    def __init__(self, instance_id, image_size=None, log=None):
        """`image_size` is (width, height) of the *original* image, and bounds every
        placement. Omitting it disables that check, which is right only for replay."""
        self.instance_id = instance_id
        self.image_size = tuple(image_size) if image_size else None
        self.log = log
        #: part name -> [landmark id], in the order the parts are to be worked. Filled by
        #: each part's own declaration.
        self.parts = {}
        #: part name -> {"kind", "covers", "extent"}, as the plan recorded them.
        self.part_info = {}
        #: The landmark names handed to the run: joints and terminals to be placed or pruned.
        #: The plan assigns each to one part or rejects it.
        self.given = []
        self.given_defs = {}
        self.assigned = {}         # part name -> the given names the plan put in it
        self.rejected = {}         # given name -> why this animal lacks it
        #: Why the plan divided the body as it did, for the plan critic.
        self.rationale = ""
        #: How the creature is posed and which of its sides faces the camera, read once from
        #: the whole animal and handed to every stage after.
        self.stance = ""
        #: What kind of body this is, at the level that decides the skeleton.
        self.body_plan = ""
        #: `[(parent id, child id)]`: the chains within parts and each branch root's declared
        #: attachment to a landmark of an earlier part.
        self.edges = []
        #: The plan's three enums about the photograph, from which the animal frame takes its
        #: signs. Kept here so replay has them.
        self.frame = {}
        #: scope name -> working region in original-image pixels.
        self.regions = {}
        self._points = {}
        self._n = 0

    # -- reading ---------------------------------------------------------------

    def __len__(self):
        return len(self._points)

    def __iter__(self):
        return iter(self._points.values())

    def __getitem__(self, kp_id):
        try:
            return self._points[kp_id]
        except KeyError:
            raise KeyError(f"no keypoint {kp_id!r} in {self.instance_id}") from None

    def by_name(self, name):
        return next((p for p in self._points.values() if p.name == name), None)

    def resolve(self, ref):
        """A landmark by id *or* by name -- the two ways the model refers to one."""
        if ref in self._points:
            return self._points[ref]
        found = self.by_name(ref)
        if found is not None:
            return found
        raise KeyError(f"no keypoint {ref!r}; refer to one by its id "        # no instance id: this goes to the
                       f"(`k7`) or by its name (`left_elbow`)")               # model, and the id holds the file name

    def placed(self):
        return [p for p in self._points.values() if p.placed]

    def outstanding(self):
        """Slots still to resolve -- what a stopping condition would look at."""
        return [p for p in self._points.values() if p.status == "planned"]

    @property
    def axial_part(self):
        return next((n for n, i in self.part_info.items() if i.get("kind") == "axial"), None)

    def part_of(self, kp_id):
        return next((name for name, ids in self.parts.items() if kp_id in ids), None)

    def parent_of(self, kp_id):
        return next((a for a, b in self.edges if b == kp_id), None)

    def roots_of(self, part):
        """The landmarks of `part` whose parent is outside it, or absent: a limb pair has one
        per side, the axial part exactly one."""
        ids = self.parts.get(part) or []
        return [i for i in ids if self.parent_of(i) not in ids]

    # -- the plan --------------------------------------------------------------

    def set_given(self, names, subtask_id=None, definitions=None):
        """The landmark names handed to the run before its plan: joints and terminals to be
        placed or pruned, no parts and no parents, since the parts are the agent's own division.
        A numbered sample is dropped (`SAMPLE_NAME`). `definitions`, optional, maps a name to
        the benchmark's one-sentence definition of it; a name without one is placed by the
        prompt's own conventions.
        Returns `(kept, dropped)`; the log carries both."""
        kept, dropped = [], []
        for n in names:
            n = str(n).strip()
            if not n or n in kept or n in dropped:
                continue
            (dropped if SAMPLE_NAME.match(n) else kept).append(n)
        self.given = kept
        self.given_defs = {n: str(d).strip() for n, d in (definitions or {}).items()
                           if n in kept and d and str(d).strip()}
        self._emit("plan_amend", subtask_id, change="given", names=list(kept), dropped=list(dropped),
                   **({"definitions": dict(self.given_defs)} if self.given_defs else {}))
        return kept, dropped

    def set_assignment(self, assigned, rejected, subtask_id=None):
        """The plan's decision on the given names: which part each belongs to, and which this
        animal lacks, with why. Validated by `actions.plan_skeleton` before it gets here."""
        self.assigned = {part: list(names) for part, names in assigned.items() if names}
        self.rejected = dict(rejected)
        self._emit("plan_amend", subtask_id, change="assigned", assigned=dict(self.assigned),
                   rejected=dict(self.rejected))

    def add(self, names, subtask_id=None, why=None):
        """A part's declaration: one planned slot per name, in the order given."""
        if isinstance(names, str):
            names = [names]
        # Every name checked before any point is made, so a refused batch leaves no trace.
        taken = {p.name for p in self._points.values()}
        for name in names:
            if name in taken:
                raise ValueError(f"{self.instance_id} already has a keypoint named {name!r}; "
                                 f"a name may appear once in the whole layout, so two parts "
                                 f"cannot both claim it -- give them distinct names")
            taken.add(name)
        added = []
        for name in names:
            self._n += 1
            point = Keypoint(id=f"k{self._n}", name=name)
            self._points[point.id] = point
            added.append(point)
        self._emit("plan_amend", subtask_id, change="add",
                   points=[{"id": p.id, "name": p.name} for p in added], why=why)
        return added

    # -- placing ---------------------------------------------------------------

    def place(self, kp_id, x, y, frame_id, status="observed", basis=None,
              note=None, subtask_id=None, xyz=None, picks=None):
        """Give a planned slot coordinates, in original-image pixels; `xyz` is the 3D marker
        beside them, never their source, `picks` the record."""
        point = self[kp_id]
        if point.status != "planned":
            raise ValueError(f"{kp_id} is already {point.status}; use revise()")
        updated = self._validated(replace(point, status=status, x=float(x), y=float(y),
                                          frame_id=frame_id, basis=basis, note=note,
                                          xyz=_xyz(xyz), picks=_picks(picks)))
        self._points[kp_id] = updated
        self._emit("keypoint_place", subtask_id, **updated.as_dict())
        return updated

    def revise(self, kp_id, why, subtask_id=None, **changes):
        """Change a point that already exists, recording what it was."""
        point = self[kp_id]
        for key in ("x", "y"):
            if key in changes and changes[key] is not None:
                changes[key] = float(changes[key])
        if changes.get("xyz") is not None:
            changes["xyz"] = _xyz(changes["xyz"])
        if changes.get("picks") is not None:
            changes["picks"] = _picks(changes["picks"])
        if changes.get("status") in PLACED and "reason" not in changes:
            changes["reason"] = None          # a prune's reason does not survive a placement
        updated = self._validated(replace(point, **changes))
        if updated == point:
            raise ValueError(f"revise({kp_id}) changed nothing")
        self._points[kp_id] = updated
        self._emit("keypoint_revise", subtask_id, id=kp_id, why=why,
                   previous=point.as_dict(), now=updated.as_dict())
        return updated

    def prune(self, kp_id, why, subtask_id=None, reason="hidden"):
        """Leave a real part unplaced: occlusion reached the leaf with nothing to constrain
        it (`hidden`), or the part lies beyond the picture's edge (`off_frame`). `why` is kept
        on the point as well as in the log, and so is the reason."""
        return self.revise(kp_id, why, subtask_id=subtask_id, status="pruned",
                           x=None, y=None, frame_id=None, basis=None, note=why, xyz=None,
                           picks=None, reason=reason)

    def _validated(self, point):
        _validated(point)
        if point.placed and self.image_size:
            w, h = self.image_size
            if not (0 <= point.x <= w and 0 <= point.y <= h):
                raise ValueError(
                    f"{point.id} ({point.name}) at ({point.x:.0f}, {point.y:.0f}) falls "
                    f"outside the {w}x{h} image. Nothing can be {point.status} where there "
                    f"is no picture; if the part lies beyond the frame, prune it instead, "
                    f"with reason `off_frame`.")
        return point

    def _emit(self, event, subtask_id, **fields):
        if self.log is not None:
            self.log.append(event, subtask_id=subtask_id, instance_id=self.instance_id,
                            **fields)

    # -- replay ----------------------------------------------------------------

    @classmethod
    def from_log(cls, events, instance_id, upto=None, image_size=None):
        """Rebuild the state from the log, optionally as it stood at sequence `upto`."""
        state = cls(instance_id, image_size=image_size)
        for e in events:
            if e.get("instance_id") != instance_id:
                continue
            if upto is not None and e["seq"] > upto:
                break
            state._apply(e)
        return state

    def _apply(self, e):
        event = e["event"]
        if event == "region":
            self.regions[e["scope"]] = tuple(e["bbox"])
        elif event == "plan_amend" and e.get("change") == "parts":
            self.parts = {p["name"]: list(p["keypoints"]) for p in e["parts"]}
            info = {p["name"]: {k: p[k] for k in ("kind", "covers", "extent") if k in p}
                    for p in e["parts"] if "kind" in p or "extent" in p}
            if info:
                self.part_info = info
            self.stance = e.get("stance") or self.stance
            self.body_plan = e.get("body_plan") or self.body_plan
            if e.get("why") and not e.get("declared"):
                self.rationale = e["why"]
            self.edges = [tuple(pair) for pair in e.get("edges") or []] or self.edges
            if e.get("frame") is not None:
                self.frame = dict(e["frame"])
        elif event == "plan_amend" and e.get("change") == "given":
            self.given = list(e.get("names") or [])
            self.given_defs = dict(e.get("definitions") or {})
        elif event == "plan_amend" and e.get("change") == "assigned":
            self.assigned = {k: list(v) for k, v in (e.get("assigned") or {}).items()}
            self.rejected = dict(e.get("rejected") or {})
        elif event == "plan_amend":
            for entry in e["points"]:
                self._points[entry["id"]] = Keypoint(id=entry["id"], name=entry["name"])
                self._n = max(self._n, _id_number(entry["id"]))
        elif event == "keypoint_place":
            fields = {k: v for k, v in e.items()
                      if k in Keypoint.__dataclass_fields__ and k != "id"}
            fields["xyz"] = _xyz(fields.get("xyz"))
            fields["picks"] = _picks(fields.get("picks"))
            self._points[e["id"]] = Keypoint(id=e["id"], **fields)
        elif event == "keypoint_revise":
            now = e["now"]
            self._points[e["id"]] = Keypoint(
                **{k: now.get(k) for k in Keypoint.__dataclass_fields__
                   if k not in ("status", "xyz", "picks")},
                status=now.get("status", "planned"), xyz=_xyz(now.get("xyz")),
                picks=_picks(now.get("picks")))


def _validated(point):
    if point.status not in ("planned",) + PLACED + ("pruned",):
        raise ValueError(f"unknown status {point.status!r}")
    if point.status == "inferred" and point.basis not in BASES:
        raise ValueError(f"an inferred point must record its basis, one of {BASES}; "
                         f"got {point.basis!r}")
    if point.status != "inferred" and point.basis is not None:
        raise ValueError(f"basis is only meaningful for an inferred point, not {point.status}")
    if point.status == "pruned" and point.reason not in PRUNE_REASONS:
        raise ValueError(f"a pruned point must record its reason, one of {PRUNE_REASONS}; "
                         f"got {point.reason!r}")
    if point.status != "pruned" and point.reason is not None:
        raise ValueError(f"reason is only meaningful for a pruned point, not {point.status}")
    if point.placed and (point.x is None or point.y is None):
        raise ValueError(f"{point.id} is {point.status} but has no coordinates")
    if not point.placed and (point.x is not None or point.y is not None
                             or point.xyz is not None or point.picks is not None):
        raise ValueError(f"{point.id} is {point.status} but carries coordinates")
    return point


def _xyz(value):
    """A world position as a plain tuple of three floats, so the frozen record hashes and a
    replayed list compares equal to the live tuple."""
    if value is None:
        return None
    if len(value) != 3:
        raise ValueError(f"xyz needs three coordinates, got {value!r}")
    return tuple(float(v) for v in value)


def _picks(value):
    """The record as a tuple of (side, frame_id, u, v) tuples: one pick or two."""
    if value is None:
        return None
    out = []
    for p in value:
        if len(p) != 4:
            raise ValueError(f"a pick is (side, frame_id, u, v), got {p!r}")
        out.append((str(p[0]), str(p[1]), float(p[2]), float(p[3])))
    if not 1 <= len(out) <= 2:
        raise ValueError(f"a record holds one or two picks, got {len(out)}")
    return tuple(out)


def _id_number(kp_id):
    return int(kp_id[1:]) if kp_id[1:].isdigit() else 0


def children_of(state):
    """`{parent id: [child id]}` from the declared tree. An edge naming a landmark that no
    longer exists is skipped rather than raised on."""
    kids = {}
    for parent, child in state.edges:
        if parent in state._points and child in state._points:
            kids.setdefault(parent, []).append(child)
    return kids


def descendants_of(state, kp_id):
    """Everything hanging below `kp_id`, however deep."""
    kids = children_of(state)
    out, stack = [], list(kids.get(kp_id, []))
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(kids.get(node, []))
    return out


def tree_findings(state):
    """What the declared tree says about the answer so far, computed rather than judged:
    `orphans` (a placed joint hanging off an unplaced one), `inferable` (a placed child under
    a planned parent), `empty` (a branch with nothing placed anywhere in it), `stranded` (a
    point inferred from a child every one of whose children was later pruned)."""
    kids = children_of(state)
    orphans, inferable, empty, stranded = [], [], [], []
    for parent, cs in kids.items():
        for child in cs:
            if state[child].placed and not state[parent].placed and state[parent].reason != "off_frame":
                orphans.append((parent, child))
            if state[parent].status == "planned" and state[child].placed:
                inferable.append((parent, child))
            branch = [child] + descendants_of(state, child)
            if state[parent].placed and not any(state[i].placed for i in branch):
                empty.append((parent, branch))
    for point in state:
        cs = kids.get(point.id) or []
        if (point.status == "inferred" and point.basis == "child"
                and cs and all(state[c].status == "pruned" for c in cs)):
            stranded.append((point.id, list(cs)))
    return {"orphans": orphans, "inferable": inferable, "empty": empty,
            "stranded": stranded}


def tree_note(state, ids=None):
    """`tree_findings` as text for the model, or "" when the tree has nothing to report.
    `ids` scopes it to findings that are a part's own problem."""
    f = tree_findings(state)
    if ids is not None:
        keep = set(ids)
        f = {
            "orphans": [e for e in f["orphans"] if e[1] in keep],
            "inferable": [e for e in f["inferable"] if e[0] in keep],
            "empty": [e for e in f["empty"] if any(i in keep for i in e[1])],
            "stranded": [e for e in f["stranded"] if e[0] in keep],
        }
    n = lambda i: f"{i} {state[i].name}"
    lines = []
    for parent, child in f["orphans"]:
        lines.append(f"  - {n(child)} is placed, but its parent {n(parent)} is not. A joint "
                     f"cannot hang off nothing: place the parent, or the branch is unattached.")
    for parent, child in f["inferable"]:
        lines.append(f"  - {n(parent)} is still unplaced and its child {n(child)} is placed. "
                     f"A visible part further out fixes where the joint above it must lie, so "
                     f"this one can be inferred rather than left open.")
    for parent, branch in f["empty"]:
        names = ", ".join(state[i].name for i in branch)
        lines.append(f"  - nothing is placed anywhere below {n(parent)}: {names}. If that "
                     f"whole limb is genuinely hidden, say so; if it is visible, something "
                     f"else has been put where it belongs.")
    for point, kids in f["stranded"]:
        names = ", ".join(state[i].name for i in kids)
        lines.append(f"  - {n(point)} was inferred from a visible part further out along its "
                     f"own limb, and every one of those has since been pruned: {names}. The "
                     f"evidence it was placed from no longer exists, so its position rests on "
                     f"nothing. Look again: either it can be seen or reasoned some other way, "
                     f"or it should be pruned too.")
    return ("\nWhat the declared skeleton says about the answer so far:\n"
            + "\n".join(lines) + "\n") if lines else ""
