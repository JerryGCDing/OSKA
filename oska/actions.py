"""The state-changing tools that act on the photograph and the tree, and the assembly point
for an instance's tool set. Placement is not among them: a point is fixed through the session
-- a pick on the photograph, or a pair of rays in two faces of the reconstruction -- so `pick`
and `place` live in `scene.py`.

`plan_skeleton` names parts and no keypoints, and the photograph's `frame`;
`declare_keypoints` is a part's own declaration: the named attachment is the edge, `reattach`
moves a keypoint, and the code checks that the keypoint hung from exists outside the part and
nothing else.

Every bound tool takes `(reg, ...)` so the dispatch has one calling convention. What a tool
returns says what goes back to the model: a `View` sends an image, a string sends text, and
`(View, str)` sends both.
"""

from functools import partial

from .overlay import overlay_state
from . import vocabulary
from .state import BASES, PART_KINDS, PRUNE_REASONS, SAMPLE_NAME, descendants_of
from .tools import MAX_EDGE, TOOL_FUNCTIONS, crop, zoom

#: The frame `plan_skeleton_no_3d` passes: none asked for, none checked, none recorded.
NO_FRAME = object()


def plan_skeleton(state, reg, parts, rationale, stance, body_plan, frame, rejected=None):
    """Stage 2's layout: the parts this creature in this pose is worked in, one subtask each,
    in the order given -- and no keypoints -- plus the three enums that fix the animal frame's
    signs. Validated whole before anything is recorded."""
    from . import body
    if len(state):
        raise ValueError("the layout is fixed once a part has declared its keypoints; add to a "
                         "part with `declare_keypoints` instead")
    if not parts:
        raise ValueError("a plan needs at least one part")
    seen, axial = set(), []
    for i, part in enumerate(parts):
        name = (part.get("name") or "").strip()
        if not name:
            raise ValueError("every part needs a name")
        if name in seen:
            raise ValueError(f"part {name!r} is listed twice")
        seen.add(name)
        kind = part.get("kind")
        if kind not in PART_KINDS:
            raise ValueError(f"part {name!r}: `kind` must be one of {PART_KINDS}, got {kind!r}")
        if not (part.get("covers") or "").strip():
            raise ValueError(f"part {name!r} needs `covers`: the structures it is responsible "
                             f"for, in one clause, so that every part knows what is its own")
        if not (part.get("extent") or "").strip():
            raise ValueError(f"part {name!r} needs `extent`: whether the photograph's edges "
                             f"contain it whole or cut it off, and where")
        if part.get("keypoints"):
            raise ValueError(f"part {name!r} lists keypoints, and none are planned here. Each "
                             f"part declares its own with `declare_keypoints` once it is worked "
                             f"and has looked at itself")
        if kind == "axial":
            axial.append(i)
    if len(axial) != 1:
        raise ValueError(f"exactly one part is axial -- the column from skull to tail that every "
                         f"other part hangs from; this plan has {len(axial)}")
    if axial[0] != 0:
        raise ValueError("list the axial part first: it is worked first, because every branch "
                         "part attaches to a keypoint it will have declared and placed")
    # The given names: each in exactly one part's `assigned`, or in `rejected`
    # with why this animal lacks it; nothing assigned or rejected when none were given.
    assigned = {}
    for part in parts:
        names = [str(n).strip() for n in (part.get("assigned") or []) if str(n).strip()]
        if names:
            assigned[part["name"].strip()] = names
    rej = [dict(r) for r in (rejected or []) if isinstance(r, dict)]
    rejected_map = {}
    if not state.given:
        if assigned or rej:
            raise ValueError("no keypoint names were given for this run, so nothing is assigned or "
                             "rejected here; each part declares its own keypoints in its subtask")
    else:
        given, owner = set(state.given), {}
        for pn, names in assigned.items():
            for n in names:
                if n not in given:
                    raise ValueError(f"part {pn!r} assigns {n!r}, which is not among the given names: "
                                     f"{', '.join(state.given)}")
                if n in owner:
                    raise ValueError(f"{n!r} is assigned to both {owner[n]!r} and {pn!r}; a given name "
                                     f"belongs to exactly one part")
                owner[n] = pn
        for r in rej:
            n, why = (r.get("name") or "").strip(), (r.get("why") or "").strip()
            if n not in given:
                raise ValueError(f"`rejected` names {n!r}, which is not among the given names")
            if not why:
                raise ValueError(f"rejecting {n!r} needs `why`: what about this animal, seen whole, says "
                                 f"it has no such joint")
            if n in owner:
                raise ValueError(f"{n!r} is both assigned to {owner[n]!r} and rejected")
            rejected_map[n] = why
        missing = [n for n in state.given if n not in owner and n not in rejected_map]
        if missing:
            raise ValueError(f"every given name goes in one part's `assigned` or in `rejected` with a "
                             f"reason; not yet decided: {', '.join(missing)}")
    if frame is NO_FRAME:
        fr = {}
    else:
        fr = dict(frame or {})
        for key, allowed in (("camera_side", body.SIDES),
                             ("body_toward", tuple(body.IMAGE_DIRECTIONS)),
                             ("dorsal_toward", tuple(body.IMAGE_DIRECTIONS))):
            if fr.get(key) not in allowed:
                raise ValueError(f"frame.{key} must be one of {allowed}, got {fr.get(key)!r}")
        body.from_plan(fr)

    state.parts = {p["name"].strip(): [] for p in parts}
    state.part_info = {p["name"].strip(): {"kind": p["kind"], "covers": p["covers"].strip(),
                                          "extent": p["extent"].strip()} for p in parts}
    state.edges = []
    state.stance = stance
    state.body_plan = body_plan
    state.rationale = rationale
    state.frame = fr
    state._emit("plan_amend", None, change="parts", parts=_parts_record(state), why=rationale,
                stance=stance, body_plan=body_plan, edges=[], frame=fr)
    if state.given:
        state.set_assignment(assigned, rejected_map)
    lines = [f"planned {len(state.parts)} parts, worked in this order; each declares its own "
             f"keypoints when its turn comes."]
    for name, info in state.part_info.items():
        lines.append(f"  {name} ({info['kind']}) covers {info['covers']}; {info['extent']}"
                     + (f"; assigned from the given names: {', '.join(state.assigned[name])}"
                        if state.assigned.get(name) else ""))
    if state.rejected:
        lines.append("  rejected given names: " + "; ".join(f"{n} ({why})" for n, why in state.rejected.items()))
    return "\n".join(lines)


def _parts_record(state):
    """The parts as the log carries them: grouping, kind and what shows, per part."""
    return [{"name": n, "keypoints": list(ids), **state.part_info.get(n, {})}
            for n, ids in state.parts.items()]


def declare_keypoints(state, scope, reg, part, keypoints=None, attaches_to=None,
                      reattach=None):
    """A part's own keypoints, declared from inside its subtask after a close look.

    The first call for a part names its chain: exactly one root -- the skeleton's root for
    the axial part, the keypoint hanging from `attaches_to` for a branch part -- and every
    other keypoint with a `parent` in the same part. Later calls add to the chain, each
    addition with its parent. `reattach` moves a keypoint to hang from another: a branch
    part's root to a keypoint of another part, for the case where an axial node is added after
    the branches were hung; or any keypoint to another keypoint of its own part, one declared
    in the same call included, so a node can go between two that exist or a leaf can hang
    under a node added beyond it. Nothing moves by itself, and the chain stays a tree.
    """
    if part not in state.parts:
        raise ValueError(f"{part!r} is not a part of the plan; the parts are "
                         f"{', '.join(state.parts) or 'none yet'}")
    if scope in state.parts and scope != part:
        raise ValueError(f"you are working {scope!r}; a part declares its own keypoints, and a "
                         f"neighbor's chain is changed through its points, not redeclared")
    entries = [{"name": k} if isinstance(k, str) else dict(k) for k in (keypoints or [])]
    moves = [dict(m) for m in (reattach or [])]
    if not entries and not moves:
        raise ValueError("declare_keypoints needs keypoints to declare, or a root to reattach")

    kind = state.part_info.get(part, {}).get("kind", "branch")
    first = not state.parts[part]
    here = {state[i].name for i in state.parts[part]}
    names = [(e.get("name") or "").strip() for e in entries]
    taken = {p.name for p in state}
    for name in names:
        if not name:
            raise ValueError("every keypoint needs a name")
        if name in taken or names.count(name) > 1:
            raise ValueError(f"{name!r} is already a keypoint; a name appears once in the whole "
                             f"animal, so say which limb it belongs to (`left_forepaw`, "
                             f"`left_hindpaw`) rather than reusing it")
    if first:
        owed = [n for n in state.assigned.get(part, []) if n not in names]
        if owed:
            raise ValueError(f"the plan assigned {', '.join(owed)} to {part!r} from the given names, and "
                             f"this first declaration does not carry {'it' if len(owed) == 1 else 'them'}: "
                             f"declare each with its parent, under the given name exactly. A given "
                             f"joint this animal turns out to lack is pruned later with reason "
                             f"'absent'; one the picture does not fix, with 'hidden' or 'off_frame'")

    # Where the roots hang. A branch part may have several -- a limb pair has one per side --
    # and each hangs from a keypoint of the parts before it, given either as `attaches_to`
    # for every keypoint declared with no parent, or as that keypoint's own `parent`. The
    # axial part is what everything hangs from: its first declaration has exactly one
    # keypoint with no parent, the skeleton's root, and nothing of it hangs outside. An
    # `attaches_to` given for the axial part, or an empty string, is dropped, not refused.
    attaches_to = (attaches_to or "").strip() or None
    if kind == "axial":
        attaches_to = None
    anchor = None
    if attaches_to is not None:
        try:
            anchor = state.resolve(attaches_to)
        except KeyError:
            placed = ", ".join(f"{p.id} {p.name}" for p in state.placed()) or "none"
            raise ValueError(f"`attaches_to` names {attaches_to!r}, which is not a keypoint; "
                             f"the placed ones are {placed}") from None
        if anchor.id in state.parts[part]:
            raise ValueError("a root attaches outside its own part")
    hangs, tree_root = {}, []          # new name -> the keypoint it hangs from; the axial root
    for e, name in zip(entries, names):
        e["name"] = name
        ref = e.get("parent")
        if not ref:
            e["parent"] = None
            if anchor is not None:
                hangs[name] = anchor
            elif kind == "axial":
                tree_root.append(name)
            else:
                raise ValueError(f"{name!r} has no parent. A branch part's root hangs from a "
                                 f"keypoint of the parts before you: name it in `attaches_to`, "
                                 f"or as this keypoint's `parent`")
            continue
        if ref in names or ref in here:
            continue
        try:
            found = state.resolve(ref)
        except KeyError:
            raise ValueError(f"{name!r} names {ref!r} as its parent, which is not a keypoint: a "
                             f"parent is declared in this call or earlier for {part!r}, or is a "
                             f"placed keypoint of an earlier part that this root hangs "
                             f"from") from None
        if found.id in state.parts[part]:
            e["parent"] = found.name
        elif kind == "axial":
            raise ValueError(f"{name!r} names {ref!r} as its parent, which is outside the axial "
                             f"part. The column is what everything else hangs from, and its own "
                             f"root has no parent")
        else:
            hangs[name], e["parent"] = found, None
    if kind == "axial" and first and len(tree_root) != 1:
        raise ValueError(f"the axial part's first declaration has exactly one keypoint with no "
                         f"parent -- the root the whole skeleton hangs from, the column keypoint the "
                         f"rest hangs from; this one has {len(tree_root)}")
    if kind == "axial" and not first and tree_root:
        raise ValueError(f"{part!r} already has its root; every keypoint added now needs a "
                         f"`parent` in the part")

    # A tree within the part: every parent leads back to a root or to an existing keypoint.
    parent_of = {e["name"]: e["parent"] for e in entries if e.get("parent")}
    _tree(parent_of, {n: n for n in set(names) | here})

    # Reattachments, checked before anything is applied. A part's root may move to a keypoint
    # of another part; any keypoint may also move to another keypoint of its own part, one
    # declared in this same call included, as long as the chain stays a tree.
    new_parent = {e["name"]: (e.get("parent") or (hangs[e["name"]].name if e["name"] in hangs else None))
                  for e in entries}

    def names_above(name):
        """The names above `name`, a keypoint declared in this call or one that exists."""
        out, seen, cur = [], {name}, name
        while True:
            if cur in new_parent:
                cur = new_parent[cur]
            else:
                pid = state.parent_of(state.resolve(cur).id)
                cur = state[pid].name if pid else None
            if cur is None or cur in seen:
                return out
            seen.add(cur)
            out.append(cur)

    resolved_moves = []
    for m in moves:
        point = state.resolve(m.get("keypoint") or "")
        to_ref = (m.get("to") or "").strip()
        to_name = to_ref if to_ref in names else state.resolve(to_ref).name
        to_part = part if to_ref in names else _part_of(state, state.resolve(to_ref).id)
        own = _part_of(state, point.id)
        above = state.parent_of(point.id)
        if above is None:
            raise ValueError(f"{point.id} {point.name} is the skeleton's root, which hangs from nothing")
        if to_name == point.name or point.name in names_above(to_name):
            raise ValueError(f"{point.id} {point.name} cannot hang from {to_name}: that keypoint hangs "
                             f"below it, and the chain would close on itself")
        if to_part != own and _part_of(state, above) == own:
            raise ValueError(f"{point.id} {point.name} is not its part's root, so it moves only to "
                             f"another keypoint of `{own}`; a part's root is what moves to a "
                             f"keypoint of another part")
        resolved_moves.append((above, point, to_name))

    created = state.add(names, why=f"declared by {part}") if entries else []
    by_name = {p.name: p.id for p in state}
    for e, point in zip(entries, created):
        if e.get("parent"):
            state.edges.append((by_name[e["parent"]], point.id))
        elif e["name"] in hangs:
            state.edges.append((hangs[e["name"]].id, point.id))
    state.parts[part].extend(p.id for p in created)
    for above, point, to_name in resolved_moves:
        state.edges = [(by_name[to_name], b) if (a, b) == (above, point.id) else (a, b)
                       for a, b in state.edges]
    state._emit("plan_amend", None, change="parts", parts=_parts_record(state),
                why=f"{part} declared its keypoints", stance=state.stance,
                body_plan=state.body_plan, edges=state.edges, frame=state.frame,
                declared={"part": part, "keypoints": [p.id for p in created],
                          "hangs_from": [[by_name[n], k.id] for n, k in hangs.items()],
                          "reattached": [[p.id, by_name[t]] for _, p, t in resolved_moves]})

    lines = []
    if created:
        lines.append(f"declared {len(created)} keypoints for `{part}`: "
                     + ", ".join(f"{p.id} {p.name}" for p in created) + ".")
    for name, k in hangs.items():
        lines.append(f"  {by_name[name]} {name} hangs from {k.id} {k.name}.")
    for above, point, to_name in resolved_moves:
        lines.append(f"  {point.id} {point.name} now hangs from {by_name[to_name]} {to_name}, not "
                     f"{above} {state[above].name}.")
    if kind == "axial" and not first and created:
        beside = {by_name[e["parent"]] for e in entries if e.get("parent")}
        hung = [(a, b) for a, b in state.edges
                if a in beside and _part_of(state, b) not in (part, None)]
        if hung:
            lines.append("  Branch roots hanging beside the new node(s): "
                         + ", ".join(f"{b} {state[b].name} (from {a} {state[a].name})"
                                     for a, b in hung)
                         + ". If one belongs on the new node, move it with `reattach`.")
    if created:
        lines.append(f"Place them now. "
                     f"{len(state.outstanding())} keypoints unplaced in all.")
    # Beside given names, the names of the part's own are restated against them: an own name
    # can take the joint a given name means, and nothing else at declaration sets the one
    # against the other.
    own = [p.name for p in created if state.given and p.name not in state.given and not SAMPLE_NAME.match(p.name)]
    if own and state.assigned.get(part):
        lines.append(f"  Your own names beside this part's given ones ({', '.join(state.assigned[part])}): "
                     + ", ".join(f"`{n}`" for n in own) + ". Each is a joint none of the given names "
                     "covers; one that is the joint a given name means is that name's, and is pruned `absent`.")
    off = vocabulary.off_list([p.name for p in created]) if created else []
    if off:
        lines.append("  Not reference names, so matched by meaning when the scorer can, not outright: "
                     + ", ".join(f"`{n}`" for n in off) + ". The reference names are in this tool's description.")
    return "\n".join(lines)


def _part_of(state, kp_id):
    return next((name for name, ids in state.parts.items() if kp_id in ids), None)


def _siblings(state, point):
    """The rest of this part, as it stands, appended to every placement."""
    part = _part_of(state, point.id)
    if not part:
        return ""
    rest = [state[i] for i in state.parts[part] if i != point.id]
    placed = [p for p in rest if p.placed]
    lines = [f"    {p.id} {p.name} ({p.x:.0f}, {p.y:.0f})" for p in placed]
    out = f"\n  In `{part}` so far:\n" + ("\n".join(lines) if lines else "    nothing else yet")
    if any(not p.placed and p.status == "planned" for p in rest):
        left = ", ".join(p.name for p in rest if p.status == "planned")
        out += f"\n  Still to do in this part: {left}"
    return out


def prune_keypoint(state, reg, keypoint_id, why, reason):
    """Leave a keypoint unplaced because it cannot be located. `reason` says which way.
    `hidden`: a placed descendant contradicts the criterion the act is defined by, so the
    prune is refused then. `off_frame`: the joint lies beyond the picture's edge, which a
    descendant that re-enters the picture does not fix, so the prune stands with its
    descendants placed."""
    if reason not in PRUNE_REASONS:
        raise ValueError(f"reason must be one of {PRUNE_REASONS}; got {reason!r}. `hidden` is a "
                         f"joint inside the picture that nothing visible fixes; `off_frame` is "
                         f"one beyond the picture's edge; `absent` is a structure this animal "
                         f"does not have")
    keypoint_id = state.resolve(keypoint_id).id
    placed_below = [i for i in descendants_of(state, keypoint_id) if state[i].placed]
    names = ", ".join(f"{i} {state[i].name}" for i in placed_below)
    if placed_below and reason in ("hidden", "absent"):
        raise ValueError(
            f"{keypoint_id} cannot be pruned as {reason}: {names} lies further out along the same "
            f"limb and is already placed. Pruning means nothing visible constrains the point, "
            f"and a placed descendant constrains it -- infer it from below, status 'inferred' "
            f"with basis 'child', instead. If the joint lies beyond the picture's edge, prune "
            f"it with reason 'off_frame'.")
    point = state.prune(keypoint_id, why, reason=reason)
    out = (f"{point.id} {point.name} pruned, {reason.replace('_', ' ')}. "
           f"{len(state.outstanding())} keypoints still unplaced.")
    if placed_below:
        out += (f" {names} below it {'stays' if len(placed_below) == 1 else 'stay'} placed; "
                f"the chain keeps the gap the picture has.")
    return out + _siblings(state, point)


def plan_skeleton_no_3d(state, reg, parts, rationale, stance, body_plan, rejected=None):
    """`plan_skeleton` for the 2D ablation arm: the same layout without `frame`,
    whose only use is to orient the reconstruction; `state.frame` stays empty."""
    return plan_skeleton(state, reg, parts, rationale, stance, body_plan, NO_FRAME, rejected)


ACTION_FUNCTIONS = {
    "plan_skeleton": plan_skeleton,
    "declare_keypoints": declare_keypoints,
    "prune_keypoint": prune_keypoint,
}


def bind_tools(state, scope="instance"):
    """One instance's complete tool set, with its state already supplied.

    `scope` binds `refine_region` to whatever the running subtask owns and holds
    `declare_keypoints` to the part being worked; a correction, which runs unscoped, names the
    part it adds to. A state marked `no_3d` (the 2D ablation arm) gets `plan_skeleton_no_3d`.
    """
    bound = {name: partial(fn, state) for name, fn in ACTION_FUNCTIONS.items()
             if name != "declare_keypoints"}
    if getattr(state, "no_3d", False):
        bound["plan_skeleton"] = partial(plan_skeleton_no_3d, state)
    tools = {**TOOL_FUNCTIONS, "overlay_state": partial(overlay_state, state),
             "refine_region": partial(refine_region, state, scope),
             "declare_keypoints": partial(declare_keypoints, state, scope),
             **bound}
    return tools


def _basis(value, status):
    """The schema says basis is required when inferred and *ignored otherwise*, so honor
    that: a basis supplied alongside `observed` is dropped rather than refused."""
    if status != "inferred":
        return None
    if value in (None, ""):
        return None
    if value not in BASES:
        raise ValueError(f"basis must be one of {BASES}, got {value!r}; put anything more "
                         f"specific in `why`")
    return value


def _tree(parent_of, by_name):
    """`{child name: parent name}` -> `[(parent id, child id)]`, checked for being a tree."""
    edges = []
    for child, parent in parent_of.items():
        if parent not in by_name:
            raise ValueError(f"{child!r} attaches to {parent!r}, which is not in the plan")
        if parent == child:
            raise ValueError(f"{child!r} attaches to itself")
        edges.append((by_name[parent], by_name[child]))

    if parent_of:
        roots = [n for n in by_name if n not in parent_of]
        if not roots:
            raise ValueError("every keypoint has a parent, so the skeleton has no root; one "
                             "point -- the column keypoint the rest hangs from -- "
                             "must have none")
        for start in parent_of:
            seen, node = {start}, parent_of[start]
            while node in parent_of:
                if node in seen:
                    raise ValueError(f"{start!r} is its own ancestor; the skeleton is a tree, "
                                     f"so the parents must lead back to a root")
                seen.add(node)
                node = parent_of[node]
    return edges


def refine_region(state, scope, reg, frame_id, bbox, why):
    """Correct the working region of whatever is being worked on. It never bounds where a
    point may go; it decides what is looked at and what a reviewer is shown."""
    x0, y0, x1, y1 = _clamp_to_image(reg.to_original_box(frame_id, bbox), state.image_size)
    before = state.regions.get(scope)
    state.regions[scope] = (x0, y0, x1, y1)
    state._emit("region", None, scope=scope, bbox=[x0, y0, x1, y1],
                previous=list(before) if before else None, why=why)
    w, h = x1 - x0, y1 - y0
    pad = 0.18 * max(w, h)
    padded = _clamp_to_image((x0 - pad, y0 - pad, x1 + pad, y1 + pad), state.image_size)
    view = zoom(reg, crop(reg, reg.ROOT_ID, padded).frame_id, MAX_EDGE)
    gain = view.frame.scale_x
    if gain > 1.15:
        closer = f"shown at {gain:.1f}x"
    elif gain >= 0.95:
        closer = ("shown at roughly life size -- the region is nearly as large as the "
                  "photograph, so this is no closer a look than the one the box came from")
    else:
        closer = (f"shown at {gain:.2f}x, SMALLER than the original -- the region is too large "
                  f"to enlarge into one view, so this shows the framing but will not settle a "
                  f"boundary. Crop to one edge and zoom on it if you need to judge that edge")
    return view, (
        f"{scope} region is now ({x0:.0f}, {y0:.0f})-({x1:.0f}, {y1:.0f}), {w:.0f}x{h:.0f} px "
        f"in the original image. Here it is with margin around it, {closer}; the region's own "
        f"edges are inside this view, so you can see what falls just outside them.")


def _clamp_to_image(bbox, image_size):
    x0, y0, x1, y1 = bbox
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if image_size:
        w, h = image_size
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(w), x1), min(float(h), y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ValueError(f"an empty region {bbox}; give a box with real width and height")
    return x0, y0, x1, y1
