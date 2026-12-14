"""The 3D agentic loop: one instance, plan then reconstruct, the six faces, then part by part.

    plan_skeleton  ->  plan critic, one round        parts only: kind, covers, extent, frame
    mask gate      ->  reconstruction                one click, three candidates, a choice
    faces                                            the six faces rendered once, no model turn
    per part, in the order the plan gives them:
        declaration, then placement (one context)    describe -> pick -> place; every answer a
                                                     photograph pick, a paired root adding one
                                                     face ray for its depth
        part critic                                  one round, structure only; a correction
    skeleton critic                                  once; one unscoped correction

Control flow is code, not a model-driven main loop, and state is shared, so a fold carries no
payload. The harness estimates no depth and holds no number
about the animal: what it computes after a placement (the findings) is handed to the critics
as information, never as a verdict.
"""

from pathlib import Path
from string import Template

import yaml

from . import body
from .actions import bind_tools
from .backends import Conversation
from .blender_client import BlenderClient, BlenderError
from .frames import FrameRegistry
from .overlay import overlay_state
from .photo_scene import PhotoScene
from .scene import MaskGate, Scene
from .state import SkeletonState, tree_note
from .tools import PROMPTS, crop, load_tool_spec, zoom

#: Turns a part may spend, from how many keypoints it declared: computed once from the first
#: declaration; later additions do not extend it, the token allowance is the real bound.
#: One call per turn: a visible joint is describe, pick, place -- three turns -- and a hidden
#: one five. Five per slot covers a part of hidden joints and costs nothing when one finishes
#: early.
PART_TURNS_BASE = 4
PART_TURNS_PER_SLOT = 5
#: Free turns for planning; the commit turn is taken after them.
MAX_PLAN_TURNS = 6
#: A correction is pointed at a known problem, but it still has to describe, pick and place:
#: about five turns per joint. Ten is the floor; the keypoints the verdict names raise it by
#: `CORRECT_TURNS_PER_NAMED` each, to the cap.
MAX_CORRECT_TURNS = 10
CORRECT_TURNS_PER_NAMED = 4
MAX_CORRECT_TURNS_CAP = 20
#: The mask stage: a look, a click, a look at the candidates, a choice -- with one retry.
#: Turns across the whole mask stage: clicking, choosing a candidate, and judging the
#: reconstruction it produces.
MAX_MASK_TURNS = 9
#: Looks before the declaration call; then one forced turn offering the call alone.
MAX_DECLARE_TURNS = 3
#: The closing turn of a part: decide from what has been seen.
MAX_RESOLVE_TURNS = 4
#: Looks a reviewer may take before it must answer; the last turn offers no tools. The rule
#: that an occluded point is judged in the face that sees its own side costs a crop and a zoom
#: on its own.
MAX_CRITIC_LOOKS = 3

PLAN_TOOLS = frozenset({"crop", "zoom", "adjust", "refine_region", "plan_skeleton"})
REPLAN_TOOLS = frozenset({"crop", "zoom", "adjust", "plan_skeleton"})
LOOK_TOOLS = frozenset({"crop", "zoom", "adjust"})
DECLARE_TOOLS = frozenset({"crop", "zoom", "adjust", "declare_keypoints"})
PLACE_TOOLS = frozenset({"crop", "zoom", "adjust", "overlay_state", "declare_keypoints",
                         "prune_keypoint", "describe_target", "pick", "place"})
CORRECT_TOOLS = PLACE_TOOLS
#: The closing turn: looking is withdrawn; every pick surface is held from the start, so a
#: keypoint can always be picked or pruned.
RESOLVE_TOOLS = frozenset({"describe_target", "pick", "place", "prune_keypoint"})

#: Instance budget in **uncached** prompt tokens -- what a run actually pays for. A part's
#: allowance is this divided by the parts left (`Budget.share`); the turn cap does not depend
#: on it.
DEFAULT_BUDGET = 800_000


def _open(backend, tools, preamble, text, views):
    """A stage's conversation. One system message for the whole run -- the frame note -- and
    every tool offered on every turn, so the request prefix that the API caches is the same
    for every subtask of a run; the stage's own instructions head its first user message, and
    what may run at each step is the dispatch's decision."""
    conv = Conversation(backend, system=tools["frame_note"])
    conv.add_user(preamble + "\n\n" + text, views)
    return conv


def _looks(state):
    return {k: v for k, v in bind_tools(state).items() if k in LOOK_TOOLS}


def part_turns(n_slots):
    return PART_TURNS_BASE + PART_TURNS_PER_SLOT * n_slots


def _resolving(dispatch):
    """The closing turn's dispatch: looking is withdrawn, deciding is what runs. The
    tool list offered stays the run's one list; a look is refused with the step's tools named."""
    return {k: v for k, v in dispatch.items() if k in RESOLVE_TOOLS}


def load_loop_spec(path=None):
    return yaml.safe_load(Path(path or PROMPTS / "loop.yaml").read_text())


class Budget:
    """Uncached prompt tokens spent, and whether there is room for another subtask.

    `spent` is input minus what the provider served from its cache, which is the part that is
    paid for at full rate; `resent` counts all input beside it, since the two answer
    different questions -- what this run cost, and how much context it carried."""

    def __init__(self, limit=DEFAULT_BUDGET):
        self.limit = limit
        self.spent = 0
        self.resent = 0

    def charge(self, usage):
        u = usage or {}
        self.resent += u.get("input") or 0
        self.spent += max(0, (u.get("input") or 0) - (u.get("cache_read") or 0))

    @property
    def remaining(self):
        return max(0, self.limit - self.spent)

    @property
    def exhausted(self):
        return self.spent >= self.limit

    def share(self, parts_left):
        return self.remaining / parts_left


def run_instance(backend, image_path, instance, out_dir, log=None, budget=None, spec=None,
                 tools=None, max_part_turns=None, npz=None, mask=None, given=None, no_3d=False):
    """Work one instance start to finish. Returns its `SkeletonState`, with `aborted` set
    when the axial part declared nothing.

    `npz` skips the mask stage and opens the session on an existing reconstruction; `mask`
    names the SAM 3 mask it was built from (default: the file beside the npz).

    `no_3d` is the 2D ablation arm: no mask stage, no reconstruction, no session or
    faces; the parts are placed on the photograph through `PhotoScene`. Its prompts are the
    caller's to pass (`tools.NO_3D_SPECS`); the plan tool loses its frame through the state.
    """
    spec = spec or load_loop_spec()
    tools = tools or load_tool_spec()
    budget = budget or Budget()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = FrameRegistry.from_path(image_path, log=log)
    size = (reg.root().frame.width, reg.root().frame.height)
    state = SkeletonState(instance.instance_id, image_size=size, log=log)
    state.aborted = None
    state.no_3d = no_3d
    if given:
        # a list of names, or `{name: definition or None}` (`run_instance.read_given`)
        state.set_given(list(given), subtask_id="plan",
                        definitions=given if isinstance(given, dict) else None)

    _plan(backend, reg, state, instance, spec, tools, budget, log)
    if not state.parts:
        state.aborted = "no plan"
        return state
    _critique_plan(backend, reg, state, instance, spec, tools, budget, log)

    client = None
    if no_3d:
        scene = PhotoScene(reg, state, log)
    elif npz is None:
        gate = MaskGate(image_path, out_dir / "mask", log=log)
        _mask(backend, reg, state, instance, spec, tools, budget, log, gate)
        npz, mask = gate.npz, gate.mask
        if npz is None:
            _note(log, "no_reconstruction", clicks=len(gate.rounds))
            state.aborted = "no reconstruction"
            return state
    else:
        _note(log, "reconstruction_given", npz=str(npz))

    if not no_3d:
        client = BlenderClient(str(npz), stderr_log=str(out_dir / "blender.log"))
    try:
        if client is not None:
            scene = Scene(client, reg, state, log, out_dir, str(npz), mask=mask)
            _faces(reg, scene, log)

        parts = list(state.parts)
        for i, part_name in enumerate(parts):
            if budget.exhausted:
                _note(log, "budget exhausted", part=part_name, spent=budget.spent)
                break
            if state.aborted:
                _note(log, "part_skipped", part=part_name, reason=state.aborted)
                continue
            declared = _place_part(backend, reg, state, scene, instance, part_name, spec, tools,
                                   budget, log, max_part_turns, budget.share(len(parts) - i))
            if not declared:
                if part_name == state.axial_part:
                    # An undeclared axial part cascades: no branch root can hang from
                    # anything, so the branch parts are not opened at all.
                    state.aborted = "the axial part declared nothing"
                continue
            _critique_part(backend, reg, state, scene, instance, part_name, spec, tools, budget, log)

        if state.placed():
            _critique_skeleton(backend, reg, state, scene, instance, spec, tools, budget, log)
    finally:
        if client is not None:
            client.close()
    return state


# --------------------------------------------------------------------------------- planning

def _plan(backend, reg, state, instance, spec, tools, budget, log):
    conv = _open(backend, tools, spec["plan_system"], Template(spec["plan_user"]).safe_substitute(
        bbox=_fmt_bbox(_region(state, instance)), width=state.image_size[0],
        height=state.image_size[1], description=_description(instance),
        given=_given_text(state)), views=[reg.root()])
    committed = lambda: bool(state.parts)
    dispatch = {k: v for k, v in bind_tools(state).items() if k in PLAN_TOOLS}
    _drive(backend, conv, reg, dispatch, tools, budget, log,
           MAX_PLAN_TURNS, subtask_id="plan", until=committed)
    if committed():
        return
    _note(log, "plan_forced", after_turns=MAX_PLAN_TURNS)
    _drive(backend, conv, reg, dispatch, tools, budget, log,
           1, subtask_id="plan", until=committed, force="plan_skeleton",
           turn_offset=MAX_PLAN_TURNS)


def _plan_listing(state):
    """The plan as its readers see it: each part, its kind, what it covers and what of it the
    photograph's edges contain, and, when names were given, which the plan assigned to it and
    which it rejected. No keypoints exist at the plan."""
    out = "\n".join(_part_line(state, name) for name in state.parts)
    if state.rejected:
        out += "\n  rejected given names: " + "; ".join(f"{n} ({why})" for n, why in state.rejected.items())
    return out


def _named(state, names):
    """Given names for a prompt: inline when none carries a definition, else one per line with
    its definition beside it."""
    defs = getattr(state, "given_defs", {}) or {}
    if not any(n in defs for n in names):
        return ", ".join(names) + "."
    return "\n" + "\n".join(f"  {n}" + (f" -- {defs[n]}" if n in defs else "") for n in names) + "\n"


def _given_text(state):
    """The given names, for the plan and its critic; empty when none were given."""
    if not state.given:
        return ""
    return ("Keypoint names given for this animal, each a joint, an anchor or an extremity to be "
            "placed or pruned: " + _named(state, state.given) + " In `plan_skeleton`, put each in "
            "`assigned` of the one part that covers it, or in `rejected` with why this animal, seen "
            "whole, has no such joint. The part then declares them among its keypoints under these "
            "exact names, and adds whatever else its chain needs.\n")


def _assigned_text(state, part_name):
    names = state.assigned.get(part_name) or []
    if not names:
        return ""
    return ("Given names assigned to this part, to be declared among its keypoints under these exact "
            "names, each placed or pruned: " + _named(state, names) + "\n")


def _part_line(state, name):
    info = state.part_info.get(name, {})
    line = f"  {name} ({info.get('kind', '?')})"
    if info.get("covers"):
        line += f" covers {info['covers']}"
    line += f"; {info['extent']}" if info.get("extent") else ""
    if state.assigned.get(name):
        line += "; assigned from the given names: " + ", ".join(state.assigned[name])
    return line


def _coverage(state, part_name):
    """The plan's division of the skeleton as a part and its critic read it: every other part
    and what it covers."""
    return "\n".join(_part_line(state, n) for n in state.parts if n != part_name) or "  (none)"


def _parts_signature(state):
    return tuple((n, tuple(sorted(state.part_info.get(n, {}).items()))) for n in state.parts)


def _critique_plan(backend, reg, state, instance, spec, tools, budget, log):
    listing = _plan_listing(state)
    conv = _open(backend, tools, spec["plan_critic_system"], Template(spec["plan_critic_user"]).safe_substitute(given=_given_text(state), 
        plan=listing, rationale=state.rationale or "(none given)", stance=state.stance,
        body_plan=state.body_plan, frame=_frame_words(state)),
        views=[_instance_view(reg, instance, _region(state, instance))])
    verdict = _review(backend, conv, reg, state, tools, budget, log, "critic:plan")
    _note(log, "plan_critic", verdict=verdict)

    if _is_revise(verdict):
        # One critic round, no re-check: the plan is short enough that re-planning
        # replaces amending, and the coverage partition is seen again by the skeleton critic.
        before = _parts_signature(state)
        conv2 = _open(backend, tools, spec["plan_correct_system"], Template(spec["plan_correct_user"]).safe_substitute(
            plan=listing, verdict=verdict, stance=state.stance, body_plan=state.body_plan,
            frame=_frame_words(state), width=state.image_size[0], height=state.image_size[1],
            bbox=_fmt_bbox(_region(state, instance))), views=[reg.root()])
        changed = lambda: _parts_signature(state) != before
        _drive(backend, conv2, reg, {k: v for k, v in bind_tools(state).items() if k in REPLAN_TOOLS},
               tools, budget, log, MAX_CORRECT_TURNS, subtask_id="plan:correct", until=changed)
        _note(log, "correction", part="plan", changed=[changed()],
              parts_before=[n for n, _ in before])


def _frame_words(state):
    f = state.frame or {}
    return (f"camera on the animal's {f.get('camera_side', '?')} side, body toward "
            f"{body.body_toward(f) or '?'}, back toward {f.get('dorsal_toward', '?')}")


# ---------------------------------------------------------------------------------- the mask

def _mask(backend, reg, state, instance, spec, tools, budget, log, gate):
    conv = _open(backend, tools, spec["reconstruct_system"], Template(spec["reconstruct_user"]).safe_substitute(
        width=state.image_size[0], height=state.image_size[1],
        bbox=_fmt_bbox(_region(state, instance)), description=_description(instance),
        plan=_plan_listing(state), stance=state.stance, body_plan=state.body_plan),
        views=[reg.root()])
    gated = gate.bind()
    judging = ("accept_reconstruction", "retry_reconstruction")
    clicking = {**_looks(state), **{k: v for k, v in gated.items()
                                    if k != "choose_mask" and k not in judging}}
    choosing = {**_looks(state), **{k: v for k, v in gated.items() if k not in judging}}
    dispatch = {**_looks(state), **gated}
    chosen = lambda: gate.chosen is not None
    accepted = lambda: gate.npz is not None
    used = _drive(backend, conv, reg, clicking, tools,
                  budget, log, MAX_MASK_TURNS // 3, subtask_id="mask",
                  until=lambda: bool(gate.rounds))
    if not gate.rounds:
        _note(log, "click_forced", after_turns=used)
        used += _drive(backend, conv, reg, clicking, tools, budget, log,
                       1, subtask_id="mask", until=lambda: bool(gate.rounds), force="query_point",
                       turn_offset=used)
        if not gate.rounds:
            return
    used += _drive(backend, conv, reg, choosing, tools, budget, log,
                   max(1, 2 * MAX_MASK_TURNS // 3 - used), subtask_id="mask", until=chosen,
                   turn_offset=used)
    if not chosen():
        _note(log, "choice_forced", after_turns=used)
        used += _drive(backend, conv, reg, choosing, tools, budget, log, 1,
                       subtask_id="mask", until=chosen, force="choose_mask", turn_offset=used)
        if not chosen():
            return
    # The reconstruction is the model's to judge: a silhouette number cannot tell a mesh in the
    # wrong place from one completing a hidden limb, so the harness shows the overlay and the
    # model either keeps it or spends another seed.
    used += _drive(backend, conv, reg, dispatch, tools, budget, log,
                   max(1, MAX_MASK_TURNS - used), subtask_id="mask", until=accepted,
                   turn_offset=used)
    if not accepted():
        _note(log, "acceptance_forced", after_turns=used)
        _drive(backend, conv, reg, dispatch, tools, budget, log, 1, subtask_id="mask",
               until=accepted, force="accept_reconstruction", turn_offset=used)


# --------------------------------------------------------------------------------- the faces

def _preamble(spec, key, scene):
    """A 3D stage's instructions: its own text and the frame words with the photograph's
    direction filled in. Heads the stage's first user message (`_open`); the frame note is the
    run's one system message."""
    words = Template(spec["frame_words"]).safe_substitute(
        photo_side=scene.photo_side, photograph=scene.photo_text)
    return spec[key] + "\n\n" + words


def _faces(reg, scene, log):
    """The six faces, rendered by the harness with no model turn."""
    scene.render_faces(reg)
    _note(log, "overview", faces={s_: f["frame_id"] for s_, f in scene.faces.items()},
          photograph=scene.photo_text, fill=scene.fill)


# -------------------------------------------------------------------------------- placement

def _neighbors_text(state, scene):
    others = state.placed()
    if not others:
        return ""
    lines = []
    for p in others:
        line = f"  {p.id}  {p.name}  ({p.x:.0f}, {p.y:.0f}) in f0, {p.status}"
        lines.append(line)
    return ("\n  Already placed by the parts before you, " + ("drawn on the faces, " if scene.faces else "")
            + "and movable by "
            "describing, picking and placing again if your closer view shows one to be wrong. A "
            "branch part's roots hang from these:\n" + "\n".join(lines) + "\n")


def _open_part(backend, reg, state, scene, part_name, spec, tools, budget, log, allowance,
               turns="?"):
    """A part's context and its declaration turns. Returns `(conv, dispatch, used,
    declared)`."""
    info = state.part_info.get(part_name, {})
    surface = scene.pick_surface(reg, part_name)
    face_views = scene.face_views(reg)
    conv = _open(backend, tools, _preamble(spec, "place_system", scene), Template(spec["place_user"]).safe_substitute(
        turns=turns, part_name=part_name, kind=info.get("kind", "branch"), covers=info.get("covers", ""),
        extent=info.get("extent", ""), coverage=_coverage(state, part_name),
        assigned=_assigned_text(state, part_name),
        context=_neighbors_text(state, scene),
        stance=state.stance, body_plan=state.body_plan, width=state.image_size[0],
        height=state.image_size[1], photograph=scene.photo_text, photo_side=scene.photo_side,
        surface=surface.frame_id, surface_scale=f"{surface.frame.scale_x:.1f}",
        faces=scene.face_text()),
        views=[reg.root(), surface, *face_views])

    dispatch = {**{k: v for k, v in bind_tools(state, part_name).items() if k in PLACE_TOOLS},
                **scene.bind()}
    prune = dispatch["prune_keypoint"]

    def prune_and_clear(reg, keypoint_id, why, reason):
        text = prune(reg, keypoint_id, why, reason)
        scene.remove_marker(state.resolve(keypoint_id).id)
        return text
    dispatch["prune_keypoint"] = prune_and_clear

    declared = lambda: bool(state.parts.get(part_name))
    declaring = {k: v for k, v in dispatch.items() if k in DECLARE_TOOLS}
    used = _drive(backend, conv, reg, declaring, tools, budget, log,
                  MAX_DECLARE_TURNS, subtask_id=part_name, until=declared, allowance=allowance)
    if not declared():
        _note(log, "declare_forced", part=part_name, after_turns=used)
        used += _drive(backend, conv, reg, declaring, tools, budget,
                       log, 1, subtask_id=part_name, until=declared, force="declare_keypoints",
                       turn_offset=used)
    return conv, dispatch, used, declared()


def _place_part(backend, reg, state, scene, instance, part_name, spec, tools, budget, log,
                max_turns, allowance):
    """One part: its declaration, then its placement, then its closing turn. Returns whether
    the part declared anything."""
    spent_at_start = budget.spent
    # the allowance the part is told about: what it will get once it has declared, since the
    # cap is computed from the declaration and the model reads this before making it; eight
    # slots stand in for the declaration
    told = max_turns or part_turns(8)
    conv, dispatch, used, declared = _open_part(backend, reg, state, scene, part_name, spec,
                                                tools, budget, log, allowance, turns=told)
    if not declared:
        _note(log, "part_undeclared", part=part_name, turns=used)
        return False

    ids = state.parts[part_name]                      # the live list; a later call extends it
    cap = max_turns or part_turns(len(ids))          # computed once, from the first declaration
    done = lambda: all(state[i].status != "planned" for i in ids)
    # The tool set widens here, from the declaration's to the placement's, and the model is
    # told so: a reply with no call ends a drive.
    conv.add_user(spec["declared_note"])
    used += _drive(backend, conv, reg, dispatch, tools, budget, log,
                   cap, subtask_id=part_name, until=done,
                   allowance=max(0, allowance - (budget.spent - spent_at_start)), turn_offset=used)
    if not done():
        # The part's commit turn: looking is withdrawn, deciding is required, and declining is
        # a real answer -- which is why the harness cannot auto-prune. It carries no findings.
        _note(log, "resolve_forced", part=part_name,
              unresolved=[i for i in ids if state[i].status == "planned"])
        conv.add_user(spec["resolve_note"] + (tree_note(state, ids) or ""))
        _drive(backend, conv, reg, _resolving(dispatch), tools, budget, log,
               MAX_RESOLVE_TURNS, subtask_id=part_name, until=done, force="required",
               turn_offset=used)
    unresolved = [i for i in ids if state[i].status == "planned"]
    if unresolved:
        _note(log, "part_incomplete", part=part_name, unresolved=unresolved,
              reason="left planned at the closing turn")
    return True


def _critic_line(state, scene, kp_id):
    p = state[kp_id]
    line = (f"  {p.id}  {p.name}  {p.status}" + (f" from {p.basis}" if p.basis else "")
            + (f", {p.reason.replace('_', ' ')}" if p.reason else ""))
    for fid, d in (scene.descriptions.get(kp_id) or {}).items():
        line += f"\n      described in {fid} as: {d['appearance']} -- {d['where']}"
    if p.placed and p.xyz:
        # The marker's kind travels with the position, as in `place`'s own reply and the
        # findings, so a branch, a side and a station computed from a chord midpoint do not
        # read here as measurements.
        line += (f"\n      at ({p.x:.0f}, {p.y:.0f}) in f0; marker: {scene.marker_words(p)}. "
                 + scene.report(p).strip())
    elif p.placed and not scene.faces:
        # the 2D ablation arm: a photograph pick, no marker in 3D to describe
        line += f"\n      at ({p.x:.0f}, {p.y:.0f}) in f0."
    if p.note and not p.placed:
        line += f"\n      {p.note[:160]}"
    return line


def _critique_part(backend, reg, state, scene, instance, part_name, spec, tools, budget, log):
    """The part critic: the structural question, the shape test and the declaration,
    judged against this part's coverage alone, in a fresh context; a REVISE opens a correction
    with the placement tools and the verdict, without the placer's descriptions."""
    ids = state.parts[part_name]
    if not any(state[i].placed for i in ids):
        return
    meta = state.part_info.get(part_name, {})
    # One round, no re-review.
    listing = "\n".join(_critic_line(state, scene, i) for i in ids) + (tree_note(state, ids) or "")
    findings = scene.findings(part_name)
    photo = overlay_state(state, reg, _instance_view(reg, instance, _region(state, instance)).frame_id)
    faces = scene.face_views(reg)
    conv = _open(backend, tools, _preamble(spec, "part_critic_system", scene), Template(spec["part_critic_user"]).safe_substitute(
        part_name=part_name, listing=listing, stance=state.stance, body_plan=state.body_plan,
        covers=meta.get("covers", ""), extent=meta.get("extent", ""),
        coverage=_coverage(state, part_name), assigned=_assigned_text(state, part_name),
        findings=_findings_text(scene, findings),
        faces=scene.face_text()), views=[photo, *faces])
    verdict = _review(backend, conv, reg, state, tools, budget, log, f"critic:{part_name}")
    _note(log, "part_critic", part=part_name, round=0, verdict=verdict,
          views=[photo.frame_id] + [v.frame_id for v in faces])
    if not _is_revise(verdict):
        return
    changed = _correct(backend, reg, state, scene, instance, part_name, ids, verdict, photo,
                       spec, tools, budget, log, scope=part_name)
    if not changed:
        _note(log, "correction_no_change", part=part_name)


def _named_in(verdict, state, ids):
    """The keypoints a verdict names, by id (`k19`) or by name (`right_hip`), among `ids` and
    in their order. A token scan, so `k1` does not match inside `k15` nor `right_hip` inside
    `right_hip_2`."""
    tokens = set("".join(ch if (ch.isalnum() or ch == "_") else " " for ch in (verdict or "")).split())
    return [i for i in ids if i in tokens or state[i].name in tokens]


def _correction_turns(n_named):
    """The correction's turn budget from how many keypoints the verdict named."""
    return min(MAX_CORRECT_TURNS_CAP, max(MAX_CORRECT_TURNS, CORRECT_TURNS_PER_NAMED * n_named))


def _correct(backend, reg, state, scene, instance, part_name, ids, verdict, judged, spec, tools,
             budget, log, scope):
    """A correction after a critic: the placement tools and the verdict, without the placer's
    descriptions, a turn budget from the keypoints the verdict names, and a commit turn when
    nothing changed, when something is left planned, or when a named keypoint was never
    touched. Returns whether anything changed. `scope` is the part (its declaration
    tool bound to it) or `instance` for the skeleton critic's unscoped correction."""
    ids = list(ids)
    listing = "\n".join(
        f"  {i}  {state[i].name}  {state[i].status}"
        + (f"  ({state[i].x:.0f}, {state[i].y:.0f}) in f0" if state[i].placed else "")
        + _defined(state, state[i].name)
        for i in ids)
    surface = scene.pick_surface(reg, part_name) if part_name in state.parts else \
        _instance_view(reg, instance, _region(state, instance))
    faces = scene.face_views(reg)
    conv = _open(backend, tools, _preamble(spec, "correct_system", scene), Template(spec["correct_user"]).safe_substitute(
        part_name=part_name, listing=listing, verdict=verdict, surface=surface.frame_id,
        photograph=scene.photo_text, photo_side=scene.photo_side, faces=scene.face_text(),
        width=state.image_size[0], height=state.image_size[1]),
        views=[reg.root(), judged, surface, *faces])
    dispatch = {**{k: v for k, v in bind_tools(state, scope).items() if k in CORRECT_TOOLS},
                **scene.bind()}
    prune = dispatch["prune_keypoint"]
    dispatch["prune_keypoint"] = lambda reg, keypoint_id, why, reason: (
        prune(reg, keypoint_id, why, reason), scene.remove_marker(state.resolve(keypoint_id).id))[0]
    # A keypoint a call named is addressed, whether or not the call was accepted: a refused
    # attempt is an answer to the verdict, and naming it back at the commit turn would only
    # be refused again.
    addressed = set()

    def _noting(fn):
        def run(reg, **kw):
            kid = kw.get("keypoint_id")
            if kid is not None:
                try:
                    addressed.add(state.resolve(kid).id)
                except Exception:
                    pass
            return fn(reg, **kw)
        return run
    for name in ("describe_target", "pick", "place", "prune_keypoint"):
        if name in dispatch:
            dispatch[name] = _noting(dispatch[name])
    before = {i: (state[i].x, state[i].y, state[i].status) for i in ids}
    live = (lambda: [i for ids_ in state.parts.values() for i in ids_]) if scope == "instance" \
        else (lambda: list(state.parts.get(scope, [])))

    def changed():
        now = live()
        return any(i not in before for i in now) or \
            any(before[i] != (state[i].x, state[i].y, state[i].status) for i in ids if i in before)
    open_ = lambda: [i for i in live() if state[i].status == "planned"]
    # The keypoints the verdict names, and their full record before the correction: a named
    # keypoint whose record is unchanged afterwards was never reached.
    named = _named_in(verdict, state, ids)
    record_before = {i: state[i].as_dict() for i in named}
    untouched = lambda: [i for i in named if state[i].as_dict() == record_before[i] and i not in addressed]
    used = _drive(backend, conv, reg, dispatch, tools, budget, log,
                  _correction_turns(len(named)), subtask_id=f"{part_name}:correct", until=lambda: False)
    if not changed() or open_() or untouched():
        # The commit turn a correction needs as much as a placement does: looking is
        # withdrawn and the deciding tools are required. It fires when nothing changed, when
        # the correction declared nodes it did not reach, and when a keypoint the verdict
        # named was never touched, which is then named back to the model.
        _note(log, "correction_resolve_forced", part=part_name, unresolved=open_(),
              untouched=untouched())
        note = spec["resolve_note"]
        if untouched():
            names = ", ".join(f"{i} {state[i].name}" for i in untouched())
            note += (f"\nThe reviewer named {names} and this correction has not touched "
                     f"{'it' if len(untouched()) == 1 else 'them'}. Decide each now: place it "
                     f"again from a frame you hold -- where it is, if it is right -- or prune it.")
        conv.add_user(note)
        _drive(backend, conv, reg, _resolving(dispatch), tools, budget, log,
               MAX_RESOLVE_TURNS, subtask_id=f"{part_name}:correct",
               until=lambda: changed() and not open_() and not untouched(), force="required",
               turn_offset=used)
    _note(log, "correction", part=part_name, changed=changed(),
          added=[i for i in live() if i not in before], unresolved=open_(), named=named,
          untouched=untouched())
    return changed()


def _critique_skeleton(backend, reg, state, scene, instance, spec, tools, budget, log):
    """The skeleton critic: once, on the assembled tree, with the findings and the
    coverage map; a REVISE opens one unscoped correction, then the run ends."""
    photo = overlay_state(state, reg, _instance_view(reg, instance, _region(state, instance)).frame_id)
    faces = scene.face_views(reg)
    listing = "\n".join(_point_line(state, scene, p) for p in state) + (tree_note(state) or "")
    findings = scene.findings()
    conv = _open(backend, tools, _preamble(spec, "skeleton_critic_system", scene), Template(spec["skeleton_critic_user"]).safe_substitute(
        listing=listing, stance=state.stance, body_plan=state.body_plan,
        coverage=_plan_listing(state), findings=_findings_text(scene, findings),
        faces=scene.face_text()), views=[photo, *faces])
    verdict = _review(backend, conv, reg, state, tools, budget, log, "critic:skeleton")
    _note(log, "skeleton_critic", verdict=verdict, views=[photo.frame_id] + [v.frame_id for v in faces])
    if not _is_revise(verdict):
        return
    _correct(backend, reg, state, scene, instance, "the skeleton as a whole",
             [p.id for p in state], verdict, photo, spec, tools, budget, log, scope="instance")


def _findings_text(scene, findings):
    """The findings as a reader gets them."""
    return "\n".join(findings) if findings else "  (none)"


def _point_line(state, scene, p):
    line = f"  {p.id}  {p.name}  {p.status}"
    if p.status == "inferred" and p.basis:
        line += f" from {p.basis}"
    if p.reason:
        line += f", {p.reason.replace('_', ' ')}"
    if p.placed:
        line += f"  ({p.x:.0f}, {p.y:.0f})"
        part = state.part_of(p.id)
        parent = state.parent_of(p.id)
        if parent:
            line += f"  hangs from {parent} {state[parent].name}"
        if part:
            line += f"  [{part}]"
    if p.note:
        line += f"  -- {p.note[:110]}"
    return line + _defined(state, p.name)


def _defined(state, name):
    """A given name's definition, for the listings the critics and corrections read: they never see
    the plan's or the part's opening, where it is first shown."""
    d = (getattr(state, "given_defs", {}) or {}).get(name)
    return f"\n      defined as: {d}" if d else ""


# ----------------------------------------------------------------------------------- driving

def _review(backend, conv, reg, state, tools, budget, log, subtask_id):
    """A reviewer's answer, after at most `MAX_CRITIC_LOOKS` looks. Looking only."""
    dispatch = {name: fn for name, fn in bind_tools(state).items() if name in LOOK_TOOLS}
    reply = None
    for look in range(MAX_CRITIC_LOOKS + 1):
        offer = None if look == MAX_CRITIC_LOOKS else tools
        reply = backend.send(conv, offer)
        budget.charge(reply.usage)
        if log is not None:
            log.append("model_turn", subtask_id=subtask_id, turn=look, usage=reply.usage,
                       text=reply.text, reasoning=reply.reasoning, context=conv.take_unsent(),
                       tool_calls=[{"name": c.name, "args": c.args} for c in reply.tool_calls])
        if not reply.tool_calls:
            break
        for call in _first_call(reply, conv, log, subtask_id):
            try:
                if call.name not in dispatch:
                    raise ValueError(f"a reviewer may only look: {call.name} is not available "
                                     f"here. Use crop, zoom or adjust, then give your verdict.")
                view = dispatch[call.name](reg, **call.args)
            except Exception as exc:
                if log is not None:
                    log.tool_call(call.name, call.args, error=exc, subtask_id=subtask_id)
                conv.add_tool_error(call.id, f"{type(exc).__name__}: {exc}")
                continue
            if log is not None:
                log.tool_call(call.name, call.args, view=view, subtask_id=subtask_id)
            conv.add_tool_result(call.id, f"ok, frame {view.frame_id}", view)
    return reply.text.strip()


def _is_revise(verdict):
    """A reviewer's verdict is REVISE when any line of it opens with the word, markup and
    list markers stripped, so a sentence written before the REVISE does not hide it."""
    return any(line.strip().lstrip("*#-> ").upper().startswith("REVISE")
               for line in verdict.splitlines())


def _first_call(reply, conv, log, subtask_id):
    """One call per turn, with one pair excepted: a
    `describe_target` and the `pick` it precedes, for the same keypoint in the same frame, run
    together, since the describe's reply is an acknowledgment the pick does not need. Every
    other extra call is returned unrun, so it is made with its predecessor's reply in view. A
    returned call is not a failed one and does not count toward `stuck`; it is logged, since
    the model did issue it."""
    calls = reply.tool_calls
    run = calls[:1]
    if len(calls) >= 2 and calls[0].name == "describe_target" and calls[1].name == "pick":
        a, b = calls[0].args or {}, calls[1].args or {}
        if a.get("keypoint_id") and a.get("keypoint_id") == b.get("keypoint_id") \
                and a.get("frame_id") and a.get("frame_id") == b.get("frame_id"):
            run = calls[:2]
    for call in calls[len(run):]:
        if log is not None:
            log.tool_call(call.name, call.args, error="not run: one call per turn", subtask_id=subtask_id)
        conv.add_tool_skipped(call.id, f"one call per turn; `{call.name}` arrived with another call "
                                       f"and was not run. Make it on your next turn, with this turn's "
                                       f"reply in view.")
    return run


def _drive(backend, conv, reg, dispatch, tools, budget, log, max_turns, subtask_id, until,
           allowance=None, force=None, turn_offset=0, nudges=1):
    """Run one subtask's conversation until `until()`, its allowance, the turn cap, or trouble.

    `dispatch` maps tool names to callables taking `(reg, **args)`. A tool may return a string,
    a `View`, or a pair of a string and a `View` (or list of views), in either order. Returns
    the number of turns used. A reply with no tool call ends the drive -- the model has said
    it is done -- except that while `until()` is false it is nudged once (`nudges`) to use the
    tools it was offered.
    """
    start = budget.spent
    if force not in (None, "required"):
        # A forced step runs that one tool: the API sees to it where it can force, and this does
        # for a model it cannot (`models.py`).
        dispatch = {force: dispatch[force]}
    max_turns = backend.forced_turns(force, max_turns)
    for turn in range(turn_offset, turn_offset + max_turns):
        reply = backend.send(conv, tools, force=force)
        budget.charge(reply.usage)
        if log is not None:
            # The turn's context delta -- every message added since the previous turn, with
            # the frame ids of its images -- and the model's reasoning summary travel with the
            # reply, whole: a turn is then rebuildable from the trajectory alone.
            log.append("model_turn", subtask_id=subtask_id, turn=turn, usage=reply.usage,
                       text=reply.text, reasoning=reply.reasoning, context=conv.take_unsent(),
                       tool_calls=[{"name": c.name, "args": c.args} for c in reply.tool_calls])
        if not reply.tool_calls:
            if until() or nudges <= 0:
                return turn + 1 - turn_offset
            nudges -= 1
            _note(log, "nudged", subtask=subtask_id, turn=turn)
            conv.add_user("No tool was called. The tools that run at this step are the ones to use: "
                          + ", ".join(f"`{name}`" for name in sorted(dispatch))
                          + ". Continue with them, or reply with no call when there is nothing left to do.")
            continue
        for call in _first_call(reply, conv, log, subtask_id):
            try:
                if "__unparsed__" in call.args:
                    # Said in the model's terms, not as the Python signature error the call
                    # would otherwise raise.
                    raise ValueError(f"the arguments of `{call.name}` were not valid JSON and could not "
                                     f"be closed; they began {str(call.args['__unparsed__'])[:80]!r}. "
                                     f"Make the call again with complete arguments.")
                if call.name not in dispatch:
                    raise ValueError(f"{call.name} is not available at this step; the tools that run now "
                                     f"are {', '.join(sorted(dispatch))}")
                result = dispatch[call.name](reg, **call.args)
            except (BlenderError, Exception) as exc:
                if log is not None:
                    log.tool_call(call.name, call.args, error=exc, subtask_id=subtask_id)
                conv.add_tool_error(call.id, f"{type(exc).__name__}: {exc}")
                continue
            text, views = _split(result)
            if log is not None:
                log.tool_call(call.name, call.args, view=views[0] if views else None,
                              subtask_id=subtask_id)
            conv.add_tool_result(call.id, text, views)
        if until():
            return turn + 1 - turn_offset
        if conv.stuck:
            _note(log, "stuck", subtask=subtask_id, errors=conv.consecutive_errors)
            return turn + 1 - turn_offset
        if allowance is not None and budget.spent - start >= allowance:
            _note(log, "allowance_spent", subtask=subtask_id, turns=turn + 1 - turn_offset,
                  spent=budget.spent - start, allowance=round(allowance))
            return turn + 1 - turn_offset
        if budget.exhausted:
            return turn + 1 - turn_offset
    return max_turns


def _split(result):
    """What a tool returned -> (text, [views])."""
    if isinstance(result, str):
        return result, []
    if isinstance(result, tuple):
        a, b = result
        text, rest = (a, b) if isinstance(a, str) else (b, a)
        views = list(rest) if isinstance(rest, (list, tuple)) else [rest]
        return text, [v for v in views if v is not None]
    return f"ok, frame {result.frame_id}", [result]


# ------------------------------------------------------------------------------------ helpers

def _region(state, instance):
    return state.regions.get("instance", tuple(instance.bbox))


def _description(instance):
    return (f"\nTelling it from anything else in that box: {instance.description}\n"
            if instance.description else "\n")


def _instance_view(reg, instance, region):
    """The instance cropped out and enlarged for a reviewer, built once per region."""
    key = f"_instance_view:{instance.instance_id}:{tuple(round(v, 1) for v in region)}"
    cached = getattr(reg, key, None)
    if cached is None:
        cached = zoom(reg, crop(reg, reg.ROOT_ID, region).frame_id, 1024)
        setattr(reg, key, cached)
    return cached


def _fmt_bbox(bbox):
    return "(%.0f, %.0f)-(%.0f, %.0f)" % tuple(bbox)


def _note(log, event, **fields):
    """A non-tool event in the trajectory -- a verdict, a forced turn, a stop."""
    if log is not None:
        payload = {"stage": event, "usage": {}, "text": "", "tool_calls": []}
        payload.update(fields)
        log.append("model_turn", **payload)
