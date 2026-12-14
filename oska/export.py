"""The run's answer: per instance, its detection, an adaptive layout, and placement with a
status per point.

A keypoint fixed through the session carries `xyz` (its marker in the reconstruction's world
frame), its `picks` (the record of frames and pixels it was fixed from), and `answer`: `pick`,
the photograph pixel being the model's own pick. `plan.parts` carries kind, covers and extent
per part with the keypoints each declared.

`basis`, an enum plus a note in the state, is written as one string.
"""


def keypoint_record(point):
    """One keypoint's record. Pruned points keep their name and lose their coordinates."""
    basis = point.basis
    if basis and point.note:
        basis = f"{basis}: {point.note}"
    picks = None if point.picks is None else [list(p) for p in point.picks]
    answer = "pick" if point.placed and picks else None
    return {
        "name": point.name,
        "status": point.status,
        "x": None if point.x is None else round(point.x, 1),
        "y": None if point.y is None else round(point.y, 1),
        "basis": basis,
        "reason": point.reason,
        "xyz": None if point.xyz is None else [round(v, 4) for v in point.xyz],
        "picks": picks,
        "answer": answer,
    }


def instance_record(instance, state, stance="", rationale=""):
    """One instance's answer. `plan.keypoint_names` covers **every** declared slot including
    pruned ones; `keypoints` matches it one for one. `creature` stays empty: the run names no
    species."""
    points = list(state)
    parts = [{"name": name, **getattr(state, "part_info", {}).get(name, {}),
              "keypoints": [state[i].name for i in ids]}
             for name, ids in state.parts.items()]
    given = set(getattr(state, "given", []) or [])
    keypoints = [keypoint_record(p) for p in points]
    for k in keypoints:
        k["given"] = k["name"] in given
    return {
        "bbox": {k: round(v, 1) for k, v in zip(("x0", "y0", "x1", "y1"), instance.bbox)},
        "description": instance.description,
        "creature": "",
        "stance": stance,
        "plan": {"keypoint_names": [p.name for p in points], "rationale": rationale,
                 "parts": parts, "frame": dict(getattr(state, "frame", {}) or {}),
                 "given": list(getattr(state, "given", []) or []),
                 "rejected": [{"name": n, "why": why} for n, why in
                              (getattr(state, "rejected", {}) or {}).items()]},
        "keypoints": keypoints,
    }


def run_record(records):
    """The whole image's answer: `{"instances": [...]}`."""
    return {"instances": list(records)}


def formal_checks(record, image_size):
    """Formal checks on one instance's record; none of this scores accuracy. In
    `keypoints_cover_plan_names` the plan's names are what the parts declared."""
    width, height = image_size
    names = [k["name"] for k in record["keypoints"]]
    placed = [k for k in record["keypoints"] if k["x"] is not None]
    return {
        "plan_non_empty": bool(names),
        "something_placed": bool(placed),
        "keypoints_cover_plan_names": names == record["plan"]["keypoint_names"],
        "names_distinct": len(set(names)) == len(names),
        "names_snake_case": all(n and n.replace("_", "").isalnum() and n.islower()
                                for n in names),
        "coords_present_unless_pruned": all(
            (k["x"] is None) == (k["status"] == "pruned") for k in record["keypoints"]),
        # every given name ends declared (so placed or pruned by the check above) or rejected
        "given_all_decided": all(
            n in names or n in {r["name"] for r in record["plan"].get("rejected", [])}
            for n in record["plan"].get("given", [])),
        "coords_inside_image": all(0 <= k["x"] <= width and 0 <= k["y"] <= height
                                   for k in placed),
        "basis_present_when_inferred": all(
            k["basis"] for k in record["keypoints"] if k["status"] == "inferred"),
    }
