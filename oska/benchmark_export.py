"""OSKA runs in VerteSkel's prediction format.

    python -m oska.benchmark_export RUN_ROOT [--name oska]

RUN_ROOT is a `run_batch` output, `RUN_ROOT/<model>/<image stem>/` per image. Writes
`RUN_ROOT/predictions/<name>/<stem>.json` for every finished run, and `RUN_ROOT/subset.json` listing the
images. Model-free. Needs the VerteSkel devkit at `data/VerteSkel/devkit/` for the class vocabulary.

The format is the devkit's (`data/VerteSkel/devkit/README.md`): `points` with `class`, `status`, `x`, `y`,
and `edges` as index pairs into `points`. Per point:
- `class`: the landmark's name when it is a benchmark class (`metrics/common.POINT_CLASSES`) or a
  chain sample (`neck_k`, `spine_k`, `tail_k`, `trunk_k`), else null; `align.py` then sets `class`
  from `name` through the benchmark's correspondence table, and a name with no correspondence stays
  unmatched, neither rewarded nor counted as an error;
- `status`: observed, inferred or pruned, or `planned` for a landmark declared but never resolved
  (unplaced); a point declared and then pruned as `absent` stays `pruned`, with `absent: true`. A
  listed name the plan rejected outright (this animal does not have it: the tail of a tailless
  primate) was never declared, so it is no point at all; it is listed with the plan's reason under
  `meta.rejected`;
- `x`, `y` in the original image's pixels, null unless placed;
- kept beside them: `name` (the agent's own, which alignment reads), `basis` and `reason`.

The edges are the agent's declared tree, read by replaying the trajectory (the answer file carries
the landmarks but not their parents). Per record, `meta` names the run: the system and version,
the model, the commit, the prompt hashes, the run directory, the listed names (`given`) and those the
plan rejected. Checks before writing: every non-null class is a benchmark class, no class is held twice,
the edges index real points, the coordinates lie inside the image, whose size is the file's.
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from .state import SkeletonState

ROOT = Path(__file__).resolve().parent.parent
BENCH_METRICS = ROOT / "data" / "VerteSkel" / "devkit" / "metrics"


def benchmark_classes():
    """The scorer's own definitions: `(POINT_CLASSES, SAMPLE)` from `metrics/common.py`."""
    sys.path.insert(0, str(BENCH_METRICS))
    import common
    return common.POINT_CLASSES, common.SAMPLE


def convert(run_dir, classes=None, sample=None):
    """`(prediction, problems)` for one finished run directory."""
    if classes is None:
        classes, sample = benchmark_classes()
    run_dir = Path(run_dir)
    rows = [json.loads(line) for line in open(run_dir / "trajectory.jsonl") if line.strip()]
    header = rows[0]
    iid = next((r["instance_id"] for r in rows if r.get("instance_id")), None)
    image_path = ROOT / header["image"] if not Path(header["image"]).is_absolute() else Path(header["image"])
    W, H = Image.open(image_path).size
    state = SkeletonState.from_log(rows, iid, image_size=(W, H))
    answer = json.load(open(run_dir / "answer.json"))["instances"][0]

    points, index = [], {}
    for kp in state:
        cls = kp.name if kp.name in classes else (kp.name if sample.match(kp.name) else None)
        placed = kp.status in ("observed", "inferred")
        p = {"class": cls, "status": kp.status, "x": round(float(kp.x), 2) if placed else None,
             "y": round(float(kp.y), 2) if placed else None, "name": kp.name}
        if kp.basis:
            p["basis"] = kp.basis
        if kp.reason:
            p["reason"] = kp.reason
            if kp.reason == "absent":
                p["absent"] = True
        index[kp.id] = len(points)
        points.append(p)
    edges = [[index[a], index[b]] for a, b in state.edges if a in index and b in index]

    problems = []
    held = [p["class"] for p in points if p["class"] and not sample.match(p["class"])]
    dup = sorted({c for c in held if held.count(c) > 1})
    if dup:
        problems.append(f"classes held twice (scored as omitted): {dup}")
    for p in points:
        if p["x"] is not None and not (0 <= p["x"] <= W and 0 <= p["y"] <= H):
            problems.append(f"{p['name']} lies outside the {W}x{H} image")
    if any(not (0 <= a < len(points) and 0 <= b < len(points)) for a, b in edges):
        problems.append("an edge indexes no point")
    run_end = next((r for r in reversed(rows) if r.get("event") == "run_end"), None)
    if run_end is None:
        problems.append("the trajectory has no run_end")
    plan = answer.get("plan") or {}
    meta = {"system": "oska", "version": header.get("version", "unknown"), "model": header.get("model"),
            "service_tier": header.get("service_tier"), "git_head": header.get("git_head"),
            "git_dirty": header.get("git_dirty"), "prompts_sha": header.get("prompts_sha"),
            "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
            "started": header.get("t"), "image": header["image"], "width": W, "height": H,
            "given": plan.get("given") or [], "rejected": plan.get("rejected") or [],
            "creature": answer.get("creature"), "stance": answer.get("stance"),
            "turns": (run_end or {}).get("turns"),
            # a variant's runs say which (`ablation`); the full system's do not
            **({"ablation": header["ablation"]} if header.get("ablation") else {})}
    return {"points": points, "edges": edges, "meta": meta}, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_root", type=Path)
    ap.add_argument("--name", default="oska", help="the predictions subdirectory")
    a = ap.parse_args(argv)
    classes, sample = benchmark_classes()
    out = a.run_root / "predictions" / a.name
    out.mkdir(parents=True, exist_ok=True)
    images, failed = [], []
    for run_dir in sorted(p for p in a.run_root.glob("*/*/") if (p / "trajectory.jsonl").exists()
                          and p.parent.name != "predictions" and not p.parent.name.startswith("_")):
        if not (run_dir / "answer.json").exists():
            failed.append((run_dir.name, "no answer.json"))
            continue
        pred, problems = convert(run_dir, classes, sample)
        stem = Path(pred["meta"]["image"]).stem
        (out / f"{stem}.json").write_text(json.dumps(pred, indent=1))
        images.append(Path(pred["meta"]["image"]).name)
        n_placed = sum(1 for p in pred["points"] if p["x"] is not None)
        n_class = sum(1 for p in pred["points"] if p["class"])
        print(f"{stem}: {len(pred['points'])} points, {n_placed} placed, {n_class} with a class, "
              f"{len(pred['edges'])} edges" + (f"; PROBLEMS: {'; '.join(problems)}" if problems else ""))
        if problems:
            failed.append((stem, "; ".join(problems)))
    (a.run_root / "subset.json").write_text(json.dumps({"images": sorted(images)}, indent=1))
    print(f"-> {out}/ ({len(images)} files) and {a.run_root / 'subset.json'}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
