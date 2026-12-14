"""Run OSKA end to end on one image.   python -m oska.run_instance IMAGE [options]

    python -m oska.run_instance IMAGE                               # Open: the photograph only
    python -m oska.run_instance IMAGE --keypoints KEYPOINTS         # Oracle: given landmark names (and definitions)
    python -m oska.run_instance IMAGE --model openai/gpt-6.1-sol    # another backbone (`models.py`)
    python -m oska.run_instance IMAGE --npz NPZ     # an existing reconstruction: skip the mask
    python -m oska.run_instance IMAGE --no-3d       # w/o 3D: no mask, mesh or orthographic views

**Makes real API calls**, and without `--npz` or `--no-3d` runs SAM 3 and SAM 3D Objects on a GPU.
Detection runs first, then the loop works the largest instance. Writes to `OUT/MODEL/STEM/`
(`--out` defaults to `runs/oska`) the trajectory log, the answer, the six orthographic views,
and an overlay of the answer on the photograph -- dots and bones, no mesh.
"""

import argparse
import json
import re
from pathlib import Path

from .backends import Backend
from .detect import detect_instances
from .export import formal_checks, instance_record, run_record
from .frames import FrameRegistry
from .loop import DEFAULT_BUDGET, Budget, load_loop_spec, run_instance
from .models import MODELS, service_tier
from .overlay import overlay_state, render_report, state_text
from .tools import DETECT_SPEC, NO_3D_SPECS, PROMPTS, SPECS, crop, load_tool_spec, zoom, spec_fingerprint
from .trajectory import TrajectoryLog
from . import single_prompt

#: The single-prompt variant's one call: its output allowance, reasoning included, and its timeout.
SINGLE_MAX_TOKENS, SINGLE_TIMEOUT_S = 32768, 600

DEFAULT_MODEL = "openai/gpt-6-astra"
ROOT = Path(__file__).resolve().parent.parent


def read_given(path):
    """The given landmarks as `{name: definition or None}`, in the file's order. A file of names,
    one per line (blank lines and `#` comments skipped), each optionally followed by `: ` and its
    definition; or JSON: a list of names, a list of `{"name": ..., "def": ...}` (`definition` also
    read), an object mapping each name to its definition, or a VerteSkel Oracle input for the image
    (an object whose `keypoints` is such a list). Definitions are optional, per name: VerteSkel's
    Oracle inputs give one for every name, and a name without one is placed by the prompt's own
    conventions."""
    text = Path(path).read_text()
    stripped = text.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        if isinstance(data.get("keypoints"), list):     # a VerteSkel Oracle input
            return {str(k["name"]): (str(k["def"]) if k.get("def") else None) for k in data["keypoints"]}
        return {str(n): (str(d) if d else None) for n, d in data.items()}
    if stripped.startswith("["):
        out = {}
        for item in json.loads(stripped):
            if isinstance(item, dict):
                d = item.get("def") or item.get("definition")
                out[str(item["name"])] = str(d) if d else None
            else:
                out[str(item)] = None
        return out
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, d = line.partition(": ")
        out[name.strip()] = d.strip() or None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=MODELS)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "oska")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--max-part-turns", type=int, default=None)
    ap.add_argument("--npz", default=None, help="an existing reconstruction; skips the mask stage")
    ap.add_argument("--mask", default=None, help="the SAM 3 mask the npz was built from (default: beside it)")
    ap.add_argument("--keypoints", default=None,
                    help="Oracle: a file of landmark names the run must place or prune, one per line or JSON, "
                         "each optionally with its definition (`name: definition`, or see `read_given`): "
                         "joints and terminals only; numbered chain samples are dropped")
    ap.add_argument("--bbox", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="the instance's box in image pixels, skipping detection: for an image known to hold "
                         "one animal that detection leaves out")
    ap.add_argument("--description", default="",
                    help="with --bbox, what detection said tells the instance from anything else in that box")
    ap.add_argument("--name", default=None,
                    help="the run directory's name under OUT/MODEL/ (default: the image's stem); "
                         "`run_batch` gives repeats their own, since a run replaces its directory")
    ap.add_argument("--no-flex", action="store_true",
                    help="turn off OpenAI's flex service tier, which is on by default for openai/ models: "
                         "half price for the same model and output, slower under load")
    ap.add_argument("--no-3d", action="store_true",
                    help="w/o 3D: the full system without auxiliary 3D reasoning -- no mask stage, "
                         "reconstruction, orthographic views, body frame, cross-view rays or symmetry "
                         "reflection -- on the prompts "
                         f"{' and '.join(NO_3D_SPECS)}; needs no GPU")
    ap.add_argument("--single-prompt", action="store_true",
                    help="the single-prompt variant: OSKA's w/o 3D instructions consolidated into one prompt "
                         "answered in one call (prompts/single_prompt.yaml), no detection stage, no loop; "
                         "implies --no-3d")
    args = ap.parse_args()
    args.no_3d = args.no_3d or args.single_prompt
    if args.no_3d and (args.npz or args.mask):
        ap.error("--no-3d builds no reconstruction; --npz and --mask do not apply")
    if args.npz is None and not args.no_3d:
        # Before anything is spent or replaced: SAM 3D Objects needs a card with room, and a run
        # that found none only after its plan and mask turns would already have paid for them.
        from .pipeline import RECON_NEED_MB, StageError, pinned_cards, wait_for_gpu
        try:
            wait_for_gpu(RECON_NEED_MB, cards=pinned_cards())
        except StageError as exc:
            print(f"RUN NOT STARTED: {exc}")
            return 4

    image = Path(args.image)
    tag = re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
    run_dir = args.out / tag / (args.name or image.stem)
    if run_dir.exists():
        # One run per model and image, replaced each time. Renders are regenerable, so
        # nothing here is the only copy.
        superseded = sorted(p.name for p in run_dir.iterdir())
        for old in sorted(run_dir.rglob("*"), reverse=True):
            old.unlink() if old.is_file() else old.rmdir()
        print(f"replacing the previous run in {run_dir}/ ({', '.join(superseded)})")
    run_dir.mkdir(parents=True, exist_ok=True)
    tier = service_tier(args.model, args.no_flex)
    if args.single_prompt:
        # the whole skeleton from one call, reasoning included in the output allowance
        backend = Backend(args.model, service_tier=tier, max_tokens=SINGLE_MAX_TOKENS, timeout=SINGLE_TIMEOUT_S)
        specs = (single_prompt.SPEC,)
        tools = loop_spec = single_prompt.load_spec()
        arm = {"ablation": ["no-3d", "single-prompt"], "max_tokens": SINGLE_MAX_TOKENS}
    else:
        backend = Backend(args.model, service_tier=tier)
        specs = NO_3D_SPECS if args.no_3d else SPECS
        tools, loop_spec = load_tool_spec(PROMPTS / specs[1]), load_loop_spec(PROMPTS / specs[0])
        arm = {"ablation": ["no-3d"]} if args.no_3d else {}
    with TrajectoryLog(run_dir / "trajectory.jsonl", model=args.model, image=str(image),
                       tool_spec=tools["id"], loop_spec=loop_spec["id"],
                       service_tier=backend.service_tier or "default",
                       **spec_fingerprint(specs if args.single_prompt else specs + (DETECT_SPEC,)), **arm) as log:
        given = read_given(args.keypoints) if args.keypoints else None
        if given is not None:
            print(f"given keypoint names: {', '.join(given) or '(none)'}"
                  + (f"; {sum(1 for d in given.values() if d)} with a definition" if any(given.values()) else ""))
        if args.single_prompt:
            if args.bbox:
                print("--bbox ignored: the single prompt has no detection stage; the answer carries the subject's box")
            instance, state = single_prompt.run(backend, image, log=log, spec=loop_spec, given=given)
            budget = None
        elif args.bbox:
            from .detect import Instance
            instances = [Instance(f"{image.stem}#0", tuple(args.bbox), args.description)]
            log.append("model_turn", stage="detect_given", instances=[i.as_dict() for i in instances],
                       usage={}, text="", tool_calls=[])
        else:
            instances = detect_instances(backend, image, log=log)
        if not args.single_prompt:
            if not instances:
                print("no instances detected")
                return 1
            instance = instances[0]
            print(f"{len(instances)} instance(s); working {instance.instance_id} "
                  f"bbox={tuple(round(v) for v in instance.bbox)}")

            budget = Budget(args.budget)
            state = run_instance(backend, image, instance, run_dir, log=log, budget=budget,
                                 spec=loop_spec, tools=tools, max_part_turns=args.max_part_turns,
                                 npz=args.npz, mask=args.mask, given=given, no_3d=args.no_3d)

        print(f"\nplan: {len(state)} keypoints in {len(state.parts)} parts")
        for name, ids in state.parts.items():
            print(f"  {name:16} " + ", ".join(state[i].name for i in ids))
        print(f"\n{state_text(state)}")

        record = instance_record(instance, state, stance=state.stance, rationale=state.rationale)
        checks = formal_checks(record, state.image_size)
        print("\nformal checks: " + "  ".join(
            f"{k}={'ok' if v else 'FAIL'}" for k, v in checks.items()))
        if budget is not None:
            print(f"budget: {budget.spent:,} / {budget.limit:,} uncached prompt tokens "
                  f"({budget.resent:,} carried in all, cache served {1 - budget.spent / max(budget.resent, 1):.0%})")

        (run_dir / "answer.json").write_text(json.dumps(run_record([record]), indent=2))
        (run_dir / "instance.json").write_text(json.dumps(instance.as_dict(), indent=2))

        # A registry of its own, unlogged: this render happens after the run.
        reg = FrameRegistry.from_path(image)
        view = zoom(reg, crop(reg, "f0", instance.bbox).frame_id, 1100)
        render_report(state, overlay_state(state, reg, view.frame_id)).save(
            run_dir / "render.jpg", quality=92)
        print(f"\nrun -> {run_dir}/  (trajectory.jsonl, answer.json, render.jpg, renders/)")
    if getattr(state, "aborted", None):
        print(f"\nRUN ABORTED: {state.aborted}; exiting non-zero")
        return 3
    if not checks.get("something_placed"):
        print("\nNOTHING WAS PLACED -- see the checks above; exiting non-zero")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
