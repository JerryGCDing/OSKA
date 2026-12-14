"""Run OSKA over many images, a chunk of them at a time.

    python -m oska.run_batch SOURCES... --out runs/oska \\
        --chunk 4 [--repeats 2] [--model openai/gpt-6-astra] [--max-usd 30] [--yes]

**Makes real API calls**, one `run_instance` process per sample, each running SAM 3 and SAM 3D
Objects on a GPU unless the sample names a cached mesh or `--no-3d` is set. Without `--yes` it
prints the samples, those skipped as done, and an estimate of the cost, and launches nothing. A
batch of any size outlives a session: launch it in tmux.

SOURCES are image files, globs, directories (their .jpg, .jpeg and .png), or manifests: a
`.txt` with one image per line, or a `.jsonl` with one object per line holding `image` and any
of `npz`, `mask`, `keypoints` (an Oracle landmark list, `run_instance --keypoints`),
`bbox` (the instance's box, skipping detection) and `name`.

Up to `--chunk` samples run at once; the next starts as soon as one finishes, and launches are
spaced `--stagger` seconds apart. Each slot is pinned to one GPU (`--gpus`, default every card
nvidia-smi lists, or the cards `CUDA_VISIBLE_DEVICES` already names), slot k to the k-th card
modulo their number. Both GPU stages, SAM 3 and SAM 3D Objects, claim their card under a lock
held from reading its free memory until the stage holds its own (`pipeline.claim_card`), so a
chunk larger than the card count shares cards and queues for them without overfilling one. At most
`--api-slots` model calls are in flight across the node at once (`locks.api_slot`, default 64,
0 for no cap): a sample waits for a slot instead of meeting rate limits. A run has one call in
flight at a time, so slots at or above the chunk never queue. `--repeats N` runs each image N
times under the names STEM, STEM.r2 ... A sample whose run directory already holds an
`answer.json` and a finished trajectory is skipped unless `--rerun`. `--max-usd` stops new
launches once the finished samples' cost plus the estimate for those running reaches it.

Writes OUT/_batch/<stamp>/: one log per sample, `manifest.jsonl` (a line as each sample starts
and as it ends, with its exit code, minutes, turns and cost) and `summary.json`. Costs are at
the rates in `models.py`, halved under flex; for an unpriced model the tokens are recorded and
the cost is left out.
"""

import argparse
import glob as globmod
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path

from .models import usd_of

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXT = (".jpg", ".jpeg", ".png")
DEFAULT_MODEL = "openai/gpt-6-astra"
#: The planning estimate per sample, in USD (`--est-usd`).
EST_USD = 3.0


@dataclass
class Sample:
    image: str
    name: str
    npz: str = None
    mask: str = None
    keypoints: str = None
    bbox: list = None
    description: str = None


# ------------------------------------------------------------------------------ the samples

def _images_in(source):
    p = Path(source)
    if p.is_dir():
        return sorted(str(q) for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT)
    if any(ch in source for ch in "*?["):
        return sorted(q for q in globmod.glob(source) if Path(q).suffix.lower() in IMAGE_EXT)
    return [source]


def collect_samples(sources, repeats=1):
    """Every sample the sources name, in order, each once by name; repeats as STEM.rK."""
    base = []
    for source in sources:
        p = Path(source)
        if p.suffix == ".jsonl":
            for line in p.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    base.append(Sample(image=row["image"], name=row.get("name") or Path(row["image"]).stem,
                                       npz=row.get("npz"), mask=row.get("mask"), keypoints=row.get("keypoints"),
                                       bbox=row.get("bbox"), description=row.get("description")))
        elif p.suffix == ".txt":
            for line in p.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    base.extend(Sample(image=i, name=Path(i).stem) for i in _images_in(line))
        else:
            base.extend(Sample(image=i, name=Path(i).stem) for i in _images_in(source))
    out, seen = [], {}
    for s in base:
        for k in range(1, max(1, repeats) + 1):
            name = s.name if k == 1 else f"{s.name}.r{k}"
            if name in seen:
                # the same image named twice is one sample; two images under one name would
                # share a run directory, and a run replaces its directory
                if os.path.abspath(seen[name]) != os.path.abspath(s.image):
                    raise ValueError(f"two images would share the run name {name!r}: {seen[name]} and "
                                     f"{s.image}; give one a `name` in a .jsonl manifest")
                continue
            seen[name] = s.image
            out.append(Sample(**{**asdict(s), "name": name}))
    return out


def model_tag(model):
    """The directory `run_instance` files a model's runs under."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def run_dir(out, model, name):
    return Path(out) / model_tag(model) / name


def is_complete(path):
    """A finished run: its answer written and its trajectory ending in `run_end`."""
    path = Path(path)
    traj = path / "trajectory.jsonl"
    if not (path / "answer.json").exists() or not traj.exists():
        return False
    last = None
    with open(traj) as f:
        for line in f:
            if line.strip():
                last = line
    try:
        return last is not None and json.loads(last).get("event") == "run_end"
    except ValueError:
        return False


def run_cost(traj_path):
    """`(turns, usd or None, usage)` from a trajectory's header and `run_end`; usd at the
    model's rates (`models.usd_of`), halved under flex, and None for an unpriced model or an
    unfinished run."""
    header, end = None, None
    try:
        with open(traj_path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if header is None:
                    header = row
                if row.get("event") == "run_end":
                    end = row
    except (OSError, ValueError):
        return None, None, None
    if end is None:
        return None, None, None
    usage = end.get("usage") or {}
    usd = usd_of(str(header.get("model", "")), usage, header.get("service_tier")) if header else None
    return end.get("turns"), usd, usage


# ------------------------------------------------------------------------------ launching

def command(sample, args):
    cmd = [sys.executable, "-u", "-m", "oska.run_instance", sample.image,
           "--model", args.model, "--out", str(args.out), "--name", sample.name]
    for flag, value in (("--npz", sample.npz), ("--mask", sample.mask), ("--keypoints", sample.keypoints)):
        if value:
            cmd += [flag, value]
    if sample.bbox:
        cmd += ["--bbox", *(str(v) for v in sample.bbox)]
    if sample.description:
        cmd += ["--description", sample.description]
    if args.budget is not None:
        cmd += ["--budget", str(args.budget)]
    if args.max_part_turns is not None:
        cmd += ["--max-part-turns", str(args.max_part_turns)]
    if args.no_flex:
        cmd.append("--no-flex")
    if args.no_3d:
        cmd.append("--no-3d")
    if args.single_prompt:
        cmd.append("--single-prompt")
    return cmd


def gpu_pool(spec, env=None):
    """The physical cards the slots are pinned to: `--gpus` as given, else the cards an
    inherited `CUDA_VISIBLE_DEVICES` names, else every card nvidia-smi lists; empty means no
    pinning."""
    env = os.environ if env is None else env
    if spec == "none":
        # No pinning: each stage claims whichever card has room when it starts
        # (`pipeline.claim_card`, under the card locks) -- the better choice on a shared node
        # where other jobs leave only some cards with room.
        return []
    if spec and spec != "auto":
        return [int(v) for v in spec.split(",") if v.strip() != ""]
    inherited = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if inherited:
        return [int(v) for v in inherited.split(",") if v.strip().isdigit()]
    from .pipeline import _gpus
    return [i for i, _ in _gpus()]


def slot_env(slot, cards, env=None, api_slots=None, gpu_wait_min=None):
    env = dict(os.environ if env is None else env)
    if gpu_wait_min is not None:
        env["AGENT_GPU_WAIT_S"] = str(int(gpu_wait_min * 60))
    if cards:
        env["CUDA_VISIBLE_DEVICES"] = str(cards[slot % len(cards)])
    if api_slots is not None:
        env["AGENT_API_SLOTS"] = str(api_slots)
    return env


def schedule(samples, chunk, launch, on_start=None, on_done=None, stop=None, stagger=0.0,
             poll=1.0, clock=time.time, sleep=time.sleep):
    """Run `samples` through `launch(sample, slot) -> process` with at most `chunk` alive,
    starting the next as soon as a slot frees, launches at least `stagger` s apart, until
    `stop()` says to launch no more. Returns `(results, unlaunched)`, results being
    `(sample, returncode, seconds)` in finishing order."""
    pending, running, results = deque(samples), {}, []
    free = list(range(max(1, chunk)))
    last_launch = None
    stop = stop or (lambda: False)
    while pending or running:
        while pending and free and not stop():
            if last_launch is not None and clock() - last_launch < stagger:
                break
            slot = free.pop(0)
            sample = pending.popleft()
            proc = launch(sample, slot)
            running[slot] = (sample, proc, clock())
            last_launch = clock()
            if on_start:
                on_start(sample, slot, len(running))
        for slot, (sample, proc, t0) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                del running[slot]
                free.append(slot)
                free.sort()
                results.append((sample, rc, clock() - t0))
                if on_done:
                    on_done(sample, rc, clock() - t0)
        if stop() and not running:
            break
        if pending or running:
            sleep(poll)
    return results, list(pending)


# ------------------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sources", nargs="+", help="images, globs, directories, or .txt / .jsonl manifests")
    ap.add_argument("--out", type=Path, required=True, help="e.g. runs/oska")
    ap.add_argument("--chunk", type=int, default=2, help="samples running at once (default 2)")
    ap.add_argument("--repeats", type=int, default=1, help="runs per image, named STEM, STEM.r2 ...")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gpus", default="auto",
                    help="cards to pin slots to, e.g. 0,1,2,3; `auto` (default, every card); `none` to pin none")
    ap.add_argument("--stagger", type=float, default=20.0, help="seconds between launches (default 20)")
    ap.add_argument("--gpu-wait-min", type=float, default=None,
                    help="how long a sample waits for a card with room before failing (default the pipeline's 45)")
    ap.add_argument("--api-slots", type=int, default=64,
                    help="model calls in flight across the node at once (default 64; 0 for no cap)")
    ap.add_argument("--max-usd", type=float, default=None, help="stop launching once this is reached")
    ap.add_argument("--est-usd", type=float, default=EST_USD, help=f"estimate per sample (default {EST_USD})")
    ap.add_argument("--rerun", action="store_true", help="run samples whose run is already complete")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--max-part-turns", type=int, default=None)
    ap.add_argument("--no-flex", action="store_true")
    ap.add_argument("--no-3d", action="store_true",
                    help="w/o 3D (`run_instance --no-3d`): no mask, reconstruction or orthographic views")
    ap.add_argument("--single-prompt", action="store_true",
                    help="the single-prompt variant (`run_instance --single-prompt`): one call per image, no loop")
    ap.add_argument("--yes", action="store_true",
                    help="launch; without it only the samples and cost estimate are printed")
    args = ap.parse_args(argv)

    try:
        samples = collect_samples(args.sources, args.repeats)
    except ValueError as exc:
        print(exc)
        return 2
    missing = [s.image for s in samples if not Path(s.image).exists()]
    if missing:
        print(f"no such image: {', '.join(missing[:5])}" + (" ..." if len(missing) > 5 else ""))
        return 2
    args.no_3d = args.no_3d or args.single_prompt
    if args.no_3d and any(s.npz or s.mask for s in samples):
        print("--no-3d builds no reconstruction, and the manifest names an npz or a mask")
        return 2
    todo =[s for s in samples if args.rerun or not is_complete(run_dir(args.out, args.model, s.name))]
    done = len(samples) - len(todo)
    cards = gpu_pool(args.gpus)
    print(f"{len(samples)} sample(s), {done} already complete and skipped, {len(todo)} to run, "
          f"{args.chunk} at a time on {('cards ' + ','.join(map(str, cards))) if cards else 'no pinned card'}, "
          f"{args.api_slots or 'unlimited'} model call(s) in flight at most; "
          f"model {args.model}, out {args.out}")
    print(f"estimate: about ${args.est_usd * len(todo):.2f} at ${args.est_usd:.2f} a sample"
          + (f"; launches stop at ${args.max_usd:.2f}" if args.max_usd is not None else ""))
    for s in todo[:20]:
        print(f"  {s.name:40s} {s.image}" + (f"  npz={s.npz}" if s.npz else "") + (f"  keypoints={s.keypoints}" if s.keypoints else ""))
    if len(todo) > 20:
        print(f"  ... and {len(todo) - 20} more")
    if not args.yes:
        print("plan only: nothing launched (add --yes to launch; every sample makes real API calls)")
        return 0
    if not todo:
        return 0

    batch = Path(args.out) / "_batch" / time.strftime("%Y%m%d-%H%M%S")
    batch.mkdir(parents=True, exist_ok=True)
    manifest = open(batch / "manifest.jsonl", "a")
    spent = {"usd": 0.0, "unpriced": 0}
    running = {"n": 0}
    procs = {}

    def note(**row):
        manifest.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
        manifest.flush()

    def launch(sample, slot):
        log = open(batch / f"{sample.name}.log", "w")
        env = slot_env(slot, cards, api_slots=args.api_slots, gpu_wait_min=args.gpu_wait_min)
        proc = subprocess.Popen(command(sample, args), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        procs[sample.name] = proc
        note(event="start", name=sample.name, image=sample.image, slot=slot,
             gpu=env.get("CUDA_VISIBLE_DEVICES"), cmd=command(sample, args))
        return proc

    def on_start(sample, slot, n):
        running["n"] = n
        print(f"[{time.strftime('%H:%M:%S')}] start {sample.name} (slot {slot}, {n} running)", flush=True)

    def on_done(sample, rc, seconds):
        running["n"] -= 1
        procs.pop(sample.name, None)
        turns, usd, usage = run_cost(run_dir(args.out, args.model, sample.name) / "trajectory.jsonl")
        if usd is None:
            spent["unpriced"] += 1
        else:
            spent["usd"] += usd
        note(event="end", name=sample.name, returncode=rc, minutes=round(seconds / 60, 1), turns=turns,
             usd=None if usd is None else round(usd, 2), usage=usage)
        print(f"[{time.strftime('%H:%M:%S')}] end   {sample.name}: exit {rc}, {seconds / 60:.1f} min"
              + (f", {turns} turns" if turns else "") + (f", ${usd:.2f}" if usd is not None else "")
              + f"; spent ${spent['usd']:.2f} so far", flush=True)

    def stop():
        return args.max_usd is not None and spent["usd"] + args.est_usd * running["n"] >= args.max_usd

    print(f"batch -> {batch}", flush=True)
    try:
        results, unlaunched = schedule(todo, args.chunk, launch, on_start, on_done, stop, stagger=args.stagger,
                                       poll=5.0)
    except KeyboardInterrupt:
        # Each sample runs in its own session with its Blender and SAM children: end the group.
        for name, proc in procs.items():
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            note(event="killed", name=name)
        print("interrupted: running samples were sent SIGTERM", flush=True)
        manifest.close()
        return 130
    failed = [(s.name, rc) for s, rc, _ in results if rc != 0]
    summary = {"samples": len(samples), "skipped_complete": done, "launched": len(results),
               "unlaunched": [s.name for s in unlaunched], "failed": failed,
               "usd": round(spent["usd"], 2), "unpriced": spent["unpriced"], "out": str(args.out),
               "model": args.model, "chunk": args.chunk, "cards": cards, "api_slots": args.api_slots}
    (batch / "summary.json").write_text(json.dumps(summary, indent=2))
    manifest.close()
    print(f"\n{len(results)} run, {len(failed)} failed" + (f" ({failed})" if failed else "")
          + (f", {len(unlaunched)} not launched (the cost cap)" if unlaunched else "")
          + f"; about ${spent['usd']:.2f}" + (f", {spent['unpriced']} unpriced" if spent["unpriced"] else "")
          + f" -> {batch}/summary.json")
    return 0 if not failed and not unlaunched else 1


if __name__ == "__main__":
    raise SystemExit(main())
