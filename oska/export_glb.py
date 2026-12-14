"""Write the landmarks a run fixed in 3D into the reconstruction, as one GLB for any viewer.

    python -m oska.export_glb RUN_DIR [--npz NPZ]

Writes `RUN_DIR/keypoints.glb` and `RUN_DIR/keypoints.glb.json` beside it.

The mesh is the asset's outer wall as SAM 3D Objects produced it, in its own canonical frame
(`V` in the npz, unscaled, unrotated), with its vertex colors, and drawn translucent so the
landmarks inside it show through. The outer wall only: the raw mesh is a double-walled hollow
shell, and its inner wall, a coarser surface wound toward the void with loose pieces inside, is
what a translucent view exposes; the framework takes its geometry from the outer wall alone and so
does this file. A GLB has no "draw over the depth buffer", so the body is made see-through
instead (alpha 0.35, blended, double-sided). The landmarks drawn are those the model fixed in
3D itself -- a photograph pick with one orthographic-view ray beside it, met at their closest
approach -- as blue spheres, with a bone to the parent where the parent is such a landmark too.
Landmarks picked on the photograph alone are not drawn: their answer is a pixel, and the
framework's marker for them is a chord midpoint that claims no depth -- unless `--zbuffer`, which
puts every placed landmark of the chosen part on the surface the camera saw under its pixel: the
nearest hit of the camera's ray through the pixel on the mesh, the depth buffer's value there, as
a green sphere, with a bone to the parent when both are drawn that way. `--part` restricts the
file to one part, `--out` names the file. World-frame positions (`frame.Reconstruction.world`,
the frame the run placed in) are mapped back into the asset's frame exactly, and both are in the
sidecar JSON.

No model, no Blender: numpy and trimesh, from the agent's environment.
"""

import argparse
import json
import os
import struct

import numpy as np
import trimesh

from .frame import Reconstruction, T
from .state import SkeletonState
from .trajectory import TrajectoryLog

BLUE, GRAY, GREEN = (60, 140, 255, 255), (200, 200, 200, 255), (40, 200, 80, 255)
MESH_ALPHA = 0.35
MARKER_RADIUS = 0.012     # of the asset's extent


def _colored(mesh, rgba):
    mesh.visual.vertex_colors = np.tile(np.asarray(rgba, np.uint8), (len(mesh.vertices), 1))
    return mesh


def _npz_from_log(events):
    for e in events:
        v = e.get("npz")
        if isinstance(v, str) and v.endswith(".npz"):
            return v
    return None


def _translucent(glb, geom_name, alpha):
    """Give one mesh of a GLB a blended material of the given alpha, keeping its vertex colors.

    trimesh writes vertex colors as COLOR_0 with no material, and a material without them, so
    the material is added to the file: the JSON chunk gains one material and the mesh's
    primitives point at it (COLOR_0 multiplies the base color, so the colors stay)."""
    magic, version, _ = struct.unpack_from("<III", glb, 0)
    assert magic == 0x46546C67 and version == 2, "not a glTF 2 binary"
    n, kind = struct.unpack_from("<II", glb, 12)
    assert kind == 0x4E4F534A, "the first chunk is not JSON"
    j = json.loads(glb[20:20 + n])
    rest = glb[20 + n:]
    j.setdefault("materials", []).append({"pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, alpha],
                                                                  "metallicFactor": 0.0, "roughnessFactor": 1.0},
                                          "alphaMode": "BLEND", "doubleSided": True})
    mid = len(j["materials"]) - 1
    for mesh in j["meshes"]:
        if mesh.get("name") == geom_name:
            for prim in mesh["primitives"]:
                prim["material"] = mid
    data = json.dumps(j, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 4)
    out = struct.pack("<II", len(data), 0x4E4F534A) + data + rest
    return struct.pack("<III", magic, version, 12 + len(out)) + out


def _zbuffer_hit(rec, mesh_world, x, y):
    """The surface point the camera sees at pixel (x, y): the nearest intersection of the
    camera's ray through it with the mesh, in the world frame; None when the ray misses."""
    o, d = rec.ray_through_pixel(float(x), float(y))
    hits, _, _ = mesh_world.ray.intersects_location(o[None, :], d[None, :], multiple_hits=True)
    if len(hits) == 0:
        return None
    t = (hits - o) @ d
    return hits[int(np.argmin(t))]


def build(run_dir, npz_path=None, part=None, zbuffer=False, out=None):
    events = TrajectoryLog.read(os.path.join(run_dir, "trajectory.jsonl"))
    npz_path = npz_path or _npz_from_log(events)
    if not npz_path:
        raise SystemExit("no reconstruction recorded in the log; pass --npz")
    instance_id = next(e["instance_id"] for e in events if e.get("instance_id"))
    state = SkeletonState.from_log(events, instance_id)
    rec = Reconstruction(npz_path)
    to_native = lambda xyz: (np.asarray(xyz, float) @ T @ rec.R.T) / rec.s   # the exact inverse of `world`
    extent = float(np.linalg.norm(rec.V.max(0) - rec.V.min(0)))

    scene = trimesh.Scene()
    mesh = trimesh.Trimesh(rec.V, rec.F, process=False)
    mesh.visual.vertex_colors = (np.clip(rec.C, 0, 1) * 255).astype(np.uint8)
    parts = mesh.split(only_watertight=False)
    outer = max(parts, key=lambda q: q.volume)      # the outer wall: the largest signed volume
    dropped = len(mesh.faces) - len(outer.faces)
    scene.add_geometry(outer, node_name="asset", geom_name="asset")

    r = MARKER_RADIUS * extent
    joints = {p.id: p for p in state if p.placed and p.xyz is not None
              and p.picks and any(s != "photograph" for s, *_ in p.picks)
              and (part is None or state.part_of(p.id) == part)}
    legend = {"frame": "the asset's own (V in the npz); xyz_world is the run's placement frame",
              "mesh": f"translucent, alpha {MESH_ALPHA}", "blue sphere": "a joint whose depth the model fixed: a photograph pick with one ray",
              "gray": "a bone to the parent, where the parent is such a joint", "keypoints": []}
    for p in joints.values():
        xyz = to_native(p.xyz)
        label = f"{p.id} {p.name} [{'+'.join(s for s, *_ in p.picks)}; {p.status}" + (f", {p.basis}" if p.basis else "") + "]"
        sphere = _colored(trimesh.creation.icosphere(subdivisions=3, radius=r), BLUE)
        sphere.apply_translation(xyz)
        scene.add_geometry(sphere, node_name=label, geom_name=label)
        legend["keypoints"].append({"id": p.id, "name": p.name, "status": p.status, "basis": p.basis, "picks": p.picks,
                                    "parent": state.parent_of(p.id), "xyz_native": [round(float(c), 5) for c in xyz],
                                    "xyz_world": [round(float(c), 5) for c in p.xyz]})
    bones = 0
    for p in joints.values():
        q = state.parent_of(p.id)
        if q in joints:
            a, b = to_native(p.xyz), to_native(joints[q].xyz)
            if np.linalg.norm(a - b) > 1e-6:
                scene.add_geometry(_colored(trimesh.creation.cylinder(radius=0.3 * r, segment=[a, b]), GRAY),
                                   node_name=f"bone {p.id}-{q}", geom_name=f"bone {p.id}-{q}")
                bones += 1

    surface = {}
    if zbuffer:
        legend["green sphere"] = ("the surface the camera saw under the keypoint's pixel: the nearest hit of the "
                                  "camera's ray on the mesh, the depth buffer's value there")
        mesh_world = trimesh.Trimesh(rec.world, rec.F, process=False)
        for p in state:
            if not p.placed or p.x is None or (part is not None and state.part_of(p.id) != part):
                continue
            hit = _zbuffer_hit(rec, mesh_world, p.x, p.y)
            if hit is None:
                legend.setdefault("missed", []).append(f"{p.id} {p.name}: the ray through ({p.x:.0f}, {p.y:.0f}) misses the mesh")
                continue
            surface[p.id] = hit
            xyz = to_native(hit)
            label = f"{p.id} {p.name} surface [z-buffer at ({p.x:.0f}, {p.y:.0f}); {p.status}" + (f", {p.basis}" if p.basis else "") + "]"
            sphere = _colored(trimesh.creation.icosphere(subdivisions=3, radius=r), GREEN)
            sphere.apply_translation(xyz)
            scene.add_geometry(sphere, node_name=label, geom_name=label)
            back = rec.project_to_image(hit)
            legend["keypoints"].append({"id": p.id, "name": p.name, "status": p.status, "basis": p.basis, "kind": "z-buffer surface hit",
                                        "pixel": [round(float(p.x), 1), round(float(p.y), 1)],
                                        "reprojects_to": None if back is None else [round(float(back[0]), 1), round(float(back[1]), 1)],
                                        "depth_from_camera": round(float(np.linalg.norm(hit - rec.src_loc)), 5),
                                        "parent": state.parent_of(p.id), "xyz_native": [round(float(c), 5) for c in xyz],
                                        "xyz_world": [round(float(c), 5) for c in hit],
                                        "run_marker_world": None if p.xyz is None else [round(float(c), 5) for c in p.xyz],
                                        "run_marker_to_surface": None if p.xyz is None else round(float(np.linalg.norm(np.asarray(p.xyz) - hit)), 5)})
        for pid, hit in surface.items():
            q = state.parent_of(pid)
            if q in surface:
                a, b = to_native(hit), to_native(surface[q])
                if np.linalg.norm(a - b) > 1e-6:
                    scene.add_geometry(_colored(trimesh.creation.cylinder(radius=0.3 * r, segment=[a, b]), GRAY),
                                       node_name=f"surface bone {pid}-{q}", geom_name=f"surface bone {pid}-{q}")
                    bones += 1

    out = out or os.path.join(run_dir, "keypoints.glb")
    with open(out, "wb") as f:
        f.write(_translucent(scene.export(file_type="glb"), "asset", MESH_ALPHA))
    with open(out + ".json", "w") as f:
        json.dump(legend, f, indent=1)
    print(f"{out}: the asset's outer wall, {len(outer.faces):,} faces ({dropped:,} of the inner shell dropped), "
          f"translucent; {len(joints)} joints fixed in 3D, {len(surface)} on the surface under their pixel, "
          f"{bones} bones; {os.path.getsize(out) / 1e6:.1f} MB")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--npz", default=None, help="the reconstruction the run placed in (default: as recorded in the log)")
    ap.add_argument("--part", default=None, help="only this part's landmarks (e.g. axial)")
    ap.add_argument("--zbuffer", action="store_true", help="also every placed landmark at the surface under its pixel, the depth buffer's value")
    ap.add_argument("--out", default=None, help="the GLB to write (default: <run dir>/keypoints.glb)")
    a = ap.parse_args()
    build(a.run_dir, a.npz, part=a.part, zbuffer=a.zbuffer, out=a.out)


if __name__ == "__main__":
    main()
