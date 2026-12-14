"""The curve skeleton of a reconstruction: branches with stations, radii and curvature.

No bpy. Runs in the agent's environment, once per reconstruction, and caches the result beside
the npz (`<stem>.skeleton.json`); the session never computes it and the model never sees it.
What it is for: the trunk direction the body frame checks its length axis against
(`body.from_reconstruction`), and the filled voxel solid that stands in for an outer surface
that is a skin (`closed_surface`, `enclosed_share`).

Method: voxel thinning of the filled outer surface, then a topology cleanup -- the largest
connected component, spurs shorter than SPUR of the extent pruned to a fixpoint, junction nodes
within JUNCTION_MERGE of one another merged into one junction -- then each branch resampled by
arc length.

A **branch** runs between two key nodes (junctions or endpoints). Its `station` is arc-length
fraction, 0 at the end nearer the trunk -- the branch with the largest radius-weighted length
-- and 1 at the far end. `radius` per point is the local half-thickness, from the distance
transform; `curvature` is the turning angle per unit length of the resampled polyline, in
1/extent.
"""

import json
import os

import networkx as nx
import numpy as np
import trimesh
from scipy.spatial import cKDTree

SPUR = 0.08              # of the extent
JUNCTION_MERGE = 0.06    # of the extent: two junctions this close, or joined by a connector this short, are one
RESAMPLE = 0.015         # of the extent, spacing of the resampled branch polylines


# ------------------------------------------------------------------------------- computing

def outer_surface(recon):
    """The reconstruction's outer surface: the component with the largest volume, as the
    session takes it (`blender_session.py`)."""
    full = trimesh.Trimesh(recon.world, recon.F, process=False)
    return max(full.split(only_watertight=False), key=lambda p: p.volume)


PITCH = 0.010            # of the extent: the voxel grid for thinning and the distance transform
#: Voxels a sound fill leaves, as a multiple of the shell's own. See `_solid`.
FILLED = 1.15
#: Below this `enclosed_share` the outer surface is a skin and the scene measures against
#: `closed_surface` instead. SAM 3D's outer surface can be watertight yet two closely spaced
#: walls around an empty cavity, and the body's interior then reads as outside it.
ENCLOSED_MIN = 0.9
ENCLOSED_SAMPLES = 300


def compute(recon, spur=SPUR, merge=JUNCTION_MERGE, resample=RESAMPLE):
    """Skeletonize `recon` (a frame.Reconstruction). Returns the JSON-able record.

    Thinning (Lee et al. 1994) of the filled voxel solid, radii from the distance transform:
    the medial axis by construction, its radii exact half-thicknesses.
    """
    ext = recon.extent
    outer = outer_surface(recon)
    if not (outer.is_watertight and outer.is_winding_consistent):
        raise ValueError("outer surface is not watertight; no skeleton")
    V, R, edges = _thinning(outer, ext)
    fill = _thinning.last_fill
    g = nx.Graph()
    g.add_nodes_from(range(len(V)))
    g.add_edges_from(edges)
    g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
    # Topology cleanup to a fixpoint: spurs shorter than `spur` go, junctions closer than
    # `merge` (straight-line, or along a connector branch) become one, and a merge can expose
    # a new spur, so the two alternate until neither changes anything.
    for _ in range(10):
        changed = _prune_spurs(g, V, spur * ext)
        changed |= _merge_junctions(g, V, merge * ext)
        if not changed:
            break
    key, chains = _branches(g)
    branches = []
    for chain in chains:
        pts, rad = V[chain], R[chain]
        P, Rr = _resample(pts, rad, resample * ext)
        branches.append({"nodes": [int(chain[0]), int(chain[-1])], "points": P, "radius": Rr})
    # the trunk: the branch with the largest radius-weighted length
    def weight(b):
        seg = np.linalg.norm(np.diff(b["points"], axis=0), axis=1)
        return float((seg * ((b["radius"][1:] + b["radius"][:-1]) / 2) ** 2).sum())
    trunk = int(np.argmax([weight(b) for b in branches])) if branches else None
    # orient every branch so station 0 is the end nearer the trunk
    deg = dict(g.degree())
    if trunk is not None:
        tpts = branches[trunk]["points"]
        for i, b in enumerate(branches):
            if i == trunk:
                continue
            d0 = np.linalg.norm(tpts - b["points"][0], axis=1).min()
            d1 = np.linalg.norm(tpts - b["points"][-1], axis=1).min()
            if d1 < d0:
                b["points"], b["radius"] = b["points"][::-1], b["radius"][::-1]
                b["nodes"] = b["nodes"][::-1]
    out = {"extent": float(ext), "trunk": trunk, "spur": spur, "merge": merge, "resample": resample,
           "fill": fill, "branches": [], "junctions": [], "endpoints": []}
    for i, b in enumerate(branches):
        P = b["points"]; seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(arc[-1]) if arc[-1] > 0 else 1e-9
        curv = _curvature(P, ext)
        out["branches"].append({
            "id": i, "nodes": b["nodes"], "length": length,
            "points": np.round(P, 5).tolist(), "radius": np.round(b["radius"], 5).tolist(),
            "station": np.round(arc / length, 4).tolist(),
            "curvature": np.round(curv, 3).tolist(),
            "kinds": [("junction" if deg.get(n, 0) >= 3 else "endpoint") for n in b["nodes"]],
        })
    for n in key:
        rec = {"node": int(n), "world": np.round(V[n], 5).tolist(), "radius": float(R[n]),
               "branches": [b["id"] for b in out["branches"] if n in b["nodes"]]}
        (out["junctions"] if deg[n] >= 3 else out["endpoints"]).append(rec)
    return out


def _thinning(outer, ext, pitch=PITCH):
    """Voxel thinning of the filled solid; radius per node from the distance transform."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    vox = outer.voxelized(pitch * ext)
    solid, how = _solid(vox)
    _thinning.last_fill = how
    edt = ndimage.distance_transform_edt(solid) * pitch * ext
    skel = skeletonize(solid)
    idx = np.argwhere(skel)
    V = vox.indices_to_points(idx)
    R = edt[tuple(idx.T)]
    tree = cKDTree(idx)
    edges = [list(p) for p in tree.query_pairs(r=np.sqrt(3) + 1e-6)]
    return np.asarray(V, float), np.asarray(R, float), edges


def _solid(vox):
    """The filled voxel solid: a plain hole fill, and, when that leaks, a fill of the shell
    closed by one voxel of dilation, eroded back afterwards.

    `binary_fill_holes` needs a gap-free shell: one missing voxel at the pitch connects the
    interior to the outside and nothing fills. Closing the shell first repairs that -- and
    merges structures a voxel apart, such as two paws side by side, into one looped branch. So
    the plain fill is tried first and the closed fill only when the plain one produced no
    interior.

    `FILLED` is what counts as filled. A leaking shell is a sharp signal, not a gradual one:
    the flood reaches the interior from outside, so nothing is marked and the ratio is 1.00.
    A body's own thickness sets how far above 1 a sound fill lands: a thin body, whose shell is
    most of its voxels, lands low."""
    from scipy import ndimage
    shell = vox.matrix
    solid = ndimage.binary_fill_holes(shell)
    if solid.sum() >= FILLED * shell.sum():
        return solid, "plain"
    closed = ndimage.binary_dilation(shell, iterations=1)
    solid = ndimage.binary_erosion(ndimage.binary_fill_holes(closed), iterations=1) | shell
    if solid.sum() >= FILLED * shell.sum():
        return solid, "closed"
    # The third rung, for a shell that is open, not gapped: a thin skin over the visible
    # surface with the underside never seen and left open can be edge-watertight and enclose
    # almost nothing, so the flood walks in through the opening at every pitch and no closing
    # seals it. A ray-parity vote does not need the shell closed everywhere: only the rays
    # through the opening are wrong, and they lose the vote.
    solid = _parity_fill(shell)
    if solid.sum() < FILLED * shell.sum():
        raise ValueError("the voxel solid did not fill: the outer surface's shell is open, and "
                         "even a ray-parity vote over the six axis directions finds no interior")
    # The vote's solid is ragged at the opening's rim and pocketed where votes tied, and
    # thinning turns every pocket into a spur. Enclosed pockets are filled and the solid
    # closed by two voxels.
    # A closing this wide would merge limbs on a standing animal, which is why it is done
    # only on this rung, where the body is a closed skin nothing else could fill.
    solid = ndimage.binary_closing(ndimage.binary_fill_holes(solid), iterations=2) | shell
    return solid, "parity"


def solid_voxels(recon, pitch=PITCH, outer=None):
    """`(outer surface, voxel grid, filled solid, fill rung)`: the voxel solid `_solid` fills
    from the outer surface at the pitch, the one the skeleton is thinned from."""
    if outer is None:
        outer = outer_surface(recon)
    vox = outer.voxelized(pitch * recon.extent)
    solid, how = _solid(vox)
    return outer, vox, solid, how


def enclosed_share(outer, vox, solid, n=ENCLOSED_SAMPLES):
    """The share of the voxel solid's interior (eroded by one voxel) that the surface's own
    inside test -- the nearest face's normal, as `Scene.signed_distance` asks it -- counts as
    inside. About 1 for a surface that encloses the body; low for a skin that encloses only its
    own thickness, open or closed (see `ENCLOSED_MIN`)."""
    from scipy import ndimage
    idx = np.argwhere(ndimage.binary_erosion(solid, iterations=1))
    if not len(idx):
        return 1.0
    rng = np.random.default_rng(0)
    pts = vox.indices_to_points(idx[rng.choice(len(idx), size=min(n, len(idx)), replace=False)])
    closest, _, tri = trimesh.proximity.ProximityQuery(outer).on_surface(pts)
    return float((((closest - pts) * outer.face_normals[tri]).sum(1) > 0).mean())


def closed_surface(recon, pitch=PITCH, voxels=None):
    """A closed mesh of the filled voxel solid, by marching cubes, for a reconstruction whose
    outer surface is a skin -- open (`fill == "parity"`) or closed over its own thickness
    (`"shell"`, see `ENCLOSED_MIN`): what the scene asks about inside and outside, chords and
    segments should be asked of the solid the skeleton came from, since the skin itself
    encloses only its own thickness and every point in the body reads as outside it. Coarse
    at the pitch, a hundredth of the extent. `voxels` is a
    `solid_voxels` result already computed."""
    from skimage import measure
    _, vox, solid, how = voxels or solid_voxels(recon, pitch)
    padded = np.pad(solid, 1)
    verts, faces, _, _ = measure.marching_cubes(padded.astype(np.uint8), level=0.5)
    verts = vox.indices_to_points(verts - 1.0)
    mesh = trimesh.Trimesh(verts, faces, process=True)
    mesh.fix_normals()
    return mesh, how


def _parity_fill(shell, votes=4):
    """Inside by ray parity, voted over the six axis directions: a voxel off the shell is
    inside when, for at least `votes` of the six directions, the ray from it out of the grid
    crosses the shell an odd number of times, a run of consecutive shell voxels counting as
    one crossing. A closed shell agrees in all six; a shell open on one side is wrong only in
    the direction through the opening; a grazing ray is wrong in one direction and outvoted.
    Numpy over the grid, milliseconds."""
    inside = np.zeros(shell.shape, np.int8)
    for axis in range(3):
        for flip in (False, True):
            s = np.flip(shell, axis) if flip else shell
            prev = np.roll(s, 1, axis=axis)
            first = [slice(None)] * 3
            first[axis] = 0
            prev[tuple(first)] = False
            starts = s & ~prev                       # the first voxel of each shell run
            crossings = np.cumsum(starts, axis=axis)  # runs entered at or before this voxel
            odd = (crossings % 2 == 1) & ~s
            inside += np.flip(odd, axis) if flip else odd
    return shell | (inside >= votes)


def _prune_spurs(g, V, min_len):
    """Remove terminal chains shorter than `min_len` (world length) that end at a junction,
    to a fixpoint. Returns whether anything was removed."""
    removed_any = False
    while True:
        drop = []
        for n in [n for n in g.nodes if g.degree(n) == 1]:
            chain, prev, cur, length = [n], None, n, 0.0
            while True:
                nxt = [m for m in g.neighbors(cur) if m != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                length += float(np.linalg.norm(V[prev] - V[cur]))
                chain.append(cur)
                if g.degree(cur) != 2:
                    break
            # A one-edge terminal chain is a single step, not a curve, whatever its length, so it
            # goes with the short ones.
            if g.degree(chain[-1]) >= 3 and (length < min_len or len(chain) <= 2):
                drop.extend(chain[:-1])
        if not drop:
            return removed_any
        g.remove_nodes_from(set(drop))
        removed_any = True


def _merge_junctions(g, V, tol):
    """Junctions closer than `tol` -- straight-line, or joined by a connector chain shorter
    than `tol` -- become one node. Returns whether anything changed."""
    changed = False
    while True:
        junc = [n for n in g.nodes if g.degree(n) >= 3]
        pair = None
        # connector chains between two junctions shorter than tol
        key = {n for n in g.nodes if g.degree(n) != 2}
        for a in junc:
            for nb in g.neighbors(a):
                chain, prev, cur, length = [a], a, nb, float(np.linalg.norm(V[a] - V[nb]))
                while cur not in key:
                    nxt = [m for m in g.neighbors(cur) if m != prev]
                    if not nxt:
                        break
                    prev, cur = cur, nxt[0]
                    length += float(np.linalg.norm(V[prev] - V[cur]))
                    chain.append(cur)
                chain.append(cur)
                if cur in junc and cur != a and length < tol:
                    pair = (a, cur, chain[1:-1])
                    break
            if pair:
                break
        if pair is None:
            for i, a in enumerate(junc):
                for b in junc[i + 1:]:
                    if np.linalg.norm(V[a] - V[b]) < tol:
                        pair = (a, b, [])
                        break
                if pair:
                    break
        if pair is None:
            return changed
        a, b, between = pair
        keep, gone = (a, b) if g.degree(a) >= g.degree(b) else (b, a)
        for m in list(g.neighbors(gone)):
            if m != keep and m not in between:
                g.add_edge(keep, m)
        g.remove_nodes_from([gone] + [n for n in between if n in g])
        changed = True


def _branches(g):
    """Chains between key nodes (degree != 2), each including both end nodes."""
    key = {n for n in g.nodes if g.degree(n) != 2}
    seen, out = set(), []
    for k in sorted(key):
        for nb in g.neighbors(k):
            if (k, nb) in seen:
                continue
            chain, prev, cur = [k], k, nb
            seen.add((k, nb)); seen.add((nb, k))
            while cur not in key:
                chain.append(cur)
                nxt = [n for n in g.neighbors(cur) if n != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                seen.add((prev, cur)); seen.add((cur, prev))
            chain.append(cur)
            out.append(chain)
    return sorted(key), out


def _resample(pts, rad, spacing):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if arc[-1] < spacing:
        return pts.copy(), rad.copy()
    t = np.linspace(0, arc[-1], max(3, int(arc[-1] / spacing) + 1))
    P = np.stack([np.interp(t, arc, pts[:, k]) for k in range(3)], axis=1)
    Rr = np.interp(t, arc, rad)
    # light smoothing of the interior, radius 1 sample, so the voxel grid's steps do not read as bends
    if len(P) > 4:
        Q = P.copy()
        Q[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
        P = Q
    return P, Rr


def _curvature(P, ext):
    """Turning angle per unit length at each interior sample, in 1/extent; 0 at the ends."""
    n = len(P)
    c = np.zeros(n)
    if n < 3:
        return c
    a = P[1:-1] - P[:-2]; b = P[2:] - P[1:-1]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = np.clip((a * b).sum(1) / np.maximum(na * nb, 1e-12), -1, 1)
    ang = np.arccos(cos)
    c[1:-1] = ang / np.maximum((na + nb) / 2, 1e-12) * ext
    return c


# --------------------------------------------------------------------------------- reading

class Skeleton:
    """The cached record, with the queries the harness makes of it."""

    def __init__(self, record):
        self.rec = record
        self.trunk = record["trunk"]
        self.branches = record["branches"]

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.rec, f)

    def trunk_direction(self):
        """Unit vector along the trunk branch, first point to last (sign arbitrary)."""
        P = np.asarray(self.branches[self.trunk]["points"])
        v = P[-1] - P[0]
        return v / np.linalg.norm(v)

    def summary(self):
        fill = self.rec.get("fill")
        return (f"{len(self.branches)} branches, {len(self.rec['junctions'])} junctions, "
                f"{len(self.rec['endpoints'])} endpoints; trunk is branch {self.trunk}"
                + (f"; the shell was open and its solid was filled by a ray-parity vote" if fill == "parity" else ""))


def cached_path(npz_path):
    return os.path.splitext(npz_path)[0] + ".skeleton.json"


def for_reconstruction(npz_path):
    """The skeleton for an npz, built and cached on first use."""
    path = cached_path(npz_path)
    if os.path.exists(path):
        return Skeleton.load(path)
    from .frame import Reconstruction
    rec = compute(Reconstruction(npz_path))
    sk = Skeleton(rec)
    sk.save(path)
    return sk
