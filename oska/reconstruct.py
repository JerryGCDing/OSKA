"""Image + instance mask -> the reconstruction `BlenderSession` loads. Runs SAM 3D Objects.

Runs under `paths.SAM3D_PYTHON`, never in the agent's environment:

    $SAM3D_PYTHON -m oska.reconstruct IMAGE --mask MASK.png --out DIR

The mask is SAM 3's binary PNG (`segment.py`); the two stages talk through that file and
nothing else. Writes `DIR/<stem>.npz`: the mesh in its native frame with
per-vertex colors, the normalized MoGe intrinsics, and the l2c pose. `frame.Reconstruction`
reads it.

Three things the upstream pipeline gets wrong for reprojection, each corrected here:

* **`with_layout_postprocess` is off in the upstream demo.** On, the object's apparent size
  and center come into line with the SAM 3 mask. The pose-refinement step is the difference
  between a render that is roughly right and one that overlays the photograph.
* **`run()` computes the intrinsics and drops them.** `compute_pointmap` returns them; `run()`
  spreads only the pose and the decoded outputs. One extra MoGe forward recovers them.
* **`to_glb` rotates the mesh z-up -> y-up for glTF**, while the pose is expressed in the
  native frame. `glb.vertices @ M.T` undoes it; the colors are per-vertex and index-aligned.
  Composing the exported GLB with the pose directly gives a plausible-looking wrong answer.

And one thing it cannot correct: the mesh is a hollow, double-walled shell.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import paths

M_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # to_glb's z-up -> y-up


def reconstruct(image_path, mask_path, out_dir, seed=42):
    repo = paths.path("SAM3D_REPO")
    # notebook/inference.py sets CUDA_HOME from CONDA_PREFIX at import time, and a subprocess
    # that names the interpreter rather than activating the env does not have it.
    os.environ.setdefault("CONDA_PREFIX", str(Path(sys.executable).parents[1]))
    sys.path.append(str(repo / "notebook"))
    from inference import Inference  # noqa: E402  (needs the path above)

    image = np.array(Image.open(image_path).convert("RGB")).astype(np.uint8)
    mask = np.array(Image.open(mask_path)) > 0
    if mask.ndim == 3:
        mask = mask[..., -1]
    if mask.shape != image.shape[:2]:
        raise ValueError(f"mask {mask.shape} does not match image {image.shape[:2]}")
    H, W = image.shape[:2]

    inf = Inference(str(repo / "checkpoints/hf/pipeline.yaml"), compile=False)
    pipe = inf._pipeline
    rgba = inf.merge_mask_to_rgba(image, mask)

    K = pipe.compute_pointmap(rgba)["intrinsics"].detach().cpu().numpy()
    out = pipe.run(rgba, None, seed, stage1_only=False, with_mesh_postprocess=False,
                   with_texture_baking=False, with_layout_postprocess=True,
                   use_vertex_color=True, stage1_inference_steps=None, pointmap=None)

    glb = out["glb"]
    # Stored as small as is exact: the GLB's positions are float32 and M_GLTF only permutes and
    # negates axes, the colors are 8-bit, the face indices fit 32 bits. `frame.Reconstruction`
    # widens all three on load.
    V = (np.asarray(glb.vertices, dtype=np.float64) @ M_GLTF.T).astype(np.float32)
    F = np.asarray(glb.faces, dtype=np.int32)
    C = np.asarray(glb.visual.vertex_colors, dtype=np.uint8)

    stem = Path(image_path).stem
    os.makedirs(out_dir, exist_ok=True)
    path = Path(out_dir) / f"{stem}.npz"
    np.savez_compressed(path, V=V, F=F, C=C, K=K, H=H, W=W,
             rotation=np.asarray(out["rotation"].detach().cpu()),
             translation=np.asarray(out["translation"].detach().cpu()),
             scale=np.asarray(out["scale"].detach().cpu()))
    return path, V.shape[0], F.shape[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--mask", required=True, help="binary PNG from SAM 3")
    ap.add_argument("--out", required=True, help="directory for <stem>.npz")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    path, nv, nf = reconstruct(a.image, a.mask, a.out, a.seed)
    print(f"wrote {path}  ({nv} vertices, {nf} faces)")


if __name__ == "__main__":
    main()
