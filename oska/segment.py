"""Image + query point -> the three SAM 3 candidate masks. Stage one of the reconstruction.

Runs under `paths.SAM3_PYTHON`, never in the agent's environment:

    $SAM3_PYTHON -m oska.segment IMAGE --point X Y --out DIR

Writes, for stem S:

    DIR/S.cand0.png .. S.cand2.png   each candidate, cleaned, as a binary PNG
    DIR/S.candidates.json            the point, and per candidate its score and area fraction
    DIR/S.candidates.png             the three candidates over the photograph, the click starred

**No candidate is selected here.** SAM 3 returns three masks for one click and scores them,
but which one is the animal is the agent's decision, taken from the sheet: the agent accepts
an index or clicks again. Each candidate is cleaned: stray islands are dropped and pinholes
filled, while real see-through background is kept.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image

SAM3_ID = "facebook/sam3"


def segment(image_path, point, out_dir, max_hole_px=32, min_component_frac=0.01):
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    raw = Image.open(image_path).convert("RGB")
    image = np.array(raw).astype(np.uint8)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(out_dir, exist_ok=True)

    model = Sam3TrackerModel.from_pretrained(SAM3_ID).to("cuda").eval()
    processor = Sam3TrackerProcessor.from_pretrained(SAM3_ID)
    # 4 dims: (image, object, point_per_object, xy); labels 3 dims, 1 = positive click
    inputs = processor(images=raw, input_points=[[[list(point)]]], input_labels=[[[1]]],
                       return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"])[0][0].numpy()   # (3, H, W)
    scores = np.asarray(outputs.iou_scores.cpu()).reshape(-1)[: len(masks)]

    record = {"image": os.path.abspath(image_path), "point": [int(point[0]), int(point[1])],
              "candidates": []}
    cleaned = []
    for i, (m, s) in enumerate(zip(masks, scores)):
        m = clean_mask(m.astype(bool), max_hole_px, min_component_frac)
        cleaned.append(m)
        path = os.path.join(out_dir, f"{stem}.cand{i}.png")
        Image.fromarray(m.astype(np.uint8) * 255).save(path)
        record["candidates"].append({"index": i, "mask": path, "score": float(s),
                                     "area": float(m.mean())})
        print(f"  candidate {i}: score={s:.3f} area={m.mean():.3%}")
    sheet = os.path.join(out_dir, f"{stem}.candidates.png")
    save_sheet(image, cleaned, point, sheet)
    record["sheet"] = sheet
    with open(os.path.join(out_dir, f"{stem}.candidates.json"), "w") as f:
        json.dump(record, f, indent=2)
    return record


def clean_mask(mask, max_hole_px, min_component_frac):
    """Keep the whole instance only: drop stray islands, fill pinholes.

    Large enclosed regions are left alone -- they are real see-through background (grass
    between an animal's legs), not decoder noise.
    """
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = [i + 1 for i, sz in enumerate(sizes) if sz >= min_component_frac * mask.sum()]
        mask = np.isin(lab, keep)
    holes = ndimage.binary_fill_holes(mask) & ~mask
    hl, nh = ndimage.label(holes)
    if nh:
        hsz = ndimage.sum(holes, hl, range(1, nh + 1))
        small = [i + 1 for i, sz in enumerate(hsz) if sz <= max_hole_px]
        mask = mask | np.isin(hl, small)
    return mask


def save_sheet(image, masks, point, path):
    """The three candidates side by side: the photograph dimmed to a quarter outside each
    mask, the click as a red star, the index as the title. This is what the agent reads."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(masks), figsize=(4.5 * len(masks), 4))
    for i, (ax, m) in enumerate(zip(axes, masks)):
        overlay = image.copy()
        overlay[~m] = (overlay[~m] * 0.25).astype(np.uint8)
        ax.imshow(overlay)
        ax.plot(point[0], point[1], "r*", markersize=14)
        ax.set_title(f"candidate {i}")
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--point", type=int, nargs=2, required=True, metavar=("X", "Y"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    segment(a.image, a.point, a.out)


if __name__ == "__main__":
    main()
