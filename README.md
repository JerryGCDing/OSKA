<div align="center">
<h1>OSKA: Open-Schema Skeleton Construction for Diverse Animal Anatomy</h1>
<a href="https://arxiv.org/abs/2612.25136"><img src="https://img.shields.io/badge/arXiv-2612.25136-b31b1b" alt="arXiv"></a>
<a href="https://jerrygcding.github.io/oska/"><img src="https://img.shields.io/badge/Project-Page-orange" alt="Project Page"></a>
<a href="https://huggingface.co/datasets/GCaesar/VerteSkel"><img src="https://img.shields.io/badge/Benchmark-VerteSkel-yellow?logo=huggingface" alt="Benchmark"></a>

[Tianye Ding<sup>1</sup>](https://jerrygcding.github.io/),
[Qixing Huang<sup>1</sup>](https://www.cs.utexas.edu/~huangqx/index.html),
[Georgios Pavlakos<sup>1</sup>](https://geopavlakos.github.io/)\
<sup>1</sup> University of Texas at Austin
</div>

## 📢 Updates
* **[2026-12-15]** Paper released on [arXiv](https://arxiv.org/abs/2612.25136).
* **[2026-12-14]** Code released.

## 📝 To-Do List

- [x] Release inference code (Open and Oracle settings)
- [x] Release the w/o 3D and single-prompt variants
- [x] Release the VerteSkel benchmark on Hugging Face

## 🛠️ Installation

OSKA uses three environments: the agent, SAM 3 (masks), and SAM 3D Objects (reconstruction and rendering).

```bash
# 1. Clone the repository
git clone https://github.com/JerryGCDing/OSKA.git
cd OSKA

# 2. Agent environment
conda create -n oska -y python=3.12
conda activate oska
pip install -r requirements.txt

# 3. SAM 3 environment
conda create -n oska-sam3 -y python=3.11
conda activate oska-sam3
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.16.1 numpy scipy pillow matplotlib

# 4. SAM 3D Objects environment: set it up following its README, then add bpy and trimesh
git clone https://github.com/facebookresearch/sam-3d-objects third_party/sam-3d-objects
git -C third_party/sam-3d-objects checkout f91db41    # tested commit
pip install bpy==4.3.0 trimesh
```

Request access to [`facebook/sam3`](https://huggingface.co/facebook/sam3) and
[`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) and run `hf auth login` in
environments 3 and 4. Then, in the agent environment:

```bash
export SAM3_PYTHON=/path/to/oska-sam3/bin/python
export SAM3D_PYTHON=/path/to/sam3d-objects/bin/python
export SAM3D_REPO=/path/to/sam-3d-objects    # default: third_party/sam-3d-objects
export OPENAI_API_KEY=...                     # or ANTHROPIC_API_KEY
```

Auxiliary 3D reasoning (SAM 3, SAM 3D Objects) needs a GPU (about 4 min per image on an A6000). The `--no-3d` and
`--single-prompt` variants need only the agent environment.

## 🚀 Usage
Run all commands from the repository root.

### Inference
```bash
# Open: no landmark list; OSKA infers the landmark inventory
python -m oska.run_instance IMAGE

# Oracle: landmark names (and definitions) given; OSKA connects, places or prunes them
python -m oska.run_instance IMAGE --keypoints KEYPOINTS

# examples
python -m oska.run_instance examples/maned_wolf.jpg
python -m oska.run_instance examples/maned_wolf.jpg --keypoints examples/maned_wolf.keypoints.json --out runs/oska_oracle
```
Results are saved in `runs/oska/<model>/<image>/` (`--out` changes `runs/oska`); `render.jpg` draws the skeleton
on the photograph. `KEYPOINTS` (the landmark list) is a text file with one `name` or `name: definition` per line,
or JSON (see `read_given` in `oska/run_instance.py`).

### Examples
`examples/` holds five VerteSkel photographs with their Oracle landmark lists ([credits](examples/README.md)).
OSKA's results on them, GPT-6 Astra, one run each (reruns vary):

| | Oracle | Open |
|:-:|:-:|:-:|
| Maned wolf | <img src="examples/results/maned_wolf_oracle.jpg" width="400"> | <img src="examples/results/maned_wolf_open.jpg" width="400"> |
| Nurse shark | <img src="examples/results/nurse_shark_oracle.jpg" width="400"> | <img src="examples/results/nurse_shark_open.jpg" width="400"> |
| Big brown bat | <img src="examples/results/big_brown_bat_oracle.jpg" width="400"> | <img src="examples/results/big_brown_bat_open.jpg" width="400"> |
| Sandhill crane | <img src="examples/results/sandhill_crane_oracle.jpg" width="400"> | <img src="examples/results/sandhill_crane_open.jpg" width="400"> |
| Green sea turtle | <img src="examples/results/green_sea_turtle_oracle.jpg" width="400"> | <img src="examples/results/green_sea_turtle_open.jpg" width="400"> |

### Batch inference
```bash
python -m oska.run_batch SOURCES... --out OUT_DIR --chunk N --yes    # without --yes: samples and cost estimate only

# example
python -m oska.run_batch "data/VerteSkel/data/images/*.jpg" --out runs/oska --chunk 4 --yes
```

### Backbones and variants
Flags of both `run_instance` and `run_batch`:

| Flag | Effect |
|---|---|
| `--model MODEL` | `openai/gpt-6-astra` (default), `openai/gpt-6.1-sol`, `openai/gpt-6.1-terra`, `anthropic/claude-opus-5-5` |
| `--no-3d` | w/o 3D: no auxiliary 3D reasoning (SAM 3, SAM 3D Objects); photograph only |
| `--single-prompt` | single-prompt: OSKA's instructions consolidated into one prompt, one call; implies `--no-3d` |

### Visualization
```bash
python -m oska.video RUN_DIR                         # the run as a video
python -m oska.export_glb RUN_DIR                    # landmarks fixed in 3D, inside the mesh, as GLB
```

## 📊 Evaluation
VerteSkel's README describes the evaluation settings and the scorer.

```bash
# download VerteSkel
hf download GCaesar/VerteSkel --repo-type dataset --local-dir data/VerteSkel

# Oracle runs on all 100 images (for Open, omit "keypoints")
mkdir -p runs
ls data/VerteSkel/data/images/*.jpg | while read f; do
  s=$(basename "$f" .jpg); echo "{\"image\": \"$f\", \"keypoints\": \"data/VerteSkel/data/oracle_inputs/$s.json\"}"
done > runs/verteskel_oracle.jsonl
python -m oska.run_batch runs/verteskel_oracle.jsonl --out runs/oska_oracle --yes

# export, align, score
python -m oska.benchmark_export runs/oska_oracle --name oska_oracle
python3 data/VerteSkel/devkit/metrics/align.py --run runs/oska_oracle/predictions/oska_oracle --out runs/oska_oracle/aligned
python3 data/VerteSkel/devkit/metrics/score.py --run runs/oska_oracle/aligned --name "OSKA (Oracle)" \
    --images runs/oska_oracle/subset.json --out runs/oska_oracle/scores.json
```

## 🗂️ Code Structure
```
oska/      the agent: run_instance.py, run_batch.py (entry points), loop.py (stages), prompts/
examples/  example photographs, their Oracle landmark lists and OSKA's results
data/      datasets, not tracked; VerteSkel goes here
```

## 📖 Citation
If you find this repository useful in your research, please consider giving a star ⭐ and a citation
```bibtex
@article{ding2026oska,
  title={OSKA: Open-Schema Skeleton Construction for Diverse Animal Anatomy},
  author={Ding, Tianye and Huang, Qixing and Pavlakos, Georgios},
  journal={arXiv preprint arXiv:2612.25136},
  year={2026}
}
```

## 🙏 Acknowledgments
We would like to thank the authors of the following open source projects:
[SAM 3](https://github.com/facebookresearch/sam3),
[SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects),
[Blender](https://www.blender.org/),
[LiteLLM](https://github.com/BerriAI/litellm),
and the [iNaturalist](https://www.inaturalist.org/) observers whose photographs make up VerteSkel.

## 📄 License
Copyright (c) 2026 Tianye Ding, Qixing Huang, Georgios Pavlakos.

This repository is released under the Creative Commons Attribution-NonCommercial 4.0 International license
([CC BY-NC 4.0](LICENSE)), except the photographs in `examples/` and the results drawn on them, which keep the
licenses of their sources ([examples/README.md](examples/README.md)). VerteSkel is released separately under its
own license.
