# Kansei shape audit

Code and precomputed results for:

> Luca Bux, Thiago Rios, Ingo Scholtes, and Stefan Menzel. 2027. Do Vision-Language Models Agree on
> the Affective Qualities of Shape? A Cross-Model Audit for Generative Design Interfaces.
> In Proceedings of the 32nd International Conference on Intelligent User Interfaces (IUI '27).

The audit renders untextured ShapeNet objects, embeds them with six vision-language encoders,
projects them on bipolar adjective directions (e.g. modern→traditional) and measures how
consistently the encoders rank the objects (cross-model convergence).

## Status

Release accompanying the IUI 2027 paper. The code reproduces the numbers in Sections 4 and 5.

## Setup

```bash
uv sync
```

Rendering uses pyrender with EGL (headless GPU). Embedding needs a CUDA GPU; Qwen3-VL-Embedding-2B
runs in float16.

## Data

The 3D models come from ShapeNetCore v2, which is not included. Request access at
https://shapenet.org and accept its terms of use (non-commercial research and education only).
Then point the code to it:

```bash
export SHAPENET_ROOT=/path/to/ShapeNetCore.v2
export KANSEI_WORK=/path/to/work   # renders, embeddings and scores, default ./work
```

Included in this repository:

- `data/vocabulary.json`: geometric, affective and irrelevant adjective pairs per category
- `data/object_ids/`: the ShapeNet model IDs used in the paper (4,950 objects)
- `results/`: precomputed audit values (convergence per category and axis, confidence intervals,
  admission status, alignment, ensembles)

Not included:

- ShapeNet meshes and renders. ShapeNet may only be shared with people who accepted its terms.
- Image embeddings and per-object scores. They are written to `KANSEI_WORK` when you run the
  scripts.
- Model weights. They are downloaded from Hugging Face on first use.

## Models

| Encoder | Hugging Face ID | License |
|---|---|---|
| CLIP ViT-L/14 | `openai/clip-vit-large-patch14` | none stated, research use |
| OpenCLIP ViT-H/14 | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | MIT |
| SigLIP2 so400m | `google/siglip2-so400m-patch14-384` | Apache-2.0 |
| ALIGN | `kakaobrain/align-base` | none stated, research use |
| FLAVA | `facebook/flava-full` | BSD-3-Clause |
| Qwen3-VL-Embedding-2B | `Qwen/Qwen3-VL-Embedding-2B` | Apache-2.0 |

Check each model card before using the weights outside research.

## Reproduce

```bash
uv run python scripts/01_render.py          # 8 grey views per object
uv run python scripts/02_embed.py           # image embeddings, 6 encoders
uv run python scripts/03_project.py         # text directions and projections
uv run python scripts/04_audit.py           # convergence, CIs, admission rule
uv run python scripts/05_analyses.py        # all numbers in Sec. 4, compared with the paper
uv run python scripts/06_prompt_ablation.py # Table 5
uv run python scripts/07_figures.py         # Figures 2-4 and Table 6
```

`scripts/00_sample.py` shows how the objects were sampled (500 per category, seed 42). It is not
needed to reproduce the results, since the final IDs are in `data/object_ids/`.

| Paper | Script | Output |
|---|---|---|
| Tier means, CL, KS (Sec. 4.1) | 05 | `results/paper_numbers.txt` |
| Encoder agreement matrix (App. A) | 05 | `results/paper_numbers.txt` |
| Categories, Fig. 3 | 05, 07 | `results/categories.csv` |
| Reliability, Table 2 | 05 | `results/paper_numbers.txt` |
| Alignment, Fig. 4 | 05, 07 | `results/alignment.csv` |
| Tables 3 and 4, specificity | 05 | `results/paper_numbers.txt` |
| Table 5 | 06 | `results/prompt_ablation.csv` |
| Ensembles, leave-one-out | 05 | `results/ensembles.csv` |
| Admission rule, Table 6 | 04, 07 | `results/affective_controls.csv` |

## Authors

Luca Bux, Thiago Rios, Stefan Menzel (Honda Research Institute Europe), Ingo Scholtes
(Julius-Maximilians-Universität Würzburg).

## License

See `LICENSE`. ShapeNet data is subject to its own terms of use and is not redistributed here.
