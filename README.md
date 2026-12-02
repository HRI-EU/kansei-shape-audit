# Kansei shape audit

Code for the IUI 2027 paper:

> Luca Bux, Thiago Rios, Ingo Scholtes, and Stefan Menzel. 2027. Do Vision-Language Models Agree on
> the Affective Qualities of Shape? A Cross-Model Audit for Generative Design Interfaces.
> In Proceedings of the 32nd International Conference on Intelligent User Interfaces (IUI '27).

We render untextured ShapeNet objects, embed them with 6 vision-language encoders and project
them onto adjective pairs such as modern–traditional. We then measure how consistently the
encoders rank the objects, which we call cross-model convergence.

## Status

This is the version used for the paper. The scripts reproduce the results in Sections 4 and 5.
`05_analyses.py` prints each number next to the value reported in the paper.

## Setup

```bash
uv sync
```

The embedding step requires a CUDA GPU. Rendering runs headless with pyrender and EGL.

## Data

ShapeNet cannot be redistributed, so a local copy of ShapeNetCore v2 is required
(https://shapenet.org, non-commercial research and teaching only). Set the paths:

```bash
export SHAPENET_ROOT=/path/to/ShapeNetCore.v2
export KANSEI_WORK=/path/to/work   # renders, embeddings, scores (default: ./work)
```

Included in the repository:

- `data/vocabulary.json`: all adjective pairs (geometric, affective, irrelevant)
- `data/object_ids/`: the ShapeNet IDs used in the paper, per category
- `results/`: audit values (convergence per category and axis, confidence intervals, status,
  alignment, ensembles)

Not included: meshes and renders (ShapeNet terms of use), embeddings and per-object scores (written
to `KANSEI_WORK` by the scripts), and model weights (downloaded from Hugging Face).

The encoders are CLIP ViT-L/14, OpenCLIP ViT-H/14, SigLIP2 so400m, ALIGN, FLAVA and
Qwen3-VL-Embedding-2B. The exact checkpoints are listed in `src/kansei_audit/encoders.py`. Their
licenses differ, and CLIP and ALIGN are released for research use only. Please check the model
cards before using them for other purposes.

## Usage

```bash
uv run python scripts/01_render.py           # 8 views per object
uv run python scripts/02_embed.py            # image embeddings
uv run python scripts/03_project.py          # text directions and scores
uv run python scripts/04_audit.py            # convergence, CIs, admission rule
uv run python scripts/05_analyses.py         # all numbers in Sec. 4
uv run python scripts/06_prompt_ablation.py  # Table 5
uv run python scripts/07_figures.py          # Figs. 2-4, Table 8
uv run python scripts/08_fig_axes.py RENDERS # Fig. 1, requires local renders
```

`00_sample.py` documents how the objects were sampled (500 per category, seed 42). It is not
required to reproduce the results, since the IDs are provided in `data/object_ids/`.

Mapping to the paper:

- Sec. 4.1 to 4.4, Tables 2 to 4, App. A: `05`, written to `results/paper_numbers.txt`
- Fig. 3 and per-category results: `results/categories.csv`
- Fig. 4: `results/alignment.csv`
- Table 5: `results/prompt_ablation.csv`
- Ensembles and leave-one-out: `results/ensembles.csv`
- Admission rule and Table 8: `results/affective_controls.csv`

## Acknowledgement

<img src="docs/eu_funded.png" alt="Funded by the European Union" height="60">

This work has received funding from the European Union's Horizon Europe research and innovation
programme under the Marie Skłodowska-Curie grant agreement No 101226927 (GenAIDE,
https://www.genaide.eu). Views and opinions expressed are however those of the author(s) only and
do not necessarily reflect those of the European Union or the European Research Executive Agency
(REA). Neither the European Union nor the granting authority can be held responsible for them.

## Authors

Luca Bux, Thiago Rios and Stefan Menzel (Honda Research Institute Europe GmbH), Ingo Scholtes
(Julius-Maximilians-Universität Würzburg). Contact: luca.bux@honda-ri.de

## License

Copyright Honda Research Institute Europe GmbH, released under the BSD-3-Clause license (see `LICENSE`). The ShapeNet 3D models are not part of this repository and have their own terms of use.
