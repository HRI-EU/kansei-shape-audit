# Kansei shape audit

This is the code for our IUI 2027 paper:

> Luca Bux, Thiago Rios, Ingo Scholtes, and Stefan Menzel. 2027. Do Vision-Language Models Agree on
> the Affective Qualities of Shape? A Cross-Model Audit for Generative Design Interfaces.
> In Proceedings of the 32nd International Conference on Intelligent User Interfaces (IUI '27).

We render untextured ShapeNet objects, embed them with 6 vision-language encoders and project
them on adjective pairs like modern–traditional. Then we check how much the encoders agree on the
ranking of the objects. We call this cross-model convergence.

## Status

This is the version used for the paper. Running the scripts gives the numbers in Sections 4 and 5.
`05_analyses.py` prints every number next to the value in the paper, so you can check it.

## Setup

```bash
uv sync
```

You need a CUDA GPU for the embeddings. Rendering runs headless with pyrender and EGL.

## Data

We can't share ShapeNet, so you need your own copy of ShapeNetCore v2 (https://shapenet.org, only
for non-commercial research and teaching). Set the paths:

```bash
export SHAPENET_ROOT=/path/to/ShapeNetCore.v2
export KANSEI_WORK=/path/to/work   # renders, embeddings, scores (default: ./work)
```

What is in the repo:

- `data/vocabulary.json`: all adjective pairs (geometric, affective, irrelevant)
- `data/object_ids/`: the ShapeNet IDs we used, per category
- `results/`: our audit values (convergence per category and axis, CIs, status, alignment, ensembles)

What is not: the meshes and renders (ShapeNet terms), the embeddings and per-object scores (the
scripts write them to `KANSEI_WORK`), and the model weights (downloaded from Hugging Face).

The encoders are CLIP ViT-L/14, OpenCLIP ViT-H/14, SigLIP2 so400m, ALIGN, FLAVA and
Qwen3-VL-Embedding-2B. The exact checkpoints are in `src/kansei_audit/encoders.py`. They come with
different licenses, and CLIP and ALIGN are meant for research only, so check the model cards if you
want to use them for something else.

## Running it

```bash
uv run python scripts/01_render.py           # 8 views per object
uv run python scripts/02_embed.py            # image embeddings
uv run python scripts/03_project.py          # text directions and scores
uv run python scripts/04_audit.py            # convergence, CIs, admission rule
uv run python scripts/05_analyses.py         # all numbers in Sec. 4
uv run python scripts/06_prompt_ablation.py  # Table 5
uv run python scripts/07_figures.py          # Figs. 2-4, Table 8
uv run python scripts/08_fig_axes.py RENDERS # Fig. 1, needs your renders
```

`00_sample.py` is how we picked the objects (500 per category, seed 42). You don't need it, the IDs
are already in `data/object_ids/`.

Where to find things from the paper:

- Sec. 4.1 to 4.4, Tables 2 to 4, App. A: `05`, written to `results/paper_numbers.txt`
- Fig. 3 and category results: `results/categories.csv`
- Fig. 4: `results/alignment.csv`
- Table 5: `results/prompt_ablation.csv`
- Ensembles and leave-one-out: `results/ensembles.csv`
- Admission rule and Table 8: `results/affective_controls.csv`

## Authors

Luca Bux, Thiago Rios and Stefan Menzel (Honda Research Institute Europe), Ingo Scholtes
(Julius-Maximilians-Universität Würzburg). Questions: luca.bux@honda-ri.de

## License

See `LICENSE`. ShapeNet has its own terms and is not part of this repo.
