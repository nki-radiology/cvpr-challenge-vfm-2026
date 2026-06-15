# Fomofo solution to 2026 CVPR CT FM Challenge (cvpr-challenge-vfm-2026)

Solution of the **fomofo** team for the 2026 CVPR CT foundation model challenge
([CVPR 2026: Foundation Models for General CT Image Diagnosis](https://www.codabench.org/competitions/12650/)).
The challenge pretrains foundation models for CT and evaluates them via linear
probing on frozen features.

## What it does

We distill the **SPECTRE** foundation model into two lightweight intermediate
heads that take their input from another foundation model, **TAP-CT**. SPECTRE
exposes two embedding levels, both of which we use as distillation targets:

- **Combiner CLS** — a scan-level global descriptor → distilled by the **global** head.
- **Per-crop backbone CLS** — one descriptor per 128×128×64 mm crop → distilled by the **per-crop** head.

For each SPECTRE crop (or whole scan), we extract the **TAP-CT patch grid of the
same physical volume** and train a `VLAHead` (3D CNN) to regress the matching
SPECTRE CLS token under a cosine distillation loss. The geometric correspondence
between a SPECTRE crop and the TAP-CT grid is handled by the coordinate mapping
in `utils/helpers.py` (resampled RAS voxels → physical mm → native voxels →
LPS → resized-224 voxels → grid patch indices).

At inference, both frozen distilled heads run on the TAP-CT grid and their
outputs are concatenated with classical pooled TAP-CT features to form the
linear-probing feature vector. A single foundation model (TAP-CT) is used at
evaluation time.

<p align="center">
  <img src="resources/challenge-diagram-v3.svg" alt="Challenge solution overview">
</p>

## Repository structure

```
cvpr_challenge_vfm/
├── extraction/            # Teacher/student embedding extraction
│   ├── spectre_extract.py #   SPECTRE: per-crop backbone CLS + combiner CLS
│   └── tapct_extract.py   #   TAP-CT: dense patch grids
├── data/
│   └── distillation.py    # DistillationDataset (global) + PerCropDistillDataset
├── distillation/          # Training entry points
│   ├── global.py          #   Global head distillation (DDP)
│   ├── per_crop.py        #   Per-crop head distillation (DDP)
│   └── loss.py            #   Cosine distillation loss
├── models/
│   └── vla_head.py        # VLAHead student (3D CNN → 1080-dim)
├── utils/
│   ├── helpers.py         # SPECTRE-crop ↔ TAP-CT-grid coordinate mapping
│   ├── preprocessing.py   # NIfTI loading, resampling, LPS conversion
│   ├── aggregation.py     # Feature pooling for linear probing
│   ├── distributed.py     # DDP helpers (torchrun)
│   └── constants.py       # Patch sizes, spacings, HU ranges
└── extract_feat_lp.py     # Final linear-probing feature extraction

scripts/                   # SLURM submission wrappers (configurable via flags/env)
├── extract_tapct_grids.sh
├── extract_spectre_embeddings.sh
├── distill_global.sh
├── distill_per_crop.sh
└── extract_feat_lp.sh
```

## Workflow

The pipeline runs in three stages. Each step has a SLURM wrapper in `scripts/`;
pass `--help` to any of them for the full set of options.

### 1. Extract embeddings

Extract teacher (SPECTRE) and student (TAP-CT) embeddings for each dataset:

```bash
./scripts/extract_tapct_grids.sh \
    --input-dir /path/to/scans \
    --output-dir /path/to/tapct_grids

./scripts/extract_spectre_embeddings.sh \
    --input-dir /path/to/scans \
    --output-dir /path/to/spectre_embeddings
```

### 2. Train the distillation heads

Train the per-crop and global VLA heads (multi-GPU via DDP / torchrun):

```bash
./scripts/distill_per_crop.sh \
    --grid-dirs /path/to/tapct_grids \
    --target-dirs /path/to/spectre_embeddings \
    --output-dir /path/to/per_crop_ckpt \
    --gpus 2

./scripts/distill_global.sh \
    --grid-dirs /path/to/tapct_grids \
    --spectre-dirs /path/to/spectre_embeddings \
    --output-dir /path/to/global_ckpt \
    --gpus 2
```

Pass `--val-stems FILE` (one scan stem per line) to hold out a validation split.

### 3. Extract linear-probing features

Run the frozen TAP-CT backbone + both distilled heads to produce the final
feature vectors for linear probing:

```bash
./scripts/extract_feat_lp.sh \
    --input-dir /path/to/scans \
    --output-dir /path/to/features \
    --global-vla-checkpoint /path/to/global_ckpt/best_vla_head.pt \
    --per-crop-vla-checkpoint /path/to/per_crop_ckpt/best_vla_head_per_crop.pt
```

## Development

Uses a `.venv` virtual environment. Lint and type-check with Astral tooling:

```bash
ruff check .
ty check .
```
