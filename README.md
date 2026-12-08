# DAN-S: Differentiable Adaptive Neighbor Sampling for Hyperspectral Image Classification

## Overview

DAN-S is a differentiable adaptive neighbor sampling framework designed for graph-based hyperspectral image (HSI) classification.

## Datasets

The proposed method is evaluated on three widely used hyperspectral image datasets:

- Indian Pines (IP)
- Pavia University (PU)
- Salinas (SA)

The original datasets are publicly available at the [Hyperspectral Remote Sensing Scenes repository](https://www.ehu.eus/ccwintco/index.php?title=Hyperspectral_Remote_Sensing_Scenes).

## Data Splits

This repository provides the training, validation, and test splits used in the experiments to support reproducibility and fair comparison.

For each dataset, five experimental splits are provided, corresponding to seeds 42, 43, 44, 45, and 46.

The experimental protocol uses approximately 5% of the labeled pixels per class for training, 1% for validation, and the remaining labeled pixels for testing.

The splits are organized as follows:

- `splits/IP/`: Indian Pines
- `splits/PU/`: Pavia University
- `splits/Salinas/`: Salinas

Each `.npz` file contains:

- `train_idx`: Training node indices.
- `val_idx`: Validation node indices.
- `test_idx`: Test node indices.
- `valid_pixel_idx`: Mapping between graph nodes and the original image pixels.

## Code Availability

The experimental data splits are currently available in this repository.

The complete source code of DAN-S will be made publicly available upon acceptance of the manuscript.
