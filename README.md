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

## Installation and Execution

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run all experiments:

```bash
python main.py
```

To run experiments on a specific dataset:

```bash
# Indian Pines
python main.py --datasets ip

# Pavia University
python main.py --datasets pu

# Salinas
python main.py --datasets sa
```

To run a specific experimental section:

```bash
python main.py --datasets ip --sections 4.2
```

To run multiple sections:

```bash
python main.py --datasets pu --sections 4.3.1 4.3.2 4.3.3 4.3.4
```

## Results

The experimental results are automatically saved in the output directory.
