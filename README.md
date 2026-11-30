
# HighATOM

![Python](https://img.shields.io/badge/Python-3.10.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-orange)
![CUDA](https://img.shields.io/badge/CUDA-12.4-green)
![RDKit](https://img.shields.io/badge/RDKit-2024.9.2-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

**HighATOM** is an all-atom learning framework for cyclic peptide membrane permeability prediction with heterogeneous experimental supervision.

HighATOM integrates permeability measurements from cyclic peptides, nonpeptidic macrocycles, and small molecules within a shared molecular representation framework, extending experimental supervision beyond the target molecular class.

---

## Overview

Accurate prediction of membrane permeability is important for the development of cyclic peptide therapeutics. However, the limited availability of experimentally measured cyclic peptide permeability data remains a challenge for data-driven modeling.

HighATOM addresses this challenge by incorporating auxiliary permeability measurements from nonpeptidic macrocycles and small molecules. The framework combines shared all-atom representations, conformational ensemble information, and assay context to predict continuous permeability values.

The main features of HighATOM include:

- **Heterogeneous experimental supervision**
  - Integrates permeability data from cyclic peptides, nonpeptidic macrocycles, and small molecules.
  - Explores the complementary contributions of different molecular classes to cyclic peptide permeability prediction.

- **Shared all-atom molecular representation**
  - Represents different molecular classes within a unified atom-level framework.
  - Incorporates atomic, atom-pair, and molecular-level information.

- **Conformational ensemble modeling**
  - Generates molecular conformations using ETKDGv3.
  - Performs molecular geometry optimization and extracts Boltzmann-weighted conformational descriptors.

- **Pair-Guided Atom Encoder (PGAE)**
  - Integrates atomic representations with atom-pair information.
  - Incorporates pairwise structural information into attention-based molecular representation learning.

- **Assay-aware permeability prediction**
  - Incorporates experimental assay context, including PAMPA and Caco-2.
  - Predicts continuous membrane permeability values.

---

## Datasets

The curated datasets used in this study comprise three molecular classes:

| Molecular class | Number of samples | Data source |
| --- | ---: | --- |
| Cyclic peptides | 7,551 | CycPeptMPDB |
| Nonpeptidic macrocycles | 3,989 | NPMMPD |
| Small molecules | 6,036 | TDC and OCHEM |
| **Total** | **17,576** | — |

Experimental permeability values were standardized to a common logarithmic scale and clipped to the range of [-8, -4].

For classification-based evaluation, molecules with log permeability values greater than or equal to -6 are considered highly permeable, while those below -6 are considered poorly permeable.

The datasets used in this study are provided in this repository.

---

## Heterogeneous Supervision Strategy

Four training compositions were constructed to investigate the contributions of different auxiliary molecular classes.

| Training set | Cyclic peptides | Nonpeptidic macrocycles | Small molecules |
| --- | :---: | :---: | :---: |
| Set1 | Yes | No | No |
| Set2 | Yes | Yes | No |
| Set3 | Yes | No | Yes |
| Set4 (Full) | Yes | Yes | Yes |

All training compositions use the same model architecture.

Five-fold cross-validation is performed on the cyclic peptide dataset. Auxiliary molecular data are used exclusively during training, and identical cyclic peptide test folds are maintained across all training compositions.

---

## Environment

The experimental environment used in this study is summarized below.

| Component | Configuration |
| --- | --- |
| Operating system | Ubuntu 22.04.5 |
| Python | 3.10.13 |
| PyTorch | 2.5.1 |
| CUDA | 12.4 |
| RDKit | 2024.9.2 |
| CPU | Intel Xeon Gold 6430 |
| GPU | NVIDIA A800 80 GB |

The Python dependencies are provided in `requirements.txt`.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/xiaohou-88/HighATOM.git
cd HighATOM
```

### 2. Create a Conda environment

```bash
conda create -n highatom python=3.10.13 -y
conda activate highatom
```

### 3. Install PyTorch

Install PyTorch with CUDA 12.4 support:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---


## Main Results

HighATOM achieves improved cyclic peptide permeability prediction through heterogeneous experimental supervision.

| Training composition | RMSE | R² |
| --- | ---: | ---: |
| Cyclic peptides only (Set1) | 0.4385 | 0.6613 |
| HighATOM (Full) | **0.4100** | **0.7034** |

Compared with training on cyclic peptides alone, the full heterogeneous supervision strategy achieves a 6.92% reduction in pooled mean absolute error (MAE).

HighATOM also achieves the best mean predictive performance among the 11 evaluated modeling pipelines in the study.

---

## Data and Code Availability

The molecular datasets and HighATOM model implementation are available in this repository.

Additional documentation may be provided in future updates.

---

## Citation

Citation information will be updated upon publication of the associated manuscript.

---

## License

The source code is released under the MIT License. See the [LICENSE](LICENSE) file for details.

Third-party datasets remain subject to their respective original licensing and usage terms.

---




