
# HighATOM Data and Model Checkpoints

The curated datasets, data preparation materials, trained model checkpoints, and prediction results used in the HighATOM study are available for download.

## Download

- [Baidu Netdisk](https://pan.baidu.com/s/1inRzPosIGydgDlX9ZBP1sg)
- Access code: `HATO`

## Directory Structure

The provided files are organized into two directories:

### `data/` — Heterogeneous Supervision Experiments

| Directory | Training composition |
| --- | --- |
| `1_peptide` | Set1: Cyclic peptides only |
| `2_peptide+ non-peptide` | Set2: Cyclic peptides + nonpeptidic macrocycles |
| `3_peptide+small` | Set3: Cyclic peptides + small molecules |
| `4_all_full` | Set4: All three molecular classes |

### `model/` — Ablation Experiments

| Model variant | Molecular representation |
| --- | --- |
| 01 | 2D molecular features |
| 02 | 2D features + pairwise distances |
| 03 | 2D features + pairwise distances + hydrogen-bond information |
| 04 | Full HighATOM representation |

## Experimental Outputs

The experimental results are organized according to five-fold cross-validation.

- `fold_1`–`fold_5`: Fold-specific experimental outputs.
- `checkpoint.pt`: Trained model checkpoint.
- `predictions.csv`: Prediction results.
- `dataset_summary.csv`: Dataset summary.

Please refer to the associated manuscript for detailed data preparation procedures, model architecture, and experimental settings.
