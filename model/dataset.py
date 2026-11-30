from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from model.conformer_features import ConformerConfig
from model.constants import (
    ASSAY_TYPE_TO_ID,
    ATOM_3D_FLOAT_DIM,
    ATOM_3D_FLOAT_FEATURE_NAMES,
    ATOM_CATEGORICAL_SPECS,
    ATOM_FLOAT_DIM,
    MOL_3D_FLOAT_FEATURE_NAMES,
    MOL_3D_FLOAT_DIM,
    MOLECULE_CLASS_TO_ID,
    MODEL_INPUT_COLUMNS,
    PAIR_2D_FLOAT_DIM,
    PAIR_3D_FLOAT_DIM,
    PAIR_3D_FLOAT_FEATURE_NAMES,
)
from model.featurization_2d import MolFeatures, featurize_smiles, load_permeability_frame


@dataclass
class FeatureScaler:
    mean: np.ndarray
    std: np.ndarray
    feature_names: list[str]

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
            "feature_names": list(self.feature_names),
        }


FeatureScalerMap = dict[str, FeatureScaler]


class PermeabilityDataset(Dataset):
    """CSV dataset that exposes molecule, condition, label, fold, and RDKit features."""

    def __init__(
        self,
        csv_path: str | Path,
        folds: Iterable[int] | None = None,
        max_atoms: int = 256,
        limit: int | None = None,
        cache_features: bool = True,
        use_3d_conformer_features: bool = False,
        conformer_config: ConformerConfig | None = None,
        feature_mode: str = "none",
        cache_3d_features: bool = True,
        conformer_cache_dir: str | Path | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.max_atoms = max_atoms
        self.cache_features = cache_features
        self.use_3d_conformer_features = use_3d_conformer_features
        self.conformer_config = conformer_config
        self.feature_mode = feature_mode
        self.cache_3d_features = cache_3d_features
        self.conformer_cache_dir = Path(conformer_cache_dir) if conformer_cache_dir else None
        self._feature_cache: dict[str, MolFeatures] = {}
        self.feature_scalers: FeatureScalerMap | None = None

        frame = load_permeability_frame(self.csv_path, require_fold=folds is not None)
        if folds is not None:
            frame = frame[frame["fold"].isin(list(folds))].copy()
        frame = frame.dropna(subset=MODEL_INPUT_COLUMNS)

        valid_rows = []
        skipped_invalid = 0
        skipped_too_large = 0
        for row in frame.itertuples(index=True):
            smiles = str(row.canonical_smiles)
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                skipped_invalid += 1
                continue
            if mol.GetNumAtoms() > max_atoms:
                skipped_too_large += 1
                continue
            valid_rows.append(row)
            if limit is not None and len(valid_rows) >= limit:
                break

        self.rows = valid_rows
        self.skipped_invalid = skipped_invalid
        self.skipped_too_large = skipped_too_large
        if not self.rows:
            raise ValueError("No valid rows were available for this dataset split.")

    def __len__(self) -> int:
        return len(self.rows)

    def _get_features(self, smiles: str) -> MolFeatures:
        if self.cache_features and smiles in self._feature_cache:
            return self._feature_cache[smiles]
        features = featurize_smiles(
            smiles,
            use_3d_conformer_features=self.use_3d_conformer_features,
            conformer_config=self.conformer_config,
            feature_mode=self.feature_mode,
            cache_3d_features=self.cache_3d_features,
            conformer_cache_dir=self.conformer_cache_dir,
        )
        if self.cache_features:
            self._feature_cache[smiles] = features
        return features

    def set_3d_feature_scalers(self, scalers: FeatureScalerMap | None) -> None:
        self.feature_scalers = scalers

    def iter_raw_features(self) -> Iterator[MolFeatures]:
        for row in self.rows:
            yield self._get_features(str(row.canonical_smiles))

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        smiles = str(row.canonical_smiles)
        molecule_class = str(row.molecule_class)
        assay_type = str(row.assay_type)
        if molecule_class not in MOLECULE_CLASS_TO_ID:
            raise ValueError(f"Unknown molecule_class: {molecule_class}")
        if assay_type not in ASSAY_TYPE_TO_ID:
            raise ValueError(f"Unknown assay_type: {assay_type}")

        return {
            "sample_index": int(getattr(row, "Index", index)),
            "features": scale_3d_features(
                self._get_features(smiles), self.feature_scalers
            ),
            "molecule_class": MOLECULE_CLASS_TO_ID[molecule_class],
            "assay_type": ASSAY_TYPE_TO_ID[assay_type],
            "target": float(row.y_log_permeability),
            "smiles": smiles,
        }


def collate_permeability_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    batch_size = len(batch)
    max_atoms = max(item["features"].n_atoms for item in batch)  # type: ignore[union-attr]
    n_atom_cat = len(ATOM_CATEGORICAL_SPECS)

    atom_categorical = torch.zeros(batch_size, max_atoms, n_atom_cat, dtype=torch.long)
    atom_float = torch.zeros(batch_size, max_atoms, ATOM_FLOAT_DIM, dtype=torch.float32)
    pair_distance = torch.zeros(batch_size, max_atoms, max_atoms, dtype=torch.long)
    pair_bond_type = torch.zeros(batch_size, max_atoms, max_atoms, dtype=torch.long)
    pair_float = torch.zeros(
        batch_size, max_atoms, max_atoms, PAIR_2D_FLOAT_DIM, dtype=torch.float32
    )
    pair_3d_float = torch.zeros(
        batch_size, max_atoms, max_atoms, PAIR_3D_FLOAT_DIM, dtype=torch.float32
    )
    mol_3d_float = torch.zeros(batch_size, MOL_3D_FLOAT_DIM, dtype=torch.float32)
    atom_3d_float = torch.zeros(
        batch_size, max_atoms, ATOM_3D_FLOAT_DIM, dtype=torch.float32
    )
    atom_mask = torch.zeros(batch_size, max_atoms, dtype=torch.bool)
    molecule_class = torch.zeros(batch_size, dtype=torch.long)
    assay_type = torch.zeros(batch_size, dtype=torch.long)
    target = torch.zeros(batch_size, dtype=torch.float32)
    sample_index = torch.zeros(batch_size, dtype=torch.long)
    conformer_success = torch.zeros(batch_size, dtype=torch.bool)
    n_conformers = torch.zeros(batch_size, dtype=torch.long)
    smiles: list[str] = []
    forcefield_used: list[str] = []
    aggregation_mode_used: list[str] = []
    exposure_method_used: list[str] = []
    hbond_geometry_mode_used: list[str] = []
    forcefield_fallback = torch.zeros(batch_size, dtype=torch.bool)
    aggregation_fallback = torch.zeros(batch_size, dtype=torch.bool)
    exposure_method_fallback = torch.zeros(batch_size, dtype=torch.bool)
    hbond_geometry_fallback = torch.zeros(batch_size, dtype=torch.bool)

    

    return {
        "sample_index": sample_index,
        "smiles": smiles,
        "atom_categorical": atom_categorical,
        "atom_float": atom_float,
        "pair_distance": pair_distance,
        "pair_bond_type": pair_bond_type,
        "pair_float": pair_float,
        "pair_3d_float": pair_3d_float,
        "mol_3d_float": mol_3d_float,
        "atom_3d_float": atom_3d_float,
        "atom_mask": atom_mask,
        "molecule_class": molecule_class,
        "assay_type": assay_type,
        "target": target,
        "conformer_success": conformer_success,
        "n_conformers": n_conformers,
        "forcefield_used": forcefield_used,
        "forcefield_fallback": forcefield_fallback,
        "aggregation_mode_used": aggregation_mode_used,
        "aggregation_fallback": aggregation_fallback,
        "exposure_method_used": exposure_method_used,
        "exposure_method_fallback": exposure_method_fallback,
        "hbond_geometry_mode_used": hbond_geometry_mode_used,
        "hbond_geometry_fallback": hbond_geometry_fallback,
    }


def fit_3d_feature_scalers(dataset: PermeabilityDataset) -> FeatureScalerMap:
    atom_values: list[np.ndarray] = []
    pair_values: list[np.ndarray] = []
    mol_values: list[np.ndarray] = []

    

    return {
        "atom_3d": _fit_feature_scaler(atom_values, ATOM_3D_FLOAT_FEATURE_NAMES),
        "pair_3d": _fit_feature_scaler(pair_values, PAIR_3D_FLOAT_FEATURE_NAMES),
        "mol_3d": _fit_feature_scaler(mol_values, MOL_3D_FLOAT_FEATURE_NAMES),
    }


def _fit_feature_scaler(
    values: list[np.ndarray],
    feature_names: list[str],
) -> FeatureScaler:
    dim = len(feature_names)
    if not values:
        return FeatureScaler(
            mean=np.zeros(dim, dtype=np.float32),
            std=np.ones(dim, dtype=np.float32),
            feature_names=list(feature_names),
        )
    
    return FeatureScaler(mean=mean, std=std, feature_names=list(feature_names))


def scale_3d_features(
    features: MolFeatures,
    scalers: FeatureScalerMap | None,
) -> MolFeatures:
   
    return replace(
        features,
        atom_3d_float=atom_3d,
        pair_3d_float=pair_3d,
        mol_3d_float=mol_3d,
    )


def _scale_pair_3d(pair_3d: np.ndarray, scaler: FeatureScaler) -> np.ndarray:
    n_atoms = pair_3d.shape[0]
    scaled = np.zeros_like(pair_3d, dtype=np.float32)
   
    return scaled


def save_3d_feature_scalers(scalers: FeatureScalerMap, output_dir: Path) -> None:
    


def feature_scalers_to_dict(scalers: FeatureScalerMap | None) -> dict[str, object] | None:
    if scalers is None:
        return None
    return {name: scaler.to_dict() for name, scaler in scalers.items()}


def summarize_conformer_quality(
    dataset: PermeabilityDataset,
    split: str,
) -> list[dict[str, object]]:
    grouped: dict[str, list[MolFeatures]] = {"all": []}
    
    return rows


def _summarize_feature_group(
    split: str,
    molecule_class: str,
    features_list: list[MolFeatures],
) -> dict[str, object]:
    n_samples = len(features_list)
   
    return {
        "split": split,
        "molecule_class": molecule_class,
        "n_samples": n_samples,
        "conformer_success_rate": float(success.mean()),
        "mean_n_conformers": float(n_conformers.mean()),
        "median_n_conformers": float(np.median(n_conformers)),
        "mmff_rate": float(np.mean([feature.forcefield_used == "MMFF" for feature in features_list])),
        "uff_fallback_rate": float(np.mean([feature.forcefield_fallback for feature in features_list])),
        "aggregation_fallback_rate": float(np.mean([feature.aggregation_fallback for feature in features_list])),
        "exposure_proxy_rate": float(np.mean([feature.exposure_method_used == "contact_proxy" for feature in features_list])),
        "hbond_geometry_fallback_rate": float(np.mean([feature.hbond_geometry_fallback for feature in features_list])),
    }
