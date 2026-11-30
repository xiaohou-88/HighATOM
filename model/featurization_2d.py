from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from model.chemistry import (
    amide_atom_set,
    bool_id,
    bucket,
    compute_gasteiger_charges,
    feature_atom_sets,
    formal_charge_id,
    ring_matrices,
    safe_total_valence,
)
from model.conformer_features import (
    ConformerConfig,
    ConformerFeatures,
    compute_conformer_features,
    get_conformer_cache_key,
    load_conformer_features_from_cache,
    save_conformer_features_to_cache,
    zero_conformer_features,
)
from model.constants import (
    ATOM_3D_FLOAT_DIM,
    ATOM_CATEGORICAL_SPECS,
    ATOM_FLOAT_DIM,
    BOND_TYPE_TO_ID,
    CHIRAL_TAG_TO_ID,
    CONFORMER_FEATURE_MODES,
    HYBRIDIZATION_TO_ID,
    MAX_DISTANCE_BUCKET,
    MODEL_INPUT_COLUMNS,
    MOL_3D_FLOAT_DIM,
    PAIR_2D_FLOAT_DIM,
    PAIR_3D_DISTANCE_FEATURE_SLICE,
    PAIR_3D_FLOAT_DIM,
    PAIR_3D_FULL_FEATURE_SLICE,
    PAIR_3D_HBOND_FEATURE_SLICE,
    TARGET_COLUMN_ALIASES,
    resolve_3d_feature_flags,
)


@dataclass(frozen=True)
class MolFeatures:
    atom_categorical: np.ndarray
    atom_float: np.ndarray
    pair_distance: np.ndarray
    pair_bond_type: np.ndarray
    pair_float: np.ndarray
    pair_3d_float: np.ndarray | None
    mol_3d_float: np.ndarray | None
    atom_3d_float: np.ndarray | None
    conformer_success: bool
    n_conformers: int
    n_atoms: int
    forcefield_used: str = "none"
    forcefield_fallback: bool = False
    aggregation_mode_used: str = "uniform"
    aggregation_fallback: bool = False
    exposure_method_used: str = "none"
    exposure_method_fallback: bool = False
    hbond_geometry_mode_used: str = "none"
    hbond_geometry_fallback: bool = False


def load_permeability_frame(csv_path: str | Path, require_fold: bool = True) -> pd.DataFrame:
    raw_frame = pd.read_csv(csv_path)
    frame = pd.DataFrame(index=raw_frame.index)
    required_columns = [
        "canonical_smiles",
        "molecule_class",
        "assay_type",
        "y_log_permeability",
    ]
    if require_fold:
        required_columns.append("fold")

    missing_columns = []
    
    return frame[MODEL_INPUT_COLUMNS]


def _compute_2d_features(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_atoms = mol.GetNumAtoms()
    donors, acceptors = feature_atom_sets(mol)
    amide_atoms = amide_atom_set(mol)
    same_ring, same_macrocycle_ring, cyclic_distance, macrocycle_atoms = ring_matrices(mol)
    gasteiger_charges = compute_gasteiger_charges(mol)

    atom_categorical = np.zeros(
        (n_atoms, len(ATOM_CATEGORICAL_SPECS)), dtype=np.int64
    )
    atom_float = np.zeros((n_atoms, ATOM_FLOAT_DIM), dtype=np.float32)

    
    return atom_categorical, atom_float, pair_distance, pair_bond_type, pair_float


def _empty_3d_features(n_atoms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.zeros((n_atoms, n_atoms, PAIR_3D_FLOAT_DIM), dtype=np.float32),
        np.zeros(MOL_3D_FLOAT_DIM, dtype=np.float32),
        np.zeros((n_atoms, ATOM_3D_FLOAT_DIM), dtype=np.float32),
    )


def _apply_3d_feature_mode(
    features: ConformerFeatures, feature_mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    

    return (
        np.nan_to_num(pair_3d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        np.nan_to_num(mol_3d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        np.nan_to_num(atom_3d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
    )


def _load_or_compute_conformer_features(
    smiles: str,
    config: ConformerConfig,
    cache_3d_features: bool,
    conformer_cache_dir: Path | None,
) -> ConformerFeatures:
   
    return compute_conformer_features(smiles, config)


def featurize_smiles(
    smiles: str,
    use_3d_conformer_features: bool = False,
    conformer_config: ConformerConfig | None = None,
    feature_mode: str = "none",
    cache_3d_features: bool = True,
    conformer_cache_dir: Path | None = None,
) -> MolFeatures:
    mol = Chem.MolFromSmiles(smiles)
    

    return MolFeatures(
        atom_categorical=atom_categorical,
        atom_float=atom_float,
        pair_distance=pair_distance,
        pair_bond_type=pair_bond_type,
        pair_float=pair_float,
        pair_3d_float=pair_3d_float,
        mol_3d_float=mol_3d_float,
        atom_3d_float=atom_3d_float,
        conformer_success=conformer_success,
        n_conformers=n_conformers,
        n_atoms=n_atoms,
        forcefield_used=forcefield_used,
        forcefield_fallback=forcefield_fallback,
        aggregation_mode_used=aggregation_mode_used,
        aggregation_fallback=aggregation_fallback,
        exposure_method_used=exposure_method_used,
        exposure_method_fallback=exposure_method_fallback,
        hbond_geometry_mode_used=hbond_geometry_mode_used,
        hbond_geometry_fallback=hbond_geometry_fallback,
    )
