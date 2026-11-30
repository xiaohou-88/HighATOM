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
    for target_column in required_columns:
        aliases = TARGET_COLUMN_ALIASES[target_column]
        source_column = next((column for column in aliases if column in raw_frame.columns), None)
        if source_column is None:
            missing_columns.append(f"{target_column} ({'/'.join(aliases)})")
            continue
        frame[target_column] = raw_frame[source_column]

    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    if "fold" not in frame.columns:
        frame["fold"] = 0

    frame["canonical_smiles"] = frame["canonical_smiles"].astype(str)
    frame["molecule_class"] = frame["molecule_class"].astype(str)
    frame["assay_type"] = frame["assay_type"].astype(str)
    frame["y_log_permeability"] = pd.to_numeric(
        frame["y_log_permeability"], errors="coerce"
    )
    frame["fold"] = pd.to_numeric(frame["fold"], errors="coerce")
    frame = frame.dropna(subset=MODEL_INPUT_COLUMNS).copy()
    frame["fold"] = frame["fold"].astype(int)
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

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        atomic_number = min(max(atom.GetAtomicNum(), 1), 118)
        atom_categorical[idx] = np.array(
            [
                atomic_number,
                bucket(atom.GetDegree(), 7),
                formal_charge_id(atom.GetFormalCharge()),
                HYBRIDIZATION_TO_ID.get(atom.GetHybridization(), 7),
                CHIRAL_TAG_TO_ID.get(atom.GetChiralTag(), 4),
                bucket(safe_total_valence(atom), 7),
                bucket(atom.GetTotalNumHs(), 4),
                bool_id(atom.GetIsAromatic()),
                bool_id(atom.IsInRing()),
                bool_id(idx in macrocycle_atoms),
                bool_id(idx in donors),
                bool_id(idx in acceptors),
                bool_id(idx in amide_atoms),
            ],
            dtype=np.int64,
        )
        atom_float[idx, 0] = atom.GetMass() / 200.0
        atom_float[idx, 1] = gasteiger_charges[idx] / 2.0

    distance_matrix = Chem.GetDistanceMatrix(mol).astype(np.int64)
    pair_distance = np.clip(distance_matrix, 0, MAX_DISTANCE_BUCKET + 1)
    pair_distance[distance_matrix > MAX_DISTANCE_BUCKET] = MAX_DISTANCE_BUCKET + 1
    pair_bond_type = np.zeros((n_atoms, n_atoms), dtype=np.int64)

    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        bond_type = BOND_TYPE_TO_ID.get(bond.GetBondType(), 5)
        pair_bond_type[begin, end] = bond_type
        pair_bond_type[end, begin] = bond_type

    is_macrocycle_atom = np.zeros(n_atoms, dtype=np.float32)
    if macrocycle_atoms:
        is_macrocycle_atom[list(macrocycle_atoms)] = 1.0
    is_donor = np.zeros(n_atoms, dtype=np.float32)
    if donors:
        is_donor[list(donors)] = 1.0
    is_acceptor = np.zeros(n_atoms, dtype=np.float32)
    if acceptors:
        is_acceptor[list(acceptors)] = 1.0
    is_amide = np.zeros(n_atoms, dtype=np.float32)
    if amide_atoms:
        is_amide[list(amide_atoms)] = 1.0
    is_aromatic = np.array(
        [float(atom.GetIsAromatic()) for atom in mol.GetAtoms()], dtype=np.float32
    )

    donor_acceptor_pair = (
        (is_donor[:, None] * is_acceptor[None, :])
        + (is_acceptor[:, None] * is_donor[None, :])
    )
    donor_acceptor_pair = np.clip(donor_acceptor_pair, 0.0, 1.0)
    both_macrocycle = is_macrocycle_atom[:, None] * is_macrocycle_atom[None, :]
    amide_related_pair = is_amide[:, None] * is_amide[None, :]
    aromatic_pair = is_aromatic[:, None] * is_aromatic[None, :]
    graph_distance_norm = np.minimum(distance_matrix, MAX_DISTANCE_BUCKET).astype(
        np.float32
    ) / MAX_DISTANCE_BUCKET

    pair_float = np.stack(
        [
            (pair_bond_type > 0).astype(np.float32),
            graph_distance_norm,
            same_ring,
            same_macrocycle_ring,
            both_macrocycle.astype(np.float32),
            donor_acceptor_pair.astype(np.float32),
            amide_related_pair.astype(np.float32),
            aromatic_pair.astype(np.float32),
            cyclic_distance.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    if pair_float.shape[-1] != PAIR_2D_FLOAT_DIM:
        raise RuntimeError(f"Expected {PAIR_2D_FLOAT_DIM} 2D pair features.")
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
    if feature_mode not in CONFORMER_FEATURE_MODES:
        raise ValueError(f"Unknown 3D feature mode: {feature_mode}")

    n_atoms = features.pair_3d_float.shape[0]
    pair_3d, mol_3d, atom_3d = _empty_3d_features(n_atoms)
    flags = resolve_3d_feature_flags(feature_mode)
    source_atom_3d = (
        features.atom_3d_float
        if features.atom_3d_float is not None
        else np.zeros((n_atoms, ATOM_3D_FLOAT_DIM), dtype=np.float32)
    )

    if flags.use_pair_distance:
        pair_3d[..., PAIR_3D_DISTANCE_FEATURE_SLICE] = features.pair_3d_float[
            ..., PAIR_3D_DISTANCE_FEATURE_SLICE
        ]
    if flags.use_pair_hbond:
        pair_3d[..., PAIR_3D_HBOND_FEATURE_SLICE] = features.pair_3d_float[
            ..., PAIR_3D_HBOND_FEATURE_SLICE
        ]
    if flags.use_pair_shielding:
        pair_3d[..., 16:PAIR_3D_FULL_FEATURE_SLICE.stop] = features.pair_3d_float[
            ..., 16:PAIR_3D_FULL_FEATURE_SLICE.stop
        ]
    if flags.use_mol_3d:
        mol_3d = features.mol_3d_float.astype(np.float32)
    if flags.use_atom_3d:
        atom_3d = source_atom_3d.astype(np.float32)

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
    if cache_3d_features and conformer_cache_dir is not None:
        cache_key = get_conformer_cache_key(smiles, config)
        cached = load_conformer_features_from_cache(conformer_cache_dir, cache_key)
        if cached is not None:
            return cached
        features = compute_conformer_features(smiles, config)
        save_conformer_features_to_cache(conformer_cache_dir, cache_key, features)
        return features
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
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    n_atoms = mol.GetNumAtoms()
    atom_categorical, atom_float, pair_distance, pair_bond_type, pair_float = _compute_2d_features(mol)

    pair_3d_float: np.ndarray | None = None
    mol_3d_float: np.ndarray | None = None
    atom_3d_float: np.ndarray | None = None
    conformer_success = False
    n_conformers = 0

    should_compute_3d = use_3d_conformer_features and feature_mode != "none"
    if should_compute_3d:
        config = conformer_config or ConformerConfig()
        conformer_features = _load_or_compute_conformer_features(
            smiles=smiles,
            config=config,
            cache_3d_features=cache_3d_features,
            conformer_cache_dir=conformer_cache_dir,
        )
        if conformer_features.pair_3d_float.shape[:2] != (n_atoms, n_atoms):
            conformer_features = zero_conformer_features(n_atoms)
        pair_3d_float, mol_3d_float, atom_3d_float = _apply_3d_feature_mode(
            conformer_features, feature_mode
        )
        conformer_success = conformer_features.conformer_success
        n_conformers = conformer_features.n_conformers
        forcefield_used = conformer_features.forcefield_used
        forcefield_fallback = conformer_features.forcefield_fallback
        aggregation_mode_used = conformer_features.aggregation_mode_used
        aggregation_fallback = conformer_features.aggregation_fallback
        exposure_method_used = conformer_features.exposure_method_used
        exposure_method_fallback = conformer_features.exposure_method_fallback
        hbond_geometry_mode_used = conformer_features.hbond_geometry_mode_used
        hbond_geometry_fallback = conformer_features.hbond_geometry_fallback
    else:
        forcefield_used = "none"
        forcefield_fallback = False
        aggregation_mode_used = "uniform"
        aggregation_fallback = False
        exposure_method_used = "none"
        exposure_method_fallback = False
        hbond_geometry_mode_used = "none"
        hbond_geometry_fallback = False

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
