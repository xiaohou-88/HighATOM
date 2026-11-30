from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdchem

try:
    from rdkit.Chem import rdFreeSASA
except Exception:  # pragma: no cover - depends on the local RDKit build.
    rdFreeSASA = None  # type: ignore[assignment]

from model.chemistry import (
    amide_atom_set,
    feature_atom_sets,
    hydrophobic_atom_mask,
    polar_atom_mask,
    ring_matrices,
)
from model.constants import (
    ATOM_3D_FLOAT_DIM,
    MAX_DISTANCE_BUCKET,
    MOL_3D_FLOAT_DIM,
    PAIR_3D_FLOAT_DIM,
)


@dataclass(frozen=True)
class ConformerAggregationConfig:
    aggregation_mode: str = "uniform"
    temperature_kelvin: float = 298.15
    gas_constant_kcal: float = 0.0019872041


@dataclass(frozen=True)
class ConformerConfig:
    num_conformers: int = 20
    max_conformers: int = 50
    random_seed: int = 42
    prune_rms_thresh: float = 0.5
    optimize_forcefield: str = "MMFF"
    max_optimization_iters: int = 200
    energy_window: float = 25.0
    num_lowest_energy_conformers: int = 5
    use_chirality: bool = True
    num_threads: int = 0
    aggregation_mode: str = "uniform"
    boltzmann_temperature: float = 298.15
    gas_constant_kcal: float = 0.0019872041
    exposure_feature_method: str = "contact_proxy"
    hbond_geometry_mode: str = "distance"

    @property
    def aggregation_config(self) -> ConformerAggregationConfig:
        return ConformerAggregationConfig(
            aggregation_mode=self.aggregation_mode,
            temperature_kelvin=self.boltzmann_temperature,
            gas_constant_kcal=self.gas_constant_kcal,
        )


@dataclass(frozen=True)
class ConformerFeatures:
    conformer_success: bool
    n_conformers: int
    conformer_energies: np.ndarray
    conformer_weights: np.ndarray
    aggregation_mode_used: str
    aggregation_fallback: bool
    forcefield_used: str
    forcefield_fallback: bool
    exposure_method_used: str
    exposure_method_fallback: bool
    hbond_geometry_mode_used: str
    hbond_geometry_fallback: bool
    pair_3d_float: np.ndarray
    mol_3d_float: np.ndarray
    atom_3d_float: np.ndarray | None


def zero_conformer_features(n_atoms: int) -> ConformerFeatures:
    return ConformerFeatures(
        conformer_success=False,
        n_conformers=0,
        conformer_energies=np.zeros(0, dtype=np.float32),
        conformer_weights=np.zeros(0, dtype=np.float32),
        aggregation_mode_used="uniform",
        aggregation_fallback=False,
        forcefield_used="none",
        forcefield_fallback=False,
        exposure_method_used="none",
        exposure_method_fallback=False,
        hbond_geometry_mode_used="none",
        hbond_geometry_fallback=False,
        pair_3d_float=np.zeros((n_atoms, n_atoms, PAIR_3D_FLOAT_DIM), dtype=np.float32),
        mol_3d_float=np.zeros(MOL_3D_FLOAT_DIM, dtype=np.float32),
        atom_3d_float=np.zeros((n_atoms, ATOM_3D_FLOAT_DIM), dtype=np.float32),
    )


def generate_3d_conformers(
    mol: Chem.Mol, config: ConformerConfig
) -> tuple[Chem.Mol, list[int], np.ndarray]:
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()

    return mol_h, conf_ids, original_atom_indices


def _mmff_energy(mol_h: Chem.Mol, conf_id: int, config: ConformerConfig) -> float:
    properties = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94")
    
    return float(forcefield.CalcEnergy())


def _uff_energy(mol_h: Chem.Mol, conf_id: int, config: ConformerConfig) -> float:
    forcefield = AllChem.UFFGetMoleculeForceField(mol_h, confId=int(conf_id))
   
    return float(forcefield.CalcEnergy())


def optimize_conformers(
    mol_h: Chem.Mol, conf_ids: list[int], config: ConformerConfig
) -> tuple[np.ndarray, str, bool]:
    forcefield_name = config.optimize_forcefield.upper()
    if forcefield_name not in {"MMFF", "UFF"}:
        raise ValueError(f"Unsupported conformer forcefield: {config.optimize_forcefield}")

    if forcefield_name == "MMFF":
        
        return uff_energies, "none", True

    uff_energies = _optimize_with_forcefield(mol_h, conf_ids, config, "UFF")
    forcefield_used = "UFF" if np.isfinite(uff_energies).any() else "none"
    return uff_energies, forcefield_used, False


def _optimize_with_forcefield(
    mol_h: Chem.Mol,
    conf_ids: list[int],
    config: ConformerConfig,
    forcefield_name: str,
) -> np.ndarray:
    energies: list[float] = []
    for conf_id in conf_ids:
        
    return np.asarray(energies, dtype=np.float32)


def select_low_energy_conformers(
    conf_ids: list[int], energies: np.ndarray, config: ConformerConfig
) -> list[int]:
    if not conf_ids:
        return []
    finite_mask = np.isfinite(energies)
    
    return [int(conf_ids[position]) for position in keep]


def compute_conformer_aggregation_weights(
    energies: np.ndarray,
    config: ConformerAggregationConfig,
    forcefield_used: str = "MMFF",
) -> tuple[np.ndarray, str, bool]:
    n_conformers = int(energies.shape[0])
    
    return weights.astype(np.float32), "boltzmann", False


def _weighted_mean(values: np.ndarray, weights: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.sum(values * _reshape_weights(weights, values, axis), axis=axis)


def _weighted_std(values: np.ndarray, weights: np.ndarray, mean: np.ndarray, axis: int = 0) -> np.ndarray:
    
    return np.sqrt(np.maximum(variance, 0.0))


def _reshape_weights(weights: np.ndarray, values: np.ndarray, axis: int) -> np.ndarray:
    
    return weights.reshape(shape)


def _boltzmann_entropy(weights: np.ndarray) -> float:
    
    return float(-np.sum(weights * np.log(weights + 1e-12)))


def compute_conformer_distance_matrices(
    

    
    return np.stack(matrices, axis=0)


def compute_intramolecular_hbond_features(
    distance_matrices: np.ndarray,
    donors: set[int],
    acceptors: set[int],
    weights: np.ndarray | None = None,
    mol_h: Chem.Mol | None = None,
    conf_ids: list[int] | None = None,
    geometry_mode: str = "distance",
) -> tuple[np.ndarray, dict[str, float | bool | str]]:
    n_atoms = distance_matrices.shape[1] if distance_matrices.ndim == 3 else 0
    hbond = np.zeros((n_atoms, n_atoms, 5), dtype=np.float32)
    empty_summary: dict[str, float | bool | str] = {
        "hbond_count_mean": 0.0,
        "hbond_count_max": 0.0,
        "hbond_occupancy_sum": 0.0,
        "fraction_pairs_hbonded": 0.0,
        "hbond_geometry_mode_used": "none",
        "hbond_geometry_fallback": False,
    }
    
    return hbond, {
        "hbond_count_mean": float(np.sum(counts_per_conf * weights)),
        "hbond_count_max": float(np.max(counts_per_conf)),
        "hbond_occupancy_sum": float(np.sum(occupancy) / 2.0),
        "fraction_pairs_hbonded": float((np.sum(occupancy > 0.0) / 2.0) / unique_possible_pairs),
        "hbond_geometry_mode_used": hbond_geometry_mode_used,
        "hbond_geometry_fallback": hbond_geometry_fallback,
    }


def _normalise_weights(weights: np.ndarray | None, n_items: int) -> np.ndarray:
    if n_items <= 0:
        return np.zeros(0, dtype=np.float32)
    
    return weights / total


def _compute_distance_angle_hbond_matrices(
    distance_matrices: np.ndarray,
    mol_h: Chem.Mol | None,
    n_atoms: int,
    donors: set[int],
    acceptors: set[int],
    conf_ids: list[int] | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    events = np.zeros((distance_matrices.shape[0], n_atoms, n_atoms), dtype=np.float32)
    scores = np.zeros_like(events)
    if mol_h is None or conf_ids is None or len(conf_ids) != distance_matrices.shape[0]:
        return events, scores, True

    donor_hydrogens: dict[int, list[int]] = {}
    

    
    return events, scores, False


def _atom_position(conformer: rdchem.Conformer, atom_idx: int) -> np.ndarray:
    position = conformer.GetAtomPosition(int(atom_idx))
    return np.asarray([position.x, position.y, position.z], dtype=np.float32)


def _angle_degrees(point_a: np.ndarray, vertex: np.ndarray, point_b: np.ndarray) -> float:
    vec_a = point_a - vertex
    vec_b = point_b - vertex
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    
    return float(np.degrees(np.arccos(cosine)))


def compute_3d_pair_features(
    distance_matrices: np.ndarray,
    graph_distance_matrix: np.ndarray,
    mol: Chem.Mol,
    donors: set[int],
    acceptors: set[int],
    amide_atoms: set[int],
    weights: np.ndarray | None = None,
    mol_h: Chem.Mol | None = None,
    conf_ids: list[int] | None = None,
    hbond_geometry_mode: str = "distance",
) -> tuple[np.ndarray, dict[str, float | bool | str]]:
    n_atoms = graph_distance_matrix.shape[0]
    pair_3d = np.zeros((n_atoms, n_atoms, PAIR_3D_FLOAT_DIM), dtype=np.float32)
   
    
    return np.nan_to_num(pair_3d, nan=0.0, posinf=0.0, neginf=0.0), hbond_summary


def _vdw_radius(atomic_num: int) -> float:
    table = {
        1: 1.20,
        6: 1.70,
        7: 1.55,
        8: 1.52,
        9: 1.47,
        15: 1.80,
        16: 1.80,
        17: 1.75,
        35: 1.85,
        53: 1.98,
    }
    return table.get(int(atomic_num), 1.70)


def compute_contact_based_exposure_features(
    mol: Chem.Mol,
    distance_matrices: np.ndarray,
    donors: set[int],
    acceptors: set[int],
    amide_atoms: set[int],
    macrocycle_atoms: set[int],
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_atoms = mol.GetNumAtoms()
   
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), mean_atom_sasa.astype(np.float32)


def compute_sasa_features(
    mol: Chem.Mol,
    distance_matrices: np.ndarray,
    donors: set[int],
    acceptors: set[int],
    amide_atoms: set[int],
    macrocycle_atoms: set[int],
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    return compute_contact_based_exposure_features(
        mol=mol,
        distance_matrices=distance_matrices,
        donors=donors,
        acceptors=acceptors,
        amide_atoms=amide_atoms,
        macrocycle_atoms=macrocycle_atoms,
        weights=weights,
    )


def compute_exposure_features(
    mol: Chem.Mol,
    mol_h: Chem.Mol,
    heavy_atom_indices: np.ndarray,
    conf_ids: list[int],
    distance_matrices: np.ndarray,
    donors: set[int],
    acceptors: set[int],
    amide_atoms: set[int],
    macrocycle_atoms: set[int],
    weights: np.ndarray,
    exposure_feature_method: str,
) -> tuple[np.ndarray, np.ndarray, str, bool]:
    method = exposure_feature_method.lower()
    if method not in {"contact_proxy", "freesasa"}:
        raise ValueError(f"Unsupported exposure feature method: {exposure_feature_method}")

    if method == "freesasa":
        if rdFreeSASA is not None:
            try:
                atom_sasa = _compute_weighted_freesasa_atom_values(
                    mol_h=mol_h,
                    heavy_atom_indices=heavy_atom_indices,
                    conf_ids=conf_ids,
                    weights=weights,
                )
                return _summarize_atom_exposure(
                    mol=mol,
                    atom_surface=atom_sasa,
                    donors=donors,
                    acceptors=acceptors,
                    amide_atoms=amide_atoms,
                    macrocycle_atoms=macrocycle_atoms,
                ) + ("freesasa", False)
            except Exception as exc:
                warnings.warn(
                    f"FreeSASA exposure failed; falling back to contact_proxy: {exc}",
                    RuntimeWarning,
                )
        else:
            warnings.warn(
                "RDKit rdFreeSASA is unavailable; falling back to contact_proxy exposure features.",
                RuntimeWarning,
            )
        method_fallback = True
    else:
        method_fallback = False

    features, atom_exposure = compute_contact_based_exposure_features(
        mol=mol,
        distance_matrices=distance_matrices,
        donors=donors,
        acceptors=acceptors,
        amide_atoms=amide_atoms,
        macrocycle_atoms=macrocycle_atoms,
        weights=weights,
    )
    return features, atom_exposure, "contact_proxy", method_fallback


def _compute_weighted_freesasa_atom_values(
    mol_h: Chem.Mol,
    heavy_atom_indices: np.ndarray,
    conf_ids: list[int],
    weights: np.ndarray,
) -> np.ndarray:
    if rdFreeSASA is None:
        raise RuntimeError("rdFreeSASA is unavailable.")
    heavy_atom_indices = np.asarray(heavy_atom_indices, dtype=np.int64)
    atom_sasa_values = []
    radii = rdFreeSASA.classifyAtoms(mol_h)
    for conf_id in conf_ids:
        rdFreeSASA.CalcSASA(mol_h, radii, confIdx=int(conf_id))
        atom_sasa_values.append(
            np.asarray(
                [
                    float(mol_h.GetAtomWithIdx(int(atom_idx)).GetProp("SASA"))
                    for atom_idx in heavy_atom_indices
                ],
                dtype=np.float32,
            )
        )
    stacked = np.stack(atom_sasa_values, axis=0)
    return _weighted_mean(stacked, weights, axis=0).astype(np.float32)


def _summarize_atom_exposure(
    mol: Chem.Mol,
    atom_surface: np.ndarray,
    donors: set[int],
    acceptors: set[int],
    amide_atoms: set[int],
    macrocycle_atoms: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    n_atoms = mol.GetNumAtoms()
    theoretical_surface = np.asarray(
        [4.0 * math.pi * _vdw_radius(atom.GetAtomicNum()) ** 2 for atom in mol.GetAtoms()],
        dtype=np.float32,
    )
    donor_mask = _index_mask(n_atoms, donors)
    acceptor_mask = _index_mask(n_atoms, acceptors)
    amide_mask = _index_mask(n_atoms, amide_atoms)
    macrocycle_mask = _index_mask(n_atoms, macrocycle_atoms)
    polar_mask = donor_mask | acceptor_mask | np.asarray(
        [atom.GetAtomicNum() in {7, 8, 15, 16} for atom in mol.GetAtoms()],
        dtype=bool,
    )

    total_surface = float(atom_surface.sum())
    polar_surface = float(atom_surface[polar_mask].sum())
    nonpolar_surface = max(total_surface - polar_surface, 0.0)
    theoretical_polar = float(theoretical_surface[polar_mask].sum())
    polar_burial_ratio = 1.0 - polar_surface / max(theoretical_polar, 1e-6)
    macrocycle_surface = float(atom_surface[macrocycle_mask].sum())
    macrocycle_polar_surface = float(atom_surface[macrocycle_mask & polar_mask].sum())
    features = np.asarray(
        [
            total_surface / 5000.0,
            polar_surface / 2500.0,
            nonpolar_surface / 2500.0,
            polar_surface / max(total_surface, 1e-6),
            float(atom_surface[donor_mask].sum()) / max(total_surface, 1e-6),
            float(atom_surface[acceptor_mask].sum()) / max(total_surface, 1e-6),
            float(atom_surface[amide_mask].sum()) / max(total_surface, 1e-6),
            polar_burial_ratio,
            macrocycle_surface / max(total_surface, 1e-6),
            macrocycle_polar_surface / max(macrocycle_surface, 1e-6),
            float(amide_mask.mean()),
            float((donor_mask | acceptor_mask).mean()),
            float(polar_mask.mean()),
            float(np.mean(atom_surface[amide_mask] > 0.0)) if amide_mask.any() else 0.0,
            float(np.mean(atom_surface[polar_mask] > 0.0)) if polar_mask.any() else 0.0,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), atom_surface.astype(np.float32)


def _index_mask(n_atoms: int, indices: set[int]) -> np.ndarray:
    mask = np.zeros(n_atoms, dtype=bool)
    for idx in indices:
        if idx < n_atoms:
            mask[idx] = True
    return mask


def compute_folding_shielding_features(
    mol: Chem.Mol,
    mol_h: Chem.Mol,
    heavy_atom_indices: np.ndarray,
    conf_ids: list[int],
    distance_matrices: np.ndarray,
    selected_energies: np.ndarray,
    weights: np.ndarray,
    hbond_summary: dict[str, float | bool | str],
    donors: set[int],
    acceptors: set[int],
    amide_atoms: set[int],
    macrocycle_atoms: set[int],
    exposure_feature_method: str = "contact_proxy",
) -> tuple[np.ndarray, np.ndarray, str, bool]:
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0 or distance_matrices.size == 0:
        return (
            np.zeros(MOL_3D_FLOAT_DIM, dtype=np.float32),
            np.zeros((n_atoms, ATOM_3D_FLOAT_DIM), dtype=np.float32),
            "none",
            False,
        )

    weights = _normalise_weights(weights, distance_matrices.shape[0])
    if selected_energies.size and np.isfinite(selected_energies).all():
        relative_energies = selected_energies.astype(np.float32) - float(np.min(selected_energies))
    else:
        relative_energies = np.zeros(distance_matrices.shape[0], dtype=np.float32)
    relative_energy_mean = float(np.sum(relative_energies * weights))
    relative_energy_std = float(
        np.sqrt(np.maximum(np.sum(np.square(relative_energies - relative_energy_mean) * weights), 0.0))
    )
    entropy = _boltzmann_entropy(weights)
    entropy_norm = entropy / max(math.log(max(len(weights), 2)), 1e-6)
    effective_conformer_count = math.exp(entropy) if weights.size else 0.0
    energy_features = np.asarray(
        [
            np.clip(relative_energy_mean / 25.0, 0.0, 10.0),
            np.clip(relative_energy_std / 25.0, 0.0, 10.0),
            np.clip(float(relative_energies.max() - relative_energies.min()) / 25.0, 0.0, 10.0),
            np.clip(entropy_norm, 0.0, 1.0),
            np.clip(effective_conformer_count / max(len(weights), 1), 0.0, 1.0),
        ],
        dtype=np.float32,
    )

    rg_values = np.sqrt(np.maximum(np.square(distance_matrices).sum(axis=(1, 2)) / (2.0 * n_atoms * n_atoms), 0.0))
    max_pair = distance_matrices.max(axis=(1, 2))
    mean_pair = distance_matrices.mean(axis=(1, 2))
    rg_mean = float(np.sum(rg_values * weights))
    rg_std = float(np.sqrt(np.maximum(np.sum(np.square(rg_values - rg_mean) * weights), 0.0)))
    folding_features = np.asarray(
        [
            rg_mean / 20.0,
            float(rg_values.min()) / 20.0,
            rg_std / 20.0,
            float(np.sum(max_pair * weights)) / 20.0,
            float(np.sum(mean_pair * weights)) / 20.0,
            np.clip(n_atoms / max(rg_mean, 1e-3) / 100.0, 0.0, 10.0),
        ],
        dtype=np.float32,
    )

    hbond_features = np.asarray(
        [
            float(hbond_summary["hbond_count_mean"]) / max(n_atoms, 1),
            float(hbond_summary["hbond_count_max"]) / max(n_atoms, 1),
            float(hbond_summary["hbond_occupancy_sum"]) / max(n_atoms, 1),
            float(hbond_summary["fraction_pairs_hbonded"]),
        ],
        dtype=np.float32,
    )

    exposure_features, atom_exposure, exposure_method_used, exposure_method_fallback = compute_exposure_features(
        mol=mol,
        mol_h=mol_h,
        heavy_atom_indices=heavy_atom_indices,
        conf_ids=conf_ids,
        distance_matrices=distance_matrices,
        donors=donors,
        acceptors=acceptors,
        amide_atoms=amide_atoms,
        macrocycle_atoms=macrocycle_atoms,
        weights=weights,
        exposure_feature_method=exposure_feature_method,
    )
    macrocycle_rg = 0.0
    macrocycle_compactness = 0.0
    macrocycle_atoms_sorted = sorted(idx for idx in macrocycle_atoms if idx < n_atoms)
    if len(macrocycle_atoms_sorted) >= 2:
        sub = distance_matrices[:, macrocycle_atoms_sorted][:, :, macrocycle_atoms_sorted]
        macro_rg_values = np.sqrt(
            np.maximum(np.square(sub).sum(axis=(1, 2)) / (2.0 * len(macrocycle_atoms_sorted) ** 2), 0.0)
        )
        macrocycle_rg_mean = float(np.sum(macro_rg_values * weights))
        macrocycle_rg = macrocycle_rg_mean / 20.0
        macrocycle_compactness = np.clip(
            len(macrocycle_atoms_sorted) / max(macrocycle_rg_mean, 1e-3) / 100.0,
            0.0,
            10.0,
        )
    macro_features = np.asarray(
        [
            len(macrocycle_atoms_sorted) / max(n_atoms, 1),
            macrocycle_rg,
            macrocycle_compactness,
            exposure_features[9],
            exposure_features[13],
            exposure_features[14],
        ],
        dtype=np.float32,
    )

    mol_features = np.concatenate(
        [
            energy_features,
            folding_features,
            hbond_features,
            exposure_features[:8],
            macro_features,
        ]
    ).astype(np.float32)
    if mol_features.shape[0] != MOL_3D_FLOAT_DIM:
        raise RuntimeError(f"Expected {MOL_3D_FLOAT_DIM} molecule 3D features, got {mol_features.shape[0]}.")

    atom_mean_distance = _weighted_mean(distance_matrices.mean(axis=2), weights, axis=0)
    atom_min_distance = np.min(np.where(distance_matrices > 0.0, distance_matrices, np.inf), axis=(0, 2))
    atom_min_distance = np.nan_to_num(atom_min_distance, nan=0.0, posinf=0.0)
    atom_max_distance = np.max(distance_matrices, axis=(0, 2))
    atom_contact_count = _weighted_mean((distance_matrices < 6.0).sum(axis=-1) - 1.0, weights, axis=0)
    atom_features = np.stack(
        [
            np.clip(atom_mean_distance, 0.0, 20.0) / 20.0,
            np.clip(atom_min_distance, 0.0, 20.0) / 20.0,
            np.clip(atom_max_distance, 0.0, 20.0) / 20.0,
            np.clip(atom_contact_count / max(n_atoms - 1, 1), 0.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    return (
        np.nan_to_num(mol_features, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(atom_features, nan=0.0, posinf=0.0, neginf=0.0),
        exposure_method_used,
        exposure_method_fallback,
    )


def compute_conformer_features(smiles: str, config: ConformerConfig) -> ConformerFeatures:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    n_atoms = mol.GetNumAtoms()
    try:
        mol_h, conf_ids, atom_indices = generate_3d_conformers(mol, config)
        if not conf_ids:
            warnings.warn(f"No conformers were generated for SMILES: {smiles[:80]}", RuntimeWarning)
            return zero_conformer_features(n_atoms)

        energies, forcefield_used, forcefield_fallback = optimize_conformers(
            mol_h, conf_ids, config
        )
        selected_conf_ids = select_low_energy_conformers(conf_ids, energies, config)
        if not selected_conf_ids:
            warnings.warn(f"No low-energy conformers were selected for SMILES: {smiles[:80]}", RuntimeWarning)
            return zero_conformer_features(n_atoms)

        selected_positions = [conf_ids.index(conf_id) for conf_id in selected_conf_ids]
        selected_energies = energies[selected_positions]
        conformer_weights, aggregation_mode_used, aggregation_fallback = compute_conformer_aggregation_weights(
            selected_energies,
            config.aggregation_config,
            forcefield_used=forcefield_used,
        )
        distance_matrices = compute_conformer_distance_matrices(mol_h, atom_indices, selected_conf_ids)
        donors, acceptors = feature_atom_sets(mol)
        amide_atoms = amide_atom_set(mol)
        _, _, _, macrocycle_atoms = ring_matrices(mol)
        graph_distance_matrix = Chem.GetDistanceMatrix(mol).astype(np.float32)
        pair_3d, hbond_summary = compute_3d_pair_features(
            distance_matrices=distance_matrices,
            graph_distance_matrix=graph_distance_matrix,
            mol=mol,
            donors=donors,
            acceptors=acceptors,
            amide_atoms=amide_atoms,
            weights=conformer_weights,
            mol_h=mol_h,
            conf_ids=selected_conf_ids,
            hbond_geometry_mode=config.hbond_geometry_mode,
        )
        mol_3d, atom_3d, exposure_method_used, exposure_method_fallback = compute_folding_shielding_features(
            mol=mol,
            mol_h=mol_h,
            heavy_atom_indices=atom_indices,
            conf_ids=selected_conf_ids,
            distance_matrices=distance_matrices,
            selected_energies=selected_energies,
            weights=conformer_weights,
            hbond_summary=hbond_summary,
            donors=donors,
            acceptors=acceptors,
            amide_atoms=amide_atoms,
            macrocycle_atoms=macrocycle_atoms,
            exposure_feature_method=config.exposure_feature_method,
        )
        return ConformerFeatures(
            conformer_success=True,
            n_conformers=len(selected_conf_ids),
            conformer_energies=selected_energies.astype(np.float32),
            conformer_weights=conformer_weights.astype(np.float32),
            aggregation_mode_used=aggregation_mode_used,
            aggregation_fallback=aggregation_fallback,
            forcefield_used=forcefield_used,
            forcefield_fallback=forcefield_fallback,
            exposure_method_used=exposure_method_used,
            exposure_method_fallback=exposure_method_fallback,
            hbond_geometry_mode_used=str(hbond_summary["hbond_geometry_mode_used"]),
            hbond_geometry_fallback=bool(hbond_summary["hbond_geometry_fallback"]),
            pair_3d_float=pair_3d,
            mol_3d_float=mol_3d,
            atom_3d_float=atom_3d,
        )
    except Exception as exc:
        warnings.warn(
            f"3D conformer feature generation failed for SMILES {smiles[:80]}: {exc}",
            RuntimeWarning,
        )
        return zero_conformer_features(n_atoms)


def get_conformer_cache_key(smiles: str, config: ConformerConfig) -> str:
    mol = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else smiles
    payload = {
        "canonical_smiles": canonical,
        "num_conformers": config.num_conformers,
        "max_conformers": config.max_conformers,
        "num_lowest_energy_conformers": config.num_lowest_energy_conformers,
        "forcefield": config.optimize_forcefield.upper(),
        "random_seed": config.random_seed,
        "prune_rms_thresh": config.prune_rms_thresh,
        "max_optimization_iters": config.max_optimization_iters,
        "energy_window": config.energy_window,
        "use_chirality": config.use_chirality,
        "aggregation_mode": config.aggregation_mode,
        "boltzmann_temperature": config.boltzmann_temperature,
        "gas_constant_kcal": config.gas_constant_kcal,
        "exposure_feature_method": config.exposure_feature_method,
        "hbond_geometry_mode": config.hbond_geometry_mode,
        "atom_3d_float_dim": ATOM_3D_FLOAT_DIM,
        "pair_3d_float_dim": PAIR_3D_FLOAT_DIM,
        "mol_3d_float_dim": MOL_3D_FLOAT_DIM,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_conformer_features_from_cache(
    cache_dir: Path, cache_key: str
) -> ConformerFeatures | None:
    cache_path = cache_dir / f"{cache_key}.npz"
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            return ConformerFeatures(
               
            )
    except Exception as exc:
        warnings.warn(f"Failed to load conformer cache {cache_path}: {exc}", RuntimeWarning)
        return None


def save_conformer_features_to_cache(
    cache_dir: Path, cache_key: str, features: ConformerFeatures
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cache_key}.npz"
    atom_3d = (
        features.atom_3d_float
        if features.atom_3d_float is not None
        else np.zeros((features.pair_3d_float.shape[0], ATOM_3D_FLOAT_DIM), dtype=np.float32)
    )
    np.savez_compressed(
        cache_path,
        conformer_success=np.asarray(features.conformer_success),
        n_conformers=np.asarray(features.n_conformers, dtype=np.int64),
        conformer_energies=features.conformer_energies.astype(np.float32),
        conformer_weights=features.conformer_weights.astype(np.float32),
        aggregation_mode_used=np.asarray(features.aggregation_mode_used),
        aggregation_fallback=np.asarray(features.aggregation_fallback),
        forcefield_used=np.asarray(features.forcefield_used),
        forcefield_fallback=np.asarray(features.forcefield_fallback),
        exposure_method_used=np.asarray(features.exposure_method_used),
        exposure_method_fallback=np.asarray(features.exposure_method_fallback),
        hbond_geometry_mode_used=np.asarray(features.hbond_geometry_mode_used),
        hbond_geometry_fallback=np.asarray(features.hbond_geometry_fallback),
        pair_3d_float=features.pair_3d_float.astype(np.float32),
        mol_3d_float=features.mol_3d_float.astype(np.float32),
        atom_3d_float=atom_3d.astype(np.float32),
    )
