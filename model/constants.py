from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem


MOLECULE_CLASS_TO_ID = {
    "small_molecule": 0,
    "non_peptidic_macrocycle": 1,
    "cyclic_peptide": 2,
}
ASSAY_TYPE_TO_ID = {"PAMPA": 0, "Caco-2": 1}

MODEL_INPUT_COLUMNS = [
    "canonical_smiles",
    "molecule_class",
    "assay_type",
    "y_log_permeability",
    "fold",
]
TARGET_COLUMN_ALIASES = {
    "canonical_smiles": ("canonical_smiles", "Standardise_SMILES"),
    "molecule_class": ("molecule_class",),
    "assay_type": ("assay_type", "Assay"),
    "y_log_permeability": ("y_log_permeability", "Standardized_Value"),
    "fold": ("fold",),
}

MAX_DISTANCE_BUCKET = 16
PAIR_DISTANCE_VOCAB_SIZE = MAX_DISTANCE_BUCKET + 2
PAIR_BOND_TYPE_VOCAB_SIZE = 6

PAIR_2D_FLOAT_DIM = 9
PAIR_3D_FLOAT_DIM = 19
PAIR_FLOAT_DIM = PAIR_2D_FLOAT_DIM
MOL_3D_FLOAT_DIM = 29
ATOM_3D_FLOAT_DIM = 4

CONFORMER_FEATURE_MODES = (
    "none",
    "pair_distance",
    "pair_distance_hbond",
    "mol3d",
    "full",
)
PAIR_3D_DISTANCE_FEATURE_SLICE = slice(0, 11)
PAIR_3D_HBOND_FEATURE_SLICE = slice(11, 16)
PAIR_3D_FULL_FEATURE_SLICE = slice(0, PAIR_3D_FLOAT_DIM)


@dataclass(frozen=True)
class Feature3DFlags:
    use_atom_3d: bool
    use_pair_distance: bool
    use_pair_hbond: bool
    use_pair_shielding: bool
    use_mol_3d: bool

    @property
    def use_pair_3d(self) -> bool:
        return self.use_pair_distance or self.use_pair_hbond or self.use_pair_shielding

    @property
    def any_enabled(self) -> bool:
        return self.use_atom_3d or self.use_pair_3d or self.use_mol_3d

    @property
    def pair_feature_indices(self) -> tuple[int, ...]:
        indices: list[int] = []
        if self.use_pair_distance:
            indices.extend(range(PAIR_3D_DISTANCE_FEATURE_SLICE.start, PAIR_3D_DISTANCE_FEATURE_SLICE.stop))
        if self.use_pair_hbond:
            indices.extend(range(PAIR_3D_HBOND_FEATURE_SLICE.start, PAIR_3D_HBOND_FEATURE_SLICE.stop))
        if self.use_pair_shielding:
            indices.extend(range(16, PAIR_3D_FLOAT_DIM))
        return tuple(dict.fromkeys(indices))


def resolve_3d_feature_flags(feature_mode: str) -> Feature3DFlags:
    if feature_mode == "none":
        return Feature3DFlags(
            use_atom_3d=False,
            use_pair_distance=False,
            use_pair_hbond=False,
            use_pair_shielding=False,
            use_mol_3d=False,
        )
    if feature_mode == "pair_distance":
        return Feature3DFlags(
            use_atom_3d=False,
            use_pair_distance=True,
            use_pair_hbond=False,
            use_pair_shielding=False,
            use_mol_3d=False,
        )
    if feature_mode == "pair_distance_hbond":
        return Feature3DFlags(
            use_atom_3d=False,
            use_pair_distance=True,
            use_pair_hbond=True,
            use_pair_shielding=False,
            use_mol_3d=False,
        )
    if feature_mode == "mol3d":
        return Feature3DFlags(
            use_atom_3d=False,
            use_pair_distance=False,
            use_pair_hbond=False,
            use_pair_shielding=False,
            use_mol_3d=True,
        )
    if feature_mode == "full":
        return Feature3DFlags(
            use_atom_3d=True,
            use_pair_distance=True,
            use_pair_hbond=True,
            use_pair_shielding=True,
            use_mol_3d=True,
        )
    raise ValueError(f"Unknown 3D feature mode: {feature_mode}")


ATOM_3D_FLOAT_FEATURE_NAMES = [
    "weighted_atom_distance_mean_norm",
    "atom_distance_min_norm",
    "atom_distance_max_norm",
    "weighted_contact6_fraction",
]

PAIR_3D_FLOAT_FEATURE_NAMES = [
    "distance_min_norm",
    "weighted_distance_mean_norm",
    "weighted_distance_std_norm",
    "distance_max_norm",
    "inverse_weighted_distance_mean",
    "weighted_contact4_probability",
    "weighted_contact6_probability",
    "weighted_contact8_probability",
    "topology_distance_norm",
    "topology_contact6_delta",
    "long_range_close_contact",
    "donor_acceptor_possible",
    "hbond_distance_min_norm",
    "weighted_hbond_distance_mean_norm",
    "hbond_proximity_or_geometry_occupancy",
    "hbond_geometry_score",
    "amide_amide_close5_probability",
    "amide_hydrophobic_close5_probability",
    "amide_polar_close5_probability",
]

MOL_3D_FLOAT_FEATURE_NAMES = [
    "relative_energy_mean_norm",
    "relative_energy_std_norm",
    "relative_energy_range_norm",
    "boltzmann_entropy_norm",
    "effective_conformer_count_norm",
    "weighted_radius_of_gyration_norm",
    "radius_of_gyration_min_norm",
    "radius_of_gyration_std_norm",
    "weighted_max_pair_distance_norm",
    "weighted_mean_pair_distance_norm",
    "compactness",
    "hbond_count_mean_per_atom",
    "hbond_count_max_per_atom",
    "hbond_occupancy_sum_per_atom",
    "fraction_pairs_hbonded",
    "contact_exposure_proxy_total_norm",
    "polar_exposure_proxy_norm",
    "nonpolar_exposure_proxy_norm",
    "polar_exposure_proxy_fraction",
    "donor_exposure_proxy_fraction",
    "acceptor_exposure_proxy_fraction",
    "amide_exposure_proxy_fraction",
    "polar_shielding_proxy",
    "macrocycle_atom_fraction",
    "macrocycle_radius_of_gyration_norm",
    "macrocycle_compactness",
    "macrocycle_polar_exposure_proxy_fraction",
    "amide_exposed_fraction",
    "polar_exposed_fraction",
]

ATOM_CATEGORICAL_SPECS = [
    ("atomic_number", 119),
    ("degree", 9),
    ("formal_charge", 10),
    ("hybridization", 8),
    ("chiral_tag", 5),
    ("total_valence", 9),
    ("total_num_hs", 6),
    ("is_aromatic", 3),
    ("is_in_ring", 3),
    ("is_macrocycle_atom", 3),
    ("is_hbond_donor", 3),
    ("is_hbond_acceptor", 3),
    ("is_amide_atom", 3),
]
ATOM_FLOAT_DIM = 2

HYBRIDIZATION_TO_ID = {
    Chem.HybridizationType.S: 1,
    Chem.HybridizationType.SP: 2,
    Chem.HybridizationType.SP2: 3,
    Chem.HybridizationType.SP3: 4,
    Chem.HybridizationType.SP3D: 5,
    Chem.HybridizationType.SP3D2: 6,
}
CHIRAL_TAG_TO_ID = {
    Chem.ChiralType.CHI_UNSPECIFIED: 1,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: 2,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 3,
    Chem.ChiralType.CHI_OTHER: 4,
}
BOND_TYPE_TO_ID = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
