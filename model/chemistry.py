from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures


FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(
    str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
)
AMIDE_SMARTS = Chem.MolFromSmarts("C(=O)N")


def bool_id(value: bool) -> int:
    return 2 if value else 1


def bucket(value: int, maximum: int) -> int:
    return min(max(int(value), 0), maximum) + 1


def formal_charge_id(charge: int) -> int:
    return min(max(int(charge), -4), 4) + 5


def safe_total_valence(atom: Chem.Atom) -> int:
    try:
        return int(atom.GetTotalValence())
    except RuntimeError:
        return 0


def feature_atom_sets(mol: Chem.Mol) -> tuple[set[int], set[int]]:
    donors: set[int] = set()
    acceptors: set[int] = set()
    for feature in FEATURE_FACTORY.GetFeaturesForMol(mol):
        if feature.GetFamily() == "Donor":
            donors.update(feature.GetAtomIds())
        elif feature.GetFamily() == "Acceptor":
            acceptors.update(feature.GetAtomIds())
    return donors, acceptors


def amide_atom_set(mol: Chem.Mol) -> set[int]:
    if AMIDE_SMARTS is None:
        return set()
    atoms: set[int] = set()
    for match in mol.GetSubstructMatches(AMIDE_SMARTS):
        atoms.update(match)
    return atoms


def ring_matrices(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, np.ndarray, set[int]]:
    n_atoms = mol.GetNumAtoms()
    same_ring = np.zeros((n_atoms, n_atoms), dtype=np.float32)
    same_macrocycle_ring = np.zeros((n_atoms, n_atoms), dtype=np.float32)
    cyclic_distance = np.zeros((n_atoms, n_atoms), dtype=np.float32)
    macrocycle_atoms: set[int] = set()

    for ring in mol.GetRingInfo().AtomRings():
        ring_atoms = list(ring)
        for i in ring_atoms:
            for j in ring_atoms:
                same_ring[i, j] = 1.0

        if len(ring_atoms) >= 8:
            macrocycle_atoms.update(ring_atoms)
            ring_size = len(ring_atoms)
            positions = {atom_idx: position for position, atom_idx in enumerate(ring_atoms)}
           

    return same_ring, same_macrocycle_ring, cyclic_distance, macrocycle_atoms


def compute_gasteiger_charges(mol: Chem.Mol) -> list[float]:
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        return [0.0] * mol.GetNumAtoms()

    charges: list[float] = []
    for atom in mol.GetAtoms():
        charge_text = atom.GetProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else "0"
        try:
            charge = float(charge_text)
        except ValueError:
            charge = 0.0
        if not math.isfinite(charge):
            charge = 0.0
        charges.append(float(np.clip(charge, -2.0, 2.0)))
    return charges


def hydrophobic_atom_mask(mol: Chem.Mol, donors: set[int], acceptors: set[int]) -> np.ndarray:
    mask = np.zeros(mol.GetNumAtoms(), dtype=np.float32)
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
      
    return mask


def polar_atom_mask(mol: Chem.Mol, donors: set[int], acceptors: set[int]) -> np.ndarray:
    mask = np.zeros(mol.GetNumAtoms(), dtype=np.float32)
    for atom in mol.GetAtoms():
        
    return mask
