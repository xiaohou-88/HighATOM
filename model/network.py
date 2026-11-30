from __future__ import annotations

import math

import torch
from torch import nn

from model.constants import (
    ASSAY_TYPE_TO_ID,
    ATOM_3D_FLOAT_DIM,
    ATOM_CATEGORICAL_SPECS,
    ATOM_FLOAT_DIM,
    Feature3DFlags,
    MOL_3D_FLOAT_DIM,
    MOLECULE_CLASS_TO_ID,
    PAIR_2D_FLOAT_DIM,
    PAIR_3D_FLOAT_DIM,
    PAIR_BOND_TYPE_VOCAB_SIZE,
    PAIR_DISTANCE_VOCAB_SIZE,
    resolve_3d_feature_flags,
)


class AtomFeatureEncoder(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(vocab_size, d_model, padding_idx=0)
                for _, vocab_size in ATOM_CATEGORICAL_SPECS
            ]
        )
        self.float_projection = nn.Linear(ATOM_FLOAT_DIM, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, atom_categorical: torch.Tensor, atom_float: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.float_projection(atom_float)
       
        return self.dropout(self.norm(encoded))


class PairFeatureEncoder(nn.Module):
    def __init__(self, d_pair: int, dropout: float, pair_float_dim: int = PAIR_2D_FLOAT_DIM) -> None:
        super().__init__()
        self.distance_embedding = nn.Embedding(PAIR_DISTANCE_VOCAB_SIZE, d_pair)
        self.bond_embedding = nn.Embedding(PAIR_BOND_TYPE_VOCAB_SIZE, d_pair)
        self.float_projection = nn.Linear(pair_float_dim, d_pair)
        self.norm = nn.LayerNorm(d_pair)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        pair_distance: torch.Tensor,
        pair_bond_type: torch.Tensor,
        pair_float: torch.Tensor,
    ) -> torch.Tensor:
        
        return self.dropout(self.norm(encoded))


class Pair3DFeatureEncoder(nn.Module):
    def __init__(self, pair_3d_dim: int, d_pair: int, dropout: float) -> None:
        super().__init__()
        

    def forward(self, pair_3d_float: torch.Tensor) -> torch.Tensor:
        return self.norm(self.projection(pair_3d_float))


class Atom3DFeatureEncoder(nn.Module):
    def __init__(self, atom_3d_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
       
    def forward(self, atom_3d_float: torch.Tensor) -> torch.Tensor:
        return self.encoder(atom_3d_float)


class Molecule3DFeatureEncoder(nn.Module):
    def __init__(self, mol_3d_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        

    def forward(self, mol_3d_float: torch.Tensor) -> torch.Tensor:
        return self.encoder(mol_3d_float)


class PairBiasedSelfAttention(nn.Module):
    def __init__(
        self, d_model: int, d_pair: int, num_heads: int, dropout: float
    ) -> None:
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads.")
        

    def forward(
        
        return context * atom_mask.unsqueeze(-1)


class PairFormerLiteLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        dropout: float,
        ffn_multiplier: int = 4,
    ) -> None:
        super().__init__()
        

    def forward(
        self, single: torch.Tensor, pair: torch.Tensor, atom_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        return single, pair


class AtomPairPermeabilityNet(nn.Module):
    """Pair-biased atom-token transformer with optional conformer-aware features."""

    def __init__(
        self,
      
        debug_3d_gating: bool = False,
    ) -> None:
        super().__init__()
       

    @property
    def atom_3d_scale(self) -> torch.Tensor:
        return torch.sigmoid(self.atom_3d_gate_logit)

    @property
    def pair_3d_scale(self) -> torch.Tensor:
        return torch.sigmoid(self.pair_3d_gate_logit)

    @property
    def mol_3d_scale(self) -> torch.Tensor:
        return torch.sigmoid(self.mol_3d_gate_logit)

    def _resolve_conformer_success(
        self,
        conformer_success: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = reference.shape[0]
        
        return conformer_success.to(device=reference.device, dtype=torch.bool).view(batch_size)

    def _assert_zero_failed_embeddings(
        self,
        embedding: torch.Tensor | None,
        conformer_success: torch.Tensor,
    ) -> None:
        

    def encode_3d_embeddings(
        self,
        atom_3d_float: torch.Tensor | None,
        pair_3d_float: torch.Tensor | None,
        mol_3d_float: torch.Tensor | None,
        conformer_success: torch.Tensor | None,
        atom_reference: torch.Tensor,
        pair_reference: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        
        return atom_3d_embedding, pair_3d_embedding, mol_3d_embedding

    def forward(
        self,
        atom_categorical: torch.Tensor,
        atom_float: torch.Tensor,
        pair_distance: torch.Tensor,
        pair_bond_type: torch.Tensor,
        pair_float: torch.Tensor,
        atom_mask: torch.Tensor,
        molecule_class: torch.Tensor,
        assay_type: torch.Tensor,
        pair_3d_float: torch.Tensor | None = None,
        mol_3d_float: torch.Tensor | None = None,
        atom_3d_float: torch.Tensor | None = None,
        conformer_success: torch.Tensor | None = None,
    ) -> torch.Tensor:
        
        return self.regression_head(conditioned).squeeze(-1)


def _safe_logit(value: float) -> float:
    clipped = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))
