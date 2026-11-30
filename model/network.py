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
        for index, embedding in enumerate(self.embeddings):
            encoded = encoded + embedding(atom_categorical[..., index])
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
        encoded = (
            self.distance_embedding(pair_distance)
            + self.bond_embedding(pair_bond_type)
            + self.float_projection(pair_float)
        )
        return self.dropout(self.norm(encoded))


class Pair3DFeatureEncoder(nn.Module):
    def __init__(self, pair_3d_dim: int, d_pair: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(pair_3d_dim),
            nn.Linear(pair_3d_dim, d_pair, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_pair, d_pair, bias=False),
        )
        self.norm = nn.LayerNorm(d_pair)

    def forward(self, pair_3d_float: torch.Tensor) -> torch.Tensor:
        return self.norm(self.projection(pair_3d_float))


class Atom3DFeatureEncoder(nn.Module):
    def __init__(self, atom_3d_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(atom_3d_dim, d_model, bias=False),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model, bias=False),
        )

    def forward(self, atom_3d_float: torch.Tensor) -> torch.Tensor:
        return self.encoder(atom_3d_float)


class Molecule3DFeatureEncoder(nn.Module):
    def __init__(self, mol_3d_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(mol_3d_dim),
            nn.Linear(mol_3d_dim, d_model, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model, bias=False),
            nn.LayerNorm(d_model),
        )

    def forward(self, mol_3d_float: torch.Tensor) -> torch.Tensor:
        return self.encoder(mol_3d_float)


class PairBiasedSelfAttention(nn.Module):
    def __init__(
        self, d_model: int, d_pair: int, num_heads: int, dropout: float
    ) -> None:
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads.")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.pair_bias = nn.Linear(d_pair, num_heads, bias=False)
        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, single: torch.Tensor, pair: torch.Tensor, atom_mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, n_atoms, d_model = single.shape
        qkv = self.qkv(single)
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.view(batch_size, n_atoms, self.num_heads, self.head_dim).transpose(
            1, 2
        )
        key = key.view(batch_size, n_atoms, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, n_atoms, self.num_heads, self.head_dim).transpose(
            1, 2
        )

        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)
        scores = scores + self.pair_bias(pair).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~atom_mask[:, None, None, :], -1e9)
        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        context = torch.matmul(attention, value)
        context = context.transpose(1, 2).contiguous().view(batch_size, n_atoms, d_model)
        context = self.out_projection(context)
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
        self.single_norm_attention = nn.LayerNorm(d_model)
        self.attention = PairBiasedSelfAttention(d_model, d_pair, num_heads, dropout)
        self.single_norm_ffn = nn.LayerNorm(d_model)
        self.single_ffn = nn.Sequential(
            nn.Linear(d_model, ffn_multiplier * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_multiplier * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.pair_norm = nn.LayerNorm(d_pair)
        self.pair_transition = nn.Sequential(
            nn.Linear(d_pair, ffn_multiplier * d_pair),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_multiplier * d_pair, d_pair),
            nn.Dropout(dropout),
        )

    def forward(
        self, single: torch.Tensor, pair: torch.Tensor, atom_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        single = single + self.attention(
            self.single_norm_attention(single), pair, atom_mask
        )
        single = single + self.single_ffn(self.single_norm_ffn(single))
        single = single * atom_mask.unsqueeze(-1)

        pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
        pair = pair + self.pair_transition(self.pair_norm(pair)) * pair_mask.unsqueeze(-1)
        return single, pair


class AtomPairPermeabilityNet(nn.Module):
    """Pair-biased atom-token transformer with optional conformer-aware features."""

    def __init__(
        self,
        d_model: int = 128,
        d_pair: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
        use_3d_conformer_features: bool = False,
        feature_mode_3d: str = "none",
        use_atom_3d_features: bool | None = None,
        pair_3d_dim: int = PAIR_3D_FLOAT_DIM,
        mol_3d_dim: int = MOL_3D_FLOAT_DIM,
        atom_3d_dim: int = ATOM_3D_FLOAT_DIM,
        atom_3d_gate_initial_value: float = 0.119202922,
        pair_3d_gate_initial_value: float = 0.119202922,
        mol_3d_gate_initial_value: float = 0.119202922,
        debug_3d_gating: bool = False,
    ) -> None:
        super().__init__()
        mode_flags = resolve_3d_feature_flags(feature_mode_3d)
        if use_atom_3d_features is not None:
            mode_flags = Feature3DFlags(
                use_atom_3d=bool(use_atom_3d_features) and feature_mode_3d != "none",
                use_pair_distance=mode_flags.use_pair_distance,
                use_pair_hbond=mode_flags.use_pair_hbond,
                use_pair_shielding=mode_flags.use_pair_shielding,
                use_mol_3d=mode_flags.use_mol_3d,
            )

        self.use_3d_conformer_features = bool(use_3d_conformer_features and mode_flags.any_enabled)
        self.feature_mode_3d = feature_mode_3d
        self.feature_3d_flags = mode_flags if self.use_3d_conformer_features else resolve_3d_feature_flags("none")
        self.use_atom_3d_features = self.feature_3d_flags.use_atom_3d
        self.use_pair_3d_features = self.feature_3d_flags.use_pair_3d
        self.use_mol_3d_features = self.feature_3d_flags.use_mol_3d
        self.pair_3d_dim = pair_3d_dim
        self.mol_3d_dim = mol_3d_dim
        self.atom_3d_dim = atom_3d_dim
        self.debug_3d_gating = debug_3d_gating
        self.register_buffer(
            "pair_3d_feature_indices",
            torch.tensor(self.feature_3d_flags.pair_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.atom_encoder = AtomFeatureEncoder(d_model=d_model, dropout=dropout)
        self.pair_encoder = PairFeatureEncoder(d_pair=d_pair, dropout=dropout)
        if self.use_atom_3d_features:
            self.atom3d_encoder = Atom3DFeatureEncoder(
                atom_3d_dim=atom_3d_dim, d_model=d_model, dropout=dropout
            )
            self.atom_3d_gate_logit = nn.Parameter(
                torch.tensor(_safe_logit(atom_3d_gate_initial_value), dtype=torch.float32)
            )
        if self.use_pair_3d_features:
            self.pair3d_encoder = Pair3DFeatureEncoder(
                pair_3d_dim=len(self.feature_3d_flags.pair_feature_indices),
                d_pair=d_pair,
                dropout=dropout,
            )
            self.pair_3d_gate_logit = nn.Parameter(
                torch.tensor(_safe_logit(pair_3d_gate_initial_value), dtype=torch.float32)
            )
        if self.use_mol_3d_features:
            self.mol3d_encoder = Molecule3DFeatureEncoder(
                mol_3d_dim=mol_3d_dim, d_model=d_model, dropout=dropout
            )
            self.mol_3d_gate_logit = nn.Parameter(
                torch.tensor(_safe_logit(mol_3d_gate_initial_value), dtype=torch.float32)
            )
        self.layers = nn.ModuleList(
            [
                PairFormerLiteLayer(
                    d_model=d_model,
                    d_pair=d_pair,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.pool_score = nn.Linear(d_model, 1)
        self.molecule_class_embedding = nn.Embedding(len(MOLECULE_CLASS_TO_ID), d_model)
        self.assay_type_embedding = nn.Embedding(len(ASSAY_TYPE_TO_ID), d_model)
        regression_input_dim = 4 * d_model if self.use_mol_3d_features else 3 * d_model
        self.regression_head = nn.Sequential(
            nn.LayerNorm(regression_input_dim),
            nn.Linear(regression_input_dim, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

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
        if conformer_success is None:
            return torch.ones(batch_size, dtype=torch.bool, device=reference.device)
        return conformer_success.to(device=reference.device, dtype=torch.bool).view(batch_size)

    def _assert_zero_failed_embeddings(
        self,
        embedding: torch.Tensor | None,
        conformer_success: torch.Tensor,
    ) -> None:
        if not self.debug_3d_gating or embedding is None or bool(conformer_success.all()):
            return
        failed = ~conformer_success
        assert torch.allclose(
            embedding[failed],
            torch.zeros_like(embedding[failed]),
        )

    def encode_3d_embeddings(
        self,
        atom_3d_float: torch.Tensor | None,
        pair_3d_float: torch.Tensor | None,
        mol_3d_float: torch.Tensor | None,
        conformer_success: torch.Tensor | None,
        atom_reference: torch.Tensor,
        pair_reference: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        conformer_success = self._resolve_conformer_success(
            conformer_success, atom_reference
        )
        conformer_gate = conformer_success.float()
        atom_3d_gate = conformer_gate[:, None, None]
        pair_3d_gate = conformer_gate[:, None, None, None]
        mol_3d_gate = conformer_gate[:, None]

        atom_3d_embedding = None
        if self.use_atom_3d_features:
            if atom_3d_float is None:
                atom_3d_float = atom_reference.new_zeros(
                    atom_reference.shape[0], atom_reference.shape[1], self.atom_3d_dim
                )
            atom_3d_embedding = self.atom3d_encoder(atom_3d_float)
            atom_3d_embedding = atom_3d_embedding * atom_3d_gate

        pair_3d_embedding = None
        if self.use_pair_3d_features:
            if pair_3d_float is None:
                pair_3d_float = pair_reference.new_zeros(
                    pair_reference.shape[0],
                    pair_reference.shape[1],
                    pair_reference.shape[2],
                    self.pair_3d_dim,
                )
            pair_3d_selected = pair_3d_float.index_select(
                dim=-1, index=self.pair_3d_feature_indices
            )
            pair_3d_embedding = self.pair3d_encoder(pair_3d_selected)
            pair_3d_embedding = pair_3d_embedding * pair_3d_gate

        mol_3d_embedding = None
        if self.use_mol_3d_features:
            if mol_3d_float is None:
                mol_3d_float = atom_reference.new_zeros(
                    atom_reference.shape[0], self.mol_3d_dim
                )
            mol_3d_embedding = self.mol3d_encoder(mol_3d_float)
            mol_3d_embedding = mol_3d_embedding * mol_3d_gate

        self._assert_zero_failed_embeddings(atom_3d_embedding, conformer_success)
        self._assert_zero_failed_embeddings(pair_3d_embedding, conformer_success)
        self._assert_zero_failed_embeddings(mol_3d_embedding, conformer_success)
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
        single_2d = self.atom_encoder(atom_categorical, atom_float)
        atom_3d_embedding, pair_3d_embedding, mol_3d_embedding = self.encode_3d_embeddings(
            atom_3d_float=atom_3d_float,
            pair_3d_float=pair_3d_float,
            mol_3d_float=mol_3d_float,
            conformer_success=conformer_success,
            atom_reference=single_2d,
            pair_reference=pair_float,
        )
        if atom_3d_embedding is not None:
            single = single_2d + self.atom_3d_scale * atom_3d_embedding
        else:
            single = single_2d
        single = single * atom_mask.unsqueeze(-1)
        pair = self.pair_encoder(pair_distance, pair_bond_type, pair_float)
        if pair_3d_embedding is not None:
            pair = pair + self.pair_3d_scale * pair_3d_embedding

        for layer in self.layers:
            single, pair = layer(single, pair, atom_mask)

        pool_logits = self.pool_score(single).squeeze(-1)
        pool_logits = pool_logits.masked_fill(~atom_mask, -1e9)
        pool_weights = torch.softmax(pool_logits, dim=-1).unsqueeze(-1)
        pooled = torch.sum(pool_weights * single, dim=1)

        conditioned_parts = [pooled]
        if mol_3d_embedding is not None:
            conditioned_parts.append(self.mol_3d_scale * mol_3d_embedding)
        conditioned_parts.extend(
            [
                self.molecule_class_embedding(molecule_class),
                self.assay_type_embedding(assay_type),
            ]
        )
        conditioned = torch.cat(conditioned_parts, dim=-1)
        return self.regression_head(conditioned).squeeze(-1)


def _safe_logit(value: float) -> float:
    clipped = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))
