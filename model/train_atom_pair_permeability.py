from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.atom_pair_permeability import (  # noqa: E402
    CONFORMER_FEATURE_MODES,
    AtomPairPermeabilityNet,
    ConformerConfig,
    MODEL_INPUT_COLUMNS,
    PermeabilityDataset,
    collate_permeability_batch,
    feature_scalers_to_dict,
    fit_3d_feature_scalers,
    load_permeability_frame,
    save_3d_feature_scalers,
    summarize_conformer_quality,
)
from model.permeability_metrics import calculate_metrics, make_prediction_frame  # noqa: E402


DEFAULT_DATA = REPO_ROOT / "data" / "processed_permeability" / "permeability_5fold.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "atom_pair_permeability"
DEFAULT_CYCLIC_DATASETS_DIR = REPO_ROOT / "cyclic_peptide_5fold_datasets"
DEFAULT_CONFORMER_CACHE_DIR = DEFAULT_OUTPUT_DIR / "conformer_feature_cache"
FOLD_TRAIN_FILE_PATTERN = re.compile(r"fold_(\d+)_train\.csv$")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def move_batch_to_device(
    batch: dict[str, object], device: torch.device
) -> dict[str, object]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def build_conformer_config(args: argparse.Namespace) -> ConformerConfig:
    return ConformerConfig(
        num_conformers=args.num_conformers,
        max_conformers=args.max_conformers,
        random_seed=args.conformer_random_seed,
        prune_rms_thresh=args.prune_rms_thresh,
        optimize_forcefield=args.conformer_forcefield,
        max_optimization_iters=args.max_optimization_iters,
        energy_window=args.conformer_energy_window,
        num_lowest_energy_conformers=args.num_lowest_energy_conformers,
        use_chirality=args.conformer_use_chirality,
        num_threads=args.conformer_num_threads,
        aggregation_mode=args.conformer_aggregation,
        boltzmann_temperature=args.boltzmann_temperature,
        exposure_feature_method=args.exposure_feature_method,
        hbond_geometry_mode=args.hbond_geometry_mode,
    )


def effective_use_3d(args: argparse.Namespace) -> bool:
    return bool(args.use_3d_conformer_features and args.feature_mode_3d != "none")


def effective_use_atom_3d(args: argparse.Namespace) -> bool:
    if not effective_use_3d(args):
        return False
    if args.use_atom_3d_features is not None:
        return bool(args.use_atom_3d_features)
    return args.feature_mode_3d == "full"


def get_conformer_cache_dir(args: argparse.Namespace) -> Path:
    return Path(args.conformer_cache_dir) if args.conformer_cache_dir else DEFAULT_CONFORMER_CACHE_DIR


def build_model_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "d_model": args.d_model,
        "d_pair": args.d_pair,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "use_3d_conformer_features": effective_use_3d(args),
        "3d_feature_mode": args.feature_mode_3d,
        "feature_mode_3d": args.feature_mode_3d,
        "use_atom_3d_features": effective_use_atom_3d(args),
        "conformer_aggregation": args.conformer_aggregation,
        "boltzmann_temperature": args.boltzmann_temperature,
        "hbond_geometry_mode": args.hbond_geometry_mode,
        "exposure_feature_method": args.exposure_feature_method,
        "normalize_3d_features": args.normalize_3d_features,
        "atom_3d_gate_initial_value": args.atom_3d_gate_initial_value,
        "pair_3d_gate_initial_value": args.pair_3d_gate_initial_value,
        "mol_3d_gate_initial_value": args.mol_3d_gate_initial_value,
        "debug_3d_gating": args.debug_3d_gating,
    }


def build_runtime_metadata(args: argparse.Namespace) -> dict[str, object]:
    conformer_config = build_conformer_config(args)
    return {
        "conformer_config": asdict(conformer_config),
        "model_config": build_model_config(args),
        "effective_use_3d_conformer_features": effective_use_3d(args),
        "conformer_cache_dir_resolved": str(get_conformer_cache_dir(args)),
    }


def build_datasets(
    args: argparse.Namespace,
    train_folds: list[int],
    test_folds: list[int],
    conformer_config: ConformerConfig,
) -> tuple[PermeabilityDataset, PermeabilityDataset]:
    dataset_kwargs = {
        "max_atoms": args.max_atoms,
        "use_3d_conformer_features": effective_use_3d(args),
        "conformer_config": conformer_config,
        "feature_mode": args.feature_mode_3d,
        "cache_3d_features": args.cache_3d_features,
        "conformer_cache_dir": get_conformer_cache_dir(args),
    }
    train_dataset = PermeabilityDataset(
        args.data,
        folds=train_folds,
        limit=args.limit_train,
        **dataset_kwargs,
    )
    test_dataset = PermeabilityDataset(
        args.data,
        folds=test_folds,
        limit=args.limit_val,
        **dataset_kwargs,
    )
    return train_dataset, test_dataset


def build_model(args: argparse.Namespace) -> AtomPairPermeabilityNet:
    return AtomPairPermeabilityNet(
        d_model=args.d_model,
        d_pair=args.d_pair,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_3d_conformer_features=effective_use_3d(args),
        feature_mode_3d=args.feature_mode_3d,
        use_atom_3d_features=effective_use_atom_3d(args),
        atom_3d_gate_initial_value=args.atom_3d_gate_initial_value,
        pair_3d_gate_initial_value=args.pair_3d_gate_initial_value,
        mol_3d_gate_initial_value=args.mol_3d_gate_initial_value,
        debug_3d_gating=args.debug_3d_gating,
    )


def target_statistics(dataset: PermeabilityDataset) -> tuple[float, float]:
    values = np.array([float(row.y_log_permeability) for row in dataset.rows])
    mean = float(values.mean())
    std = float(values.std())
    if not math.isfinite(std) or std < 1e-8:
        std = 1.0
    return mean, std


def make_loader(
    dataset: PermeabilityDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_permeability_batch,
        pin_memory=device.type == "cuda",
    )


def forward_model(
    model: AtomPairPermeabilityNet, batch: dict[str, torch.Tensor]
) -> torch.Tensor:
    return model(
        atom_categorical=batch["atom_categorical"],
        atom_float=batch["atom_float"],
        pair_distance=batch["pair_distance"],
        pair_bond_type=batch["pair_bond_type"],
        pair_float=batch["pair_float"],
        atom_mask=batch["atom_mask"],
        molecule_class=batch["molecule_class"],
        assay_type=batch["assay_type"],
        pair_3d_float=batch["pair_3d_float"],
        mol_3d_float=batch["mol_3d_float"],
        atom_3d_float=batch["atom_3d_float"],
        conformer_success=batch["conformer_success"],
    )


def _conformer_summary(
    success_values: list[np.ndarray], n_conformer_values: list[np.ndarray]
) -> dict[str, float]:
    if not success_values:
        return {"conformer_success_rate": 0.0, "mean_n_conformers": 0.0}
    success = np.concatenate(success_values).astype(np.float32)
    n_conformers = np.concatenate(n_conformer_values).astype(np.float32)
    return {
        "conformer_success_rate": float(success.mean()) if success.size else 0.0,
        "mean_n_conformers": float(n_conformers.mean()) if n_conformers.size else 0.0,
    }


def frontload_test_error_columns(frame: pd.DataFrame) -> pd.DataFrame:
    leading_candidates = [
        "test_mse",
        "test_rmse",
    ]
    leading = [column for column in leading_candidates if column in frame.columns]
    remaining = [column for column in frame.columns if column not in leading]
    return frame[leading + remaining]


def train_one_epoch(
    model: AtomPairPermeabilityNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    target_mean: float,
    target_std: float,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    conformer_success_values: list[np.ndarray] = []
    n_conformer_values: list[np.ndarray] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        target_scaled = (batch["target"] - target_mean) / target_std

        optimizer.zero_grad(set_to_none=True)
        prediction_scaled = forward_model(model, batch)
        loss = loss_fn(prediction_scaled, target_scaled)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        prediction = prediction_scaled.detach() * target_std + target_mean
        predictions.append(prediction.cpu().numpy())
        targets.append(batch["target"].detach().cpu().numpy())
        conformer_success_values.append(batch["conformer_success"].detach().cpu().numpy())
        n_conformer_values.append(batch["n_conformers"].detach().cpu().numpy())

        batch_size = int(batch["target"].shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    return {
        "loss": total_loss / max(total_samples, 1),
        **calculate_metrics(y_true, y_pred),
        **_conformer_summary(conformer_success_values, n_conformer_values),
    }


@torch.no_grad()
def evaluate(
    model: AtomPairPermeabilityNet,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    target_mean: float,
    target_std: float,
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    sample_indices: list[np.ndarray] = []
    smiles_values: list[str] = []
    molecule_class_values: list[np.ndarray] = []
    assay_type_values: list[np.ndarray] = []
    conformer_success_values: list[np.ndarray] = []
    n_conformer_values: list[np.ndarray] = []
    forcefield_used_values: list[str] = []
    forcefield_fallback_values: list[np.ndarray] = []
    aggregation_mode_used_values: list[str] = []
    aggregation_fallback_values: list[np.ndarray] = []
    exposure_method_used_values: list[str] = []
    exposure_method_fallback_values: list[np.ndarray] = []
    hbond_geometry_mode_used_values: list[str] = []
    hbond_geometry_fallback_values: list[np.ndarray] = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        target_scaled = (batch["target"] - target_mean) / target_std
        prediction_scaled = forward_model(model, batch)
        loss = loss_fn(prediction_scaled, target_scaled)

        prediction = prediction_scaled * target_std + target_mean
        predictions.append(prediction.detach().cpu().numpy())
        targets.append(batch["target"].detach().cpu().numpy())
        sample_indices.append(batch["sample_index"].detach().cpu().numpy())
        smiles_values.extend(batch["smiles"])
        molecule_class_values.append(batch["molecule_class"].detach().cpu().numpy())
        assay_type_values.append(batch["assay_type"].detach().cpu().numpy())
        conformer_success_values.append(batch["conformer_success"].detach().cpu().numpy())
        n_conformer_values.append(batch["n_conformers"].detach().cpu().numpy())
        forcefield_used_values.extend(batch["forcefield_used"])
        forcefield_fallback_values.append(batch["forcefield_fallback"].detach().cpu().numpy())
        aggregation_mode_used_values.extend(batch["aggregation_mode_used"])
        aggregation_fallback_values.append(batch["aggregation_fallback"].detach().cpu().numpy())
        exposure_method_used_values.extend(batch["exposure_method_used"])
        exposure_method_fallback_values.append(
            batch["exposure_method_fallback"].detach().cpu().numpy()
        )
        hbond_geometry_mode_used_values.extend(batch["hbond_geometry_mode_used"])
        hbond_geometry_fallback_values.append(
            batch["hbond_geometry_fallback"].detach().cpu().numpy()
        )

        batch_size = int(batch["target"].shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    conformer_success = np.concatenate(conformer_success_values)
    n_conformers = np.concatenate(n_conformer_values)
    metrics = {
        "loss": total_loss / max(total_samples, 1),
        **calculate_metrics(y_true, y_pred),
        **_conformer_summary(conformer_success_values, n_conformer_values),
    }
    return metrics, make_prediction_frame(
        y_true,
        y_pred,
        sample_index=np.concatenate(sample_indices),
        smiles=smiles_values,
        molecule_class=np.concatenate(molecule_class_values),
        assay_type=np.concatenate(assay_type_values),
        conformer_success=conformer_success,
        n_conformers=n_conformers,
        forcefield_used=forcefield_used_values,
        forcefield_fallback=np.concatenate(forcefield_fallback_values),
        aggregation_mode_used=aggregation_mode_used_values,
        aggregation_fallback=np.concatenate(aggregation_fallback_values),
        exposure_method_used=exposure_method_used_values,
        exposure_method_fallback=np.concatenate(exposure_method_fallback_values),
        hbond_geometry_mode_used=hbond_geometry_mode_used_values,
        hbond_geometry_fallback=np.concatenate(hbond_geometry_fallback_values),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AtomPairPermeabilityNet on the unified permeability folds."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset label used in output summaries for explicit train/test CSV mode.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_CYCLIC_DATASETS_DIR,
        help="Root directory containing cyclic peptide train/test fold datasets.",
    )
    parser.add_argument(
        "--run-cyclic-datasets",
        action="store_true",
        help="Run every dataset under dataset-root that has fold_N_train.csv and fold_N_test.csv.",
    )
    parser.add_argument(
        "--dataset-filter",
        action="append",
        default=None,
        help="Dataset folder name to include when --run-cyclic-datasets is used. Can be repeated.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under output-dir. Defaults to the current timestamp.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        choices=range(5),
        help="Fold to run. Omit this argument to run all folds 0-4.",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-atoms", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--d-pair", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)

    conformer_group = parser.add_mutually_exclusive_group()
    conformer_group.add_argument(
        "--use-3d-conformer-features",
        dest="use_3d_conformer_features",
        action="store_true",
        help="Enable RDKit conformer-aware 3D pair and molecule features.",
    )
    conformer_group.add_argument(
        "--no-3d-conformer-features",
        dest="use_3d_conformer_features",
        action="store_false",
        help="Disable conformer-aware features and run the 2D baseline.",
    )
    parser.set_defaults(use_3d_conformer_features=False)
    parser.add_argument(
        "--3d-feature-mode",
        dest="feature_mode_3d",
        choices=CONFORMER_FEATURE_MODES,
        default="none",
        help="Ablation mode for conformer-aware features.",
    )
    atom_3d_group = parser.add_mutually_exclusive_group()
    atom_3d_group.add_argument(
        "--use-atom-3d-features",
        dest="use_atom_3d_features",
        action="store_true",
        help="Use atom-level 3D features when 3D features are enabled.",
    )
    atom_3d_group.add_argument(
        "--no-atom-3d-features",
        dest="use_atom_3d_features",
        action="store_false",
        help="Disable atom-level 3D features even when 3D features are enabled.",
    )
    parser.set_defaults(use_atom_3d_features=None)
    parser.add_argument("--num-conformers", type=int, default=20)
    parser.add_argument("--max-conformers", type=int, default=50)
    parser.add_argument("--num-lowest-energy-conformers", type=int, default=5)
    parser.add_argument("--prune-rms-thresh", type=float, default=0.5)
    parser.add_argument("--conformer-forcefield", choices=["MMFF", "UFF"], default="MMFF")
    parser.add_argument("--max-optimization-iters", type=int, default=200)
    parser.add_argument("--conformer-random-seed", type=int, default=42)
    parser.add_argument("--conformer-num-threads", type=int, default=0)
    parser.add_argument("--conformer-energy-window", type=float, default=25.0)
    parser.add_argument(
        "--conformer-aggregation",
        choices=["uniform", "boltzmann"],
        default="uniform",
    )
    parser.add_argument("--boltzmann-temperature", type=float, default=298.15)
    parser.add_argument(
        "--hbond-geometry-mode",
        choices=["distance", "distance_angle"],
        default="distance",
    )
    parser.add_argument(
        "--exposure-feature-method",
        choices=["contact_proxy", "freesasa"],
        default="contact_proxy",
    )
    normalize_group = parser.add_mutually_exclusive_group()
    normalize_group.add_argument(
        "--normalize-3d-features",
        dest="normalize_3d_features",
        action="store_true",
    )
    normalize_group.add_argument(
        "--no-normalize-3d-features",
        dest="normalize_3d_features",
        action="store_false",
    )
    parser.set_defaults(normalize_3d_features=True)
    parser.add_argument("--atom-3d-gate-initial-value", type=float, default=0.119202922)
    parser.add_argument("--pair-3d-gate-initial-value", type=float, default=0.119202922)
    parser.add_argument("--mol-3d-gate-initial-value", type=float, default=0.119202922)
    parser.add_argument(
        "--debug-3d-gating",
        action="store_true",
        help="Assert that failed-conformer samples have exactly zero 3D embeddings.",
    )
    chirality_group = parser.add_mutually_exclusive_group()
    chirality_group.add_argument(
        "--use-conformer-chirality",
        dest="conformer_use_chirality",
        action="store_true",
    )
    chirality_group.add_argument(
        "--no-conformer-chirality",
        dest="conformer_use_chirality",
        action="store_false",
    )
    parser.set_defaults(conformer_use_chirality=True)
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache-3d-features",
        dest="cache_3d_features",
        action="store_true",
        help="Cache conformer features as .npz files.",
    )
    cache_group.add_argument(
        "--no-cache-3d-features",
        dest="cache_3d_features",
        action="store_false",
        help="Disable conformer feature cache.",
    )
    parser.set_defaults(cache_3d_features=True)
    parser.add_argument("--conformer-cache-dir", type=Path, default=None)
    return parser.parse_args()


def run_fold(
    args: argparse.Namespace,
    fold: int,
    device: torch.device,
    run_output_dir: Path,
    run_name: str,
    fold_label: str | None = None,
    train_folds_override: list[int] | None = None,
    test_folds_override: list[int] | None = None,
    seed_offset: int | None = None,
) -> dict[str, float | int | str]:
    set_seed(args.seed + (fold if seed_offset is None else seed_offset))

    train_folds = (
        train_folds_override
        if train_folds_override is not None
        else [candidate for candidate in range(5) if candidate != fold]
    )
   

def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.run_cyclic_datasets:
        run_cyclic_datasets(args, device)
        return

    if (args.train_csv is None) != (args.test_csv is None):
        raise ValueError("--train-csv and --test-csv must be provided together.")

    if args.train_csv is not None and args.test_csv is not None:
        run_name = args.run_name or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_name = args.dataset_name or run_name
        run_output_dir = args.output_dir / run_name
        summary = run_single_explicit_dataset(
            args=args,
            device=device,
            train_csv=args.train_csv,
            test_csv=args.test_csv,
            run_output_dir=run_output_dir,
            run_name=run_name,
            dataset_name=dataset_name,
        )
        frontload_test_error_columns(pd.DataFrame([summary])).to_csv(
            run_output_dir / "dataset_summary.csv", index=False
        )
        print(f"\nExplicit train/test run finished. Outputs written to: {run_output_dir}")
        return

    load_permeability_frame(args.data, require_fold=True)

    run_name = args.run_name or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = args.output_dir / run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)

    folds_to_run = list(range(5)) if args.fold is None else [args.fold]
    write_run_config(args, run_output_dir, run_name, folds_to_run, device)

    print(f"Device: {device}")
    print(f"Run folder: {run_output_dir}")
    print(f"Folds to run: {folds_to_run}")

    fold_summaries = [
        run_fold(args, fold, device, run_output_dir, run_name)
        for fold in folds_to_run
    ]
    summary_frame = frontload_test_error_columns(pd.DataFrame(fold_summaries))
    summary_frame.to_csv(run_output_dir / "fold_summary.csv", index=False)

    numeric_summary = summary_frame.drop(columns=["fold"], errors="ignore")
    if not numeric_summary.empty:
        mean_summary = numeric_summary.mean(numeric_only=True).to_frame().T
        mean_summary.insert(0, "fold", "mean")
        mean_summary = frontload_test_error_columns(mean_summary)
        mean_summary.to_csv(run_output_dir / "fold_summary_mean.csv", index=False)

    print(f"\nAll requested folds finished. Outputs written to: {run_output_dir}")


if __name__ == "__main__":
    main()
