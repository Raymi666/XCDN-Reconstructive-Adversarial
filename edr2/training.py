from __future__ import annotations

import inspect
import math
import signal
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from .common import (
    CAMPAIGN_ROOT,
    CONFIG_DIR,
    RUN_DIR,
    atomic_torch_save,
    capture_rng_state,
    configure_reproducibility,
    environment_record,
    json_dump,
    read_json,
    restore_rng_state,
    sha256_file,
    write_csv,
)
from .data import DatasetBundle, WindowDataset, get_bundle, make_loader, prepare_fold
from .models import build_model


STAGE_ID = {"reconstruction": 0, "joint": 1, "refined": 2}
STOP_REQUESTED = False


def _handle_stop(signum, frame) -> None:
    del signum, frame
    global STOP_REQUESTED
    STOP_REQUESTED = True


def weighted_ce(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    losses = F.cross_entropy(logits, target, reduction="none")
    selected = weights[target]
    return torch.sum(selected * losses) / torch.sum(selected)


def reconstruction_loss(reconstruction: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mechanical = F.mse_loss(reconstruction[:, :-1], x[:, :-1])
    rpm = F.mse_loss(reconstruction[:, -1], x[:, -1])
    return 0.5 * mechanical + 0.5 * rpm, mechanical, rpm


def cross_covariance(z_c: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
    if z_c.shape[0] < 2:
        raise RuntimeError("Cross-covariance requires batch size >= 2")
    centered_c = z_c - z_c.mean(0, keepdim=True)
    centered_d = z_d - z_d.mean(0, keepdim=True)
    covariance = centered_c.T @ centered_d / (z_c.shape[0] - 1)
    return torch.sum(covariance.square()) / (z_c.shape[1] * z_d.shape[1])


def _stage_prefixes(model: torch.nn.Module, stage: str) -> tuple[str, ...]:
    if model.display_name.startswith("CNN"):
        shared = ("feature_extractor", "latent_linear")
        decoder = ("latent_to_decoder", "decoder")
    else:
        shared = ("input_embedding", "encoder_positions", "encoder", "latent_linear")
        decoder = ("latent_to_memory", "decoder_queries", "decoder", "output_projection")
    if stage == "reconstruction":
        return shared + decoder
    if stage == "refined":
        return shared + ("classifier",)
    raise ValueError(stage)


def configure_stage(model: torch.nn.Module, stage: str) -> tuple[list[torch.nn.Parameter], list[Any]]:
    for parameter in model.parameters():
        parameter.requires_grad = stage == "joint"
    if stage != "joint":
        prefixes = _stage_prefixes(model, stage)
        for name, parameter in model.named_parameters():
            if name.startswith(prefixes):
                parameter.requires_grad = True

    hooks: list[Any] = []
    if stage == "refined":
        def mask_context_rows(gradient: torch.Tensor) -> torch.Tensor:
            masked = gradient.clone()
            masked[8:] = 0
            return masked

        hooks.append(model.latent_linear.weight.register_hook(mask_context_rows))
        hooks.append(model.latent_linear.bias.register_hook(mask_context_rows))

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError(f"No trainable parameters for stage {stage}")
    return trainable, hooks


def set_stage_mode(model: torch.nn.Module, stage: str) -> None:
    model.train()
    if stage == "reconstruction":
        for name in ("classifier", "rpm_head", "rpm_bin_adversary", "class_adversary"):
            getattr(model, name).eval()
    elif stage == "refined":
        for name in (
            "latent_to_decoder",
            "latent_to_memory",
            "decoder_queries",
            "decoder",
            "output_projection",
            "rpm_head",
            "rpm_bin_adversary",
            "class_adversary",
        ):
            module = getattr(model, name, None)
            if isinstance(module, torch.nn.Module):
                module.eval()


def stage_epochs(dataset: str, stage: str) -> int:
    if stage == "reconstruction":
        return 10
    if stage == "joint":
        return 120 if dataset == "huang" else 90
    if stage == "refined":
        return 10
    raise ValueError(stage)


def stage_lr(stage: str) -> float:
    return 5e-5 if stage == "refined" else 5e-4


def stage_loss(
    stage: str,
    output: dict[str, Any],
    batch: dict[str, torch.Tensor],
    class_weights: torch.Tensor,
    bin_weights: torch.Tensor,
    joint_progress: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    components: dict[str, torch.Tensor] = {}
    if stage in ("reconstruction", "joint"):
        rec, rec_mech, rec_rpm = reconstruction_loss(output["reconstruction"], batch["x"])
        components.update({"rec": rec, "rec_mechanical": rec_mech, "rec_rpm": rec_rpm})
    if stage == "reconstruction":
        total = components["rec"]
    else:
        cls = weighted_ce(output["logits"], batch["y"], class_weights)
        components["cls"] = cls
        if stage == "refined":
            total = cls
        else:
            rpm = F.mse_loss(output["rpm_hat"], batch["rpm"])
            adv_rpm = weighted_ce(output["rpm_bin_logits"], batch["rpm_bin"], bin_weights)
            adv_class = weighted_ce(output["reverse_class_logits"], batch["y"], class_weights)
            xcov = cross_covariance(output["z_c"], output["z_d"])
            warmup = min(1.0, joint_progress / 0.1)
            total = cls + 0.5 * rpm + components["rec"] + warmup * (
                2.0 * adv_rpm + 1.5 * adv_class + 0.1 * xcov
            )
            components.update(
                {
                    "rpm": rpm,
                    "adv_rpm": adv_rpm,
                    "adv_class": adv_class,
                    "xcov": xcov,
                    "separation_warmup": cls.new_tensor(warmup),
                }
            )
    values = {name: float(value.detach().cpu()) for name, value in components.items()}
    values["total"] = float(total.detach().cpu())
    return total, values


def validation_metrics(model: torch.nn.Module, dataset: WindowDataset, batch_size: int, device: torch.device) -> dict[str, float]:
    loader, _ = make_loader(dataset, batch_size, train=False)
    truth: list[int] = []
    pred: list[int] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            output = model(batch["x"].to(device), 0.0, False)
            truth.extend(batch["y"].numpy().tolist())
            pred.extend(output["logits"].argmax(1).cpu().numpy().tolist())
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
    }


def _optimizer(parameters: list[torch.nn.Parameter], stage: str) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        parameters,
        lr=stage_lr(stage),
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        amsgrad=False,
    )


def train_stage(
    model: torch.nn.Module,
    bundle: DatasetBundle,
    prep: dict[str, Any],
    stage: str,
    seed: int,
    batch_size: int,
    device: torch.device,
    run_dir: Path,
    immutable_hashes: dict[str, str],
    resume: bool,
) -> list[dict[str, Any]]:
    parameters, hooks = configure_stage(model, stage)
    optimizer = _optimizer(parameters, stage)
    state_path = run_dir / f"training_state_{stage}.pt"
    history_path = run_dir / f"history_{stage}.csv"
    histories: list[dict[str, Any]] = []
    start_epoch = start_batch = global_step = 0
    if resume and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["immutable_hashes"] != immutable_hashes:
            raise RuntimeError(f"Resume hash mismatch in {state_path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng_state(state["rng"])
        histories = state["histories"]
        start_epoch = int(state["epoch"])
        start_batch = int(state["next_batch"])
        global_step = int(state["global_step"])
        if state.get("complete"):
            for hook in hooks:
                hook.remove()
            return histories

    epochs = stage_epochs(bundle.name, stage)
    train_dataset = WindowDataset(bundle, prep, bundle.partitions["optimization"])
    val_dataset = WindowDataset(bundle, prep, bundle.partitions["validation"])
    steps_per_epoch = len(train_dataset) // batch_size
    total_joint_steps = steps_per_epoch * stage_epochs(bundle.name, "joint")
    class_weights = torch.tensor(prep["class_weights"], dtype=torch.float32, device=device)
    bin_weights = torch.tensor(prep["rpm_bin_weights"], dtype=torch.float32, device=device)
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    try:
        for epoch in range(start_epoch, epochs):
            shuffle_seed = seed + 100000 * STAGE_ID[stage] + epoch
            loader, loader_audit = make_loader(train_dataset, batch_size, train=True, seed=shuffle_seed)
            set_stage_mode(model, stage)
            totals: defaultdict[str, float] = defaultdict(float)
            count = 0
            epoch_start = time.perf_counter()
            resume_batch = start_batch if epoch == start_epoch else 0
            for batch_index, batch in enumerate(loader):
                if batch_index < resume_batch:
                    continue
                for key in ("x", "y", "rpm", "rpm_bin"):
                    batch[key] = batch[key].to(device)
                progress = global_step / max(1, total_joint_steps) if stage == "joint" else 0.0
                alpha = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0 if stage == "joint" else 0.0
                output = model(batch["x"], alpha, reconstruct=stage != "refined")
                loss, components = stage_loss(stage, output, batch, class_weights, bin_weights, progress)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {stage} epoch {epoch} batch {batch_index}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite gradient norm in {stage}")
                optimizer.step()
                batch_n = int(batch["x"].shape[0])
                for key, value in components.items():
                    totals[key] += value * batch_n
                totals["gradient_norm_preclip"] += float(grad_norm.detach().cpu()) * batch_n
                count += batch_n
                global_step += 1
                if STOP_REQUESTED:
                    atomic_torch_save(
                        {
                            "stage": stage,
                            "epoch": epoch,
                            "next_batch": batch_index + 1,
                            "global_step": global_step,
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "rng": capture_rng_state(),
                            "histories": histories,
                            "immutable_hashes": immutable_hashes,
                            "complete": False,
                            "interrupted": True,
                        },
                        state_path,
                    )
                    raise KeyboardInterrupt(f"Safe checkpoint saved after {stage} batch {batch_index}")
            val = validation_metrics(model, val_dataset, batch_size, device)
            row: dict[str, Any] = {
                "stage": stage,
                "epoch": epoch + 1,
                "shuffle_seed": shuffle_seed,
                "seconds": time.perf_counter() - epoch_start,
                "n_seen": loader_audit["n_seen"],
                "n_dropped": loader_audit["n_dropped"],
                "dropped_sample_ids_hash": loader_audit["dropped_sample_ids_hash"],
                "sampler_order_hash": loader_audit["sampler_order_hash"],
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
            }
            row.update({f"train_{key}": value / max(1, count) for key, value in totals.items()})
            histories.append(row)
            write_csv(history_path, histories, list(histories[0]))
            atomic_torch_save(
                {
                    "stage": stage,
                    "epoch": epoch + 1,
                    "next_batch": 0,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": capture_rng_state(),
                    "histories": histories,
                    "immutable_hashes": immutable_hashes,
                    "complete": epoch + 1 == epochs,
                    "interrupted": False,
                },
                state_path,
            )
            print(
                f"{run_dir.name} {stage} epoch {epoch + 1}/{epochs} "
                f"loss={row['train_total']:.6f} val_f1={val['macro_f1']:.4f}",
                flush=True,
            )
            start_batch = 0
    finally:
        for hook in hooks:
            hook.remove()
    return histories


def _ridge_fit_predict(z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray) -> np.ndarray:
    train = np.column_stack([z_train.astype(np.float64), np.ones(len(z_train), dtype=np.float64)])
    test = np.column_stack([z_test.astype(np.float64), np.ones(len(z_test), dtype=np.float64)])
    penalty = 1e-6 * np.eye(train.shape[1], dtype=np.float64)
    coefficients = np.linalg.solve(train.T @ train + penalty, train.T @ y_train.astype(np.float64))
    return test @ coefficients


def _logistic_probe(z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mean = z_train.mean(0)
    std = z_train.std(0)
    std[std < 1e-12] = 1.0
    kwargs: dict[str, Any] = {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "fit_intercept": True,
        "max_iter": 5000,
        "tol": 1e-4,
        "class_weight": None,
        "random_state": 42,
    }
    if "multi_class" in inspect.signature(LogisticRegression).parameters:
        kwargs["multi_class"] = "multinomial"
    model = LogisticRegression(**kwargs)
    model.fit((z_train - mean) / std, y_train)
    pred = model.predict((z_test - mean) / std)
    return pred, {
        "parameters": kwargs,
        "iterations": model.n_iter_.tolist(),
        "converged": bool(np.max(model.n_iter_) < 5000),
    }


def _collect_partition(model: torch.nn.Module, dataset: WindowDataset, batch_size: int, device: torch.device) -> dict[str, np.ndarray]:
    loader, _ = make_loader(dataset, batch_size, train=False)
    collected: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            output = model(x, 0.0, reconstruct=True)
            values = {
                "logits": output["logits"],
                "probabilities": torch.softmax(output["logits"], dim=1),
                "rpm_hat_standardized": output["rpm_hat"],
                "z": output["z"],
                "z_c": output["z_c"],
                "z_d": output["z_d"],
                "reconstruction_mse_by_channel": torch.mean((output["reconstruction"] - x).square(), dim=2),
                "input_rpm_mean_standardized": x[:, -1].mean(dim=1),
            }
            for key, value in values.items():
                collected[key].append(value.cpu().numpy())
            for key in ("y", "rpm", "rpm_raw", "rpm_bin", "sample_id", "source_id"):
                collected[key].append(batch[key].numpy())
    return {key: np.concatenate(values, axis=0) for key, values in collected.items()}


def _categorical_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> dict[str, Any]:
    supported = sorted(np.unique(y_true).astype(int).tolist())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "support": np.bincount(y_true.astype(int), minlength=len(labels)).tolist(),
        "supported_classes_for_balanced_accuracy": supported,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def _safe_r2(truth: np.ndarray, prediction: np.ndarray) -> tuple[float | None, str | None]:
    if float(np.var(truth)) == 0.0:
        return None, "undefined because held-out target variance is zero"
    return float(r2_score(truth, prediction)), None


def _categorical_references(y_optimization: np.ndarray, y_test: np.ndarray, classes: int) -> dict[str, Any]:
    opt_counts = np.bincount(y_optimization.astype(int), minlength=classes).astype(np.float64)
    test_counts = np.bincount(y_test.astype(int), minlength=classes).astype(np.float64)
    priors = opt_counts / opt_counts.sum()
    frequencies = test_counts / test_counts.sum()
    majority = int(np.flatnonzero(priors == priors.max())[0])
    return {
        "optimization_priors": priors.tolist(),
        "evaluation_frequencies": frequencies.tolist(),
        "random_prior_expected_accuracy": float(np.dot(priors, frequencies)),
        "majority_class": majority,
        "majority_accuracy": float(np.mean(y_test == majority)),
        "uniform_reference_accuracy": 1.0 / classes,
        "policy": "Expected random accuracy is sum_k q[k]*p[k]; no expected Macro-F1 is claimed.",
    }


def _reconstruction_references(
    model: torch.nn.Module,
    bundle: DatasetBundle,
    prep: dict[str, Any],
    test: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    opt = bundle.partitions["optimization"]
    mean_position = np.zeros((bundle.channels, bundle.length), dtype=np.float64)
    for start in range(0, len(opt), 512):
        raw = np.asarray(bundle.x[opt[start : start + 512]], dtype=np.float64)
        mean_position += ((raw - prep["feature_mean"][None, :, None]) / prep["feature_std"][None, :, None]).sum(0)
    mean_position /= len(opt)

    test_dataset = WindowDataset(bundle, prep, bundle.partitions["test"])
    loader, _ = make_loader(test_dataset, batch_size, train=False)
    permutation = np.random.default_rng(20260919).permutation(len(test["z"]))
    totals = {
        "optimization_position_mean": np.zeros(bundle.channels, dtype=np.float64),
        "permuted_z": np.zeros(bundle.channels, dtype=np.float64),
        "zero_z": np.zeros(bundle.channels, dtype=np.float64),
    }
    seen = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            count = len(x)
            permuted_z = torch.from_numpy(test["z"][permutation[seen : seen + count]]).to(device)
            zero_z = torch.zeros((count, 16), dtype=x.dtype, device=device)
            permuted_rec = model.decode(permuted_z)
            zero_rec = model.decode(zero_z)
            mean_rec = torch.from_numpy(mean_position).to(device=device, dtype=x.dtype).unsqueeze(0)
            totals["permuted_z"] += torch.sum(torch.mean((permuted_rec - x).square(), dim=2), dim=0).cpu().numpy()
            totals["zero_z"] += torch.sum(torch.mean((zero_rec - x).square(), dim=2), dim=0).cpu().numpy()
            totals["optimization_position_mean"] += torch.sum(torch.mean((mean_rec - x).square(), dim=2), dim=0).cpu().numpy()
            seen += count
    return {
        name: {
            "mse_by_channel_standardized": (value / seen).tolist(),
            "mse_overall_standardized": float(np.mean(value / seen)),
        }
        for name, value in totals.items()
    }


def evaluate_checkpoint(
    model: torch.nn.Module,
    bundle: DatasetBundle,
    prep: dict[str, Any],
    batch_size: int,
    device: torch.device,
    run_dir: Path,
    stage: str,
) -> dict[str, Any]:
    exports: dict[str, dict[str, np.ndarray]] = {}
    for partition, indices in bundle.partitions.items():
        values = _collect_partition(model, WindowDataset(bundle, prep, indices), batch_size, device)
        exports[partition] = values
        np.savez_compressed(run_dir / f"latents_{stage}_{partition}.npz", **values)

    test = exports["test"]
    optimization = exports["optimization"]
    labels = list(range(bundle.classes))
    class_pred = np.argmax(test["probabilities"], axis=1)
    window_metrics = _categorical_metrics(test["y"], class_pred, labels)
    source_probs: dict[int, list[np.ndarray]] = defaultdict(list)
    source_truth: dict[int, int] = {}
    source_rpm_truth: dict[int, list[float]] = defaultdict(list)
    source_rpm_pred: dict[int, list[float]] = defaultdict(list)
    rpm_hat_raw = test["rpm_hat_standardized"] * prep["rpm_std"] + prep["rpm_mean"]
    for source, truth, probability, rpm_truth, rpm_pred in zip(
        test["source_id"], test["y"], test["probabilities"], test["rpm_raw"], rpm_hat_raw
    ):
        source = int(source)
        source_probs[source].append(probability)
        source_truth[source] = int(truth)
        source_rpm_truth[source].append(float(rpm_truth))
        source_rpm_pred[source].append(float(rpm_pred))
    source_ids = sorted(source_probs)
    source_y = np.asarray([source_truth[source] for source in source_ids])
    source_pred = np.asarray([np.mean(source_probs[source], axis=0).argmax() for source in source_ids])
    source_metrics = _categorical_metrics(source_y, source_pred, labels)
    source_rpm_y = np.asarray([np.mean(source_rpm_truth[source]) for source in source_ids])
    source_rpm_hat = np.asarray([np.mean(source_rpm_pred[source]) for source in source_ids])
    window_r2, window_r2_reason = _safe_r2(test["rpm_raw"], rpm_hat_raw)
    source_r2, source_r2_reason = _safe_r2(source_rpm_y, source_rpm_hat)
    direct_rpm = (
        test["input_rpm_mean_standardized"] * float(prep["feature_std"][-1])
        + float(prep["feature_mean"][-1])
    )
    direct_r2, direct_r2_reason = _safe_r2(test["rpm_raw"], direct_rpm)
    rpm_metrics = {
        "mse_standardized": float(mean_squared_error(test["rpm"], test["rpm_hat_standardized"])),
        "mae_physical": float(mean_absolute_error(test["rpm_raw"], rpm_hat_raw)),
        "rmse_physical": float(mean_squared_error(test["rpm_raw"], rpm_hat_raw) ** 0.5),
        "r2_physical": window_r2,
        "r2_physical_reason": window_r2_reason,
        "source_mae_physical": float(mean_absolute_error(source_rpm_y, source_rpm_hat)),
        "source_r2_physical": source_r2,
        "source_r2_physical_reason": source_r2_reason,
        "direct_input_rpm_mean_mae_physical": float(mean_absolute_error(test["rpm_raw"], direct_rpm)),
        "direct_input_rpm_mean_r2_physical": direct_r2,
        "direct_input_rpm_mean_r2_reason": direct_r2_reason,
        "interpretation": "retention of RPM already supplied at the input, not future RPM prediction",
    }
    ridge_zc = _ridge_fit_predict(optimization["z_c"], optimization["rpm_raw"], test["z_c"])
    ridge_zd = _ridge_fit_predict(optimization["z_d"], optimization["rpm_raw"], test["z_d"])
    pred_bin, bin_info = _logistic_probe(optimization["z_c"], optimization["rpm_bin"], test["z_c"])
    pred_class, class_info = _logistic_probe(optimization["z_d"], optimization["y"], test["z_d"])
    probes = {
        "ridge_zc_to_rpm_r2": _safe_r2(test["rpm_raw"], ridge_zc)[0],
        "ridge_zd_to_rpm_r2": _safe_r2(test["rpm_raw"], ridge_zd)[0],
        "logistic_zc_to_rpm_bin": _categorical_metrics(test["rpm_bin"], pred_bin, list(range(4))),
        "logistic_zd_to_class": _categorical_metrics(test["y"], pred_class, labels),
        "logistic_zc_to_rpm_bin_fit": bin_info,
        "logistic_zd_to_class_fit": class_info,
        "rpm_bin_references": _categorical_references(optimization["rpm_bin"], test["rpm_bin"], 4),
        "fault_class_references": _categorical_references(optimization["y"], test["y"], bundle.classes),
        "fit_partition": "optimization",
        "evaluation_partition": "test",
    }
    rec_mean = test["reconstruction_mse_by_channel"].mean(0)
    reconstruction_references = _reconstruction_references(
        model, bundle, prep, test, batch_size, device
    )
    metrics = {
        "dataset": bundle.name,
        "fold": bundle.fold,
        "checkpoint_stage": stage,
        "window_diagnosis": window_metrics,
        "source_diagnosis": source_metrics,
        "rpm_head": rpm_metrics,
        "probes": probes,
        "reconstruction_mse_by_channel_standardized": rec_mean.tolist(),
        "reconstruction_mse_mechanical_standardized": float(rec_mean[:-1].mean()),
        "reconstruction_mse_rpm_standardized": float(rec_mean[-1]),
        "reconstruction_mse_overall_standardized": float(rec_mean.mean()),
        "reconstruction_references": reconstruction_references,
        "cross_covariance_full_test": float(
            np.square(
                (test["z_c"] - test["z_c"].mean(0)).T
                @ (test["z_d"] - test["z_d"].mean(0))
                / max(1, len(test["z_c"]) - 1)
            ).sum()
            / 64.0
        ),
    }
    json_dump(run_dir / f"metrics_{stage}.json", metrics)
    rows = []
    for index in range(len(test["y"])):
        row = {
            "sample_id": int(test["sample_id"][index]),
            "source_id": int(test["source_id"][index]),
            "class_true": int(test["y"][index]),
            "class_pred": int(class_pred[index]),
            "rpm_true_physical": float(test["rpm_raw"][index]),
            "rpm_true_standardized": float(test["rpm"][index]),
            "rpm_hat_physical": float(rpm_hat_raw[index]),
            "rpm_hat_standardized": float(test["rpm_hat_standardized"][index]),
            "rpm_bin": int(test["rpm_bin"][index]),
        }
        row.update({f"logit_class_{j}": float(value) for j, value in enumerate(test["logits"][index])})
        row.update({f"probability_class_{j}": float(value) for j, value in enumerate(test["probabilities"][index])})
        rows.append(row)
    write_csv(run_dir / f"predictions_{stage}_test.csv", rows, list(rows[0]))
    return metrics


def preprocessing_record(bundle: DatasetBundle, prep: dict[str, Any]) -> dict[str, Any]:
    return {
        "fit_partition": "optimization",
        "feature_mean": prep["feature_mean"].tolist(),
        "feature_std": prep["feature_std"].tolist(),
        "zero_variance_channels": np.asarray(prep["zero_variance_channels"]).astype(int).tolist(),
        "rpm_mean": prep["rpm_mean"],
        "rpm_std": prep["rpm_std"],
        "rpm_bin_quantile_method": "linear",
        "rpm_bin_assignment": "searchsorted(edges,u,side=right)",
        "rpm_bin_edges_standardized": prep["rpm_bin_edges_standardized"].tolist(),
        "rpm_bin_edges_physical": prep["rpm_bin_edges_physical"].tolist(),
        "class_counts": prep["class_counts"].tolist(),
        "rpm_bin_counts": prep["rpm_bin_counts"].tolist(),
        "class_weights_N_over_Knk": prep["class_weights"].tolist(),
        "rpm_bin_weights_N_over_4mb": prep["rpm_bin_weights"].tolist(),
        "test_values_clipped": False,
        "partitions": {name: len(indices) for name, indices in bundle.partitions.items()},
        "source_counts": {
            name: len(np.unique(bundle.source_ids[indices])) for name, indices in bundle.partitions.items()
        },
    }


def run_id(dataset: str, fold: str, seed: int, backbone: str) -> str:
    fold_label = f"loso_{fold.lower()}" if dataset == "huang" else "outer_group_fold_0"
    return f"{dataset}_{fold_label}_{backbone}_seed{seed}_r2"


def train_run(dataset: str, fold: str, seed: int, backbone: str, batch_size: int, device: torch.device, resume: bool) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = False
    identifier = run_id(dataset, fold, seed, backbone)
    run_dir = RUN_DIR / identifier
    if run_dir.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_reproducibility(seed)
    bundle = get_bundle(dataset, fold)
    prep = prepare_fold(bundle)
    model, registry = build_model(backbone, bundle.channels, bundle.length, bundle.classes, seed)
    model.to(device)
    effective_path = CONFIG_DIR / f"config_effective_{dataset}_{backbone}.json"
    immutable_hashes = {
        "effective_config": sha256_file(effective_path),
        "shared_protocol_lock": sha256_file(CAMPAIGN_ROOT / "PROTOCOL_LOCK_R2.json"),
        "dataset_protocol_lock": sha256_file(CAMPAIGN_ROOT / f"PROTOCOL_LOCK_R2_{dataset.upper()}.json"),
        "training_source": sha256_file(Path(__file__)),
    }
    if resume and (run_dir / "immutable_hashes.json").exists():
        if read_json(run_dir / "immutable_hashes.json") != immutable_hashes:
            raise RuntimeError(f"Immutable hash mismatch for {identifier}")
    else:
        json_dump(run_dir / "immutable_hashes.json", immutable_hashes)
        json_dump(run_dir / "initialization_registry.json", registry)
        json_dump(run_dir / "environment.json", environment_record(device))
        json_dump(run_dir / "preprocessing.json", preprocessing_record(bundle, prep))
        json_dump(
            run_dir / "run_manifest.json",
            {
                "run_id": identifier,
                "dataset": dataset,
                "fold": fold,
                "seed": seed,
                "backbone": backbone,
                "display_name": model.display_name,
                "batch_size": batch_size,
                "device": str(device),
                "status": "RUNNING",
                "cold_start": True,
                "checkpoint_selection": "fixed_last_epoch_no_test_selection",
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
    if resume:
        for stage in ("refined", "joint", "reconstruction"):
            state_path = run_dir / f"training_state_{stage}.pt"
            if state_path.exists():
                model.load_state_dict(torch.load(state_path, map_location=device, weights_only=False)["model"])
                break
    try:
        train_stage(model, bundle, prep, "reconstruction", seed, batch_size, device, run_dir, immutable_hashes, resume)
        model.load_state_dict(torch.load(run_dir / "training_state_reconstruction.pt", map_location=device, weights_only=False)["model"])
        train_stage(model, bundle, prep, "joint", seed, batch_size, device, run_dir, immutable_hashes, resume)
        model.load_state_dict(torch.load(run_dir / "training_state_joint.pt", map_location=device, weights_only=False)["model"])
        atomic_torch_save({"model": model.state_dict(), "stage": "joint_final", "immutable_hashes": immutable_hashes}, run_dir / "checkpoint_joint_final.pt")
        evaluate_checkpoint(model, bundle, prep, batch_size, device, run_dir, "joint")

        allowed_prefixes = _stage_prefixes(model, "refined")
        frozen_before = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if not name.startswith(allowed_prefixes)
        }
        context_rows_before = (
            model.latent_linear.weight[8:].detach().cpu().clone(),
            model.latent_linear.bias[8:].detach().cpu().clone(),
        )
        train_stage(model, bundle, prep, "refined", seed, batch_size, device, run_dir, immutable_hashes, resume)
        model.load_state_dict(torch.load(run_dir / "training_state_refined.pt", map_location=device, weights_only=False)["model"])
        if not torch.equal(context_rows_before[0], model.latent_linear.weight[8:].detach().cpu()):
            raise RuntimeError("Context rows of latent_linear.weight changed during refined stage")
        if not torch.equal(context_rows_before[1], model.latent_linear.bias[8:].detach().cpu()):
            raise RuntimeError("Context rows of latent_linear.bias changed during refined stage")
        for name, before in frozen_before.items():
            if name.startswith("latent_linear"):
                continue
            after = dict(model.named_parameters())[name].detach().cpu()
            if not torch.equal(before, after):
                raise RuntimeError(f"Frozen parameter changed during refined stage: {name}")
        atomic_torch_save({"model": model.state_dict(), "stage": "refined_final", "immutable_hashes": immutable_hashes}, run_dir / "checkpoint_refined_final.pt")
        evaluate_checkpoint(model, bundle, prep, batch_size, device, run_dir, "refined")
        manifest = read_json(run_dir / "run_manifest.json")
        manifest.update({"status": "COMPLETE", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        json_dump(run_dir / "run_manifest.json", manifest)
    except KeyboardInterrupt:
        manifest = read_json(run_dir / "run_manifest.json")
        manifest.update({"status": "PAUSED", "paused_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        json_dump(run_dir / "run_manifest.json", manifest)
        raise
    except Exception:
        manifest = read_json(run_dir / "run_manifest.json")
        manifest.update({"status": "FAILED", "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        json_dump(run_dir / "run_manifest.json", manifest)
        raise


def inspect_model_counts(model: torch.nn.Module) -> dict[str, Any]:
    groups: defaultdict[str, int] = defaultdict(int)
    for name, parameter in model.named_parameters():
        groups[name.split(".", 1)[0]] += parameter.numel()
    return {"total": sum(groups.values()), "by_top_level_module": dict(sorted(groups.items()))}
