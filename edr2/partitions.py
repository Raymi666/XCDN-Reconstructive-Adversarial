from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .common import stable_json_hash


@dataclass
class DatasetBundle:
    name: str
    x: np.ndarray
    y: np.ndarray
    rpm: np.ndarray
    source_ids: np.ndarray
    sample_ids: np.ndarray
    condition_ids: np.ndarray | None
    partitions: dict[str, np.ndarray]
    channels: int
    length: int
    classes: int
    fold: str


def feature_stats(x: np.ndarray, indices: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = np.zeros(x.shape[1], dtype=np.float64)
    square = np.zeros(x.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, len(indices), chunk):
        values = np.asarray(x[indices[start : start + chunk]], dtype=np.float64)
        total += values.sum(axis=(0, 2))
        square += np.square(values).sum(axis=(0, 2))
        count += values.shape[0] * values.shape[2]
    mean = total / count
    variance = np.maximum(square / count - np.square(mean), 0.0)
    raw_std = np.sqrt(variance)
    zero = raw_std < 1e-8
    std = np.maximum(raw_std, 1e-8)
    return mean.astype(np.float32), std.astype(np.float32), zero


def prepare_fold(bundle: DatasetBundle) -> dict[str, Any]:
    opt = bundle.partitions["optimization"]
    mean, std, zero = feature_stats(bundle.x, opt)
    rpm_mean = float(np.mean(bundle.rpm[opt], dtype=np.float64))
    rpm_std = float(np.std(bundle.rpm[opt], dtype=np.float64, ddof=0))
    if rpm_std < 1e-8:
        raise RuntimeError("Optimization RPM has zero variance")
    rpm_scaled = (np.asarray(bundle.rpm, dtype=np.float64) - rpm_mean) / rpm_std
    edges = np.quantile(rpm_scaled[opt], [0.25, 0.50, 0.75], method="linear")
    if len(np.unique(edges)) != 3:
        raise RuntimeError(f"Coincident RPM-bin edges: {edges}")
    rpm_bin = np.searchsorted(edges, rpm_scaled, side="right").astype(np.int64)
    class_counts = np.bincount(np.asarray(bundle.y[opt]), minlength=bundle.classes)
    bin_counts = np.bincount(rpm_bin[opt], minlength=4)
    if np.any(class_counts == 0) or np.any(bin_counts == 0):
        raise RuntimeError(f"Zero optimization support: class={class_counts}, bins={bin_counts}")
    class_weights = len(opt) / (bundle.classes * class_counts)
    bin_weights = len(opt) / (4 * bin_counts)
    return {
        "feature_mean": mean,
        "feature_std": std,
        "zero_variance_channels": np.flatnonzero(zero).astype(int),
        "rpm_mean": rpm_mean,
        "rpm_std": rpm_std,
        "rpm_scaled": rpm_scaled.astype(np.float32),
        "rpm_bin_edges_standardized": edges,
        "rpm_bin_edges_physical": edges * rpm_std + rpm_mean,
        "rpm_bin": rpm_bin,
        "class_counts": class_counts,
        "rpm_bin_counts": bin_counts,
        "class_weights": class_weights.astype(np.float32),
        "rpm_bin_weights": bin_weights.astype(np.float32),
    }


class WindowDataset(Dataset):
    def __init__(self, bundle: DatasetBundle, prep: dict[str, Any], indices: np.ndarray):
        self.bundle = bundle
        self.prep = prep
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        x = (
            np.asarray(self.bundle.x[index], dtype=np.float32) - self.prep["feature_mean"][:, None]
        ) / self.prep["feature_std"][:, None]
        result = {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "y": torch.tensor(int(self.bundle.y[index]), dtype=torch.long),
            "rpm": torch.tensor(float(self.prep["rpm_scaled"][index]), dtype=torch.float32),
            "rpm_raw": torch.tensor(float(self.bundle.rpm[index]), dtype=torch.float32),
            "rpm_bin": torch.tensor(int(self.prep["rpm_bin"][index]), dtype=torch.long),
            "sample_id": torch.tensor(int(self.bundle.sample_ids[index]), dtype=torch.long),
            "source_id": torch.tensor(int(self.bundle.source_ids[index]), dtype=torch.long),
        }
        return result


class FixedEpochSampler(Sampler[int]):
    def __init__(self, size: int, seed: int):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        self.order = torch.randperm(size, generator=generator).tolist()

    def __iter__(self) -> Iterator[int]:
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)


def make_loader(dataset: WindowDataset, batch_size: int, train: bool, seed: int = 0) -> tuple[DataLoader, dict[str, Any]]:
    sampler = FixedEpochSampler(len(dataset), seed) if train else None
    loader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=False,
        drop_last=train, num_workers=0, pin_memory=False,
    )
    order = list(range(len(dataset))) if sampler is None else sampler.order
    seen = (len(order) // batch_size) * batch_size if train else len(order)
    dropped_local = order[seen:]
    dropped_ids = [int(dataset.bundle.sample_ids[dataset.indices[index]]) for index in dropped_local]
    audit = {
        "shuffle": train,
        "drop_last": train,
        "seed": seed if train else None,
        "n_seen": seen,
        "n_dropped": len(dropped_ids),
        "dropped_sample_ids": dropped_ids,
        "dropped_sample_ids_hash": stable_json_hash(dropped_ids),
        "sampler_order_hash": stable_json_hash(order),
    }
    return loader, audit
