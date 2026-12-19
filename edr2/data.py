"""Portable reader for the exact processed inputs of the ED-R2 experiments."""
import os
import warnings
from pathlib import Path

import numpy as np

from .common import CAMPAIGN_ROOT, WORKSPACE_ROOT, read_csv, read_json, sha256_file
from .partitions import DatasetBundle, WindowDataset, make_loader, prepare_fold


# The macOS arm64 pip FFT differs at just one optimization-set coefficient.
# This is the hash of the full, unmodified array from that build of NumPy.
MAFAULDA_PIP_X = "77658add1c582a4d4772b6b51be6a3e92856661b5f3453e6f54d2f78eef6e122"


def verify_inputs(dataset: str, folder: Path, *, strict=False) -> None:
    lock = read_json(CAMPAIGN_ROOT / f"PROTOCOL_LOCK_R2_{dataset.upper()}.json")
    for name, digest in lock["inputs"].items():
        file = folder / name
        if not file.is_file():
            raise FileNotFoundError(f"{file} missing. See README: Rebuild from original recordings.")
        accepted = {digest}
        if dataset == "huang" and name == "win_256_fft1.npz":
            # Same four numerical arrays, without unused timestamps or pickled metadata.
            accepted.add("938e709e8bea057e953804da27b87f10051e117b4600ca7c9b93dabebb469171")
        actual = sha256_file(file)
        if dataset == "mafaulda" and name == "X.npy" and actual == MAFAULDA_PIP_X:
            if strict:
                raise ValueError("Strict mode: MAFAULDA pip FFT variant, not byte-identical to ED-R2")
            warnings.warn("Verified MAFAULDA FFT variant: one optimization coefficient differs "
                          "by one float32 step. No validation or test inputs differ.", RuntimeWarning)
            continue
        if actual not in accepted:
            raise ValueError(f"Unexpected processed input: {name}")


def get_bundle(dataset: str, fold: str) -> DatasetBundle:
    if dataset not in ("huang", "mafaulda"):
        raise ValueError(dataset)
    if fold not in (list("ABCD") if dataset == "huang" else ["outer-group-fold-0"]):
        raise ValueError(f"Invalid split: {dataset}/{fold}")
    folder = Path(os.environ.get("EDR2_DATA", WORKSPACE_ROOT / "data")) / dataset
    lock = read_json(CAMPAIGN_ROOT / f"PROTOCOL_LOCK_R2_{dataset.upper()}.json")
    verify_inputs(dataset, folder)
    manifest = WORKSPACE_ROOT / "splits.csv"
    if sha256_file(manifest) != lock["splits_sha256"]:
        raise ValueError("Recording manifest differs from the verified split.")
    if dataset == "huang":
        with np.load(folder / "win_256_fft1.npz", allow_pickle=False) as a:
            x = a["X"].transpose(0, 2, 1)
            y = a["Y_cause"].astype(np.int64)
            rpm = a["Y_dom"].astype(np.float32)
            groups = a["dataset_ids"].astype(np.int64)
        ids, conditions, classes = np.arange(len(y)), None, 3
    else:
        def load(name):
            return np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)

        x, y, rpm = load("X"), load("y"), load("rpm")
        groups, ids, conditions = load("source_ids"), load("sample_ids"), load("condition_ids")
        classes = 10
    rows = [r for r in read_csv(manifest) if r["dataset"] == dataset and r["fold"] == fold]
    group_ids = [int(r["source_id"]) for r in rows]
    if len(group_ids) != len(set(group_ids)) or set(group_ids) != set(np.unique(groups)):
        raise ValueError("Recording overlap or incomplete coverage.")
    partitions = {
        part: np.flatnonzero(np.isin(groups, [int(r["source_id"]) for r in rows if r["partition"] == part]))
        for part in ("optimization", "validation", "test")
    }
    if sum(map(len, partitions.values())) != len(y):
        raise ValueError("Unassigned windows.")
    return DatasetBundle(dataset, x, y, rpm, groups, ids, conditions, partitions,
                         x.shape[1], x.shape[2], classes, fold)
