"""Check manuscript aggregates, recording partitions and every paired checkpoint on CPU."""
import hashlib
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
import torch

from inference import load
from reproduce import ROOT, SPLITS, TABLES, aggregate, records, results


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_tables():
    expected = records("reported.csv")
    values = {(table, ds, backbone, name): pair
              for table, ds, backbone, cells in aggregate() if table != "Probes"
              for name, pair in zip(TABLES[table], cells)}
    check(len(values) == len(expected) == 44, "Table coverage")
    for row in expected:
        key = tuple(row[k] for k in ("table", "dataset", "backbone", "metric"))
        m, sd = values.pop(key)
        check(round(m, 4) == float(row["mean"]), f"Mean mismatch: {key}")
        if row["sd"]:
            check(round(sd, 4) == float(row["sd"]), f"SD mismatch: {key}")
    check(sum(bool(r["sd"]) for r in expected) == 36, "SD coverage")
    print("OK: 44 means and 36 standard deviations match the three results tables.")


def check_splits():
    manifest = records("splits.csv")
    for ds, folds in SPLITS.items():
        test_sets = []
        for fold in folds:
            rows = [r for r in manifest if r["dataset"] == ds and r["fold"] == fold]
            count = Counter(r["partition"] for r in rows)
            counts = (18, 9, 9) if ds == "huang" else (1097, 366, 488)
            check(count == dict(zip(("optimization", "validation", "test"), counts)), fold)
            check(len(set(r["source_id"] for r in rows)) == len(rows), f"Overlap in {fold}")
            test_sets.extend(r["source_id"] for r in rows if r["partition"] == "test")
        check(len(test_sets) == len(set(test_sets)), f"Repeated held-out recordings in {ds}")
        lock = json.loads((ROOT / "edr2" / f"PROTOCOL_LOCK_R2_{ds.upper()}.json").read_text())
        check(hashlib.sha256((ROOT / "splits.csv").read_bytes()).hexdigest() == lock["splits_sha256"], ds)
    print("OK: recording splits, including four disjoint Ottawa test profiles.")


def check_models():
    runs = results()
    idx = records("checkpoints.csv")
    refs = json.loads((ROOT / "reference.json").read_text())
    check(len(idx) == len(refs) == len(runs) == 60, "Run coverage")
    check(len({r["sha256"] for r in idx}) == len(idx), "Duplicate checkpoint")
    for file in ("training", "models"):
        lock = json.loads((ROOT / "edr2" / "PROTOCOL_LOCK_R2.json").read_text())
        digest = hashlib.sha256((ROOT / "edr2" / (file + ".py")).read_bytes()).hexdigest()
        check(digest == lock[file + "_sha256"], f"Modified {file}.py")
    for name in set(r["archive"] for r in idx):
        with ZipFile(ROOT / "checkpoints" / name) as archive:
            check(sorted(archive.namelist()) == sorted(r["member"] for r in idx if r["archive"] == name), name)
    total = 0
    with torch.inference_mode(), np.load(ROOT / "examples.npz", allow_pickle=False) as examples:
        for row in runs.values():
            model = load(row)
            key = row["run_id"] + "_" + row["checkpoint_stage"]
            expected = refs[key]
            x = torch.from_numpy(examples[row["fold"]])
            pred = model(x)
            values = {"logits": pred["logits"], "rpm_hat_standardized": pred["rpm_hat"],
                      "reconstruction_mse_by_channel": (pred["reconstruction"] - x).square().mean(2),
                      "z": pred["z"]}
            for name, value in values.items():
                check(torch.isfinite(value).all(), key)
                np.testing.assert_allclose(value.numpy(), expected[name], atol=1e-3, rtol=1e-4, err_msg=key)
            np.testing.assert_array_equal(pred["logits"].argmax(1).numpy(), np.argmax(expected["logits"], axis=1))
            total += len(x)
    print(f"OK: {len(idx)} checkpoints, {total} example forward passes (not independent observations).")


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_tables()
    check_splits()
    check_models()
