"""Replay the diagnostic and contextual heads on every held-out window, without fitting."""
import argparse
import hashlib
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, r2_score

from edr2.data import get_bundle, prepare_fold
from inference import load
from reproduce import BACKBONES, NAMES, SEEDS, SPLITS, records, results


@torch.inference_mode()
def evaluate(row, inputs, target, prep, device):
    model = load(row).to(device)
    labels, speeds = [], []
    for start in range(0, len(inputs), 32):
        out = model(inputs[start:start+32].to(device), reconstruct=False)
        labels.append(out["logits"].argmax(1).cpu().numpy())
        speeds.append(out["rpm_hat"].cpu().numpy())
    labels = np.concatenate(labels)
    rpm = np.concatenate(speeds) * prep["rpm_std"] + prep["rpm_mean"]
    digest = hashlib.sha256(np.column_stack([target, labels]).astype("<i8").tobytes()).hexdigest()
    return digest, labels, rpm


def replay(dataset, stages, device):
    refs = {(r["run_id"], r["stage"]): r for r in records("test_predictions.csv")}
    index = results()
    scores = {}
    total = 0
    largest_delta = 0
    for fold in SPLITS[dataset]:
        data = get_bundle(dataset, fold)
        prep = prepare_fold(data)
        idx = data.partitions["test"]
        x = (data.x[idx] - prep["feature_mean"][:, None]) / prep["feature_std"][:, None]
        inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        target = np.column_stack([data.sample_ids[idx], data.source_ids[idx], data.y[idx]])
        for bb in BACKBONES:
            for stage in stages:
                for seed in SEEDS:
                    row = index[dataset, bb, fold, seed, stage]
                    key = row["run_id"], stage
                    ref = refs[key]
                    digest, labels, rpm = evaluate(row, inputs, target, prep, device)
                    if digest != ref["prediction_sha256"] or len(idx) != int(ref["windows"]):
                        raise ValueError(f"Test order, labels or predictions differ: {key}")
                    f1 = f1_score(data.y[idx], labels, average="macro")
                    acc = accuracy_score(data.y[idx], labels)
                    r2 = r2_score(data.rpm[idx], rpm)
                    for field, value, tolerance in [("window_macro_f1", f1, 1e-12),
                                                    ("window_accuracy", acc, 1e-12),
                                                    ("rpm_head_r2", r2, 5e-6)]:
                        delta = abs(float(row[field]) - value)
                        if not np.isfinite(value) or delta > tolerance:
                            raise ValueError(f"{key} {field}: {value} vs {row[field]}")
                    largest_delta = max(largest_delta, delta)
                    scores[bb, stage, fold, seed] = (f1, acc, r2)
                    total += len(idx)
                    print(f"{key[0]} {stage}: {len(idx)} predictions OK", flush=True)

    for bb in BACKBONES:
        for stage in stages:
            units = []
            for fold in SPLITS[dataset]:
                values = [scores[bb, stage, fold, seed] for seed in SEEDS]
                units.extend([np.mean(values, axis=0)] if dataset == "huang" else values)
            f1, acc, r2 = zip(*units)
            print(f"{NAMES[dataset]} {BACKBONES[bb]} {stage}: macro F1 {mean(f1):.4f} +/- "
                  f"{stdev(f1):.4f}, accuracy {mean(acc):.4f}, RPM R2 {mean(r2):.4f}")
    print(f"PASS: {total} test predictions; max absolute RPM R2 difference {largest_delta:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ottawa", "mafaulda"])
    parser.add_argument("--stage", choices=["joint", "refined", "both"], default="joint")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
        # Avoid materializing large attention matrices during CPU inference.
        torch.backends.mha.set_fastpath_enabled(False)
    replay("huang" if args.dataset == "ottawa" else "mafaulda",
           ("joint", "refined") if args.stage == "both" else (args.stage,), torch.device(args.device))
