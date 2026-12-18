"""Run a complete CPU forward pass on standardized test examples."""
import argparse
import json

import numpy as np
import torch

from inference import load, options, selected
from reproduce import ROOT, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--input", help="Non-standardized processed N x C x T descriptors (.npy)")
    args = parser.parse_args()
    row = selected(args)
    fold = row["fold"]
    prep = json.loads((ROOT / "preprocessing.json").read_text())[fold]
    with np.load(ROOT / "examples.npz", allow_pickle=False) as saved:
        examples = saved[fold]
    if args.input:
        x = np.load(args.input, allow_pickle=False).astype(np.float32)
        if x.ndim != 3 or x.shape[1:] != examples.shape[1:] or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"Expected finite descriptors with shape (N, {examples.shape[1]}, {examples.shape[2]}).")
        x = ((x - np.asarray(prep["feature_mean"], dtype=np.float32)[:, None])
             / np.asarray(prep["feature_std"], dtype=np.float32)[:, None])
    else:
        x = examples
    labels = {int(r["class_id"]): r["class_name"] for r in records("classes.csv") if r["dataset"] == row["dataset"]}
    model = load(row)
    print(row["run_id"], row["checkpoint_stage"])
    print("row | predicted class | recovered input RPM | standardized reconstruction MSE")
    with torch.inference_mode():
        for start in range(0, len(x), 16):
            batch = torch.from_numpy(np.ascontiguousarray(x[start:start + 16]))
            out = model(batch)
            rpm = out["rpm_hat"] * prep["rpm_std"] + prep["rpm_mean"]
            mse = (out["reconstruction"] - batch).square().mean((1, 2))
            for i, label in enumerate(out["logits"].argmax(1).tolist()):
                print(f"{start+i:4d} | {labels[label]} | {rpm[i]:.2f} | {mse[i]:.6f}")


if __name__ == "__main__":
    main()
