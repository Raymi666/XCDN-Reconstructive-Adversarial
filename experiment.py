"""Run a single evaluation or explicitly requested training job with the processed inputs."""
import argparse
from pathlib import Path

import torch

from edr2 import training
from edr2.common import configure_reproducibility
from edr2.data import get_bundle, prepare_fold
from inference import load, selected
from reproduce import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evaluate", "train", "check-data"))
    parser.add_argument("--dataset", choices=["ottawa", "mafaulda"], required=True)
    parser.add_argument("--profile", choices=list("ABCD"))
    parser.add_argument("--backbone", choices=["cnn", "transformer"], default="cnn")
    parser.add_argument("--seed", choices=[42, 52, 62], type=int, default=42)
    parser.add_argument("--stage", choices=["joint", "refined"], help="Evaluation only; default: joint")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    if args.action != "evaluate" and args.stage:
        parser.error("--stage only selects a checkpoint for evaluation")
    args.stage = args.stage or "joint"
    row = selected(args)
    ds, fold = row["dataset"], row["fold"]
    device = torch.device(args.device)
    if args.action == "train":
        training.train_run(ds, fold, args.seed, row["backbone"], 32, device, resume=False)
        return
    configure_reproducibility(args.seed)
    bundle = get_bundle(ds, fold)
    prep = prepare_fold(bundle)
    print(ds, fold, {key: len(v) for key, v in bundle.partitions.items()})
    if args.action == "check-data":
        return
    target = ROOT / "runs" / "evaluation" / row["run_id"] / args.stage
    model = load(row).to(device)
    target.mkdir(parents=True, exist_ok=False)
    metrics = training.evaluate_checkpoint(model, bundle, prep, 32, device, target, args.stage)
    print("Window macro F1:", metrics["window_diagnosis"]["macro_f1"])
    print("Contextual head R2:", metrics["rpm_head"]["r2_physical"])
    print("Results:", target)


if __name__ == "__main__":
    main()
