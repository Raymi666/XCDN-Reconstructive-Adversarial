"""Aggregate paired ED-R2 results. No third-party packages or data required."""
import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SPLITS = {"huang": list("ABCD"), "mafaulda": ["outer-group-fold-0"]}
NAMES = {"huang": "Ottawa", "mafaulda": "MAFAULDA"}
BACKBONES = {"cnn_ed": "CNN", "transformer_ed": "Transformer"}
SEEDS = (42, 52, 62)
TABLES = {
    "Joint": ("window_macro_f1", "window_accuracy", "rpm_head_r2"),
    "Reconstruction": ("rec_overall_mse", "rec_position_mean_mse",
                       "rec_permuted_z_mse", "rec_zero_z_mse"),
    "Change": ("window_macro_f1", "rpm_head_r2", "zd_class_accuracy", "rec_mechanical_mse"),
    "Probes": ("zc_rpm_r2", "zd_rpm_r2", "zc_rpm_bin_balanced_accuracy",
               "zd_class_balanced_accuracy", "zd_class_accuracy"),
}


def records(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def results():
    rows = records("results.csv")
    index = {(r["dataset"], r["backbone"], r["fold"], int(r["seed"]), r["checkpoint_stage"]): r
             for r in rows}
    keys = {(ds, bb, fold, seed, stage) for ds, folds in SPLITS.items()
            for bb, fold, seed, stage in product(BACKBONES, folds, SEEDS, ("joint", "refined"))}
    if len(rows) != len(keys) or set(index) != keys:
        raise ValueError("Unexpected, missing or duplicate run/stage.")
    for ds, bb, fold, seed, stage in keys:
        split = "loso_" + fold.lower() if ds == "huang" else "outer_group_fold_0"
        if index[ds, bb, fold, seed, stage]["run_id"] != f"{ds}_{split}_{bb}_seed{seed}_r2":
            raise ValueError("Run identifier disagrees with experiment metadata.")
    return index


def aggregate():
    index = results()
    for table, metrics in TABLES.items():
        for ds, bb in product(SPLITS, BACKBONES):
            cells = []
            for metric in metrics:
                units = []
                for fold in SPLITS[ds]:
                    values = []
                    for seed in SEEDS:
                        key = ds, bb, fold, seed
                        joint = float(index[key + ("joint",)][metric])
                        value = joint
                        if table == "Change":
                            value = float(index[key + ("refined",)][metric]) - joint
                        values.append(value)
                    # Ottawa: average seeds within profile before estimating spread.
                    units.extend([mean(values)] if ds == "huang" else values)
                cells.append((mean(units), stdev(units)))
            yield table, NAMES[ds], BACKBONES[bb], cells


def main():
    previous = None
    for table, ds, bb, cells in aggregate():
        if table != previous:
            print(f"\n{table}: " + " | ".join(TABLES[table]))
            previous = table
        print(f"{ds:9s} {bb:11s}", " | ".join(f"{m:.4f} +/- {sd:.4f}" for m, sd in cells))


if __name__ == "__main__":
    main()
