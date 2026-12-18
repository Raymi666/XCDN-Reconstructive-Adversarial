"""Strict CPU loader for original ED-R2 weights. No files are extracted."""
import hashlib
import io
from zipfile import ZipFile

import torch

from edr2.models import build_model
from reproduce import ROOT, records, results


def load(row):
    run, stage = row["run_id"], row["checkpoint_stage"]
    entries = [r for r in records("checkpoints.csv")
               if (r["run_id"], r["checkpoint_stage"]) == (run, stage)]
    if len(entries) != 1:
        raise ValueError(f"Expected one checkpoint for {run}/{stage}")
    entry = entries[0]
    path = ROOT / "checkpoints" / entry["archive"]
    with ZipFile(path) as archive:
        raw = archive.read(entry["member"])
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path}/{entry['member']}")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    metadata = {k: entry[k] for k in ("training_source", "effective_config",
                                      "shared_protocol_lock", "dataset_protocol_lock")}
    if saved["stage"] != stage + "_final" or saved["immutable_hashes"] != metadata:
        raise ValueError(f"Unexpected protocol or stage for {run}")
    dims = (2, 256, 3) if row["dataset"] == "huang" else (7, 1025, 10)
    model, _ = build_model(row["backbone"], *dims, int(row["seed"]))
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def selected(args):
    if args.dataset == "mafaulda" and args.profile is not None:
        raise ValueError("MAFAULDA has one fixed split; omit --profile.")
    ds = "huang" if args.dataset == "ottawa" else "mafaulda"
    fold = (args.profile or "A") if ds == "huang" else "outer-group-fold-0"
    return results()[ds, args.backbone + "_ed", fold, args.seed, args.stage]


def options(parser):
    parser.add_argument("--dataset", choices=["ottawa", "mafaulda"], default="ottawa")
    parser.add_argument("--profile", choices=list("ABCD"), help="Withheld Ottawa profile (default: A)")
    parser.add_argument("--backbone", choices=["cnn", "transformer"], default="cnn")
    parser.add_argument("--seed", type=int, choices=[42, 52, 62], default=42)
    parser.add_argument("--stage", choices=["joint", "refined"], default="joint")
