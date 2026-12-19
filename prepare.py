"""Regenerate the ED-R2 study inputs from original Ottawa MAT or MAFAULDA CSV files."""
import argparse
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from scipy.fft import fft, fftshift
from scipy.io import loadmat
from scipy.signal import firwin, resample

from edr2.common import WORKSPACE_ROOT as ROOT, read_csv, sha256_file
from edr2.cycle_rpm import CycleRPMConfig, estimate_cycle_rpm
from edr2.data import verify_inputs
from edr2.tachometer import detect_tachometer_events


def ottawa(content):
    mat = loadmat(io.BytesIO(content), variable_names=["Channel_1", "Channel_2"])
    vibration, encoder = (mat[name].ravel().astype(np.float64) for name in ("Channel_1", "Channel_2"))
    if vibration.size != encoder.size or not np.isfinite([vibration, encoder]).all():
        raise ValueError("Invalid vibration / encoder channels")
    edges = np.flatnonzero((encoder[:-1] < 2.0) & (encoder[1:] >= 2.0))
    if len(edges) < 2:
        raise ValueError("Insufficient rising edges")
    speeds = 60.0 / (1024 * np.diff(edges / 200_000))
    # Hold the inter-pulse estimate and extend the end values to both boundaries.
    rpm = np.repeat(speeds, np.diff(np.r_[0, edges[1:-1], encoder.size]))

    def windows(signal):
        trace = resample(signal, signal.size // 20).astype(np.float32)
        if len(trace) // 256 != 390:
            raise ValueError("Expected 390 complete Ottawa windows")
        return trace[:390 * 256].reshape(390, 256)

    # Match the original float32-to-decimal intermediate representation.
    x = windows(vibration).astype(str).astype(np.float64)
    spectrum = fftshift(fft(resample(x, 512, axis=1), axis=1), axes=1)
    return np.stack((np.abs(spectrum[:, :256]).astype(np.float32), windows(rpm)), axis=2)


def mechanical_inputs(signal):
    """Equivalent to the study's resample_poly(1, 5) for the 24 retained windows."""
    taps = firwin(101, 1 / 5, window=("kaiser", 5.0))
    # Evaluate only the decimated samples, with constant zero padding. Separate
    # multiplication and addition reproduce the original non-fused accumulation.
    count = 24 * 2048
    buffer = np.pad(signal[:5 * count + 50], ((50, 0), (0, 0)))
    output = np.zeros((count, 6), dtype=np.float64)
    for n, coefficient in enumerate(taps[::-1]):
        output += buffer[n:n + 5 * count:5] * coefficient
    return output


def mafaulda(content):
    raw = np.loadtxt(io.BytesIO(content), delimiter=",", dtype=np.float64)
    if raw.shape != (250000, 8) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite 250000 x 8 MAFAULDA recording")
    config = CycleRPMConfig()
    events = detect_tachometer_events(raw[:, 0], config.fs_hz)
    speed = estimate_cycle_rpm(raw[:, 0], events, config)
    if speed["status"] != "PASS":
        raise ValueError(f"Cycle RPM: {speed['reason']}")
    segments = mechanical_inputs(raw[:, 1:7]).reshape(24, 2048, 6)
    x = np.empty((24, 7, 1025), dtype=np.float32)
    x[:, :6] = np.log1p(np.maximum(np.abs(np.fft.rfft(segments, axis=1)), 1e-12)).transpose(0, 2, 1)
    x[:, 6] = speed["rpm_file"]
    return x


def manifest(dataset):
    index = ROOT / "recordings.csv"
    if sha256_file(index) != "dfa47f0530b8ae8a60b08144c3e84e7f6a8b6cb82427978e3d2d97522bea1d03":
        raise ValueError("Recording manifest changed")
    labels = {r["source_id"]: int(r["label"]) for r in read_csv(ROOT / "splits.csv")
              if r["dataset"] == dataset}
    rows = [r for r in read_csv(index) if r["dataset"] == dataset]
    for row in rows:
        row["label"] = labels[row["source_id"]]
    return rows


def locate(source, rows):
    # Match only complete study-relative suffixes. Never unpack the archive.
    expected = {r["relative_path"] for r in rows}
    if source.is_dir():
        entries = [str(p) for p in source.rglob("*") if p.is_file()]
    else:
        with ZipFile(source) as archive:
            entries = archive.namelist()
    found = {}
    for entry in entries:
        parts = PurePosixPath(Path(entry).as_posix()).parts
        if "__MACOSX" in parts:
            continue
        for depth in (1, 2, 3, 4):
            suffix = "/".join(parts[-depth:])
            if suffix in expected:
                if suffix in found:
                    raise ValueError(f"Duplicate recording: {suffix}")
                found[suffix] = entry
                break
    missing = sorted(expected - found.keys())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} files, starting with {missing[0]}")
    return found


@lru_cache(maxsize=1)
def archive_for_worker(path):
    return ZipFile(path)


def matches_descriptor(row, block, *, strict=False):
    digest = hashlib.sha256(block.tobytes()).hexdigest()
    if digest == row["descriptor_sha256"]:
        return True
    # Independently checked NumPy FFT build variation; no sample is altered.
    return (not strict and row["dataset"] == "mafaulda" and
            row["relative_path"] == "overhang/cage_fault/0g/14.9504.csv" and
            digest == "49932845f20677d2fc712f4b8458d1c9530dcfed8eede700c8321cf763529c55")


def convert(task):
    archive_path, member, row = task
    stream = archive_for_worker(archive_path).open(member) if archive_path else Path(member).open("rb")
    with stream:
        raw = stream.read(64 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != row["raw_sha256"]:
        raise ValueError(f"Original recording differs: {member}")
    try:
        x = ottawa(raw) if row["dataset"] == "huang" else mafaulda(raw)
    except Exception as error:
        raise ValueError(f"{member}: {error}") from error
    if not matches_descriptor(row, x):
        raise ValueError(f"Descriptors differ from ED-R2: {member}. Check the pinned environment.")
    return x


def build(source, dataset, dest, workers, *, strict=False):
    target = dest / dataset
    if target.exists():
        verify_inputs(dataset, target, strict=strict)
        print(f"Existing verified inputs: {target}. Use a new --output directory for a fresh build.")
        return
    rows = manifest(dataset)
    files = locate(source, rows)
    archive_path = None if source.is_dir() else source
    tasks = [(archive_path, files[r["relative_path"]], r) for r in rows]
    partial = dest / ("." + dataset + "-incomplete")
    partial.mkdir(parents=True, exist_ok=True)
    shape = (14040, 256, 2) if dataset == "huang" else (46824, 7, 1025)
    block = 390 if dataset == "huang" else 24
    temp = partial / "X.npy"
    x = np.lib.format.open_memmap(temp, mode="r+" if temp.exists() else "w+", dtype=np.float32, shape=shape)
    if x.shape != shape or x.dtype != np.float32:
        raise ValueError("Unexpected staging array. Use an empty output directory.")
    # An interrupted run can reuse only complete blocks with the reference hash.
    pending = [i for i, r in enumerate(rows)
               if not matches_descriptor(r, x[i*block:(i+1)*block], strict=strict)]
    done = len(rows) - len(pending)
    print(f"{dataset}: {done} verified previously; processing {len(pending)} recordings", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(pending), 32):
            ids = pending[start:start+32]
            for i, result in zip(ids, pool.map(convert, [tasks[i] for i in ids])):
                x[i*block:(i+1)*block] = result
                done += 1
            x.flush()
            print(f"Verified {done}/{len(rows)} recordings", flush=True)

    def repeat(field, dtype=np.int64):
        return np.repeat(np.array([r[field] for r in rows], dtype=dtype), block)

    if dataset == "huang":
        np.savez(partial / "win_256_fft1.npz", X=x, Y_cause=repeat("label"),
                 Y_dom=x[:, :, 1].mean(1), dataset_ids=repeat("source_id", np.int32))
        del x
        verify_inputs(dataset, partial, strict=strict)
        temp.unlink()
    else:
        np.save(partial / "rpm.npy", x[:, 6, 0])
        del x
        for key, field in [("y", "label"), ("source_ids", "source_id"), ("condition_ids", "condition_id")]:
            np.save(partial / (key + ".npy"), repeat(field))
        np.save(partial / "sample_ids.npy", np.arange(shape[0], dtype=np.int64))
        np.save(partial / "window_start.npy", np.tile(np.arange(block, dtype=np.int64) * 2048, len(rows)))
        verify_inputs(dataset, partial, strict=strict)
    partial.rename(target)
    print(f"PASS: verified inputs saved to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ottawa", "mafaulda"])
    parser.add_argument("source", type=Path, help="Original ZIP or extracted directory")
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("EDR2_DATA", ROOT / "data")))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--strict", action="store_true",
                        help="Reject the documented one-coefficient MAFAULDA FFT variant")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    build(args.source, "huang" if args.dataset == "ottawa" else "mafaulda", args.output, args.workers,
          strict=args.strict)
