"""Small checks for the raw-data pipeline; no research data or weights required."""
import io
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat

from edr2.data import MAFAULDA_PIP_X, verify_inputs
from edr2.tachometer import detect_tachometer_events
from edr2.cycle_rpm import CycleRPMConfig, estimate_cycle_rpm
from prepare import convert, locate, manifest, mechanical_inputs, ottawa
from scipy.signal import resample_poly


class TestInputs(unittest.TestCase):
    def test_manifests(self):
        for ds, count, classes in [("huang", 36, 3), ("mafaulda", 1951, 10)]:
            rows = manifest(ds)
            self.assertEqual(len(rows), count)
            self.assertEqual({r["label"] for r in rows}, set(range(classes)))
            for field in ("source_id", "relative_path", "raw_sha256"):
                self.assertEqual(len({r[field] for r in rows}), count)

    def test_wrapped_zip(self):
        row = manifest("mafaulda")[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.zip"
            with ZipFile(path, "w") as z:
                z.writestr("full/" + row["relative_path"], b"changed")
            member = locate(path, [row])[row["relative_path"]]
            with self.assertRaisesRegex(ValueError, "Original recording differs"):
                convert((path, member, row))

    def test_directory_ambiguity(self):
        rows = [{"relative_path": "H-A-1.mat"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                locate(path, rows)
            for part in ("a", "b"):
                (path / part).mkdir()
                (path / part / "H-A-1.mat").touch()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                locate(path, rows)

    def test_invalid_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "win_256_fft1.npz").write_bytes(b"not the study input")
            with self.assertRaisesRegex(ValueError, "Unexpected processed"):
                verify_inputs("huang", Path(tmp))

    def test_mafaulda_variant_is_explicit_and_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "X.npy").touch()
            lock = {"inputs": {"X.npy": "study"}}
            with patch("edr2.data.read_json", return_value=lock), patch("edr2.data.sha256_file") as sha:
                sha.return_value = "study"
                verify_inputs("mafaulda", folder, strict=True)
                sha.return_value = MAFAULDA_PIP_X
                with self.assertWarnsRegex(RuntimeWarning, "one optimization"):
                    verify_inputs("mafaulda", folder)
                with self.assertRaisesRegex(ValueError, "Strict mode"):
                    verify_inputs("mafaulda", folder, strict=True)
                sha.return_value = "unknown"
                with self.assertRaisesRegex(ValueError, "Unexpected processed"):
                    verify_inputs("mafaulda", folder)
                with self.assertRaisesRegex(ValueError, "Unexpected processed"):
                    verify_inputs("huang", folder)

    def test_ottawa_encoder(self):
        # 200 kHz, 10 samples per pulse and 1024 pulses per revolution.
        stream = io.BytesIO()
        time = np.arange(2_000_000)
        savemat(stream, {"Channel_1": np.zeros(time.size, dtype=np.float32),
                         "Channel_2": ((time % 10) < 3).astype(np.uint8) * 5})
        x = ottawa(stream.getvalue())
        self.assertEqual(x.shape, (390, 256, 2))
        np.testing.assert_allclose(x[:, :, 1], 60 * 200000 / (10 * 1024), atol=1e-3)
        self.assertEqual(np.count_nonzero(x[:, :, 0]), 0)

    def test_mafaulda_resampling(self):
        signal = np.random.default_rng(42).normal(size=(250000, 6))
        ref = resample_poly(signal, 1, 5, axis=0, window=("kaiser", 5.0), padtype="constant")
        np.testing.assert_allclose(mechanical_inputs(signal), ref[:24 * 2048], atol=1e-13, rtol=0)

    def test_mafaulda_tachometer(self):
        config = CycleRPMConfig()
        # 110 high samples per 2000-sample cycle, one pulse per revolution.
        signal = (np.arange(250000) % 2000 < 110).astype(float)
        result = estimate_cycle_rpm(signal, detect_tachometer_events(signal), config)
        self.assertEqual(result["status"], "PASS")
        self.assertAlmostEqual(result["rpm_file"], 1500, places=4)

    def test_cycle_qa_rejects_broad_waveform(self):
        config = CycleRPMConfig()
        signal = np.sin(2 * np.pi * 25 * np.arange(250000) / config.fs_hz)
        result = estimate_cycle_rpm(signal, detect_tachometer_events(signal), config)
        self.assertNotEqual(result["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
