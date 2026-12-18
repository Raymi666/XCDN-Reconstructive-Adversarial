# XCDN: reconstructive adversarial diagnosis

Research code for **Cause–context disentanglement: A reconstructive adversarial model for vibration-based fault diagnosis under variable operating conditions**  
Raymi Vásquez · Viviana Meruane · Enrique López

How much operating speed remains accessible from the diagnostic representation? How much fault information remains in the contextual representation? ED-R2 studies these questions alongside diagnosis and reconstruction. High diagnostic accuracy alone does not establish separation.

## Start here

Download the repository ZIP and extract it once, or clone it. Leave the archives inside `checkpoints/` zipped. From the project root:

```bash
python3 reproduce.py
```

This command needs Python 3.10 or later and **no external packages**. It aggregates the frozen measurements in `results.csv`. It does not perform inference.

For inference, use Python 3.10 (tested on macOS arm64). No GPU, training or dataset download is required for the following checks.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python demo.py --dataset mafaulda --backbone transformer --seed 52
python verify.py
```

On Windows, activate with `.venv\Scripts\activate` instead. The default demo uses Ottawa A, CNN, seed 42, joint. Try `--profile B` for another Ottawa split or `--stage refined` for the paired secondary state. A row shows the predicted fault, the RPM recovered from the supplied context and the standardized reconstruction error. The small example set is not a benchmark.

`verify.py` checks the manuscript's 44 means and 36 standard deviations, recording splits, source file hashes for the model and training code, and all 60 states. It runs 264 example forward passes, comparing latent codes, logits, speed and reconstruction error by channel against archived references. It fails on missing, mismatched or corrupted weights. The example inputs are reused across seeds and states.

## What is being compared?

One reconstructive adversarial design, implemented with two backbones. A 16-dimensional code is split directly into the diagnostic component `z_c` (first eight entries) and the contextual component `z_d` (last eight). The classifier uses `z_c`; the speed head uses `z_d`. Both components feed the decoder. Two gradient-reversal adversaries target speed bins from `z_c` and class from `z_d`. Independent ridge and logistic probes are fitted **after training**, on optimization codes only.

| Dataset | Held-out unit | Recordings: optimization / validation / test | Windows per split | Input | Classes |
|---|---|---:|---:|---:|---:|
| Ottawa (Huang and Baddour) | One speed profile, A to D | 18 / 9 / 9 | 7,020 / 3,510 / 3,510 | 2 × 256 | 3 |
| MAFAULDA | Recordings, one fixed split | 1,097 / 366 / 488 | 26,328 / 8,784 / 11,712 | 7 × 1,025 | 10 |

Ottawa: 4 profiles × 2 backbones × 3 seeds = 24 runs. MAFAULDA: 1 split × 2 backbones × 3 seeds = 6 runs. Seeds are 42, 52 and 62. Each of the **30 training trajectories** has two final states, not two independent runs.

- **Joint** (primary): 10 reconstruction epochs, then 120 joint epochs for Ottawa or 90 for MAFAULDA.
- **Refined** (secondary): 10 additional diagnostic epochs. The shared encoder can still change. Contextual projection rows are masked; the decoder, contextual head and adversaries are frozen.

### Joint test results

| Dataset | Backbone | Window macro F1 (mean ± SD) | Accuracy | Contextual head R² |
|---|---|---:|---:|---:|
| Ottawa | CNN | 0.9954 ± 0.0078 | 0.9955 | 0.9850 |
| Ottawa | Transformer | 0.9925 ± 0.0103 | 0.9925 | 0.9864 |
| MAFAULDA | CNN | 0.9996 ± 0.0004 | 0.9997 | 0.9950 |
| MAFAULDA | Transformer | 0.9971 ± 0.0020 | 0.9977 | 0.9941 |

For Ottawa, average seeds within each held-out profile, then compute the mean and sample SD across the four profiles. For MAFAULDA, use the three seeds on one fixed recording split. Changes are computed as refined minus joint within run before aggregation. Speed is provided at the input, so the contextual head measures retention, not independent speed estimation. MAFAULDA does not test unseen speed profiles.

## Explain a prediction

```bash
python -m pip install -r requirements-xai.txt
python explain.py
```

This repeats DeepSHAP on the frozen **heads**, not raw signals. The four joint runs use seed 42, Ottawa A or the fixed MAFAULDA split, and both backbones. The original class-balanced, recording-aware selection (seed 777) uses 63 / 60 optimization windows as background and 48 / 160 held-out windows for explanation, respectively. The script checks diagnostic logits, standardized speed and physical RPM contributions against `explanations.npz`. Coordinates are specific to each trained representation.

## Full experiments

The original recordings and complete processed datasets are not distributed here. Request the processed ED-R2 inputs from the corresponding author. `inputs.json` gives the required filenames and SHA-256 hashes. Do not substitute other descriptors with matching dimensions. The loader checks the inputs and applies `splits.csv` by recording.

```text
data/
  huang/win_256_fft1.npz
  mafaulda/
    X.npy             y.npy          rpm.npy
    source_ids.npy    sample_ids.npy condition_ids.npy    window_start.npy
```

Alternatively, set `EDR2_DATA` to the directory containing both subdirectories. Only the selected dataset is needed. Check the inputs first:

```bash
python experiment.py check-data --dataset ottawa --profile A
python experiment.py check-data --dataset mafaulda
python experiment.py evaluate --dataset ottawa --profile A --backbone cnn --seed 42 --stage joint
```

Evaluation computes all partitions, reconstruction controls and post hoc probes for one checkpoint. It writes a new directory under `runs/evaluation/`. For a new, potentially expensive training run, use an explicit command such as `python experiment.py train --dataset ottawa --profile A --backbone cnn --seed 42 --device cpu`. Training uses batch size 32, saves both states under `runs/` and will not overwrite an existing run. The default device is CPU; `mps` and `cuda` depend on hardware. The original neural training used MPS. Retraining need not yield identical weights.

### Input conventions

- Ottawa: the verified descriptor archive contains 390 windows per recording. Each vibration window at 10 kHz has 256 samples. After Fourier interpolation to 512 points, the first 256 magnitudes of the centered FFT exclude DC. The second channel is the corresponding 256-sample temporal RPM trace. Its mean supplies the target.
- MAFAULDA: six acceleration channels, no microphone. Polyphase resampling from 50 to 10 kHz, 24 non-overlapping windows of 2,048 samples per file. Apply log1p to the 1,025 real-FFT magnitudes per channel, with the archived numerical floor of 1e-12. The seventh channel repeats the tachometer-derived file RPM. The cycle estimator is in `edr2/cycle_rpm.py`.
- For new descriptors use `python demo.py --input descriptors.npy` with the matching dataset and profile options. Supply finite, unstandardized processed inputs in [windows, channels, positions] order. The saved optimization statistics are applied automatically. Do not feed raw waveforms.

## Audit trail

| File | Role |
|---|---|
| `edr2/models.py`, `edr2/training.py` | Original model, loss, optimization, evaluation, probes and controls. |
| `edr2/data.py`, `edr2/partitions.py` | Portable cache reader and original fold preprocessing, dataset and sampler logic. |
| `edr2/config_effective_*.json` | Four configuration snapshots. MAFAULDA uses the cycle-RPM training amendment. These document the original settings; they are not a hyperparameter editor. |
| `checkpoints.csv` | Maps run and state to archive member, original weight checksum, training source and original protocol/configuration digests. |
| `results.csv`, `reported.csv` | Unrounded measurements per state and transcribed manuscript table cells. |
| `preprocessing.json`, `classes.csv`, `splits.csv` | Training-only normalization, labels, recording partitions. |
| `examples.npz`, `reference.json` | One standardized test window per class per split and the corresponding archived outputs. |

The model and training modules are byte-identical to the ED-R2 archive. Local paths have been removed from configuration snapshots. The portable locks identify the original hashes but are not the original machine-specific files. The repository starts at verified descriptors, not raw-signal regeneration.

**Numerical reproducibility.** All archived test head predictions were checked on the saved representations. In the original macOS arm64 conda environment (Python 3.10.19, NumPy 1.26.4, SciPy 1.15.2, scikit-learn 1.7.2, OpenBLAS 0.3.30) all probe metrics matched when refitted on the original codes. A separate pip environment with the same Python package versions produced differences up to 0.342 percentage points in ordinary accuracy for the Ottawa Transformer speed-bin probe. This is a post hoc fit, not a change to the archived fault predictions. Use the frozen measurements for the exact reported aggregates.

Private research snapshot. No redistribution license is granted in this version.
