from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.signal import find_peaks


METHOD_ID = "R2_FILE_RPM_CYCLE_V1"


@dataclass(frozen=True)
class CycleRPMConfig:
    fs_hz: float = 50000.0
    ppr: float = 1.0
    min_events: int = 12
    min_cycles: int = 12
    min_coverage: float = 0.80
    min_cycle_inband_fraction: float = 0.90
    cycle_inband_lower: float = 0.50
    cycle_inband_upper: float = 1.50
    zero_lag_high_run_factor: float = 2.0
    acf_min_height: float = 0.60
    acf_min_prominence: float = 0.01
    harmonic_window_fraction: float = 0.10
    min_harmonic_recurrence_fraction: float = 0.45
    min_harmonic_recurrences: int = 3
    phase_density_half_width_fraction: float = 0.10
    phase_assignment_tolerance_fraction: float = 0.30
    phase_fit_iterations: int = 3
    max_acf_cycle_disagreement_fraction: float = 0.05
    spectral_frequency_tolerance_fraction: float = 0.03
    spectral_max_harmonic: int = 8
    min_spectral_fundamental_support: float = 0.10
    ambiguity_score_ratio: float = 0.95
    harmonic_ratio_tolerance_fraction: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _blocked(reason: str, **values: Any) -> dict[str, Any]:
    return {
        "status": "FILE_RPM_QA_BLOCKED",
        "reason": reason,
        "method": METHOD_ID,
        **values,
    }


def hysteretic_binary(
    signal: np.ndarray,
    threshold_low: float,
    threshold_high: float,
) -> np.ndarray:
    """Return a binary pulse state without altering the input signal."""
    values = np.asarray(signal, dtype=np.float64)
    state = np.zeros(values.size, dtype=np.uint8)
    high_state = False
    for index, value in enumerate(values):
        if high_state:
            if value <= threshold_low:
                high_state = False
        elif value >= threshold_high:
            high_state = True
        state[index] = int(high_state)
    return state


def _positive_run_widths(binary: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(binary, dtype=np.int8), (1, 1))
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    return (stops - starts).astype(np.int64)


def _autocorrelation(binary: np.ndarray, max_lag: int) -> np.ndarray:
    centered = np.asarray(binary, dtype=np.float64) - float(np.mean(binary))
    energy = float(np.dot(centered, centered))
    if not np.isfinite(energy) or energy <= np.finfo(np.float64).eps:
        raise ValueError("Binarized tachometer has no usable variance")
    size = centered.size
    nfft = 1 << int(np.ceil(np.log2(2 * size - 1)))
    spectrum = np.fft.rfft(centered, n=nfft)
    numerator = np.fft.irfft(spectrum * np.conjugate(spectrum), n=nfft)[: max_lag + 1]
    denominator = np.arange(size, size - max_lag - 1, -1, dtype=np.float64)
    acf = numerator / denominator
    acf /= acf[0]
    return acf


def _group_close_peaks(peaks: np.ndarray, values: np.ndarray, fraction: float) -> list[int]:
    if peaks.size == 0:
        return []
    groups: list[list[int]] = [[int(peaks[0])]]
    for peak in peaks[1:]:
        current = groups[-1]
        reference = float(np.median(current))
        if float(peak) <= reference * (1.0 + fraction):
            current.append(int(peak))
        else:
            groups.append([int(peak)])
    return [max(group, key=lambda index: (float(values[index]), -index)) for group in groups]


def _harmonic_fit(
    acf: np.ndarray,
    base_lag: int,
    max_lag: int,
    window_fraction: float,
) -> dict[str, Any]:
    harmonics: list[int] = []
    lags: list[int] = []
    strengths: list[float] = []
    maximum_harmonic = max(1, int(max_lag // base_lag))
    for harmonic in range(1, maximum_harmonic + 1):
        expected = harmonic * base_lag
        # Keep neighboring harmonics disjoint: tolerance is relative to the
        # candidate period, not to the progressively larger expected lag.
        half_width = max(2, int(round(base_lag * window_fraction)))
        left = max(1, expected - half_width)
        right = min(max_lag, expected + half_width)
        if right <= left:
            continue
        local = acf[left : right + 1]
        maximum = float(np.max(local))
        tied = np.flatnonzero(np.isclose(local, maximum, rtol=1e-10, atol=1e-12)) + left
        best = int(tied[int(np.argmin(np.abs(tied - expected)))])
        harmonics.append(harmonic)
        lags.append(best)
        strengths.append(float(acf[best]))
    k = np.asarray(harmonics, dtype=np.float64)
    lag = np.asarray(lags, dtype=np.float64)
    positive = np.asarray(strengths) >= 0.0
    if int(np.sum(positive)) < 2:
        return {
            "period_samples": float(base_lag),
            "recurrence_fraction": 0.0,
            "recurrence_score": float("nan"),
            "harmonics": harmonics,
            "lags": lags,
            "strengths": strengths,
        }
    k_fit = k[positive]
    lag_fit = lag[positive]
    period = float(np.dot(k_fit, lag_fit) / np.dot(k_fit, k_fit))
    recurrent = np.asarray(strengths) >= 0.50 * float(acf[base_lag])
    return {
        "period_samples": period,
        "recurrence_fraction": float(np.mean(recurrent)),
        "recurrence_score": float(np.mean(np.asarray(strengths)[recurrent])) if np.any(recurrent) else 0.0,
        "harmonics": harmonics,
        "lags": lags,
        "strengths": strengths,
    }


def _spectral_control(
    binary: np.ndarray,
    period_samples: float,
    config: CycleRPMConfig,
) -> dict[str, Any]:
    centered = np.asarray(binary, dtype=np.float64) - float(np.mean(binary))
    power = np.abs(np.fft.rfft(centered)) ** 2
    frequencies = np.fft.rfftfreq(centered.size, d=1.0 / config.fs_hz)
    fundamental_hz = config.fs_hz / period_samples
    low_hz = config.fs_hz * config.min_cycles / centered.size
    high_hz = config.fs_hz / max(2.0, config.zero_lag_high_run_factor)
    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    band[0] = False
    if not np.any(band) or float(np.max(power[band])) <= 0:
        return {
            "status": "BLOCKED",
            "reason": "No usable complementary spectral peak",
            "fundamental_hz": fundamental_hz,
            "dominant_hz": float("nan"),
            "dominant_harmonic": None,
            "fundamental_support_ratio": 0.0,
        }
    band_indices = np.flatnonzero(band)
    dominant_index = int(band_indices[int(np.argmax(power[band]))])
    dominant_hz = float(frequencies[dominant_index])
    dominant_harmonic = int(round(dominant_hz / fundamental_hz)) if fundamental_hz > 0 else 0
    harmonic_error = (
        abs(dominant_hz - dominant_harmonic * fundamental_hz) / (dominant_harmonic * fundamental_hz)
        if dominant_harmonic > 0
        else float("inf")
    )
    tolerance = config.spectral_frequency_tolerance_fraction
    fundamental_band = np.abs(frequencies - fundamental_hz) <= tolerance * fundamental_hz
    fundamental_power = float(np.max(power[fundamental_band])) if np.any(fundamental_band) else 0.0
    support = fundamental_power / float(power[dominant_index])
    harmonic_supported = (
        1 <= dominant_harmonic <= config.spectral_max_harmonic
        and harmonic_error <= tolerance
    )
    passed = harmonic_supported and support >= config.min_spectral_fundamental_support
    return {
        "status": "PASS" if passed else "BLOCKED",
        "reason": "" if passed else "Spectral control does not support the ACF fundamental",
        "fundamental_hz": fundamental_hz,
        "dominant_hz": dominant_hz,
        "dominant_harmonic": dominant_harmonic,
        "dominant_harmonic_relative_error": harmonic_error,
        "fundamental_support_ratio": support,
    }


def _circular_phase_center(phases: np.ndarray, period: float, half_width: float) -> float:
    ordered = np.sort(np.mod(phases, period))
    extended = np.concatenate((ordered, ordered + period))
    left = 0
    best_left = 0
    best_right = 0
    for right in range(extended.size):
        while extended[right] - extended[left] > 2.0 * half_width:
            left += 1
        if right - left > best_right - best_left:
            best_left, best_right = left, right
    cluster = extended[best_left : best_right + 1]
    angles = 2.0 * np.pi * np.mod(cluster, period) / period
    center = np.angle(np.mean(np.exp(1j * angles)))
    return float(np.mod(center, 2.0 * np.pi) * period / (2.0 * np.pi))


def _consolidate_events(
    event_samples: np.ndarray,
    period_samples: float,
    config: CycleRPMConfig,
) -> dict[str, Any]:
    event_samples = np.asarray(event_samples, dtype=np.float64)
    half_width = config.phase_density_half_width_fraction * period_samples
    phase = _circular_phase_center(event_samples, period_samples, half_width)
    slope = float(period_samples)
    intercept = float(phase)
    selected_indices = np.empty(0, dtype=np.int64)
    cycle_indices = np.empty(0, dtype=np.int64)
    residuals = np.empty(0, dtype=np.float64)
    assigned_cycles = np.full(event_samples.size, -1, dtype=np.int64)
    selected_mask = np.zeros(event_samples.size, dtype=bool)
    eligible_mask = np.zeros(event_samples.size, dtype=bool)
    for _ in range(config.phase_fit_iterations):
        cycle = np.rint((event_samples - intercept) / slope).astype(np.int64)
        predicted = intercept + cycle * slope
        residual = event_samples - predicted
        eligible = np.abs(residual) <= config.phase_assignment_tolerance_fraction * slope
        chosen: list[int] = []
        for value in np.unique(cycle[eligible]):
            candidates = np.flatnonzero(eligible & (cycle == value))
            chosen.append(int(candidates[int(np.argmin(np.abs(residual[candidates])))]))
        selected_indices = np.asarray(sorted(chosen), dtype=np.int64)
        if selected_indices.size < 2:
            break
        cycle_indices = cycle[selected_indices]
        design = np.column_stack((np.ones(cycle_indices.size), cycle_indices))
        intercept, slope = np.linalg.lstsq(design, event_samples[selected_indices], rcond=None)[0]
        intercept = float(intercept)
        slope = float(slope)
        assigned_cycles = cycle
        residuals = residual
        selected_mask = np.zeros(event_samples.size, dtype=bool)
        selected_mask[selected_indices] = True
        eligible_mask = eligible
    if selected_indices.size:
        cycle_indices = assigned_cycles[selected_indices]
    reasons = np.full(event_samples.size, "phase_outlier", dtype="U24")
    reasons[eligible_mask] = "duplicate_same_cycle"
    reasons[selected_mask] = "selected"
    cycle_differences = np.diff(cycle_indices)
    sample_differences = np.diff(event_samples[selected_indices])
    valid_differences = cycle_differences > 0
    normalized_periods = sample_differences[valid_differences] / cycle_differences[valid_differences]
    mapping = {
        "event_index": np.arange(event_samples.size, dtype=np.int64),
        "event_sample": event_samples,
        "cycle_index": assigned_cycles,
        "phase_residual_samples": residuals,
        "reason": reasons,
    }
    return {
        "selected_indices": selected_indices,
        "selected_samples": event_samples[selected_indices],
        "cycle_indices": cycle_indices,
        "normalized_periods_samples": normalized_periods,
        "fitted_period_samples": slope,
        "fitted_intercept_samples": intercept,
        "mapping": mapping,
    }


def estimate_cycle_rpm(
    tachometer: np.ndarray,
    original_detection: dict[str, Any],
    config: CycleRPMConfig,
) -> dict[str, Any]:
    signal = np.asarray(tachometer, dtype=np.float64)
    events_s = np.asarray(original_detection.get("events", []), dtype=np.float64)
    common = {
        "fs_raw_hz": config.fs_hz,
        "ppr": config.ppr,
        "ppr_physically_verified": False,
        "n_original_events": int(events_s.size),
        "threshold_q001": float(original_detection.get("q001", np.nan)),
        "threshold_q999": float(original_detection.get("q999", np.nan)),
        "threshold_low": float(original_detection.get("threshold_low", np.nan)),
        "threshold_high": float(original_detection.get("threshold_high", np.nan)),
    }
    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        return _blocked("Tachometer must be finite, non-empty, and one-dimensional", **common)
    if events_s.size < config.min_events:
        return _blocked("Insufficient original threshold events", **common)
    binary = hysteretic_binary(signal, common["threshold_low"], common["threshold_high"])
    widths = _positive_run_widths(binary)
    if widths.size == 0:
        return _blocked("Binarized tachometer contains no positive runs", **common)
    median_high_width = float(np.median(widths))
    zero_lag_exclusion = max(2, int(np.ceil(config.zero_lag_high_run_factor * median_high_width)))
    max_lag = int(signal.size // config.min_cycles)
    if zero_lag_exclusion >= max_lag:
        return _blocked("Zero-lag exclusion leaves no admissible period range", **common)
    try:
        acf = _autocorrelation(binary, max_lag)
    except ValueError as exc:
        return _blocked(str(exc), **common)
    local_peaks, properties = find_peaks(
        acf[zero_lag_exclusion : max_lag + 1],
        height=config.acf_min_height,
        prominence=config.acf_min_prominence,
    )
    peaks = local_peaks + zero_lag_exclusion
    grouped = _group_close_peaks(peaks, acf, config.harmonic_window_fraction)
    candidates: list[dict[str, Any]] = []
    for peak in grouped:
        fit = _harmonic_fit(acf, peak, max_lag, config.harmonic_window_fraction)
        enough_recurrences = int(
            np.sum(np.asarray(fit["strengths"]) >= 0.50 * float(acf[peak]))
        ) >= config.min_harmonic_recurrences
        fit.update(
            {
                "base_lag": int(peak),
                "base_acf": float(acf[peak]),
                "eligible": bool(
                    enough_recurrences
                    and fit["recurrence_fraction"] >= config.min_harmonic_recurrence_fraction
                ),
            }
        )
        candidates.append(fit)
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    if not eligible:
        return _blocked(
            "No recurrent ACF fundamental passed the frozen candidate rules",
            **common,
            median_high_run_width_samples=median_high_width,
            zero_lag_exclusion_samples=zero_lag_exclusion,
            acf_candidates=candidates,
        )
    for candidate in eligible:
        candidate["spectral_control"] = _spectral_control(binary, candidate["period_samples"], config)
    jointly_supported = [
        candidate for candidate in eligible if candidate["spectral_control"]["status"] == "PASS"
    ]
    if not jointly_supported:
        return _blocked(
            "No ACF candidate passed the complementary spectral control",
            **common,
            median_high_run_width_samples=median_high_width,
            zero_lag_exclusion_samples=zero_lag_exclusion,
            acf_candidates=candidates,
        )
    # Fundamental selection is based on the smallest jointly supported
    # recurring period, never on the globally largest autocorrelation peak.
    selected = jointly_supported[0]
    spectral = selected["spectral_control"]
    ambiguous: list[dict[str, float]] = []
    for candidate in jointly_supported[1:]:
        ratio = candidate["period_samples"] / selected["period_samples"]
        integer = max(1, int(round(ratio)))
        harmonic_error = abs(ratio - integer) / integer
        comparably_strong = candidate["recurrence_score"] >= (
            config.ambiguity_score_ratio * selected["recurrence_score"]
        )
        if harmonic_error > config.harmonic_ratio_tolerance_fraction and comparably_strong:
            ambiguous.append(
                {
                    "period_samples": float(candidate["period_samples"]),
                    "ratio_to_selected": float(ratio),
                    "recurrence_score": float(candidate["recurrence_score"]),
                }
            )
    if ambiguous:
        return _blocked(
            "Competing non-harmonic periodicities remain ambiguous",
            **common,
            acf_candidates=candidates,
            acf_period_samples=selected["period_samples"],
            spectral_control=spectral,
            ambiguous_candidates=ambiguous,
        )
    consolidated = _consolidate_events(events_s * config.fs_hz, selected["period_samples"], config)
    periods = consolidated["normalized_periods_samples"]
    interval_ok = bool(periods.size and np.isfinite(periods).all() and np.all(periods > 0))
    median_period_samples = float(np.median(periods)) if interval_ok else float("nan")
    mad_period_samples = (
        float(np.median(np.abs(periods - median_period_samples))) if interval_ok else float("nan")
    )
    inband = (
        (periods >= config.cycle_inband_lower * median_period_samples)
        & (periods <= config.cycle_inband_upper * median_period_samples)
        if interval_ok and median_period_samples > 0
        else np.zeros(periods.size, dtype=bool)
    )
    inband_fraction = float(np.mean(inband)) if periods.size else 0.0
    selected_samples = consolidated["selected_samples"]
    duration_samples = float(signal.size)
    coverage = (
        float((selected_samples[-1] - selected_samples[0]) / duration_samples)
        if selected_samples.size >= 2
        else 0.0
    )
    acf_cycle_disagreement = (
        abs(median_period_samples - selected["period_samples"]) / selected["period_samples"]
        if np.isfinite(median_period_samples) and selected["period_samples"] > 0
        else float("inf")
    )
    passed = bool(
        consolidated["selected_indices"].size >= config.min_cycles
        and interval_ok
        and coverage >= config.min_coverage
        and inband_fraction >= config.min_cycle_inband_fraction
        and acf_cycle_disagreement <= config.max_acf_cycle_disagreement_fraction
    )
    median_period_s = median_period_samples / config.fs_hz
    return {
        "status": "PASS" if passed else "FILE_RPM_QA_BLOCKED",
        "reason": "" if passed else "One or more frozen cycle-level RPM QA criteria failed",
        "method": METHOD_ID,
        **common,
        "median_high_run_width_samples": median_high_width,
        "zero_lag_exclusion_samples": zero_lag_exclusion,
        "acf_period_samples": float(selected["period_samples"]),
        "acf_base_lag_samples": int(selected["base_lag"]),
        "acf_base_strength": float(selected["base_acf"]),
        "acf_recurrence_fraction": float(selected["recurrence_fraction"]),
        "acf_recurrence_score": float(selected["recurrence_score"]),
        "acf_cycle_disagreement_fraction": float(acf_cycle_disagreement),
        "spectral_control": spectral,
        "n_consolidated_cycles": int(consolidated["selected_indices"].size),
        "n_duplicate_same_cycle": int(np.sum(consolidated["mapping"]["reason"] == "duplicate_same_cycle")),
        "n_phase_outliers": int(np.sum(consolidated["mapping"]["reason"] == "phase_outlier")),
        "n_cycle_intervals": int(periods.size),
        "all_cycle_intervals_positive_finite": interval_ok,
        "coverage": coverage,
        "median_period_s": median_period_s,
        "interval_mad_s": mad_period_samples / config.fs_hz,
        "inband_fraction": inband_fraction,
        "out_of_band_fraction": 1.0 - inband_fraction,
        "event_frequency_hz": float(1.0 / median_period_s) if median_period_s > 0 else float("nan"),
        "rpm_file": float(60.0 / (config.ppr * median_period_s)) if median_period_s > 0 else float("nan"),
        "mapping": consolidated["mapping"],
        "acf_candidates": candidates,
        "binary": binary,
        "acf": acf,
    }
