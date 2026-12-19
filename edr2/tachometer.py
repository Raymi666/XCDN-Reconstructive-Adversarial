from typing import Any

import numpy as np

FS_RAW = 50000.0


def detect_tachometer_events(tach: np.ndarray, fs_raw: float = FS_RAW) -> dict[str, Any]:
    signal = np.asarray(tach, dtype=np.float64)
    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Tachometer must be a finite non-empty one-dimensional signal")
    q_low, q_high = np.quantile(signal, [0.001, 0.999], method="linear")
    amplitude = q_high - q_low
    floor = 100 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(signal))))
    if not np.isfinite(amplitude) or amplitude <= floor:
        raise ValueError("Tachometer robust amplitude is below the ED-R2 floor")
    low = q_low + 0.30 * amplitude
    high = q_low + 0.70 * amplitude
    events: list[float] = []
    armed = False
    for index, value in enumerate(signal):
        if not armed:
            if value <= low:
                armed = True
            continue
        if value >= high:
            previous = signal[index - 1] if index else value
            fraction = 0.0 if value == previous else float((high - previous) / (value - previous))
            fraction = min(1.0, max(0.0, fraction))
            events.append((max(0, index - 1) + fraction) / fs_raw)
            armed = False
    return {
        "events": np.asarray(events, dtype=np.float64),
        "q001": float(q_low),
        "q999": float(q_high),
        "threshold_low": float(low),
        "threshold_high": float(high),
        "amplitude_floor": float(floor),
    }
