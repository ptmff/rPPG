"""POS: Wang et al., "Algorithmic Principles of Remote PPG", IEEE TBME 2017.
No training; works on the mean skin colour over time."""
import numpy as np
from scipy.signal import periodogram

from .. import multiregion
from .. import signal as sig


class POS:
    name = "POS"
    needs = "rgb"

    def __init__(self, fs=30.0, window_s=10.0, denoise=True):
        self.fs = fs
        self.denoise = denoise
        self.window_s = window_s

    def bvp(self, t, x):
        """t: (N,) timestamps in s; x: (N, 3) mean skin colour, or (N, N_FEATURES, 3) from
        FaceTracker.features() for the multi-region run with denoising. Returns (fs, BVP)."""
        if np.ndim(x) == 3:
            return multiregion.bvp(self.trace, self.fs, t, x, self.denoise)[:2]
        return self.trace(t, x)

    def trace(self, t, rgb):
        """BVP of one colour trace: t (N,) timestamps, rgb (N, 3). Returns (fs, BVP)."""
        _, c = sig.resample_uniform(t, rgb, self.fs)
        n = len(c)
        l = int(np.ceil(1.6 * self.fs))  # 1.6 s sub-windows, overlap-added
        h = np.zeros(n)
        if n >= l:
            windows = np.lib.stride_tricks.sliding_window_view(c, l, axis=0)
            norm = windows / (windows.mean(axis=2, keepdims=True) + 1e-9)
            red, green, blue = norm.transpose(1, 0, 2)
            x = green - blue
            y = green + blue - 2 * red
            pulse = x + x.std(axis=1, keepdims=True) / (y.std(axis=1, keepdims=True) + 1e-9) * y
            pulse -= pulse.mean(axis=1, keepdims=True)
            for offset in range(l):
                h[offset:offset + len(pulse)] += pulse[:, offset]
        h = sig.detrend(h, 100)
        return self.fs, sig.bandpass(h, self.fs)


def _regional_spectrum(waves, fs):
    frequencies, power = periodogram(waves, fs=fs, window="hann", nfft=2048, detrend=False)
    band = (frequencies >= sig.F_LO) & (frequencies <= sig.F_HI)
    bpm = 60 * frequencies[band]
    power = power[:, band]
    energy = power.sum(axis=1, keepdims=True)
    power = np.divide(power, energy, out=np.zeros_like(power), where=energy > 1e-14)
    combined = power.mean(axis=0)
    peak = bpm[np.argmax(combined)]
    concentration = combined[np.abs(bpm - peak) <= 6].sum()
    return peak, concentration, bpm[np.argmax(power, axis=1)]


def regional_pulse(method, timestamps, regions):
    """Estimate a shared pulse using phase-independent spectra of separate skin ROIs."""
    usable = np.isfinite(regions).all(axis=(0, 2))
    if usable.sum() < 2:
        return None
    traces = regions[:, usable, :].transpose(1, 0, 2)
    fs, waves = zip(*(method.bvp(timestamps, trace) for trace in traces))
    fs = fs[0]
    waves = np.asarray(waves)
    peak, concentration, region_peaks = _regional_spectrum(waves, fs)
    if concentration < 0.32 or (np.abs(region_peaks - peak) <= 6).sum() < 2:
        return None

    # Compare overlapping portions of the longer window to reject transient artefacts.
    span = round(9 * fs)
    for segment in (waves[:, :span], waves[:, -span:]):
        sub_peak, sub_concentration, _ = _regional_spectrum(segment, fs)
        if abs(sub_peak - peak) > 8 or sub_concentration < 0.21:
            return None
    return float(peak)
