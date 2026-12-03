"""Data access and signal processing for the visualization app (no plotting here)."""

import re
from functools import lru_cache

import librosa
import numpy as np
import pandas as pd
import pywt
from pyts.approximation import PiecewiseAggregateApproximation
from pyts.image import GramianAngularField, MarkovTransitionField, RecurrencePlot
from scipy import signal as sps

from femto_rul.config import APPROACHES, EOL, METHODS, RAW_SCALING, RECORD_LENGTH, ROOT, RUL, SAMPLE_RATE, Settings
from femto_rul.config import TEST_BEARINGS, TRAIN_BEARINGS
from femto_rul.data import last_cycle_index

CHANNELS = ("horizontal", "vertical")
SAMPLES_PER_SECOND = RECORD_LENGTH // 10  # one record of 2560 samples every 10 s of lifetime
SCALINGS = ("raw", "min-max", "standard")
SETTINGS = Settings()


# ---------------------------------------------------------------------- bearings
def bearing_kind(bearing):
    """Data folder of the run-to-failure recording: "train" or "full"."""
    return "train" if bearing in TRAIN_BEARINGS else "full"


def bearing_label(bearing):
    """Readable name, e.g. "13 (test)"."""
    return f"{bearing} ({'train' if bearing in TRAIN_BEARINGS else 'test'})"


def bearing_options():
    """Options for a bearing selector: ``{label: bearing}``."""
    return {bearing_label(b): b for b in (*TRAIN_BEARINGS, *TEST_BEARINGS)}


def data_available():
    """True if the raw recordings ``data/train/`` and ``data/full/`` are there."""
    return all((SETTINGS.raw_dir(bearing_kind(b)) / f"array_{b}.npy").is_file()
               for b in (*TRAIN_BEARINGS, *TEST_BEARINGS))


@lru_cache(maxsize=2)
def load_bearing(bearing):
    """Raw run-to-failure acceleration ``(2, samples)`` in g."""
    return np.load(SETTINGS.raw_dir(bearing_kind(bearing)) / f"array_{bearing}.npy").T


@lru_cache(maxsize=32)
def channel_stats(bearing):
    """Per-channel min, max, mean and std of a bearing (for per-bearing scaling)."""
    x = load_bearing(bearing)
    return x.min(axis=1), x.max(axis=1), x.mean(axis=1), x.std(axis=1)


def scale(bearing, x, scaling, clip=False):
    """Scale ``x`` ``(2, n)`` of ``bearing`` per channel.

    Args:
        bearing: Bearing whose statistics are used.
        x: Signal of that bearing.
        scaling: "raw", "min-max" (to [-1, 1]) or "standard" (zero mean, unit variance).
        clip: Clip the result to [-1, 1].
    """
    low, high, mean, std = (s[:, None] for s in channel_stats(bearing))
    if scaling == "min-max":
        x = 2 * (x - low) / (high - low) - 1
    elif scaling == "standard":
        x = (x - mean) / std
    return np.clip(x, -1, 1) if clip else x


def lifetime(n_samples):
    """Lifetime in seconds of every sample; record ``r`` starts at ``10 r`` seconds."""
    return np.arange(n_samples) / SAMPLES_PER_SECOND


def cut_time(bearing):
    """End of the truncated test recording in seconds (None for train bearings)."""
    return None if bearing in TRAIN_BEARINGS else EOL[bearing] - RUL[bearing]


def envelope(x, y, n_bins=2000):
    """Downsample a long signal to its min/max envelope, interleaved for a line plot.

    Args:
        x: Positions, 1D array.
        y: Values ``(n,)`` or ``(channels, n)``.
        n_bins: Number of buckets.

    Returns:
        Tuple ``(x, y)`` with ``2 * n_bins`` points per channel.
    """
    if x.shape[-1] <= 2 * n_bins:
        return x, y
    starts = np.linspace(0, x.shape[-1], n_bins, endpoint=False).astype(int)
    low = np.minimum.reduceat(y, starts, axis=-1)
    high = np.maximum.reduceat(y, starts, axis=-1)
    y_out = np.stack([low, high], axis=-1).reshape(*y.shape[:-1], -1)
    return np.repeat(x[starts], 2), y_out


@lru_cache(maxsize=32)
def bearing_envelope(bearing):
    """Min/max envelope of the raw signal of a bearing over its lifetime."""
    x = load_bearing(bearing)
    return envelope(lifetime(x.shape[1]), x)


def scaled_envelope(bearing, scaling, clip=False):
    """Envelope of the scaled signal (scaling is monotonic, so the envelope can be scaled)."""
    t, y = bearing_envelope(bearing)
    return t, scale(bearing, y, scaling, clip)


# ---------------------------------------------------------------------- windows
def max_label(bearing, window_size=SETTINGS.window_size):
    """Largest RUL label (seconds) of a window that still fits into the recording."""
    return (load_bearing(bearing).shape[1] - window_size) // SAMPLES_PER_SECOND


def window(bearing, label, window_size=SETTINGS.window_size):
    """Raw window whose last record has the RUL ``label`` seconds, as in the windowed datasets.

    Returns:
        Tuple ``(start sample, window (2, window_size))``.
    """
    x = load_bearing(bearing)
    start = x.shape[1] - label * SAMPLES_PER_SECOND - window_size
    return start, x[:, start:start + window_size]


def method_scaling(method):
    """Raw scaling of ``method`` as in the thesis: (scaling name, clip)."""
    min_max, clip = RAW_SCALING[method]
    return ("min-max" if min_max else "standard"), clip


# ---------------------------------------------------------------------- spectra
def welch(x, nperseg, hop, window_name):
    """Welch power spectral density of every channel of ``x`` ``(2, n)``."""
    nperseg = min(nperseg, x.shape[1])
    return sps.welch(x, fs=SAMPLE_RATE, window=window_name, nperseg=nperseg,
                     noverlap=max(0, nperseg - min(hop, nperseg)), axis=-1)


@lru_cache(maxsize=8)
def fft_amplitude(bearing, n_bins=4000):
    """Single-sided FFT amplitude spectrum of the standardised bearing, maximum per frequency bucket."""
    x = scale(bearing, load_bearing(bearing), "standard")
    n = x.shape[1]
    amplitude = 2 / n * np.abs(np.fft.rfft(x, axis=-1))
    freqs = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    starts = np.linspace(0, len(freqs), n_bins, endpoint=False).astype(int)
    return freqs[starts], np.maximum.reduceat(amplitude, starts, axis=-1)


# ---------------------------------------------------------------------- encodings
def peak_frequency(z, freqs):
    """Frequency with the largest magnitude of every time column."""
    return freqs[np.argmax(z, axis=0)]


def pool(z, x, y, max_rows=320, max_cols=500):
    """Mean-pool an image to at most ``max_rows`` x ``max_cols`` float32 cells for display."""
    fr, fc = max(1, -(-z.shape[0] // max_rows)), max(1, -(-z.shape[1] // max_cols))
    rows, cols = z.shape[0] // fr * fr, z.shape[1] // fc * fc
    z = z[:rows, :cols].reshape(rows // fr, fr, cols // fc, fc).mean(axis=(1, 3))
    return z.astype(np.float32), x[:cols].reshape(-1, fc).mean(axis=1), y[:rows].reshape(-1, fr).mean(axis=1)


def encode_channel(method, x, params, image_size=SETTINGS.image_size):
    """Encode one scaled channel of a window like ``femto_rul.encoders`` (before resizing).

    Args:
        method: One of ``METHODS``.
        x: Scaled channel ``(window_size,)``.
        params: Encoder parameters with the names of ``config.ENCODER_SPACES``.
        image_size: Image size of RP, GAF and MTF.

    Returns:
        Dict with ``z`` (image), ``x`` and ``y`` (axis values in seconds or Hz), ``y_title``
        and, for the spectral methods, ``peak`` (peak frequency per time column).
    """
    duration = len(x) / SAMPLE_RATE
    if method in ("stft", "lms"):
        if method == "stft":
            z = librosa.power_to_db(np.abs(librosa.stft(x, n_fft=params["w_stft"], hop_length=params["hop"])))
            freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=params["w_stft"])
        else:
            z = librosa.power_to_db(librosa.feature.melspectrogram(
                y=x, sr=SAMPLE_RATE, n_fft=params["w_stft"], hop_length=params["hop"], n_mels=params["n_mels"],
                htk=True))
            freqs = librosa.mel_frequencies(n_mels=params["n_mels"] + 2, fmin=0, fmax=SAMPLE_RATE / 2, htk=True)[1:-1]
        times = librosa.frames_to_time(np.arange(z.shape[1]), sr=SAMPLE_RATE, hop_length=params["hop"])
        return {"z": z, "x": times, "y": freqs, "y_title": "Frequency [Hz]", "peak": peak_frequency(z, freqs)}

    if method == "cwt":
        scales = np.linspace(params["scale_min"], params["scale_max"], params["n_scales"])
        coef, freqs = pywt.cwt(x, scales, f"cmor{params['b']:g}-{params['fc']:g}", sampling_period=1 / SAMPLE_RATE,
                               method="fft")
        z, freqs = np.abs(coef)[::-1], freqs[::-1]  # ascending frequency
        times = np.arange(len(x)) / SAMPLE_RATE
        return {"z": z, "x": times, "y": freqs, "y_title": "Frequency [Hz]", "peak": peak_frequency(z, freqs)}

    axis = np.linspace(0, duration, image_size)
    if method == "gaf":
        field = GramianAngularField(image_size=image_size, sample_range=None, method=params["method"])
        z = field.fit_transform(x[None])
    else:
        paa = PiecewiseAggregateApproximation(window_size=None, output_size=image_size).transform(x[None])
        if method == "rp":
            threshold = params["threshold_float"] if params["threshold"] == "float" else params["threshold"]
            field = RecurrencePlot(threshold=threshold, percentage=params["percentage"], dimension=1, time_delay=1)
        else:
            field = MarkovTransitionField(n_bins=params["n_bins"], strategy=params["strategy"])
        z = field.fit_transform(paa)
    return {"z": z[0], "x": axis, "y": axis, "y_title": "Time in window [s]"}


def encode_window(method, bearing, label, params):
    """Scale and encode both channels of a window as in the thesis.

    Returns:
        Tuple ``(start sample, scaled window (2, n), [encoding per channel])``.
    """
    start, raw = window(bearing, label)
    scaling, clip = method_scaling(method)
    x = scale(bearing, raw, scaling, clip)
    return start, x, [encode_channel(method, channel, params) for channel in x]


def mother_wavelet(name):
    """Wavelet function of a continuous wavelet: ``(t, psi, central frequency)``."""
    psi, t = pywt.ContinuousWavelet(name).wavefun()
    return t, psi, pywt.central_frequency(name)


# ---------------------------------------------------------------------- results
# Measured in the thesis runs: encoding of the windows and total evaluation time per method (README, Conclusion).
THESIS_TIMES = {"stft": ("1 h 15 m", "5 h 39 m"), "lms": ("1 h 41 m", "7 h 33 m"), "cwt": ("7 h 25 m", "35 h 5 m"),
                "rp": ("45 s", "4 m"), "gaf": ("59 s", "5 m"), "mtf": ("63 s", "5 m")}


def experiment_label(approach, method):
    """Name of an experiment, e.g. "im_CNN / stft".

    pann has no encoder choice: its Wavegram-Logmel-CNN14 computes a learned wavegram and a log mel
    spectrogram (LMS) of the raw signal itself.
    """
    return "pann / wavegram + lms" if approach == "pann" else f"{approach} / {method}"


def experiments():
    """Every experiment as ``{label: (approach, method)}``."""
    return {experiment_label(a, m): (a, m) for a in APPROACHES for m in (("pann",) if a == "pann" else METHODS)}


def _find(filename):
    """``{"approach / method": path}`` of every experiment whose result folder has ``filename``."""
    paths = {name: SETTINGS.result_dir(approach, method) / filename
             for name, (approach, method) in experiments().items()}
    return {name: path for name, path in paths.items() if path.is_file()}


def find_results():
    """``{"approach / method": path}`` of every ``predictions.csv`` written by the final test."""
    return _find("predictions.csv")


def find_digitized():
    """``{"approach / method": path}`` of every ``predictions_digitized.csv`` (see ``visualize/digitize.py``)."""
    return _find("predictions_digitized.csv")


def load_digitized(path, approach, method):
    """Predictions read off a result figure of the thesis and the values printed with them.

    Returns:
        Tuple ``(predictions, printed)``: the predictions like ``load_predictions`` (set
        "ensemble" only) and ``{"bearings": {bearing: (loss, score)}, "MAE": ..., "score": ...}``
        with the loss and score per bearing of the figure and over all windows of the thesis log.
    """
    values = pd.read_csv(path.with_name("figure_values.csv"))
    log = load_thesis_log(approach, method)
    printed = {"bearings": {int(r.bearing): (r.loss, r.score) for r in values.itertuples()},
               "MAE": log["loss test"], "score": log["score test"]}
    return pd.read_csv(path), printed


_VALUE = r"([^,\s]+)"
_ENSEMBLE = re.compile(rf"^loss test {_VALUE}, score test {_VALUE}$")
_BEARING = re.compile(r"^Bearing (\d+), RUL pred (-?\d+), RUl true (\d+)$")
_SCORE_CUT = re.compile(rf"^score final {_VALUE}$")


def thesis_log_path(approach, method):
    """Log of the final test of the thesis run (``<method>_final_result.txt``), or None."""
    paths = sorted(SETTINGS.result_dir(approach, method).glob("*final_result.txt"))
    return paths[0] if paths else None


@lru_cache(maxsize=16)
def load_thesis_log(approach, method):
    """Final test of the thesis run, parsed from its log ``*final_result.txt``.

    The log ends with the test of the ensemble of the cross-validation models of the best trial.
    If the final test was run several times, the last run is used.

    Returns:
        Dict with ``bearings`` (DataFrame with the ensemble's RUL in seconds at the cut point of
        every test bearing), ``loss test`` and ``score test`` (ensemble, all windows of the test bearings),
        ``score at cut`` (ensemble) and ``path``; None if there is no log.
    """
    path = thesis_log_path(approach, method)
    if path is None:
        return None
    lines = path.read_text(errors="replace").splitlines()
    blocks = [i for i, line in enumerate(lines) if line.startswith("Tracking result from best trial")]
    if not blocks:
        return None
    result = {"path": path}
    bearings = []
    for line in lines[blocks[-1] + 1:]:
        if m := _ENSEMBLE.match(line):
            result["loss test"], result["score test"] = float(m.group(1)), float(m.group(2))
        elif m := _BEARING.match(line):
            bearings.append({"bearing": int(m.group(1)), "RUL true [s]": int(m.group(3)),
                             "RUL pred [s]": int(m.group(2))})
        elif m := _SCORE_CUT.match(line):
            result["score at cut"] = float(m.group(1))
            break
    result["bearings"] = pd.DataFrame(bearings, columns=["bearing", "RUL true [s]", "RUL pred [s]"])
    return result


def load_predictions(path):
    """Predictions of one experiment, see ``femto_rul.regression.save_predictions``."""
    return pd.read_csv(path)


def cut_index():
    """Index of the cut point of every test bearing inside its windows (time order)."""
    return last_cycle_index(SETTINGS, SETTINGS.hop)
