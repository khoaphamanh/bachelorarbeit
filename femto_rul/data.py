"""Windowing of the raw recordings, dataset loading and normalisation."""

import logging

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import TensorDataset
from torchvision import transforms

from .config import RECORD_LENGTH

log = logging.getLogger(__name__)

N_CHANNELS = 2  # horizontal and vertical acceleration


def bearings_of(settings, kind):
    """Return the bearing numbers of ``kind`` ("train", "test" or "full")."""
    return settings.train_bearings if kind == "train" else settings.test_bearings


def n_windows(settings, kind, window_size, hop):
    """Count the windows of every bearing.

    Args:
        settings: Experiment settings.
        kind: "train", "test" or "full".
        window_size: Window length in samples.
        hop: Hop between consecutive windows in samples.

    Returns:
        Dict ``{bearing: number of windows}``.
    """
    return {b: (settings.n_samples[kind][b] - window_size) // hop + 1 for b in bearings_of(settings, kind)}


def last_cycle_index(settings, hop):
    """Index of the cut point of every test bearing inside its run-to-failure windows.

    The windows of a bearing are in time order, so the cut point is the last window of the
    truncated test recording.
    """
    return {b: n - 1 for b, n in n_windows(settings, "test", settings.window_size, hop).items()}


def window_starts(settings, kind, window_size, hop):
    """Start sample and label of every window of the run-to-failure recordings.

    Windows are created backwards from the end of life in steps of ``hop`` samples. Each
    label is ``[RUL / EOL, bearing]``, i.e. 0 at failure and 1 at the start of the recording.

    Args:
        settings: Experiment settings.
        kind: "train" or "full".
        window_size: Window length in samples.
        hop: Hop between windows in samples.

    Returns:
        List of ``(bearing, starts, labels)`` in dataset order: start samples ``(n,)`` and
        float64 labels ``(n, 2)``.
    """
    sr = settings.sample_rate
    label_step = hop * 100 // sr  # hop expressed in label units (seconds)
    label_offset = (window_size - RECORD_LENGTH) * 100 // sr  # first window must start at sample 0
    counts = n_windows(settings, kind, window_size, hop)
    index = []
    for bearing in bearings_of(settings, kind):
        eol = settings.eol[bearing]
        rul_seconds = np.arange(0, eol - label_offset + 1, label_step)
        if len(rul_seconds) != counts[bearing]:
            raise ValueError(f"bearing {bearing}: {len(rul_seconds)} windows, expected {counts[bearing]}")
        starts = settings.n_samples[kind][bearing] - rul_seconds * sr // 100 - window_size
        labels = np.stack([rul_seconds / eol, np.full(len(rul_seconds), bearing, dtype=np.float64)], axis=1)
        index.append((bearing, starts, labels))
    return index


def build_windowed_dataset(settings, kind, window_size, hop, out_path):
    """Cut the run-to-failure recordings into labelled windows and save them as a TensorDataset.

    Args:
        settings: Experiment settings (the raw recordings must be in ``data/train/`` and ``data/full/``).
        kind: "train" or "full".
        window_size: Window length in samples.
        hop: Hop between windows in samples.
        out_path: Target ``.pt`` file.
    """
    index = window_starts(settings, kind, window_size, hop)
    features = np.zeros((sum(len(starts) for _, starts, _ in index), N_CHANNELS, window_size))
    labels = np.concatenate([labels for *_, labels in index])
    start = 0
    for bearing, starts, _ in index:
        raw = np.load(settings.raw_dir(kind) / f"array_{bearing}.npy").T  # (channels, samples)
        for i, begin in enumerate(starts):
            features[start + i] = raw[:, begin:begin + window_size]
        start += len(starts)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(TensorDataset(torch.tensor(features), torch.tensor(labels).float()), out_path)
    log.info("saved %d windows to %s", len(features), out_path)


def iter_windows(settings, kind, chunk_size):
    """Yield the windows of ``kind`` chunk by chunk, cut on demand from the raw recordings.

    Same windows, labels and order as ``build_windowed_dataset`` with the window size and hop
    of ``settings``, without holding the whole dataset in memory. A chunk never spans two
    bearings.

    Yields:
        Tuples ``(features, labels)``: float64 ``(n, 2, window)`` and float32 ``(n, 2)``.
    """
    for bearing, starts, labels in window_starts(settings, kind, settings.window_size, settings.hop):
        raw = np.load(settings.raw_dir(kind) / f"array_{bearing}.npy", mmap_mode="r").T
        for i in range(0, len(starts), chunk_size):
            features = np.stack([raw[:, b:b + settings.window_size] for b in starts[i:i + chunk_size]])
            yield torch.from_numpy(features), torch.from_numpy(labels[i:i + chunk_size]).float()


def ensure_datasets(settings):
    """Create the windowed ``train.pt`` and ``full.pt`` if they are missing."""
    for kind in ("train", "full"):
        path = settings.dataset_dir() / f"{kind}.pt"
        if not path.is_file():
            log.info("creating %s", path)
            build_windowed_dataset(settings, kind, settings.window_size, settings.hop, path)


def load_windows(path):
    """Load a windowed dataset.

    Returns:
        Tuple ``(features, labels)`` with shapes ``(N, 2, window)`` and ``(N, 2)``.
    """
    return torch.load(path, weights_only=False).tensors


def fit_raw_scaler(features, min_max):
    """Fit a per-channel scaler on raw windows.

    Args:
        features: Tensor ``(N, 2, window)``.
        min_max: Scale to [-1, 1] if True, else standardise.
    """
    return fit_raw_scaler_chunks([features], min_max)


def fit_raw_scaler_chunks(chunks, min_max):
    """Fit the scaler of ``fit_raw_scaler`` chunk by chunk (``partial_fit``) on windows ``(n, 2, window)``.

    ``fit`` of both scalers is a ``partial_fit`` on all data, so one chunk gives the same scaler;
    several chunks give the same minimum and maximum and a mean and variance that differ only
    by rounding.
    """
    scaler = MinMaxScaler(feature_range=(-1, 1)) if min_max else StandardScaler()
    for features in chunks:
        scaler.partial_fit(features.transpose(1, 2).reshape(-1, N_CHANNELS).numpy())
    return scaler


def scale_raw(scaler, features, clamp=False):
    """Apply a fitted raw scaler to windows ``(N, 2, window)`` and optionally clip to [-1, 1]."""
    flat = features.transpose(1, 2).reshape(-1, N_CHANNELS).numpy()
    scaled = scaler.transform(flat).reshape(len(features), -1, N_CHANNELS)
    scaled = torch.from_numpy(np.transpose(scaled, (0, 2, 1)).copy())
    return scaled.clamp(-1, 1) if clamp else scaled


def fit_pixel_scaler(images):
    """Return a Normalize transform that maps every channel of ``images`` to [0, 1]."""
    low, high = pixel_range(images)
    return pixel_scaler(low, high)


def pixel_range(images, low=None, high=None):
    """Per-channel minimum and maximum of ``images`` ``(N, 2, H, W)``, merged with a previous range."""
    new_low = [images[:, c].min() for c in range(N_CHANNELS)]
    new_high = [images[:, c].max() for c in range(N_CHANNELS)]
    if low is not None:
        new_low = [torch.minimum(a, b) for a, b in zip(low, new_low)]
        new_high = [torch.maximum(a, b) for a, b in zip(high, new_high)]
    return new_low, new_high


def pixel_scaler(low, high):
    """Normalize transform that maps the per-channel range ``[low, high]`` to [0, 1]."""
    if any(h == l for h, l in zip(high, low)):
        return transforms.Normalize((0, 0), (1, 1))
    return transforms.Normalize(tuple(low), tuple(h - l for h, l in zip(high, low)))
