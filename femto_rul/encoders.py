"""Time-series-to-image encodings: STFT, LMS, CWT, RP, GAF and MTF.

Every encoder maps windows of shape ``(N, 2, window)`` to images of shape
``(N, 2, image_size, image_size)``, one image channel per accelerometer channel.
"""

import librosa
import numpy as np
import pywt
import torch
from pyts.approximation import PiecewiseAggregateApproximation
from pyts.image import GramianAngularField, MarkovTransitionField, RecurrencePlot
from torchvision import transforms


def encoder_kwargs(method, params):
    """Pick the encoder arguments of ``method`` from a dict of trial parameters."""
    if method == "stft":
        return {"w_stft": params["w_stft"], "hop": params["hop"]}
    if method == "lms":
        return {"w_stft": params["w_stft"], "hop": params["hop"], "n_mels": params["n_mels"]}
    if method == "cwt":
        return {k: params[k] for k in ("b", "fc", "scale_min", "scale_max", "n_scales")}
    if method == "rp":
        threshold = params["threshold"]
        if threshold == "float":
            threshold = params["threshold_float"]
        return {"threshold": threshold, "percentage": params["percentage"],
                "dimension": params["dimension"], "time_delay": params["time_delay"]}
    if method == "gaf":
        return {"method": params["method"]}
    if method == "mtf":
        return {"n_bins": params["n_bins"], "strategy": params["strategy"]}
    raise ValueError(f"unknown method {method!r}")


def encode(method, features, params, image_size=224, sample_rate=25600, lms_htk=True):
    """Encode windows into images.

    Args:
        method: One of "stft", "lms", "cwt", "rp", "gaf", "mtf".
        features: Tensor ``(N, 2, window)``.
        params: Trial parameters; the relevant ones are picked by ``encoder_kwargs``.
        image_size: Side length of the output images.
        sample_rate: Sampling rate in Hz (LMS and CWT).
        lms_htk: Use the HTK mel scale for LMS (False in ts_im_CNN).

    Returns:
        Float tensor ``(N, 2, image_size, image_size)``.
    """
    kwargs = encoder_kwargs(method, params)
    resize = transforms.Resize((image_size, image_size),
                               interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)

    if method == "stft":
        def encode_one(x):
            image = librosa.power_to_db(np.abs(librosa.stft(x, n_fft=kwargs["w_stft"], hop_length=kwargs["hop"])))
            return resize(torch.from_numpy(image))

    elif method == "lms":
        def encode_one(x):
            image = librosa.feature.melspectrogram(y=x, sr=sample_rate, n_fft=kwargs["w_stft"],
                                                   hop_length=kwargs["hop"], n_mels=kwargs["n_mels"], htk=lms_htk)
            return resize(torch.from_numpy(librosa.power_to_db(image)))

    elif method == "cwt":
        wavelet = f"cmor{kwargs['b']}-{kwargs['fc']}"
        scales = np.linspace(kwargs["scale_min"], kwargs["scale_max"], kwargs["n_scales"])

        def encode_one(x):
            # FFT convolution: same coefficients as the default direct convolution up to rounding
            # (relative difference ~1e-15), about ten times faster on windows of 25600 samples
            image = np.stack([pywt.cwt(channel, scales, wavelet, sampling_period=1 / sample_rate, method="fft")[0]
                              for channel in x])
            return resize(torch.from_numpy(np.abs(image)))

    elif method in ("rp", "mtf"):
        paa = PiecewiseAggregateApproximation(window_size=None, output_size=image_size)
        if method == "rp":
            field = RecurrencePlot(**kwargs)
        else:
            field = MarkovTransitionField(**kwargs)

        def encode_one(x):
            return torch.from_numpy(field.fit_transform(paa.transform(x)))

    elif method == "gaf":
        field = GramianAngularField(sample_range=None, method=kwargs["method"], image_size=image_size)

        def encode_one(x):
            return torch.from_numpy(field.fit_transform(x))

    images = torch.empty((len(features), features.shape[1], image_size, image_size))
    for i, x in enumerate(features):
        images[i] = encode_one(x.numpy())
    return images
