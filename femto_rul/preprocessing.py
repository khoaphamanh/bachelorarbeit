"""Turn raw windows into model inputs: raw scaling, image encoding and pixel scaling."""

from dataclasses import dataclass

import torch
from joblib import Parallel, delayed, effective_n_jobs

from .config import RAW_SCALING
from .data import fit_pixel_scaler, fit_raw_scaler, fit_raw_scaler_chunks, scale_raw
from .encoders import encode


@dataclass(frozen=True)
class Preprocessor:
    """Picklable preprocessing pipeline, so folds can be prepared in joblib workers.

    Attributes:
        method: Encoding ("stft", "lms", "cwt", "rp", "gaf", "mtf") or "pann" for raw input.
        image_size: Side length of the encoded images.
        sample_rate: Sampling rate in Hz.
        lms_htk: Use the HTK mel scale for LMS (not in ts_im_CNN).
        float_raw: Cast scaled windows to float32 before encoding (ts_im_CNN).
    """

    method: str
    image_size: int = 224
    sample_rate: int = 25600
    lms_htk: bool = True
    float_raw: bool = False

    @classmethod
    def for_experiment(cls, approach, method, settings):
        """Build the preprocessor of an experiment with the settings used in the thesis."""
        return cls(method=method, image_size=settings.image_size, sample_rate=settings.sample_rate,
                   lms_htk=approach != "ts_im_CNN", float_raw=approach == "ts_im_CNN")

    @property
    def uses_images(self):
        """False for pann, which takes the raw windows."""
        return self.method != "pann"

    def fit_raw(self, features):
        """Fit the raw scaler of this method on windows ``(N, 2, window)``."""
        return fit_raw_scaler(features, min_max=RAW_SCALING[self.method][0])

    def fit_raw_chunks(self, chunks):
        """Fit the raw scaler of this method chunk by chunk on windows ``(n, 2, window)``."""
        return fit_raw_scaler_chunks(chunks, min_max=RAW_SCALING[self.method][0])

    def scale(self, raw_scaler, features):
        """Scale (and clip, if configured) raw windows with a fitted scaler."""
        scaled = scale_raw(raw_scaler, features, clamp=RAW_SCALING[self.method][1])
        return scaled.float() if self.float_raw else scaled

    def encode(self, features, params, n_jobs=1):
        """Encode scaled windows into images with the encoder parameters in ``params``.

        With ``n_jobs`` other than 1 the windows are split over that many joblib workers.
        """
        kwargs = dict(image_size=self.image_size, sample_rate=self.sample_rate, lms_htk=self.lms_htk)
        n_parts = min(effective_n_jobs(n_jobs), len(features))
        if n_parts <= 1:
            return encode(self.method, features, params, **kwargs)
        parts = Parallel(n_jobs=n_jobs)(delayed(encode)(self.method, part, params, **kwargs)
                                         for part in torch.tensor_split(features, n_parts))
        return torch.cat(parts)

    def prepare(self, train_x, eval_x, params):
        """Fit the scalers on ``train_x`` and transform both sets.

        Args:
            train_x: Raw training windows ``(N, 2, window)``.
            eval_x: Raw evaluation windows ``(M, 2, window)``.
            params: Trial parameters.

        Returns:
            Tuple ``(train_x, train_img, eval_x, eval_img, raw_scaler, pixel_scaler)``; the image
            entries and the pixel scaler are None for pann.
        """
        raw_scaler = self.fit_raw(train_x)
        train_x, eval_x = self.scale(raw_scaler, train_x), self.scale(raw_scaler, eval_x)
        if not self.uses_images:
            return train_x, None, eval_x, None, raw_scaler, None
        train_img, eval_img = self.encode(train_x, params), self.encode(eval_x, params)
        pixel_scaler = fit_pixel_scaler(train_img)
        return train_x, pixel_scaler(train_img), eval_x, pixel_scaler(eval_img), raw_scaler, pixel_scaler

    def transform(self, x, params, raw_scaler, pixel_scaler=None, n_jobs=1):
        """Transform raw windows with already fitted scalers; ``n_jobs`` workers encode the images.

        Returns:
            Tuple ``(x, images)``; ``images`` is None for pann.
        """
        x = self.scale(raw_scaler, x)
        if not self.uses_images:
            return x, None
        return x, pixel_scaler(self.encode(x, params, n_jobs))
