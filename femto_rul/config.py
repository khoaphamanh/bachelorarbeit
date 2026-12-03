"""Paths, FEMTO bearing metadata, experiment settings and hyperparameter search spaces."""

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = "data"  # raw recordings data/{train,test,full}/ and windowed datasets data/data_<window_size>/
MODEL_DIR = "pretrained_models"  # Optuna studies, scalers and model weights: <MODEL_DIR>/<approach>/<method>/
RESULT_DIR = "results"  # logs and predictions: results/<approach>/<method>/

SAMPLE_RATE = 25600
RECORD_LENGTH = 2560  # samples of one FEMTO record, recorded every 10 s

TRAIN_BEARINGS = (11, 12, 21, 22, 31, 32)
TEST_BEARINGS = (13, 14, 15, 16, 17, 23, 24, 25, 26, 27, 33)

# Samples per bearing: "train" and "full" are run to failure, "test" is cut off before failure.
N_SAMPLES = {
    "train": {11: 7175680, 12: 2229760, 21: 2332160, 22: 2040320, 31: 1318400, 32: 4190720},
    "test": {13: 4613120, 14: 2915840, 15: 5893120, 16: 5893120, 17: 3845120, 23: 3077120,
             24: 1566720, 25: 5125120, 26: 1464320, 27: 440320, 33: 901120},
    "full": {13: 6080000, 14: 3655680, 15: 6305280, 16: 6266880, 17: 5783040, 23: 5004800,
             24: 1922560, 25: 5916160, 26: 1794560, 27: 588800, 33: 1111040},
}

# End of life of every bearing in seconds.
EOL = {11: 28020, 12: 8700, 21: 9100, 22: 7960, 31: 5140, 32: 16360, 13: 23740, 14: 14270,
       15: 24620, 16: 24470, 17: 22580, 23: 19540, 24: 7500, 25: 23100, 26: 7000, 27: 2290, 33: 4330}

# RUL at the cut point and last recorded second of the truncated test bearings.
RUL = {13: 5730, 14: 2890, 15: 1610, 16: 1460, 17: 7570, 23: 7530, 24: 1390, 25: 3090, 26: 1290,
       27: 580, 33: 820}
LAST_CYCLE = {13: 18010, 14: 11380, 15: 23010, 16: 23010, 17: 15010, 23: 12010, 24: 6110,
              25: 20010, 26: 5710, 27: 1710, 33: 3510}

APPROACHES = ("im_CNN", "ts_im_CNN", "pann")
METHODS = ("stft", "lms", "cwt", "rp", "gaf", "mtf")

# Raw scaling per method: (min-max scaling to [-1, 1] instead of standardisation, clip to [-1, 1]).
RAW_SCALING = {
    "stft": (False, False), "lms": (False, False), "cwt": (False, False),
    "rp": (True, False), "gaf": (True, True), "mtf": (True, False), "pann": (False, False),
}

# Search space specs: ("int", low, high, step), ("float", low, high, step), ("log", low, high),
# ("cat", choices), ("log_if", ref, value, low, high): only sampled when params[ref] == value.
ENCODER_SPACES = {
    "stft": {"w_stft": ("int", 512, 5120, 128), "hop": ("int", 32, 512, 32)},
    "lms": {"w_stft": ("int", 512, 5120, 128), "hop": ("int", 32, 512, 32),
            "n_mels": ("int", 64, 350, 2)},
    "cwt": {"b": ("float", 0.8, 5, 0.05), "fc": ("float", 0.5, 2.5, 0.05),
            "scale_min": ("float", 0.5, 5, 0.1), "scale_max": ("int", 10, 50, 2),
            "n_scales": ("int", 100, 300, 5)},
    "rp": {"threshold": ("cat", (None, "float", "distance", "point")),
           "threshold_float": ("log_if", "threshold", "float", 0.005, 0.5),
           "percentage": ("int", 5, 80, 5), "dimension": ("int", 1, 1, 1),
           "time_delay": ("int", 1, 1, 1)},
    "gaf": {"method": ("cat", ("summation", "difference"))},
    "mtf": {"n_bins": ("int", 5, 40, 1), "strategy": ("cat", ("uniform", "quantile", "normal"))},
}


def search_space(approach, method):
    """Return the ordered Optuna search space used in the thesis.

    Args:
        approach: One of ``APPROACHES``.
        method: One of ``METHODS``; ignored for ``pann``.

    Returns:
        Ordered dict ``{param_name: spec}``; the order equals the original suggestion order.
    """
    if approach == "pann":
        return {
            "drop": ("log", 0.1, 0.8),
            "optimizer": ("cat", ("Adam", "SGD")),
            "lr": ("log", 0.000001, 0.01),
            "weight_decay": ("log", 0.000001, 0.2),
            "batch_size": ("cat", (32,)),
            "epochs": ("cat", (100,)),
        }

    space = dict(ENCODER_SPACES[method])
    if approach == "ts_im_CNN" and method == "lms":
        space["n_mels"] = ("int", 64, 350, 10)
    space.update({
        "drop": ("log", 0.1, 0.8),
        "optimizer": ("cat", ("Adam", "SGD")),
        "lr": ("log", 0.0005, 0.2),
        "weight_decay": ("log", 0.00001, 0.1),
        "batch_size": ("cat", (32,)),
        "epochs": ("cat", (100,)),
    })
    return space


@dataclass
class Settings:
    """Run-time settings shared by all experiments.

    Attributes:
        root: Repository root holding ``data/``, ``pretrained_models/`` and ``results/``.
        sample_rate: Sampling rate of the accelerometers in Hz.
        window_size: Window length in samples.
        hop: Hop between windows in samples.
        image_size: Height and width of the encoded images.
        train_bearings: Bearings used for training and cross validation.
        test_bearings: Bearings used for testing.
        n_samples: Samples per bearing, see ``N_SAMPLES``.
        eol: End of life per bearing in seconds.
        seed: Random seed.
        n_folds: Folds of the K-fold cross validation.
        total_trials: Optuna trials before the final test.
        n_jobs: Joblib workers for preparing the cross-validation folds.
        space_overrides: Specs that replace entries of ``search_space``, e.g. for quick test runs.
    """

    root: Path = ROOT
    sample_rate: int = SAMPLE_RATE
    window_size: int = 25600
    hop: int = 2560
    image_size: int = 224
    train_bearings: tuple = TRAIN_BEARINGS
    test_bearings: tuple = TEST_BEARINGS
    n_samples: dict = field(default_factory=lambda: deepcopy(N_SAMPLES))
    eol: dict = field(default_factory=lambda: dict(EOL))
    seed: int = 1998
    n_folds: int = 5
    total_trials: int = 100
    n_jobs: int = -1
    space_overrides: dict = field(default_factory=dict)

    def space(self, approach, method):
        """Return the search space of an experiment with ``space_overrides`` applied."""
        space = search_space(approach, method)
        for name, spec in self.space_overrides.items():
            if name in space:
                space[name] = spec
        return space

    def raw_dir(self, kind):
        """Return the folder of the raw recordings ``array_<bearing>.npy`` of ``kind`` ("train", "test" or "full")."""
        return self.root / DATA_DIR / kind

    def dataset_dir(self, window_size=None):
        """Return the folder of the windowed ``train.pt`` and ``full.pt`` (default: ``self.window_size``)."""
        return self.root / DATA_DIR / f"data_{window_size or self.window_size}"

    def output_dir(self, approach, method, dir_name=MODEL_DIR):
        """Return the folder for Optuna database, scalers and model weights of an experiment."""
        return self.root / dir_name / approach / method

    def result_dir(self, approach, method):
        """Return the folder for the log files and predictions of an experiment."""
        return self.root / RESULT_DIR / approach / method
