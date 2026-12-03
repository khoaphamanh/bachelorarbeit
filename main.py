"""Run the experiments of the thesis on the FEMTO bearing dataset.

For every approach and method this script
1. creates the windowed datasets if they are missing,
2. runs (or resumes) the Optuna hyperparameter search with cross validation,
3. retrains the best configuration and evaluates it on the test bearings.

Examples:
    python main.py                                    # every approach and every method
    python main.py --approach im_CNN --method stft    # a single experiment
    python main.py --approach pann -m evaluate        # evaluate the pretrained pann model
    python main.py --approach im_CNN -m evaluate --device mps   # evaluate on an Apple GPU
    python main.py --data-only                        # only build the windowed datasets
"""

import argparse
import logging
import random

import numpy as np
import torch

from femto_rul.config import APPROACHES, METHODS, Settings
from femto_rul.data import build_windowed_dataset, ensure_datasets
from femto_rul.regression import RegressionExperiment
from femto_rul.study import run_study

log = logging.getLogger("femto_rul")


def parse_args(argv=None):
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approach", choices=(*APPROACHES, "all"), default="all", help="approach to run")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all",
                        help="time-series-to-image encoding (ignored for pann)")
    parser.add_argument("-d", "--dir-name", default="model_pretrained",
                        help="folder inside the approach folder for database, scalers and models")
    parser.add_argument("-m", "--run-mode", choices=("optimize", "evaluate"), default="optimize",
                        help='"evaluate" tests the saved final model instead of retraining it, if it exists')
    parser.add_argument("--n-trials", type=int, default=None,
                        help="maximum Optuna trials per experiment in this call (default: all remaining)")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="parallel workers for preparing the folds and for encoding in evaluate mode")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                        help='torch device; "auto" uses CUDA if available, else the CPU')
    parser.add_argument("--data-only", action="store_true", help="only build the windowed datasets")
    return parser.parse_args(argv)


def setup_logging():
    """Log to the console; experiment log files are added by ``run_experiment``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("numba", "PIL"):
        logging.getLogger(name).setLevel(logging.WARNING)


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_experiments(approach, method):
    """List the ``(approach, method)`` pairs to run."""
    approaches = APPROACHES if approach == "all" else (approach,)
    pairs = []
    for a in approaches:
        if a == "pann":
            pairs.append((a, "pann"))
        else:
            pairs += [(a, m) for m in (METHODS if method == "all" else (method,))]
    return pairs


def build_all_datasets(settings):
    """Create every windowed dataset used in the thesis (skips existing files)."""
    configs = [("data_2560", 2560, 2560), ("data_25600", 25600, 2560)]
    for folder, window_size, hop in configs:
        for kind in ("train", "full"):
            path = settings.root / folder / f"{kind}.pt"
            if not path.is_file():
                build_windowed_dataset(settings, kind, window_size, hop, path)


def run_experiment(approach, method, settings, dir_name="model_pretrained", run_mode="optimize", n_trials=None,
                   device="auto"):
    """Run the hyperparameter search and the final test of one experiment.

    Args:
        approach: One of ``APPROACHES``.
        method: One of ``METHODS``, or "pann".
        settings: Experiment settings.
        dir_name: Folder inside the approach folder for database, scalers and models.
        run_mode: "optimize" or "evaluate".
        n_trials: Maximum number of trials in this call; None runs all remaining trials.
        device: "auto" (CUDA if available, else CPU), "cpu", "cuda" or "mps".
    """
    out_dir = settings.output_dir(approach, method, dir_name)
    result_dir = settings.result_dir(approach, method)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(result_dir / f"{method.upper()}.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    try:
        log.info("=== %s / %s, models in %s", approach, method, out_dir)
        seed_everything(settings.seed)
        ensure_datasets(settings)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        log.info("device: %s", device)
        experiment = RegressionExperiment(approach, method, settings, out_dir, result_dir, device)
        run_study(experiment, method.upper(), out_dir, settings, run_mode, n_trials)
    finally:
        log.removeHandler(handler)
        handler.close()


def main(argv=None):
    """Command line entry point."""
    args = parse_args(argv)
    setup_logging()
    settings = Settings(n_jobs=args.n_jobs)

    if args.data_only:
        build_all_datasets(settings)
        return

    for approach, method in select_experiments(args.approach, args.method):
        run_experiment(approach, method, settings, args.dir_name, args.run_mode, args.n_trials, args.device)


if __name__ == "__main__":
    main()
